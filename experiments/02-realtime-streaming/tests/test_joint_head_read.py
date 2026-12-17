"""CPU checks for the B35f schedule, registration and read receipts."""

from datetime import datetime, timedelta
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from analysis.exp02 import decision_head as h0, decision_head_h1 as h1, decision_head_read as read
from rtstream.decision_head_h1 import (
    REQUEST_KEY, R_ID, DecisionMLP, listening_contexts, load_head, mid_thought_test,
)
from tests.test_decision_head_h1 import MARKERS


class Tokenizer:
    all_special_ids = [99, *range(101, 107)]

    def decode(self, tokens, *, clean_up_tokenization_spaces):
        assert clean_up_tokenization_spaces is False
        return {6: "。 ", 7: "a\nb"}.get(tokens[0], "word")


def test_restricted_matches_causal_positions_and_masks_action_dependent_end():
    seq = [1, 101, 5, 6, 5, 7, 5, 99, 5, 105, 5, 102, 8, 104, 5, 106, 101]
    roles = ["env" if i in (0, 9, 15) else "model" for i in range(len(seq))]
    trace = dict(ids=seq, roles=roles, clock_at=list(range(len(seq))), prompt_len=1,
                 clock=len(seq), spec=dict(id="toy", units=["Question?"]), arrivals=[(0, 0, 0)])
    positions = h1.listening_positions(trace, MARKERS, lambda x: x in (6, 7), lambda x: x < 99, {})
    contexts = dict(listening_contexts(trace, MARKERS))
    masked = mid_thought_test(Tokenizer())
    assert set(contexts) == {p["index"] for p in positions}
    labels = np.array([p["type"] for p in positions])
    causal = []
    for p in positions:
        i = p["index"]
        blocked = masked(**contexts[i], previous=seq[i - 1])
        assert blocked == (h1.POSITION_TYPES[p["position_type"]] == "mid_thought")
        causal.append(not blocked)
    assert set(h1.POSITION_TYPES[p["position_type"]] for p in positions) == set(h1.POSITION_TYPES)
    diff = read.difference(h1.query_points(labels), np.array(causal), labels)
    assert diff["by_type"] == {"thought_end": 2} and diff["added"] == 0
    assert diff["share"] == 2 / diff["offline_queries"]


def test_restricted_v1_raw_probabilities_follow_each_token_and_batch_move(monkeypatch):
    pytest.importorskip("vllm")
    from transformers import AutoTokenizer
    from rtstream import vllm_decision_head_h1 as hook
    from vllm.v1.sample.logits_processor.interface import BatchUpdate, MoveDirectionality

    monkeypatch.setenv("RT_DECISION_QUERY", "restricted")
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    monkeypatch.setattr(hook, "STREAM_MASK", None)
    monkeypatch.setattr(hook, "MID_MASK", None)
    cfg = SimpleNamespace(model_config=SimpleNamespace(tokenizer="local"))
    proc = hook.H1RequestMask(cfg, torch.device("cpu"), False)
    active = SimpleNamespace(extra_args={REQUEST_KEY: True, "thinking": True, "previous_model": False})
    reply = SimpleNamespace(extra_args={REQUEST_KEY: False})
    generated = []
    proc.update_state(BatchUpdate(2, [], [(0, active, [5], generated), (1, reply, [5], [])], []))
    base = torch.randn(2, R_ID + 2)
    monkeypatch.setattr(hook.Qwen3ForCausalLM, "compute_logits", lambda *_: base)
    model = hook.Qwen3WithH1.__new__(hook.Qwen3WithH1)
    torch.nn.Module.__init__(model)
    model.h1_head = DecisionMLP(2)
    hidden = torch.randn(2, 2)
    expected = hook.hidden_head_logits(model.h1_head, hidden).sigmoid()
    logits = model.compute_logits(hidden)
    torch.testing.assert_close(logits.softmax(-1)[0, R_ID], expected[0])
    assert torch.equal(logits[1], base[1])
    generated.append(5)
    proc.update_state(None)
    logits = model.compute_logits(hidden)
    assert logits.softmax(-1)[0, R_ID].item() == 0
    assert torch.equal(logits[:, :R_ID], base[:, :R_ID])
    assert torch.equal(logits[:, R_ID + 1:], base[:, R_ID + 1:])
    proc.update_state(BatchUpdate(2, [], [], [(0, 1, MoveDirectionality.SWAP)]))
    assert hook.MID_MASK.tolist() == [False, True]
    generated.append(6)
    proc.update_state(None)
    torch.testing.assert_close(model.compute_logits(hidden).softmax(-1)[1, R_ID], expected[1])


@pytest.fixture
def arm(tmp_path):
    root = tmp_path / "A_fixture"
    (root / "final").mkdir(parents=True)
    (root / "final/DONE").write_text("trained")
    read.joint.save_head(root / "head.pt", DecisionMLP(3), "last")
    digest = h0.sha256(root / "head.pt")
    job = dict(head_sha256=digest, checkpoint_receipt_sha256=h0.sha256(root / "final/DONE"))
    label = f"Trained {root.name}"
    metrics = dict(too_early=13., mid_uncorrected=5., mid=8., too_late=19., post_r_wake=.73)
    points = [dict(source="rollout", bias=bias, metrics=metrics) for bias in (1., 1.5)]
    table = dict(jobs={root.name: job}, schedules={
        "restricted": {label: dict(first_post_r_bias=1.5)},
        "causal_restricted": {label: dict(head_sha256=digest, operating_points=points)}})
    return root, table


@pytest.mark.parametrize("bias", [None, 1.])
def test_fold_and_prediction(arm, bias):
    root, table = arm
    (root / "head_folded.pt").write_bytes(b"keep")
    prediction = read.fold(root, table, bias)
    assert prediction == read.preflight(root, bias, smoke_required=False)
    assert prediction["predicted"]["mid"] == 8.
    assert prediction["keep_rule"]["mid_sentence"] == ["<=", 5.3]
    assert prediction["head_sha256"] == h0.sha256(root / read.FOLDED)
    original, _ = load_head(root / "head.pt")
    folded, saved = load_head(root / read.FOLDED, deploy=True)
    assert saved["bias"] == (1.5 if bias is None else bias)
    x = torch.randn(10, 3)
    torch.testing.assert_close(folded(x), original(x) + saved["bias"])
    assert (root / "head_folded.pt").read_bytes() == b"keep"
    with pytest.raises(FileExistsError):
        read.fold(root, table, bias)


def test_read_needs_registration_passing_smoke_and_matching_resume_receipt(arm):
    root, table = arm
    with pytest.raises(FileNotFoundError, match="prediction.json"):
        read.preflight(root)
    prediction = read.fold(root, table)
    out = root / "read_restricted"
    with pytest.raises(FileNotFoundError, match="smoke.json"):
        read.preflight(root)
    smoke = dict(schedule="restricted", head_sha256=prediction["head_sha256"], features=prediction["features"],
                 passed=True, traces=[dict(masked=1, masked_nonzero=0)] * 5)
    for invalid in [dict(passed=False), dict(head_sha256="wrong"), dict(schedule="unrestricted")]:
        h0.save_json(out / "smoke.json", dict(smoke, **invalid))
        with pytest.raises(ValueError, match="smoke"):
            read.preflight(root)
    h0.save_json(out / "smoke.json", smoke)
    assert read.preflight(root) == prediction
    with pytest.raises(ValueError, match="bias"):
        read.preflight(root, 1.)
    (out / "eval").mkdir()
    with pytest.raises(ValueError, match="receipt"):
        read.preflight(root)
    receipt = out / "h1_head.sha256"
    receipt.write_text("stale")
    with pytest.raises(ValueError, match="different head"):
        read.preflight(root)
    receipt.write_text(prediction["head_sha256"])
    assert read.preflight(root) == prediction


@pytest.fixture
def near_miss(arm):
    root, table = arm
    prediction = read.fold(root, table)
    traces = [dict(item=f"corr/{i}", masked=i, masked_nonzero=0, mean_error=.0005 * i,
                   max_error=.0304 if i == 2 else .01) for i in range(5)]
    smoke = dict(schedule="restricted", head_sha256=prediction["head_sha256"], features=prediction["features"],
                 passed=False, absolute_tolerance=.03, traces=traces)
    out = root / "read_restricted"
    h0.save_json(out / "smoke.json", smoke)
    return out, prediction, smoke


APPROVAL = dict(approved_by="reviewer", reason="Consistent with bf16 noise.", max_error_limit=.0304)


def test_accept_smoke_preserves_receipts_and_reports_deviation(near_miss):
    out, prediction, smoke = near_miss
    path = out / "smoke_acceptance.json"
    original = {p: h0.sha256(p) for p in (out / "smoke.json", out / "prediction.json", out.parent / read.FOLDED)}
    with pytest.raises(ValueError, match="acceptance"):
        read.preflight(out.parent)
    read.accept_smoke(out.parent, prediction["bias"], **APPROVAL)
    record = h0.read_json(path)
    legacy = dict(smoke_sha256=original[out / "smoke.json"], head_sha256=prediction["head_sha256"],
                  approved_by=APPROVAL["approved_by"], reason=APPROVAL["reason"], observed_max_error=.0304,
                  trace_mean_errors={t["item"]: t["mean_error"] for t in smoke["traces"]},
                  max_error_limit=.0304, accepted_at_utc=record["accepted_at_utc"])
    assert path.read_bytes() == (json.dumps(legacy, indent=2) + "\n").encode()
    assert read.verified_smoke(out, prediction) == (smoke, legacy)
    assert datetime.fromisoformat(record["accepted_at_utc"]).utcoffset() == timedelta(0)
    assert record["smoke_sha256"] == original[out / "smoke.json"]
    assert record["head_sha256"] == prediction["head_sha256"]
    assert record["observed_max_error"] == .0304
    assert record["trace_mean_errors"] == {t["item"]: t["mean_error"] for t in smoke["traces"]}
    assert APPROVAL.items() <= record.items()
    assert read.preflight(out.parent) == prediction
    with pytest.raises(FileExistsError):
        read.accept_smoke(out.parent, **dict(APPROVAL, reason="Replacement"))
    assert h0.read_json(path) == record
    assert all(h0.sha256(p) == digest for p, digest in original.items())
    (out / "vs_timing_w2").mkdir()
    report = dict(candidate=dict(too_early=dict(rate=.12), mid_sentence=dict(rate=.09), too_late=dict(rate=.24)))
    h0.save_json(out / "vs_timing_w2/report.json", report)
    read.compare(out, prediction)
    text = (out / "predicted_vs_observed.md").read_text()
    assert all(s in text for s in ("deviation", "corr/2", "0.0304", "tolerance of 0.03", "reviewer", APPROVAL["reason"]))


@pytest.fixture
def diagnosed(near_miss, monkeypatch):
    pytest.importorskip("vllm")
    from rtstream import vllm_decision_head_h1 as hook

    out, prediction, smoke = near_miss
    settings = SimpleNamespace(out=out.parent.parent, run=out.parent, base=out.parent)
    monkeypatch.setenv("RTSTREAM_ROOT", str(settings.out))
    monkeypatch.setattr(read, "settings", lambda _: settings)
    monkeypatch.setattr(read.joint.h1_fit, "feature_manifest", lambda *_: {})
    monkeypatch.setattr(read.joint, "completed_extraction", lambda *_: prediction["features"])
    monkeypatch.setenv("RT_DECISION_HEAD", "")
    monkeypatch.setenv("RT_DECISION_QUERY", "")

    def replay(run, base, features, positions_path, *, steps):
        assert run == out.parent and base == run / "final" and features == prediction["features"]
        for trace in smoke["traces"]:
            for i in range(16):
                masked = i in (6, 8)
                error = trace["max_error"] if i == 7 else 0.
                steps.append(dict(item=trace["item"], index=i, masked=masked, offline_p=.1,
                                  online_p=0. if masked else .1 + error, abs_error=None if masked else error))
        return smoke

    monkeypatch.setattr(hook, "_smoke_report", replay)
    monkeypatch.setattr(sys, "argv", ["read", "smoke-diagnose", out.parent.name])
    read.main()
    path = out / "smoke_diagnosis.json"
    diagnosis = h0.read_json(path)
    assert diagnosis["conditions"]["auto_accept"] is True
    assert diagnosis["reproduces_smoke"]["outlier_is_argmax"]
    outlier, = diagnosis["outliers"]
    assert [outlier[k]["index"] for k in ("previous", "next")] == [5, 9]
    return path, diagnosis


@pytest.mark.parametrize("problem", ["smoke_sha256", "head_sha256", "auto_accept", None])
def test_accept_diagnosis_cli(near_miss, diagnosed, monkeypatch, capsys, problem):
    out, prediction, smoke = near_miss
    path, diagnosis = diagnosed
    if problem == "auto_accept":
        diagnosis["conditions"]["auto_accept"] = False
    elif problem:
        diagnosis[problem] = "stale"
    if problem:
        h0.save_json(path, diagnosis)
    monkeypatch.setattr(sys, "argv", ["read", "accept-smoke", out.parent.name, "--approved-by", "reviewer",
                                     "--reason", "Isolated deviation", "--max-error-limit", ".046",
                                     "--diagnosis", str(path)])
    acceptance = out / "smoke_acceptance.json"
    if problem:
        with pytest.raises(SystemExit) as exc:
            read.main()
        assert exc.value.code == 2 and problem in capsys.readouterr().err
        assert not acceptance.exists()
        return
    read.main()
    record = h0.read_json(acceptance)
    assert record["diagnosis_sha256"] == h0.sha256(path)
    for key in ("outliers", "histogram", "conditions"):
        assert record[f"diagnosis_{key}"] == diagnosis[key]
    assert read.verified_smoke(out, prediction) == (smoke, record)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="diagnosis"):
        read.verified_smoke(out, prediction)
    path.unlink()
    assert read.verified_smoke(out, prediction) == (smoke, record)


@pytest.mark.parametrize("passed", [None, True])
def test_diagnose_requires_existing_failed_smoke(near_miss, monkeypatch, capsys, passed):
    out, _, smoke = near_miss
    path = out / "smoke.json"
    if passed is None:
        path.unlink()
    else:
        h0.save_json(path, dict(smoke, passed=True))
    monkeypatch.setenv("RTSTREAM_ROOT", str(out.parent.parent))
    monkeypatch.setattr(read, "settings", lambda _: SimpleNamespace(out=out.parent.parent))
    monkeypatch.setattr(sys, "argv", ["read", "smoke-diagnose", out.parent.name])
    with pytest.raises(SystemExit) as exc:
        read.main()
    assert exc.value.code == 2 and "smoke.json" in capsys.readouterr().err
    assert not (out / "smoke_diagnosis.json").exists()


@pytest.mark.parametrize("problem", ["mask", "no masks", "head", "features", "schedule", "count", "resume"])
def test_accept_smoke_refuses_invalid_receipts(near_miss, problem):
    out, _, smoke = near_miss
    if problem == "mask":
        smoke["traces"][1]["masked_nonzero"] = 1
    elif problem == "no masks":
        for trace in smoke["traces"]:
            trace["masked"] = 0
    elif problem == "head":
        smoke["head_sha256"] = "stale"
    elif problem == "features":
        smoke["features"] = {}
    elif problem == "schedule":
        smoke["schedule"] = "unrestricted"
    elif problem == "count":
        smoke["traces"].pop()
    elif problem == "resume":
        (out / "h1_head.sha256").write_text("stale")
    h0.save_json(out / "smoke.json", smoke)
    with pytest.raises(ValueError):
        read.accept_smoke(out.parent, **APPROVAL)
    assert not (out / "smoke_acceptance.json").exists()


@pytest.mark.parametrize("override", [dict(max_error_limit=.03), dict(max_error_limit=float("nan")),
                                      dict(bias=0), dict(approved_by=""), dict(reason=" ")])
def test_accept_smoke_refuses_invalid_approval(near_miss, override):
    out, _, _ = near_miss
    with pytest.raises(ValueError):
        read.accept_smoke(out.parent, **(APPROVAL | override))
    assert not (out / "smoke_acceptance.json").exists()


@pytest.mark.parametrize("field", ["smoke_sha256", "head_sha256", "max_error_limit", "observed_max_error", "reason"])
def test_preflight_rechecks_smoke_acceptance(near_miss, field):
    out, _, _ = near_miss
    record = read.accept_smoke(out.parent, **APPROVAL)
    if field == "smoke_sha256":
        path = out / "smoke.json"
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        record[field] = "" if field in ("head_sha256", "reason") else .03
        h0.save_json(out / "smoke_acceptance.json", record)
    with pytest.raises(ValueError, match="smoke"):
        read.preflight(out.parent)


def test_passing_smoke_ignores_stale_acceptance(near_miss):
    out, prediction, smoke = near_miss
    read.accept_smoke(out.parent, **APPROVAL)
    smoke["traces"][2]["max_error"] = .03
    h0.save_json(out / "smoke.json", dict(smoke, passed=True))
    assert read.preflight(out.parent) == prediction


def test_observed_factor_uses_raw_mid_and_overall_lateness(arm):
    root, table = arm
    prediction = read.fold(root, table)
    out = root / "read_restricted"
    (out / "vs_timing_w2").mkdir()
    report = dict(candidate=dict(too_early=dict(rate=.12), mid_sentence=dict(rate=.09), too_late=dict(rate=.24)))
    h0.save_json(out / "vs_timing_w2/report.json", report)
    assert read.compare(out, prediction) == pytest.approx(1.8)
    assert "| Too late | 19.0000 | 24.0000 |" in (out / "predicted_vs_observed.md").read_text()


def test_query_error_distribution_uses_strict_thresholds():
    pytest.importorskip("vllm")
    from rtstream.vllm_decision_head_h1 import query_error_stats

    stats = query_error_stats([.04, .01, .02, .03, 0.])
    assert stats["error_quantiles"] == pytest.approx(dict(p50=.02, p90=.036, p99=.0396, max=.04))
    assert stats["error_counts_above"] == {"0.01": 3, "0.02": 2, "0.03": 1}
    empty = query_error_stats([])
    assert empty["max_error"] == empty["mean_error"] == 0
    assert empty["error_quantiles"]["p50"] is None
    assert not any(empty["error_counts_above"].values())


def test_diagnosis_histogram_edges():
    pytest.importorskip("vllm")
    from rtstream.vllm_decision_head_h1 import error_histogram

    edges = [0., .0001, .001, .003, .01, .02, .03, .046]
    histogram = error_histogram(edges + [math.nextafter(x, 0.) for x in edges[1:]] + [.09])
    assert histogram["total"] == 16
    assert list(histogram["bins"].values()) == [2] * 8
    assert list(error_histogram(edges)["bins"].values()) == [1] * 8


@pytest.mark.parametrize("problem,failed", [
    (None, None), ("both_high", None), ("two", "single_isolated"), ("neighbour", "single_isolated"),
    ("edge", "single_isolated"), ("crossing", "threshold_side"),
    ("mean_error", "means_ok"), ("masked_nonzero", "masks_exact"), ("max_error", "within_limit"),
])
def test_diagnosis_conditions(problem, failed):
    pytest.importorskip("vllm")
    from rtstream.vllm_decision_head_h1 import diagnosis_conditions, query_outliers

    queries = [dict(item="a", index=i, offline_p=.12, online_p=.15, abs_error=.03) for i in [1, 3, 10, 11]]
    queries[1].update(online_p=.166, abs_error=.046)
    if problem == "two":
        queries[-1].update(online_p=.16, abs_error=.04)
    elif problem == "neighbour":
        queries[2].update(online_p=.151, abs_error=.031)
    elif problem == "edge":
        queries[0]["item"] = "previous-trace"
    elif problem == "crossing":
        queries[1].update(offline_p=.454, online_p=.5)
    elif problem == "both_high":
        queries[1].update(offline_p=.5, online_p=.546)
    outliers = query_outliers(queries)
    if problem == "edge":
        assert outliers[0]["previous"] is None
    elif problem is None:
        assert outliers[0]["previous"] == dict(index=1, abs_error=.03)
        assert outliers[0]["next"] == dict(index=10, abs_error=.03)
    elif problem == "neighbour":
        assert outliers[0]["next"]["abs_error"] == .031
    elif problem == "two":
        assert len(outliers) == 2 and outliers[-1]["next"] is None
    trace = dict(mean_error=.003, masked_nonzero=0, max_error=.046)
    changed = trace.copy()
    if problem in trace:
        changed[problem] += .00001 if problem != "masked_nonzero" else 1
    for rerun, original in [(changed, trace), (trace, changed)]:
        result = diagnosis_conditions(outliers, [rerun], [original])
        assert result["auto_accept"] is (failed is None)
        if failed:
            assert result[failed] is False


def test_restricted_smoke_requires_exact_zero_even_within_tolerance(tmp_path, monkeypatch):
    vllm = pytest.importorskip("vllm")
    from rtstream import vllm_decision_head_h1 as hook

    items = list("abcde")
    positions = [dict(index=i, target=h1.SURVIVE, position_type=h1.POSITION_TYPES.index(kind))
                 for i, kind in enumerate(("after_input", "mid_thought"), 1)]
    positions.append(dict(index=3, target=h1.PROBE, position_type=0))
    manifest = tmp_path / "positions.jsonl.gz"
    h0.save_positions_manifest(manifest, [dict(item=item, ids=[105, 5], source="rollout", split="heldout",
                                               positions=positions) for item in items])
    features = dict(shards=1, manifest_sha256=h0.sha256(manifest))
    (tmp_path / "feats").mkdir()
    np.savez(tmp_path / "feats/000.npz", item=np.repeat(items, 2), index=np.tile([1, 2], 5),
             source=["rollout"] * 10, target=[h1.SURVIVE] * 10, h=np.zeros((10, 3)))
    head = DecisionMLP(3)
    with torch.no_grad():
        head[-1].weight.zero_()
        head[-1].bias.zero_()
    path = tmp_path / read.FOLDED
    read.joint.save_head(path, head, "last", features=features)
    monkeypatch.setenv("RT_DECISION_HEAD", str(path))
    monkeypatch.setenv("RT_DECISION_QUERY", "restricted")
    contexts = {item: {i: dict(thinking=True, previous_model=i == 2) for i in [1, 2]} for item in items}
    monkeypatch.setattr(hook, "smoke_contexts", lambda *_: contexts)
    monkeypatch.setattr(hook, "llm_options", lambda: {})
    monkeypatch.setattr(vllm, "SamplingParams", SimpleNamespace)

    def generate(prompts, params, **kwargs):
        assert [p.extra_args["previous_model"] for p in params] == [False, True]
        return [SimpleNamespace(outputs=[SimpleNamespace(logprobs=[{R_ID: SimpleNamespace(logprob=lp)}])])
                for lp in [np.log(probability), blocked]]

    monkeypatch.setattr(vllm, "LLM", lambda *a, **kw: SimpleNamespace(generate=generate))
    out = tmp_path / "read_restricted"
    out.mkdir()
    receipt = out / "smoke.json"
    probability = .51
    blocked = -np.inf
    hook.smoke(tmp_path, tmp_path, features, receipt=receipt)
    result = h0.read_json(receipt)
    error = abs(math.exp(np.log(probability)) - .5)
    expected = dict(passed=True, head_sha256=h0.sha256(path), features=features, absolute_tolerance=.03,
                    traces=[dict(item=item, steps=2, **hook.query_error_stats([error]), queries=1, masked=1,
                                 masked_nonzero=0) for item in items], schedule="restricted")
    assert receipt.read_bytes() == (json.dumps(expected, indent=2) + "\n").encode()
    assert result["passed"] and len(result["traces"]) == 5
    assert all(t["masked"] == t["queries"] == 1 for t in result["traces"])
    for trace in result["traces"]:
        assert trace["error_quantiles"] == pytest.approx(dict(p50=.01, p90=.01, p99=.01, max=.01))
        assert trace["error_counts_above"]["0.02"] == 0
    blocked = np.log(.001)
    with pytest.raises(RuntimeError, match="probability tolerance"):
        hook.smoke(tmp_path, tmp_path, features, receipt=receipt)
    original = h0.read_json(receipt)
    assert not original["passed"]

    # A rerun with different errors and exact masks must still produce a report.
    probability = .54
    blocked = -np.inf
    kwargs = dict(original=original, smoke_sha256=h0.sha256(receipt))
    hook.smoke_diagnose(tmp_path, tmp_path, features, **kwargs)
    diagnosis = h0.read_json(out / "smoke_diagnosis.json")
    assert diagnosis["smoke_sha256"] == kwargs["smoke_sha256"] == h0.sha256(receipt)
    assert diagnosis["head_sha256"] == expected["head_sha256"]
    assert diagnosis["features"] == features and diagnosis["schedule"] == "restricted"
    assert [(s["item"], s["index"]) for s in diagnosis["steps"]] == [(item, i) for item in items for i in [1, 2]]
    query, mask = diagnosis["steps"][:2]
    assert query["abs_error"] == pytest.approx(.04) and not query["masked"]
    assert mask == dict(item="a", index=2, position_type="mid_thought", masked=True, offline_p=.5,
                        online_p=0., abs_error=None, online_logp_is_neg_inf=True)
    assert diagnosis["histogram"]["total"] == len(diagnosis["outliers"]) == 5
    assert all(t["masked"] == 1 and t["masked_nonzero"] == 0 for t in diagnosis["trace_stats"])
    assert not diagnosis["conditions"]["masks_exact"] and not diagnosis["conditions"]["auto_accept"]
    comparison = diagnosis["reproduces_smoke"]
    assert comparison["argmax"] == dict(item="a", index=1)
    for metric in ("max_error", "mean_error"):
        assert comparison["traces"][0][metric] == pytest.approx(dict(smoke=.01, diagnosis=.04, abs_difference=.03))
    with pytest.raises(FileExistsError):
        hook.smoke_diagnose(tmp_path, tmp_path, features, **kwargs)


def test_restricted_driver_stops_on_mode_change_and_passes_prefix_flags(monkeypatch):
    from rtstream.drivers.common import Plan
    from rtstream.drivers.steprule import StepRuleDriver
    from tests.driver_helpers import completion, toy_driver

    vllm = pytest.importorskip("vllm")
    import vllm.inputs
    monkeypatch.setattr(vllm, "SamplingParams", SimpleNamespace)
    monkeypatch.setattr(vllm.inputs, "TokensPrompt", SimpleNamespace)
    monkeypatch.setenv("RT_DECISION_QUERY", "restricted")
    monkeypatch.delenv("RT_R_BIAS", raising=False)
    monkeypatch.delenv("RT_DECISION_POINTS_ONLY", raising=False)
    t, r, end = MARKERS.t, MARKERS.r, MARKERS.end

    def generate(prompts, params, **kwargs):
        prev, sampling = prompts[0].prompt_token_ids[-1], params[0]
        if prev == 70:
            assert t in sampling.stop_token_ids
            assert sampling.extra_args == {REQUEST_KEY: True, "thinking": False, "previous_model": False}
            return [completion([t], [{t: -.2, r: -100}])]
        if prev == t:
            assert sampling.extra_args == {REQUEST_KEY: True, "thinking": True, "previous_model": True}
            return [completion([5, 6, r], [{5: -.1, r: -100}, {6: -.2, r: -np.inf}, {r: 0.}])]
        assert prev == r and sampling.extra_args == {REQUEST_KEY: False}
        return [completion([80, end], [{80: -.1}, {end: -.1}])]

    driver = toy_driver(StepRuleDriver, MARKERS, generate)
    driver.h1_enabled = True
    result, = driver.run([Plan([99], [(0, [70], True)], 20)], "tsample", 1., seed=25)
    assert result.split_p == [0., 0., 0., 1.]
