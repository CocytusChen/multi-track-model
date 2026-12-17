import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from analysis.exp02 import decision_head_joint as offline
from analysis.exp02.decision_head_h1 import SURVIVE
from tests.test_joint_head import CPU, DecisionMLP, data, examples, joint, tiny_model


def fixture(layers=2):
    model = tiny_model(layers)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, DecisionMLP(16)


def mixed_steps():
    roll, teacher = examples()
    shorter = dict(roll, positions=roll["positions"][:1])
    other = dict(teacher, positions=[(2, 0, SURVIVE, -1, 0), (3, 1, SURVIVE, -1, 0)])
    return [[roll, teacher], [shorter, other]]


def run(path, model, head, *, batches=None, **options):
    path.mkdir()
    _, teacher = examples()
    return joint.train_epoch(model, head, None, batches or mixed_steps() * 3, [teacher], path, CPU, "last",
                             options.pop("coefficient", .5), micro_batch=2, global_batch=4, **options)


def log(path):
    return [json.loads(line) for line in (path / "train_log.jsonl").read_text().splitlines()]


def test_extra_ce_logging_preserves_guard_steps_and_updates(tmp_path, monkeypatch):
    def measure_at_steps():
        measurements = iter([1., 1.1, 1.01, 1.2, 1.04])
        return lambda *_: next(measurements)

    model, head = fixture()
    monkeypatch.setattr(joint, "heldout_ce", measure_at_steps())
    diagnostic = tmp_path / "diagnostic"
    result = run(diagnostic, model, head, batches=mixed_steps() * 6, guard_interval=2, ce_log_interval=1, no_save=True)
    records = log(diagnostic)
    assert [r["heldout_ce"] for r in records] == [1., 1.1, 1.01, 1.2, 1.04]
    assert [r["step"] for r in records if "stopped_ce" in r] == [2, 4]
    assert result["stopped"] and result["step"] == 4
    assert {p.name for p in diagnostic.iterdir()} == {"train_log.jsonl", "DONE_PARTIAL.json", "STOPPED_CE.json"}

    other, other_head = fixture()
    guard = iter([1., 1.01, 1.04])
    monkeypatch.setattr(joint, "heldout_ce", lambda *_: next(guard))
    without_logs = tmp_path / "default"
    run(without_logs, other, other_head, batches=mixed_steps() * 6, guard_interval=2, no_save=True)
    default_records = log(without_logs)
    assert [r["step"] for r in default_records if "heldout_ce" in r] == [0, 2, 4]
    assert [r["ce"] for r in records[1:]] == [r["ce"] for r in default_records[1:]]
    for actual, expected in zip(model.parameters(), other.parameters(), strict=True):
        assert torch.equal(actual, expected)
    with pytest.raises(ValueError, match="divide"):
        run(tmp_path / "bad", *fixture(), guard_interval=5, ce_log_interval=2, no_save=True)


def test_max_steps_keeps_full_epoch_schedule(tmp_path):
    batches = mixed_steps() * 12
    full = tmp_path / "full"
    run(full, *fixture(), batches=batches, no_save=True)
    part = tmp_path / "part"
    result = run(part, *fixture(), batches=batches, max_steps=5, no_save=True)
    assert result["step"] == 5 and result["total_steps"] == 12
    assert {p.name for p in part.iterdir()} == {"train_log.jsonl", "DONE_PARTIAL.json"}
    for a, b in zip(log(part), log(full)[:6], strict=True):
        assert {k: v for k, v in a.items() if not k.endswith("wall")} == {
            k: v for k, v in b.items() if not k.endswith("wall")}


@pytest.mark.parametrize("coefficient", [.5, 0.])
def test_option_off_and_zero_lambda_gradient(tmp_path, monkeypatch, coefficient):
    original, original_head = fixture()
    packed = [data.collate(ex, 0) for ex in mixed_steps()]
    counts = [len(batch.survival.factors) for batch in packed]
    expected_ce, expected_s = [], []
    for batch, count in zip(packed, counts, strict=True):
        ce, s, _ = joint.forward_losses(original, original_head, batch, CPU, "last", survival=bool(coefficient))
        if coefficient:
            # The original B35 backward expression.
            ((ce / len(packed)) + coefficient * s * (count / sum(counts))).backward()
        else:
            (ce / len(packed)).backward()
        expected_ce.append(ce.item())
        expected_s.append(s.item() * count)
    expected = [p.grad for p in (*original.parameters(), *original_head.parameters())]

    model, head = fixture()
    captured = []
    clip = torch.nn.utils.clip_grad_norm_

    def capture(params, *args, **kwargs):
        captured.extend(p.grad.clone() if p.grad is not None else None
                        for p in (*model.parameters(), *head.parameters()))
        return clip(params, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", capture)
    run(tmp_path / "actual", model, head, max_steps=1, coefficient=coefficient, no_save=True)
    for got, want in zip(captured, expected, strict=True):
        if want is None:
            assert got is None
        else:
            assert torch.equal(got, want)
    record = log(tmp_path / "actual")[1]
    assert record["ce"] == sum(expected_ce) / len(packed)
    if coefficient:
        assert record["s"] == sum(expected_s) / sum(counts)
    else:
        assert record["lambda_s"] == 0


@pytest.mark.parametrize(("tap", "weight", "capped"), [("last", .001, False), ("L21", 10_000., True)])
def test_cap_full_batch_body_and_uncapped_head(tap, weight, capped):
    model, head = fixture(22 if tap == "L21" else 2)
    body = tuple(model.parameters())
    head_params = tuple(head.parameters())
    packed = [data.collate(ex, 0) for ex in mixed_steps()]
    counts = [len(batch.survival.factors) for batch in packed]

    def terms():
        for batch, count in zip(packed, counts, strict=True):
            ce, s, _ = joint.forward_losses(model, head, batch, CPU, tap)
            yield ce / len(packed), weight * s * (count / sum(counts))

    for ce, _ in terms():
        ce.backward()
    ce_grad = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in body]
    model.zero_grad(set_to_none=True)
    for _, s in terms():
        s.backward()
    s_grad = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in body]
    head_grad = [p.grad.clone() for p in head_params]
    model.zero_grad(set_to_none=True)
    head.zero_grad(set_to_none=True)

    accum = joint.CappedBodyGradients(body)
    for ce, s in terms():
        accum.backward(ce, s)
    stats = accum.merge()
    ce_norm = torch.nn.utils.get_total_norm(ce_grad).item()
    s_norm = torch.nn.utils.get_total_norm(s_grad).item()
    assert stats["body_ce_grad_norm"] == pytest.approx(ce_norm)
    assert stats["body_lambda_s_grad_norm"] == pytest.approx(s_norm)
    scale = stats["grad_cap_scale"]
    if capped:
        assert 0 < scale < 1 and scale * s_norm == pytest.approx(ce_norm)
    else:
        assert scale == 1
    for p, gc, gs in zip(body, ce_grad, s_grad, strict=True):
        torch.testing.assert_close(p.grad, gc + gs * scale)
    for p, want in zip(head_params, head_grad, strict=True):
        assert torch.equal(p.grad, want)


def test_rebased_guard_uses_matching_step_and_errors_if_missing(tmp_path, monkeypatch):
    reference = tmp_path / "reference.jsonl"
    reference.write_text('{"step":0,"heldout_ce":1.0}\n{"step":1,"ce":0.5}\n{"step":2,"heldout_ce":1.2}\n'
                         '{"step":4,"heldout_ce":0.8}\n')
    values = iter([1.])
    monkeypatch.setattr(joint, "heldout_ce", lambda *_: next(values))
    out = tmp_path / "rebase"
    with pytest.raises(ValueError, match="missing heldout_ce at step 1"):
        run(out, *fixture(), guard_reference=reference, guard_interval=1, no_save=True)
    assert len(log(out)) == 1

    values = iter([1., 1.1, 1.05, 0.88, 0.9])
    out = tmp_path / "rebase_stop"
    result = run(out, *fixture(), batches=mixed_steps() * 6, guard_reference=reference,
                 guard_interval=2, ce_log_interval=1, no_save=True)
    records = log(out)
    assert records[2]["guard_reference_ce"] == 1.2
    assert records[2]["heldout_ce"] == 1.05 and not records[2]["stopped_ce"]
    assert result["stopped"] and result["step"] == 4 and result["guard_reference_ce"] == .8


def test_tagged_calibration_extraction_and_summary(tmp_path):
    base = tmp_path / "B"
    base.mkdir()
    dest, calib = joint.training_paths(tmp_path, "B", "cap")
    assert dest == tmp_path / "B_cap" and calib == base / "calib.json"
    assert joint.training_paths(tmp_path, "B", None) == (base, calib)
    with pytest.raises(ValueError, match="tagged arm"):
        joint.training_paths(tmp_path, "B", "../../elsewhere")
    metadata = dict(arm="B", init_sha256="fixture")
    calib.write_text(json.dumps(dict(metadata, **{"lambda": .5})))
    assert joint.calibrated_lambda(calib, metadata, 0., "cap") == 0.
    assert joint.calibrated_lambda(calib, metadata, None, "cap") == .5
    with pytest.raises(ValueError, match="requires --tag"):
        joint.calibrated_lambda(calib, metadata, 0., None)
    with pytest.raises(ValueError, match="identity"):
        joint.calibrated_lambda(calib, dict(arm="A"), 0., "cap")

    (dest / "final").mkdir(parents=True)
    for rel in ("DONE", "final/DONE", "head.pt"):
        (dest / rel).write_text("fixture")
    job = offline.extraction_job(SimpleNamespace(out=tmp_path), dict(manifest_sha256="m", shards=1), dest.name)
    assert job["tap"] == "L21" and joint.run_arm("A_cap_rb") == "A"
    arms = offline.summary_arms(tmp_path)
    assert arms == ["A", "B", "B_cap"]
    points = [dict(bias=bias, source=source, metrics={key: .8 for key in offline.METRICS})
              for source in offline.SOURCES for bias in (0., .5)]
    report = dict(operating_points=points, selected_bias=0., first_post_r_bias=.5, passed=True)
    statuses = {name: "Pending" for name in ("Trained A", "Trained B", *offline.REFERENCES)}
    offline.write_summary(tmp_path, {"Trained B_cap": report}, statuses, arms)
    summary = (tmp_path / "summary.md").read_text()
    assert summary.count("| Trained B_cap |") == 1 and "+0<br>+0.5" in summary


def test_order_assertion_detects_reordered_rows(monkeypatch):
    batches = mixed_steps() * 200
    digest = joint.batch_order_digest(batches, accumulation=8)
    monkeypatch.setattr(joint, "B35_FIRST_50_BATCH_SHA256", digest)
    assert joint.verify_b35_batch_order(batches) == digest
    batches[0] = list(reversed(batches[0]))
    with pytest.raises(ValueError, match="row order"):
        joint.verify_b35_batch_order(batches)


def test_tagged_gates_update_selected_report_and_summarize_all(tmp_path, monkeypatch):
    collection = tmp_path / "collect.json"
    collection.write_text(json.dumps({"heldout_items": {"rollout": ["r"], "export": ["e"]}}))
    paths = {}
    for label, name in (("Trained A_cap", "A_cap"), ("Trained B_cap", "B_cap"),
                        *zip(offline.REFERENCES, ("frozen_a", "frozen_b", "oracle"), strict=True)):
        root = tmp_path / name
        root.mkdir()
        paths[label] = root / "head.pt"
        joint.save_head(paths[label], DecisionMLP(16), "last")
        if label.startswith("Trained"):
            (root / "DONE").touch()
    existing = tmp_path / "B_cap/gates.json"
    existing.write_text("existing report")
    jobs = {"A_cap": {"tap": "last"}, "B_cap": {"tap": "L21"}}
    monkeypatch.setattr(offline, "completed_extraction", lambda args, original, arm: jobs.get(arm))
    monkeypatch.setattr(offline.arrival, "Features", lambda args: SimpleNamespace(job={}))
    monkeypatch.setattr(offline, "COHORT_SIZES", {"rollout": 1, "export": 1})
    columns = dict(source=np.array(["rollout", "export"]), item=np.array(["r", "e"]))
    monkeypatch.setattr(offline, "score_logits", lambda *_: (columns, dict.fromkeys(paths, np.zeros(2)), paths))
    monkeypatch.setattr(offline.arrival, "render", lambda *_: "# B34e gates")
    metrics = dict(too_early=5., mid=3., post_r_wake=.8, auc=.96, reopen_pct=.2, too_late=10.)
    monkeypatch.setattr(offline.arrival, "score", lambda d, z, items, bias: dict(
        bias=bias, metrics=metrics, gates=offline.arrival.gate_flags(metrics), passed=True))
    offline.gates(SimpleNamespace(out=tmp_path, run=tmp_path, arm="A_cap"))
    assert (tmp_path / "A_cap/gates.json").is_file() and (tmp_path / "A_cap/head_folded.pt").is_file()
    assert existing.read_text() == "existing report"
    summary = (tmp_path / "summary.md").read_text()
    assert summary.count("| Trained A_cap |") == summary.count("| Trained B_cap |") == 1
