"""Fixed B38 v2 parity boundaries, receipt chain and CPU controls."""

import math
import sys

import numpy as np
import pytest
import torch

from analysis.exp02 import decision_head as h0, decision_head_joint as joint
from analysis.exp02 import timing_b38_precision as precision, timing_b38_read as native
from analysis.exp02 import timing_b38_smoke_controls as controls
from tests.test_timing_b38_precision import tiny_smoke


def cohort(n):
    return [dict(item=str(i * 5 // n), index=i, position_type="wake",
                 online_p=0., offline_p=0., masked=False) for i in range(n)]


@pytest.mark.parametrize("key,limit,n", [
    ("masks_exact", 0, 5), ("means_ok", .003, 20), ("error_share", .0025, 400),
    ("crossing_share", .001, 1000), ("within_limit", .09, 400),
])
def test_inclusive_v2_boundaries(key, limit, n):
    steps = cohort(n)
    for step in steps:
        step.update(online_p=.25, offline_p=.25)
    # This masked step would otherwise be an outlier and a crossing.
    steps.append(dict(steps[-1], masked=True, offline_p=1., online_p=0.))
    if key == "means_ok":
        steps[0].update(online_p=.0126, offline_p=.0066)
        steps[1].update(online_p=.0066, offline_p=.0126)
    elif key == "within_limit":
        steps[0].update(online_p=.2067, offline_p=.1167)
    elif key == "error_share":
        steps[0].update(online_p=math.nextafter(.125, 1.), offline_p=.095)
        steps[1].update(online_p=.125, offline_p=.095)
    elif key == "crossing_share":
        steps[0].update(online_p=.5, offline_p=math.nextafter(.5, 0.))
        steps[1].update(online_p=.5, offline_p=math.nextafter(.5, 1.))
    result = native.evaluate_v2(steps)
    assert result["unmasked"] == n and result["passed"], result["observed"]
    assert result["observed"][key] == result["thresholds"][key] == limit
    if key in ("error_share", "crossing_share"):
        # One fewer unmasked query takes the pooled share just above its limit.
        del steps[-2]
    else:
        step = steps[-1 if key == "masks_exact" else 0]
        step["online_p"] = math.nextafter(step["online_p"], 1.)
    result = native.evaluate_v2(steps)
    assert not result["passed"] and result["observed"][key] > limit
    assert [k for k, passed in result["conditions"].items() if not passed] == [key]


def test_mean_exactly_at_limit_for_a_single_trace():
    steps = cohort(60)
    for step in steps[:3]:
        step.update(offline_p=.0066, online_p=.0126)
    for step in steps[3:6]:
        step.update(offline_p=.0126, online_p=.0066)
    result = native.evaluate_v2(steps)
    assert result["trace_mean_errors"]["0"] == .003 and result["passed"]


@pytest.mark.parametrize("passing", [True, False])
def test_v2_no_acceptance_even_on_failure(tiny_smoke, passing, monkeypatch):
    pytest.importorskip("vllm")
    root, registration = tiny_smoke("N1d", v2=True, passing=passing)
    out = root / "read"
    smoke, diagnosis = native.smoke_receipts(out, registration)
    assert native.RULE_NOTE in native.__doc__
    for record in (smoke, diagnosis):
        assert record["smoke_rule"] == "v2" and record["passed"] is passing
        assert record["rule_note"] == native.RULE_NOTE
        assert record["thresholds"] == native.V2_THRESHOLDS
    monkeypatch.setenv("RTSTREAM_ROOT", str(root.parents[3]))
    monkeypatch.setattr(native, "prediction", lambda *args: registration)
    monkeypatch.setattr(sys, "argv", ["reader", "accept-smoke", "N1d", "--approved-by", "reviewer",
                                      "--reason", "reviewed", "--max-error-limit", "1",
                                      "--diagnosis", str(out / "smoke_diagnosis.json")])
    with pytest.raises(ValueError, match="accept-smoke.*v2"):
        native.main()
    assert not (out / "smoke_acceptance.json").exists()
    replay = precision.precision(root, device="cpu")
    assert replay["diagnosis_sha256"] == h0.sha256(out / "smoke_diagnosis.json")
    assert replay["smoke_sha256"] == diagnosis["smoke_sha256"]
    assert not replay["extraction_mismatch"]
    if not passing:
        h0.save_json(out / "smoke_acceptance.json", dict(waived=["means_ok", "error_share"]))
        with pytest.raises(ValueError, match="failed under v2"):
            native.prepare_read(root, registration, False)
        assert not (out / "prediction.json").exists()
    else:
        # Receipt edits cannot alter the rule or masquerade as an older version.
        for change in (dict(thresholds=dict(native.V2_THRESHOLDS, within_limit=1)), dict(smoke_rule="v3")):
            h0.save_json(out / "smoke.json", dict(smoke, **change))
            h0.save_json(out / "smoke_diagnosis.json", dict(diagnosis, smoke_sha256=h0.sha256(out / "smoke.json")))
            with pytest.raises(ValueError, match="registration|Unsupported"):
                native.smoke_receipts(out, registration)


@pytest.mark.parametrize("suffix", ["", "_step160"])
def test_read_needs_bound_precision(tiny_smoke, monkeypatch, suffix):
    pytest.importorskip("vllm")
    monkeypatch.setenv("B38_CKPT", suffix.lstrip("_"))
    root, reg = tiny_smoke("N1m", v2=True, passing=True)
    out = root / ("read" + suffix)
    with pytest.raises(ValueError, match="smoke-precision"):
        native.prepare_read(root, reg, False)
    diag_path = out / "smoke_diagnosis.json"
    diag = h0.read_json(diag_path)
    for field in ("model_sha256", "smoke_sha256"):
        h0.save_json(diag_path, dict(diag, **{field: "other"}))
        with pytest.raises(ValueError, match="diagnosis"):
            precision.precision_inputs(root)
    h0.save_json(diag_path, diag)
    path = out / "smoke_precision.json"
    replay = precision.precision(root, device="cpu")
    for field in ("arm", "smoke_sha256", "model_sha256", "diagnosis_sha256"):
        h0.save_json(path, dict(replay, **{field: "other"}))
        with pytest.raises(ValueError, match="does not match"):
            native.prepare_read(root, reg, False)
    for mismatch in (True, None, 0):
        h0.save_json(path, dict(replay, extraction_mismatch=mismatch))
        with pytest.raises(ValueError, match="extraction_mismatch"):
            native.prepare_read(root, reg, False)
    assert not (out / "prediction.json").exists()
    h0.save_json(path, replay)
    assert native.prepare_read(root, reg, False) == reg["model_sha256"]
    registered = h0.read_json(out / "prediction.json")
    assert registered["precision_sha256"] == h0.sha256(path)
    assert native.RULE_NOTE in registered["qualification_header"].splitlines()
    assert "qualification_header" not in reg
    path.unlink()
    with pytest.raises(ValueError, match="smoke-precision"):
        native.prepare_read(root, reg, True)


def test_precision_boundary_only_extraction_gates():
    step = dict(item="a", hf_fp32_p=.9, online_p=1., extracted_p=0., hf_bf16_p=.001)
    assert not precision.summarize([step])["extraction_mismatch"]
    step["hf_bf16_p"] = math.nextafter(.001, 1.)
    assert precision.summarize([step])["extraction_mismatch"]


def test_controls_preserve_alignment_and_drop_unmatched_ends():
    steps = cohort(15)
    for i, s in enumerate(steps):
        s.update(online_p=i / 16, offline_p=i / 20)
    for offset in (-1, 1):
        actual = controls.shifted(steps, offset)
        expected = [dict(s, online_p=steps[i + offset]["online_p"]) for i, s in enumerate(steps)
                    if 0 <= i + offset < len(steps) and s["item"] == steps[i + offset]["item"]]
        assert len(actual) == 10 and actual == expected
    other = controls.biased(steps, .3)
    assert other[0]["online_p"] == 0 and other[8]["online_p"] == pytest.approx(1 / (1 + math.exp(-.3)))
    assert controls.swapped(steps, other) == other
    for field in ("item", "index", "position_type"):
        with pytest.raises(ValueError, match="identical"):
            controls.swapped(steps, [dict(other[0], **{field: "wrong"}), *other[1:]])
    with pytest.raises(ValueError):
        controls.swapped(steps, other[:-1])


def test_topk_keeps_numerator_inside_and_outside():
    probs = torch.tensor([[.4, .3, .2, .1], [.2, .1, .3, .4]], dtype=torch.float64)
    actual = controls.topk_probabilities(probs.log(), 0, (2, 3))
    expected = torch.tensor([[.4 / .7, .4 / .9], [.2 / .7, .2 / .9]], dtype=torch.float64)
    torch.testing.assert_close(actual[:, :, 0], expected)
    torch.testing.assert_close(actual[:, :, 1], probs[:, :1].expand(-1, 2))
    torch.testing.assert_close(actual[:, :, 2], probs.new_tensor([[.3, .1], [.3, .1]]))
    assert actual[:, :, 3].tolist() == [[0, 0], [1, 0]]
    assert controls.topk_stats(actual[:, 0].numpy())["topk_vs_full"]["crossings"] == 1
    assert controls.topk_stats(actual[:, 1].numpy())["topk_vs_full"]["crossings"] == 0


def test_pure_topk_strict_counts_and_crossings():
    stats = controls.topk_stats(np.array([[.01, 0, .01, 1], [.03, 0, .03, 1],
                                         [.5, .25, .5, 0], [.6, .5, .75, 0]]))
    assert stats["n"] == 4 and stats["r_outside_count"] == 2 and stats["r_outside_share"] == .5
    for metric, mean, p99, maximum in (("topk_vs_full", .0975, .2455, .25),
                                       ("outside_mass", .3225, .7425, .75)):
        assert stats[metric]["mean"] == pytest.approx(mean)
        assert stats[metric]["p99"] == pytest.approx(p99)
        assert stats[metric]["max"] == maximum
        assert stats[metric]["above"] == {"0.01": 3, "0.03": 2}
        assert stats[metric]["crossings"] == 1


def test_small_p_constructors_keep_full_probability_inside_and_at_boundary():
    full = np.array([0., .0002, .001, .049, .05, .6])
    outside = {20: [True, True, True, False, False, False], 50: [True, True, False, False, False, False]}
    bugs = controls.small_p_controls(full, outside)
    assert bugs["drop-outside-top20"].tolist() == [0., 0., 0., .049, .05, .6]
    assert bugs["drop-outside-top50"].tolist() == [0., 0., .001, .049, .05, .6]
    assert bugs["floor-1e-3"].tolist() == [.001, .001, .001, .049, .05, .6]
    assert bugs["halve-small"].tolist() == [0., .0001, .0005, .0245, .05, .6]


def test_small_p_relative_errors_use_reference_and_pool_clipped_logits():
    steps = [dict(item=item, online_p=p, offline_p=q, masked=False)
             for item, p, q in [("a", .06, .02), ("a", 0., .05), ("b", .01, .02),
                                ("b", 1., .9999), ("b", 0., .0001)]]
    steps.append(dict(item="b", online_p=1., offline_p=.01, masked=True))
    stats = native.small_p_stats(steps)
    a, b = stats["traces"].values()
    assert a == pytest.approx(dict(online_sum=.06, offline_sum=.07, small_evaluated=True, n=2, small_n=1, hazard=-1 / 7, small_hazard=2.))
    assert b == pytest.approx(dict(online_sum=1.01, offline_sum=1.02, small_evaluated=True, n=3, small_n=2, hazard=-.01 / 1.02, small_hazard=-.0101 / .0201))
    assert stats["hazard_max_abs"] == pytest.approx(1 / 7)
    assert stats["small_hazard_max_abs"] == pytest.approx(2)
    errors = [abs(math.log(p / (1 - p)) - math.log(q / (1 - q)))
              for p, q in [(.06, .02), (.0001, .05), (.01, .02), (.9999, .9999), (.0001, .0001)]]
    assert stats["logit_mean"] == pytest.approx(sum(errors) / 5)
    assert stats["logit_p99"] == pytest.approx(.96 * max(errors) + .04 * sorted(errors)[-2])
    assert stats["logit_max"] == pytest.approx(max(errors))
    assert stats["logit_share_above_01"] == stats["logit_share_above_03"] == 3 / 5


def test_small_p_zero_denominator_and_distinct_logit_bands():
    stats = native.small_p_stats([dict(item="a", online_p=.55, offline_p=.5, masked=False),
                                    dict(item="b", online_p=0., offline_p=0., masked=False)])
    assert stats["traces"]["a"]["small_hazard"] is None
    assert stats["traces"]["b"]["hazard"] is None
    assert stats["hazard_max_abs"] == pytest.approx(.1)
    assert stats["small_hazard_max_abs"] is None
    assert stats["logit_share_above_01"] == .5 and stats["logit_share_above_03"] == 0
    assert controls.candidate_limits({"real": dict(kind="real", small_p=stats)})["small_hazard_max_abs"] is None


def test_candidate_limits_are_inclusive_without_rounding():
    values = {"real a": .1, "real b": .2, "equal": .2, "above": math.nextafter(.2, 1),
              "twice": .4, "over twice": math.nextafter(.4, 1)}
    rows = {name: dict(kind="real" if name.startswith("real") else "small_p",
                       small_p=dict.fromkeys(controls.STAT_LABELS, value)) for name, value in values.items()}
    limits = controls.candidate_limits(rows)
    assert len(limits) == 7
    for pair in limits.values():
        assert pair["minimum"] == dict(threshold=.2, rejects=["above", "twice", "over twice"])
        assert pair["double"] == dict(threshold=.4, rejects=["over twice"])


def test_report_only_cutoff_for_a_passing_control():
    steps = cohort(4056)
    for step in steps:
        step.update(offline_p=.125, online_p=.125)
    for i, step in enumerate(steps[:11]):
        step["online_p"] += .02 - i / 1000
    result = native.evaluate_v2(steps)
    changes = controls.smaller_limits(result, steps, {"same": steps})
    assert result["passed"] and "error_share" not in changes
    cutoff = changes["error_above"]
    assert cutoff["rejects_real"] == ["same"]
    assert cutoff["limit"] == math.nextafter(.135 - .125, 0)
    assert sum(s["online_p"] - .125 > cutoff["limit"] for s in steps) == 11
    assert native.evaluate_v2(steps) == result


@torch.inference_mode()
def test_controls_cpu_matches_full_teacher_forcing(tiny_smoke, capsys, monkeypatch):
    for arm in controls.ARMS:
        root = tiny_smoke(arm, passing=True)
        precision.precision(root, device="cpu")
    _, wanted, extracted = precision.precision_inputs(root)
    model = joint.extraction_model(root / "final", torch.float32, "cpu")
    expected = {}
    for item, row in wanted.items():
        probabilities = model(torch.tensor([row["ids"]])).logits[0].double().softmax(-1)
        expected[item] = probabilities[[p["index"] - 1 for p in row["positions"]]]
    actual, summaries = controls.hf_topk(root / "final", wanted)
    outside = {}
    for i, k in enumerate(controls.TOP_K):
        summary = summaries[str(k)]
        for item, values in [*expected.items(), ("overall", torch.cat(list(expected.values())))]:
            top, ids = values.topk(k)
            retained = top.sum(-1)
            full = values[:, 3]
            renormalized = full / retained
            if item == "overall":
                stats = summary["overall"]
                assert actual[:, i, 0] == pytest.approx(renormalized.tolist())
                assert actual[:, i, 1] == pytest.approx(full.tolist())
                outside[k] = (ids != 3).all(-1).numpy()
                assert actual[:, i, 3].tolist() == outside[k].tolist()
            else:
                stats = summary["traces"][item]
            assert stats["n"] == len(values)
            assert stats["r_outside_count"] == (ids != 3).all(-1).sum().item()
            assert stats["r_outside_share"] == stats["r_outside_count"] / len(values)
            for key, x in (("topk_vs_full", (renormalized - full).abs()), ("outside_mass", 1 - retained)):
                assert stats[key]["mean"] == pytest.approx(x.mean().item())
                assert stats[key]["p99"] == pytest.approx(x.quantile(.99).item())
                assert stats[key]["max"] == pytest.approx(x.max().item())
                assert stats[key]["above"] == {str(t): (x > t).sum().item() for t in (.01, .03)}
            assert stats["topk_vs_full"]["crossings"] == ((renormalized < .5) != (full < .5)).sum().item()
            assert stats["outside_mass"]["crossings"] == (retained < .5).sum().item()

    calls = []
    extract = joint.extract_trace

    def counted(model, row, *args, **kwargs):
        calls.append(row)
        return extract(model, row, *args, **kwargs)

    monkeypatch.setattr(joint, "extract_trace", counted)
    data = controls.run_controls(root.parent)
    assert calls == list(wanted.values())
    assert data["topk"]["by_k"] == summaries
    report = controls.markdown(data)
    assert "## Small-p sensitivity" in report and "### Inclusive candidate limits" in report
    assert len(data["controls"]) == 28
    full = torch.cat(list(expected.values()))[:, 3].numpy()
    for name, online in controls.small_p_controls(full, outside).items():
        for suffix, reference in [("", [s["extracted_p"] for s in extracted]), (" vs HF full", full)]:
            row = data["controls"][name + suffix]
            steps = [dict(s, masked=False, online_p=float(p), offline_p=float(q))
                     for s, p, q in zip(extracted, online, reference, strict=True)]
            assert row["observed"] == pytest.approx(native.evaluate_v2(steps)["observed"])
            assert row["small_p"]["hazard_max_abs"] == pytest.approx(native.small_p_stats(steps)["hazard_max_abs"])
            if suffix:
                assert row["effect"]["mean"] == pytest.approx(np.abs(online - full).mean())
            assert name + suffix in report
    for key in ("topk_vs_full", "outside_mass"):
        assert report.count(f"`{key}`") == 12
    for row in data["controls"].values():
        assert row["unmasked"] == (5 if row["kind"] == "shift" else 10)
        assert row["passed"] == all(row["conditions"].values())
        assert sum(t["n"] for t in row["small_p"]["traces"].values()) == row["unmasked"]
    # Both tiny checkpoints have identical weights. A passed swap has to be flagged.
    name = "online N1c vs N1d160"
    assert "CONTROL_PASSED " + name in capsys.readouterr().out
    assert "CONTROL_PASSED " + name in report
    row = data["controls"][name]
    assert row["would_catch"]["within_limit"]["limit"] == math.nextafter(row["observed"]["within_limit"], 0.)
    assert row["thresholds"]["within_limit"] == .09
