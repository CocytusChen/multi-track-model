from types import SimpleNamespace

import numpy as np
import pytest

from analysis.exp02 import decision_head as h0, decision_head_trace as h0b, timing_policy as policy
from rtstream.format import Ids


def test_natural_and_balanced_bce():
    y = np.array([0, 0, 0, 1])
    h = np.zeros((4, 2))
    w = np.zeros(2)
    offset = np.full(4, -2.)
    natural = h0.class_weights(y, np.float64, "natural")
    balanced = h0.class_weights(y, np.float64)
    np.testing.assert_array_equal(natural, [.25] * 4)
    np.testing.assert_allclose(balanced, [1 / 6] * 3 + [.5])
    plain, _ = h0.offset_logistic(w, h, offset, y, natural, w, 0)
    reweighted, _ = h0.offset_logistic(w, h, offset, y, balanced, w, 0)
    assert plain == pytest.approx((3 * np.logaddexp(0., 2.) + np.logaddexp(0., -2.)) / 4)
    assert reweighted == pytest.approx((np.logaddexp(0., 2.) + np.logaddexp(0., -2.)) / 2)


def test_failed_fit_reports_nonconvergence(tmp_path):
    result = SimpleNamespace(success=False, nit=2000, nfev=2115, status=1,
                             message="iteration limit", jac=np.array([.01, -.02]))
    with pytest.raises(RuntimeError, match="did not converge after 2000 iterations"):
        h0.require_converged(result, {"fit_class_counts": [17, 3]}, tmp_path)
    assert not (tmp_path / "w.npy").exists()
    report = h0.read_json(tmp_path / "report.json")
    assert report["converged"] is False
    assert report["failure"]["gradient_inf_norm"] == .02
    assert report["fit_class_counts"] == [17, 3]


def test_after_reply_end_and_later_segment_use_observed_targets():
    typ = np.array(["after_reply_end", "reply_segment", "reply_segment", "inside_reply", "wake", "mid_thought"])
    y, in_loss = h0.observed_reply_targets(typ, np.array([-2, 1, 0, -2, -1, 0]),
                                          np.array([False, True, False, False, False, True]))
    assert y.tolist() == [0, 1, 0, -2, -1, 0]
    assert in_loss.tolist() == [True, True, True, False, False, True]
    with pytest.raises(ValueError, match="Missing observed action"):
        h0.observed_reply_targets(typ[:3], np.array([-2, -1, 0]), in_loss[:3])


def test_trace_causal_positions_and_horizon(monkeypatch):
    monkeypatch.setattr(policy, "draw", lambda *_: 40)
    ids = Ids(t=101, r=102, sleep=103, end=104, sleep_k={}, in_d={0: 105}, wake_k={1: 106}, now_s={})
    trace = dict(spec=dict(id="item", units=["question continued", " here."]), prompt_len=1,
                 ids=[1, 105, 2, ids.t, 4, 5, 6, 105, 7, 106, ids.r, 8, ids.end, 106, ids.t, 9, ids.sleep],
                 roles=["env"] * 3 + ["model"] * 4 + ["env"] * 3 + ["model"] * 3 + ["env"] + ["model"] * 3,
                 clock_at=[0, 10, 10, 10, 11, 12, 13, 30, 30, 80, 80, 81, 82, 100, 100, 145, 146],
                 arrivals=[(10, 0, 0), (30, 0, 1)], clock=150)
    pos = h0b.trace_positions(trace, ids, lambda t: t == 5, lambda t: t < 100, {})
    assert [p["index"] for p in pos] == [3, 4, 5, 6, 10, 14, 15]
    assert pos[2]["policy"] == "N" and pos[2]["mid_sentence"] and pos[2]["type"] == "mid_thought"
    assert pos[3]["type"] == "thought_boundary"
    assert pos[4]["type"] == "wake" and pos[4]["is_opening"] and pos[4]["before_post_r_open"]
    assert pos[4]["t_open"] == 70 and pos[4]["r_start"] == 30 and pos[4]["silence"] == 50
    assert pos[5]["at_wake"] and not pos[5]["before_post_r_open"]
    assert not pos[5]["is_opening"] and not pos[5]["mid_sentence"]


def test_trace_hazard_has_per_trace_products_and_state_filter():
    data = dict(item=["a", "a", "a", "a", "a", "b"], policy=["N", "explicit", "R", "R", "R", "N"],
                clock=[8, 10, 14, 15, 65, 30], t_open=[-1, -1, 15, 15, 15, -1],
                mid_sentence=[False, False, True, True, False, True], r_start=[0, 0, 0, 0, 0, -1],
                at_wake=[False, False, False, False, True, False], before_post_r_open=[True] * 6)
    p = [.1, .2, .4, .9, .8, .2]
    stats = h0b.trace_metrics({k: np.array(v) for k, v in data.items()}, p, ["a", "b", "no steps"])
    assert stats["n_traces"] == 3 and stats["n_early_steps"] == 4 and stats["n_mid_steps"] == 3
    assert stats["too_early"] == pytest.approx(100 / 3 * (1 - .9 * .8 * .6 + .2))
    assert stats["mid"] == pytest.approx(100 / 3 * 1.6 * (1 - .6 * .1 + .2))
    assert stats["post_r_wake"] == pytest.approx(.8)


def test_bias_sweep_and_bt_control():
    trace = dict(item=["i", "i"], policy=["N", "R"], clock=[1, 60], t_open=[-1, 40],
                 mid_sentence=[True, False], r_start=[0, 0], at_wake=[False, True], before_post_r_open=[True, True])
    sampled = dict(policy=["N", "R"] + ["N"] * 4, silence=[50, 50, 0, 0, 0, 0],
                   type=["wake", "wake", "after_reply_end", "mid_thought", "inside_reply", "reply_segment"],
                   at_wake=[True, True, False, False, False, False], before_first_open=[True] * 6,
                   phase=["pre_R", "post_R"] + ["pre_R"] * 4, label=[0, 1, -2, 0, -2, 0])
    trace, sampled = ({k: np.array(v) for k, v in data.items()} for data in (trace, sampled))
    z = np.array([-2., 2., -5., -4., -5., -2.])
    logits = {row: np.array([-8., 4.]) for row in ("bt", "h0b")}
    table = h0b.bias_sweep(trace, ["i"], sampled, logits, {"bt": z, "h0b": z})
    assert len(table) == 18
    for row in logits:
        records = [p for p in table if p["row"] == row]
        assert [p["bias"] for p in records] == list(h0b.BIAS_GRID)
        assert all(p["metrics"]["auc"] == 1 for p in records)
        assert records[-1]["metrics"]["too_early"] > records[0]["metrics"]["too_early"]
        assert records[4]["metrics"]["after_reply_end_ratio"] == pytest.approx(1)
    summary = h0b.sweep_summary(table)
    assert 0 in summary["bt_passing_biases"] and not summary["refit_needed"]
    bad = z.copy()
    bad[:2] = z[1::-1]
    summary = h0b.sweep_summary(h0b.bias_sweep(trace, ["i"], sampled, logits, {"bt": bad, "h0b": z}))
    assert summary["refit_needed"] and summary["h0b_minus_best_bt"]["auc"] == 1


def test_writer_requires_passing_exact_h0b_bias_and_metadata(tmp_path, monkeypatch):
    root = tmp_path / "h0b"
    h0_report = {"shards": 10}
    trace_report = {"shards": 1}
    for path, obj in ((tmp_path / "feats/complete.json", h0_report), (root / "trace_feats/complete.json", trace_report)):
        path.parent.mkdir(parents=True)
        h0.save_json(path, obj)
    metrics = dict(too_early=5., mid=3., auc=.96, post_r_wake=.8, after_reply_end_ratio=1.)
    point = dict(row="h0b", bias=-1.5, passed=True, gates=h0b.gate_flags(metrics), metrics=metrics)
    report = dict(w_sha256="fit", bt_row_sha256="bt", trace_features=trace_report, h0_features=h0_report,
                  operating_points=[point, dict(point, row="bt", bias=0.)])
    h0.save_json(root / "gates2.json", report)
    seen = []
    monkeypatch.setattr(h0, "evaluated_row", lambda *_a, **_: ([1., 2.], "fit", "bt"))
    monkeypatch.setattr(h0, "publish_checkpoint", lambda *args, **kwargs: seen.append((args, kwargs)))
    with pytest.raises(ValueError, match="No matching H0b PASS"):
        h0b.write_h0b(tmp_path, tmp_path / "base", 0.)
    with pytest.raises(ValueError, match="provenance"):
        h0b.require_write_gate(tmp_path, report, -1.5, "stale", "bt")
    h0b.write_h0b(tmp_path, tmp_path / "base", -1.5)
    assert seen == [((tmp_path / "base", root / "bt_h0b/final", [1., 2.], "fit"),
                     {"metadata": {"RT_R_BIAS": -1.5, "variant": "h0b"}})]
    point["metrics"]["after_reply_end_ratio"] = 2.1
    h0.save_json(root / "gates2.json", report)
    with pytest.raises(ValueError, match="No matching H0b PASS"):
        h0b.write_h0b(tmp_path, tmp_path / "base", -1.5)
    assert len(seen) == 1
