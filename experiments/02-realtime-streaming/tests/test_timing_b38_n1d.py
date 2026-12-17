"""CPU checks for the N1d within-turn labels, held-out hazards and read qualification."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from analysis.exp02 import decision_head_h1 as h1, decision_head_joint as joint, timing_b38_gates as gates
from analysis.exp02 import timing_b38_labels as labels, timing_b38_read as read, timing_b38_reopen as reopen
from analysis.exp02.timing_boundary import boundary_test
from smodel import joint_head_data as data, joint_head_n1d as n1d, joint_head_native as native
from tests.test_decision_head_h1 import MARKERS as m
from tests.timing_b38_helpers import Tokenizer, extracted_bt, fake_schedules


def trace(tokens, *, arrival=None, truncated=False):
    ids = [70, m.r, 9, *tokens]
    roles = ["env"] + ["model"] * (len(ids) - 1)
    arrivals = [(0, 0, 0)]
    if arrival is not None:
        roles[arrival] = "env"
        arrivals.append((arrival, 0, 1))
    return dict(ids=ids, roles=roles, clock_at=list(range(len(ids))), clock=len(ids),
                spec=dict(id="teacher", units=["Question?", " More?"]), arrivals=arrivals, prompt_len=1,
                truncated=truncated)


def steps(row, **kwargs):
    return h1.listening_positions(row, m, boundary_test(Tokenizer()), lambda x: x < 100,
                                  {"Question?": 1., "Question? More?": 1.}, supervise_probes=True, **kwargs)


def targets(tokens, **kwargs):
    return [p["target"] for p in steps(trace(tokens), within_turn="teacher_event", **kwargs) if p["episode"]]


def test_last_boundary_in_32_and_mid_thought():
    # Only the second boundary starts the window. The causal mid-thought step is negative.
    tokens = [m.t, 6, 9, 6, 9, 9, m.t, m.r]
    assert targets(tokens) == [h1.SURVIVE] * 3 + [h1.WINDOW, h1.SURVIVE, h1.SURVIVE, h1.WINDOW]
    row = trace(tokens)
    original = steps(row)
    result = steps(row, within_turn="teacher_event")
    after, _, events = native.native_targets(original, within_turn="teacher_event",
                                             lookup=h1.contexts(row, m, original), kind="streaming")
    assert events[0]["length"] == 4 and events[0]["members"] == 2
    assert after == [tuple(p[k] for k in data.POSITION_FIELDS) for p in result]
    assert {p["window"] for p in result if p["target"] == h1.WINDOW} == {0}
    assert result[0] == steps(row)[0]


@pytest.mark.parametrize("distance, expected", [(32, 32), (33, 8), (2, 2)])
def test_boundary_limit_and_fallback(distance, expected):
    tokens = [m.t, 6, *([m.t] * (distance - 1)), m.r]
    assert targets(tokens) == [h1.SURVIVE] * (distance + 1 - expected) + [h1.WINDOW] * expected
    assert targets([m.end, *([9] * 12), m.r]) == [h1.SURVIVE] * 5 + [h1.WINDOW] * 8
    assert targets([m.end, m.r]) == [h1.WINDOW]


def test_reopen_after_unfinished_text_uses_causal_type_even_at_r():
    row = trace([m.t, *([9] * 12), m.r])
    points = steps(row)
    assert points[-1]["type"] == "thought_end"
    assert h1.POSITION_TYPES[points[-1]["position_type"]] == "mid_thought"
    packed, _, events = native.native_targets(points, within_turn="teacher_event",
                                              lookup=h1.contexts(row, m, points), kind="streaming")
    event, = events
    assert event["length"] == 8 and event["members"] == 0
    assert [t for _, ep, t, _, _ in packed if ep == 1] == [h1.SURVIVE] * 5 + [h1.MASKED] * 8


@pytest.mark.parametrize("kind", ["streaming", "branch"])
def test_mid_thought_reopen_masks_whole_span_and_keeps_ce(kind):
    row = trace([m.t, 9, 6, 9, 9, m.r])
    points = steps(row)
    lookup = h1.contexts(row, m, points)
    ce = [-100] * len(row["ids"])
    ce[7] = m.r
    before, _, _ = native.native_targets(points)
    assert json.dumps(before).encode() == json.dumps(native.native_targets(points, within_turn="survive")[0]).encode()
    assert list(labels.conflicts(before, lookup, ce, m.r)) == [("within", 1, 8)]
    assert not list(labels.conflicts(before, lookup, [-100] * len(ce), m.r))
    after, _, events = native.native_targets(points, within_turn="teacher_event", lookup=lookup, kind=kind)
    assert events == [dict(episode=1, first=4, start=6, end=8, length=3, boundary=True, members=0)]
    assert after[:-3] == before[:-3]
    assert [p[2:4] for p in after[-3:]] == [(h1.MASKED, -1)] * 3
    assert not list(labels.conflicts(after, lookup, ce, m.r))
    batch = data.collate([dict(id="test", kind=kind, input_ids=row["ids"], labels=ce, positions=after)], 0)
    assert batch.tokens["labels"][0, 7] == m.r
    assert batch.token_index.tolist() == [0, 3, 4]
    assert targets([m.t, 9, 6, 9, 9, m.r], kind=kind) == [h1.SURVIVE] * 2 + [h1.MASKED] * 3


def test_boundary_reopen_and_heldout_mid_thought_scoring():
    assert targets([m.t, 9, 6, m.r]) == [h1.SURVIVE, h1.SURVIVE, h1.WINDOW]
    row = trace([m.t, 9, 6, 9, 9, m.r])
    points = steps(row)
    positions, _, events = native.native_targets(points, within_turn="teacher_event", kind="streaming",
                                                 lookup=h1.contexts(row, m, points), for_scoring=True)
    assert events[0]["members"] == 1
    record = dict(item="test", source="streaming", events=events,
                  positions=[dict(index=i, target=t) for i, _, t, _, _ in positions])
    result = reopen.progress([record], np.array([0., 0., 0., .6, 1., 1.]))
    assert result["n"] == result["hits"] == 1
    assert result["episodes"][0]["hazard"] == pytest.approx(.6)


def test_masked_rollout_and_only_truncated_branch_tail():
    row = trace([m.end, 9, m.r, m.t, 5, 5], truncated=True)
    for kind in ("streaming", "branch", "rollout"):
        positions = steps(row, within_turn="teacher_event", kind=kind)
        assert [p["target"] for p in positions if p["episode"] == 1] == [
            h1.MASKED if kind == "rollout" else h1.WINDOW] * 2
        assert [p["target"] for p in positions if p["episode"] == 2] == [
            h1.SURVIVE if kind == "streaming" else h1.MASKED] * 2
    packed, _, _ = native.native_targets(positions)
    example = dict(id="test", kind="rollout", input_ids=row["ids"], labels=[-100] * len(row["ids"]), positions=packed)
    batch = data.collate([example], 0)
    assert batch.token_index.tolist() == [0] and len(batch.survival.factors) == 1
    assert targets([m.end], kind="branch") == [h1.SURVIVE]
    assert targets([m.t, 9, 9]) == [h1.SURVIVE, h1.SURVIVE]
    assert targets([m.end], kind="rollout") == [h1.MASKED]


def test_new_input_within_same_episode_and_default_identity():
    row = trace([m.end, 9, 105, *([9] * 40), m.r], arrival=5)
    original = steps(row)
    assert json.dumps(original).encode() == json.dumps(steps(row, within_turn="survive")).encode()
    for kind in ("branch", "streaming", "rollout"):
        updated = steps(row, within_turn="teacher_event", kind=kind)
        assert original[0] == updated[0] and original[2:] == updated[2:]
        assert updated[1]["target"] == (h1.MASKED if kind == "rollout" else h1.SURVIVE)
    with pytest.raises(ValueError, match="within_turn"):
        steps(row, within_turn="unknown")


def test_source_split_order_independent_and_disjoint():
    teachers = [dict(kind=kind, id=f"{kind}/{i}", item=str(i))
                for i in range(40) for kind in ("streaming", "branch")]
    problems = {str(i): f"problem/{i % 20}" for i in range(40)}
    held = n1d.heldout_slice(teachers, problems)
    assert n1d.heldout_slice(reversed(teachers), problems) == held
    assert len(held["ids"]) == 3 and held["row_counts"] == {"streaming": 6, "branch": 6}
    assert n1d.slice_digest(held) == held["sha256"]
    batches = [[dict(kind="rollout", id="x"), *teachers[i:i + 2]] for i in range(0, 80, 2)]
    filtered = n1d.exclude_heldout(batches, held["rows"])
    assert all(len(b) == 3 for b in batches)
    assert len(filtered) == 40 and sum(map(len, filtered)) == 108
    assert all(problems[r["item"]] not in held["ids"] for b in filtered for r in b[1:])


def test_progress_separates_early_and_window_and_keeps_empty():
    assert reopen.cumulative_hazard([.4, .25]) == pytest.approx(.55)
    assert reopen.cumulative_hazard([1.]) == 1 and reopen.cumulative_hazard([]) == 0
    points = [dict(index=i, target=h1.WINDOW if i in (4, 6) else h1.SURVIVE) for i in range(10)]
    events = [dict(episode=1, first=2, start=4, end=6, length=3, members=2),
              dict(episode=2, first=7, start=8, end=9, length=2, members=0)]
    result = reopen.progress([dict(item="row", source="streaming", positions=points, events=events)],
                             np.array([1., 1., .1, .2, .2, 1., .375, .5, 1., 1.]))
    assert result["episodes"][0]["hazard"] == pytest.approx(.5)
    assert result["episodes"][0]["early"] == pytest.approx(.28)
    assert result["r_progress"] == result["early_reopen"] == .5
    assert result["episodes"][1]["hazard"] == 0


def test_spurious_only_no_reference_reopen_within_turn():
    lookup = {1: ("within", True, 1, False), 2: ("within", False, 1, True),
              3: ("new_input", True, 2, False), 4: ("within", True, 3, False),
              5: ("new_input", False, 3, True), 6: ("within", True, 4, False)}
    assert reopen.spurious_probes(lookup) == {4, 6}
    rollout = dict(item=np.array(["a"] * 4), target=np.full(4, h1.PROBE))
    prob = np.array([.99, .99, .2, .3])
    z = np.log(prob / (1 - prob))
    metrics = reopen.spurious_metrics(rollout, np.array([False, False, True, True]), z, z, ["a", "b"])
    assert metrics["pct"] == pytest.approx(22) and metrics["ratio"] == 1
    assert metrics["n_probes"] == metrics["n_traces"] == 2


def test_n1d_rules_exact_thresholds():
    m = dict(mid_uncorrected=7.5, too_early=14., post_r_wake=.7, auc=.95, reopen_pct=99.)
    assert not gates.failed_read_gates(m, spurious=dict(pct=1., bt_pct=.5))
    for pct, bt in ((1.01, 1.), (.99, .49), (.01, 0.)):
        assert gates.failed_read_gates(m, spurious=dict(pct=pct, bt_pct=bt)) == ["r_spurious"]
    assert gates.failed_read_gates(dict(m, auc=.949), spurious=dict(pct=0., bt_pct=0.)) == ["auc"]
    assert reopen.progress_gate(dict(N1c=dict(hits=1, n=10), N1d=dict(hits=3, n=10)))
    assert not reopen.progress_gate(dict(N1c=dict(hits=1, n=10), N1d=dict(hits=2, n=10)))


@pytest.mark.parametrize("use_step", [False, True])
def test_heldout_native_extraction_and_join(extracted_bt, monkeypatch, use_step):
    args, original, _, logits, _ = extracted_bt
    root = args.out / "N1d"
    root.mkdir()
    held = dict(rows={"test": "problem"}, row_counts={"branch": 1})
    held["sha256"] = n1d.slice_digest(held)
    joint.h0.save_json(root / "heldout_lmath.json", held)
    manifest = root / "heldout_positions.jsonl.gz"
    event = dict(episode=1, first=1, start=3, end=3, length=1, members=1)
    row = dict(item="test", ids=[1, 2, 3], source="branch", split="heldout", events=[event],
               positions=[dict(index=1, clock=1, target=h1.SURVIVE), dict(index=3, clock=3, target=h1.WINDOW)])
    joint.h0.save_positions_manifest(manifest, [row])
    info = dict(heldout_sha256=held["sha256"], data_sha256="mix")
    joint.h0.save_json(root / "labels_report.json", dict(training=info, heldout=held,
                                                        heldout_positions_sha256=joint.h0.sha256(manifest)))
    jobs = {}
    for arm in (("BT", "N1c", "N1d") if use_step else reopen.ARMS):
        if arm != "BT":
            run = args.out / arm
            (run / "final").mkdir(parents=True)
            (run / "DONE").touch()
            (run / "final/DONE").touch()
            (run / "final/model.safetensors").write_text(arm)
            joint.h0.save_json(run / "run_info.json", dict(info, native=arm))
            if use_step and arm == "N1d":
                monkeypatch.setenv("B38_CKPT", "step160")
                base = run / "ckpt_step160"
                base.mkdir()
                (base / "model.safetensors").write_text("intermediate")
                joint.h0.save_json(base / "DONE", dict(info, step=160, positions_sha256="positions",
                                                       model_sha256=joint.h0.sha256(base / "model.safetensors")))
                joint.h0.save_json(run / "run_info.json", dict(info, native=arm, positions_sha256="positions",
                                                              saved_steps=[160]))
        monkeypatch.setattr(sys, "argv", ["joint", "extract-heldout", "--arm-dir", str(args.out / arm)])
        joint.main()
        jobs[arm] = joint.native_job(args, original, arm)
        name = "N1d_step160" if use_step and arm == "N1d" else arm
        owner = args.out / arm if arm == "N1d160" else root
        saved = joint.read_native(owner / f"heldout/{name}/000.npz", joint.heldout_identity([row]))
        np.testing.assert_array_equal(saved, logits)
    assert not (root / "heldout/N1d160").exists()
    result = reopen.heldout_results(args.out, jobs)
    assert result["arms"]["N1c"]["n"] == 1
    if use_step:
        assert not result["passed"]
    else:
        assert result["passed_by_arm"] == {"N1d": False, "N1d160": False}
    jobs["BT"]["model_sha256"] = "stale"
    with pytest.raises(ValueError, match="differs"):
        reopen.heldout_results(args.out, jobs)


@pytest.mark.parametrize("gain,spurious,qualified", [(1, .02, False), (2, .02, True), (2, .021, False)])
def test_end_to_end_qualification_and_no_amendment(tmp_path, monkeypatch, gain, spurious, qualified):
    original_arms = ("BT", "N1c", "N1d")
    job = dict(manifest_sha256="manifest", model_sha256="model")
    fake_schedules(monkeypatch, job)
    args = SimpleNamespace(out=tmp_path / "b38", timing=tmp_path, run=tmp_path / "b34", bias_grid=[0.])
    args.out.mkdir()
    monkeypatch.setattr(joint.h1_fit, "feature_manifest", lambda *a: job)
    monkeypatch.setattr(joint, "completed_extraction", lambda args, original, arm, native:
                        dict(job, native=arm) if arm in original_arms else None)
    monkeypatch.setattr(joint, "score_logits", lambda *a, **k: (
        {}, {arm: np.full(2, i, dtype=float) for i, arm in enumerate(original_arms)}, {}))

    def score(data, logits, items, bias, **kwargs):
        metrics = dict(auc=.95, post_r_wake=.7, too_early=14., mid_uncorrected=7.5, mid=12.,
                       too_late=10., reopen_pct=90.)
        return dict(bias=bias, metrics=metrics, gates=gates.arrival.gate_flags(metrics))

    monkeypatch.setattr(gates.arrival, "score", score)
    monkeypatch.setattr(reopen, "spurious_mask", lambda *a: np.ones(2, dtype=bool))
    monkeypatch.setattr(reopen, "spurious_metrics", lambda data, mask, z, bt, items:
                        dict(pct=spurious if z[0] == 2 else .01, bt_pct=.01, n_probes=2, n_traces=1, ratio=1))
    arms = {arm: dict(n=10, hits=n, early_hits=1, r_progress=n / 10, early_reopen=.1)
            for arm, n in zip(original_arms, (1, 3, 3 + gain), strict=True)}
    progress = dict(features=dict(heldout_sha256="digest"), arms=arms, passed=reopen.progress_gate(arms))
    monkeypatch.setattr(reopen, "heldout_results", lambda *a: progress)
    gates.gates(args)
    table = joint.h0.read_json(args.out / "b38gates.json")
    assert set(table["jobs"]) == set(original_arms)
    assert list(table["n1d_selection"]["candidates"]) == ["N1d"]
    assert table["n1d_selection"]["selected"] == ("N1d" if qualified else None)
    assert table["schedules"]["unrestricted"]["N1d"]["qualifies"] is qualified
    assert "N1d vs N1c" in (args.out / "b38gates.md").read_text()
    assert "N1d vs BT" in (args.out / "b38gates.md").read_text()
    root = args.out / "N1d"
    with pytest.raises(ValueError, match="no amendment"):
        read.prediction(root, ("ignored", "ignored"))
    if qualified:
        registration = read.prediction(root)
        assert registration["qualification"] == "pre-registered" and registration["r_progress"]["N1d"] == .5
    else:
        table["schedules"]["unrestricted"]["N1d"]["qualifies"] = True
        joint.h0.save_json(args.out / "b38gates.json", table)
        with pytest.raises(ValueError, match="DOES NOT QUALIFY"):
            read.prediction(root)


@pytest.mark.skipif(os.getenv("N1D_REAL") != "1", reason="requires the N1d CPU build")
def test_real_epoch_receipts_and_native_loader():
    timing = Path(os.environ["RTSTREAM_ROOT"]) / "runs/timing"
    batches, guard, stats = native.load_batches(timing, "N1d")
    for arm in ("N1", "N1c"):
        info = joint.h0.read_json(timing / f"b38/{arm}/run_info.json")
        assert stats["parent"] == {k: info[k] for k in n1d.PARENT_KEYS}
    assert sum(stats["parent"]["positions"].values()) == 4728220
    assert stats["parent"]["positions_sha256"] == "1eff1a39052c37b4aa828077f9134299ef2e73b2014b9b6e43cf5e267d9d151d"
    assert len(guard) == 256 and stats["steps"] == 216
    _, features, records = reopen.heldout_manifest(timing / "b38")
    held = {r["item"] for r in records}
    assert not held.intersection(r["id"] for b in batches for r in b)
    assert stats["heldout_sha256"] == features["heldout_sha256"]
    assert sum(len(row["positions"]) for b in batches for row in b) == sum(stats["positions"].values())
    assert all(any(r["kind"] != "rollout" for r in b) for b in batches)
    result = reopen.progress(records, np.zeros(sum(len(row["positions"]) for row in records)))
    assert result["r_progress"] == result["early_reopen"] == 0 and result["n"] == 64
    root = timing / "b38/N1d"
    report = joint.h0.read_json(root / "labels_report.json")
    assert labels.markdown(report) == (root / "labels_report.md").read_text()
    before = report["totals"][labels.BEFORE]["within"]
    assert (before["ce_survive"], before["opens"]) == (422, 454)
    assert report["totals"][labels.AFTER]["within"]["ce_survive"] == 0
    assert report["windows"][labels.AFTER]["streaming/lmath"]["masked_reopens"] == 70
    assert report["windows"]["heldout"]["streaming/lmath"]["mid_thought"] == 16
    remaining = [(r["id"], ep, i) for b in batches for r in b for i, ep, t, _, _ in r["positions"]
                 if t == h1.SURVIVE and r["labels"][i - 1] == native.R_ID]
    assert sorted(remaining) == sorted((c["row"], c["episode"], c["index"])
                                       for c in report["n1d_conflicts"] for _ in range(c["draws"]))
