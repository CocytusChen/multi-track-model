"""CPU checks against main_v2/rl_log.jsonl and gate/gate_receipt.json."""
import copy
import hashlib
import math
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rtstream import rl_gate, rl_native as rl, rl_native_v2 as arm, rl_v2_monitor as monitor

ARCHIVE = Path(__file__).with_name("fixtures") / "rl_v2_parity_failure.json"
LIMITS = dict(split=dict(mean=.00039, p999=.11, max=.26, share_gt_005=.0023, max_rollout_abs_sum=.49),
              content=dict(mean=.017, p999=.97, max=1.4, share_gt_005=.076, max_rollout_abs_sum=6.5))


@pytest.fixture
def draw(monkeypatch):
    record = json.loads(ARCHIVE.read_bytes())["parity"]
    monkeypatch.setattr(rl.monitor, "c3_stats", lambda rows: record["c3"])
    deltas = [dict(split=[0.], content=[0.]) for _ in range(8)]
    monkeypatch.setattr(rl_gate, "recompute", lambda *args: deltas)
    rows = [dict(exact_r=True, content_draw="full") for _ in deltas]
    return rows, deltas, record["stats"]


def test_archived_stop_byte_identical(draw, tmp_path, monkeypatch):
    rows, _, stats = draw
    monkeypatch.setattr(rl_gate, "measure", lambda deltas: stats)
    monkeypatch.setattr(rl.time, "monotonic", lambda: json.loads(ARCHIVE.read_bytes())["wall_s"])
    run = arm.Run.__new__(arm.Run)
    run.out, run.step, run.started = tmp_path, 0, 0
    run.policy, run.tok, run.device, run.limits = None, None, "cpu", LIMITS
    run.buckets = {"timing": list(range(8))}
    args = arm.options(tmp_path, ["--out", str(tmp_path), "--approved_wait_sha", arm.PROPOSAL])
    assert not {"parity_amend", "parity_locate"}.intersection(vars(args))
    reader = SimpleNamespace(args=args, draw=lambda *args: rows)
    assert monitor.measure(run, reader) == ["parity content.max"]
    assert (tmp_path / "rl_log.jsonl").read_bytes() == ARCHIVE.read_bytes()


def test_archived_branch_one(draw, monkeypatch):
    rows, deltas, stats = draw
    # The archive has no counts. Supply the isolated-tail hypothesis separately.
    deltas[0]["content"] = [-stats["content"]["max"]]
    monkeypatch.setattr(rl_gate, "measure", lambda deltas: stats)
    result = monitor.check_parity(rows, None, None, "cpu", LIMITS, "20261213")
    assert result["amended"] is True and result["rule"] == "20261213"
    assert result["original_failures"] == ["content.max"]
    assert result["failures"] == result["amended_failures"] == []
    assert result["stats"]["content"]["n_gt_1p4"] == 1
    assert result["stats"]["split"]["n_gt_1p4"] == 0
    for term in rl_gate.TERMS:
        for key in ("mean", "p999", "share_gt_005", "max_rollout_abs_sum"):
            limits = {**LIMITS, term: {**LIMITS[term], key: 0.}}
            result = monitor.check_parity(rows, None, None, "cpu", limits, "20261213")
            assert result["failures"] == result["amended_failures"] == [f"{term}.{key}"]


@pytest.mark.parametrize("term", ["split", "content"])
@pytest.mark.parametrize("values,count,stop", [
    ([-3.1], 1, "max_gt_3"), ([-1.41, 1.41], 2, "n_gt_1p4"), ([-3., 1.4], 1, None)])
def test_hard_stops(draw, term, values, count, stop):
    rows, deltas, _ = draw
    for row, value in zip(deltas, values):
        row[term] = [value]
    # Isolate the tail checks from other metrics on this tiny synthetic draw.
    limits = {t: dict.fromkeys(rl_gate.FIELDS, 10.) for t in rl_gate.TERMS}
    result = monitor.check_parity(rows, None, None, "cpu", limits, "20261213")
    assert result["stats"][term]["n_gt_1p4"] == count
    assert result["failures"] == result["amended_failures"] == ([f"{term}.{stop}"] if stop else [])


def test_branch_startup(tmp_path, monkeypatch):
    out = tmp_path / "new"
    locate = tmp_path / "locate.json"
    locate.write_bytes(b'{}\n')
    base = ["--out", str(out), "--approved_wait_sha", arm.PROPOSAL]
    amend = ["--parity_amend", "20261213"]
    evidence = ["--parity_locate", str(locate)]
    for extra in (amend, evidence, ["--parity_amend", "020261213", *evidence],
                  [*amend, "--parity_locate", "missing"]):
        with pytest.raises(SystemExit) as exc:
            arm.options(tmp_path, base + extra)
        assert exc.value.code == 2
    monkeypatch.setenv("RTSTREAM_ROOT", str(tmp_path))
    monkeypatch.setattr("sys.argv", ["main_v2", *base, *amend, *evidence])
    monkeypatch.setattr(arm, "execute", lambda *args: json.loads((out / "parity_branch.json").read_bytes()))
    assert arm.main() == dict(branch=1, rule="20261213", rule_commit="e8a47b5", locate=str(locate),
                              locate_sha256=hashlib.sha256(locate.read_bytes()).hexdigest())


def read_rows(split_lp, deltas_split, content=(0.,)):
    """One synthetic rollout per entry: sampled split log-probs and trainer-minus-sampler deltas."""
    rows = [dict(exact_r=True, content_draw="full", policy_terms=[[w, None] for w in lp]) for lp in split_lp]
    deltas = [dict(split=list(d), content=list(content)) for d in deltas_split]
    return rows, deltas


@pytest.mark.parametrize("split,content,stops", [
    # Step-276 values: report-only failures under the RL tolerances, no hard stop.
    (dict(mean=.000451, p999=.0765, max=.128, share_gt_005=.00467, max_rollout_abs_sum=.254), {}, []),
    (dict(mean=.0021, p999=.0765, max=.128, share_gt_005=.00467, max_rollout_abs_sum=.254), {}, ["split.mean_gt_0.002"]),
    (dict(mean=.000451, p999=.0765, max=.51, share_gt_005=.00467, max_rollout_abs_sum=.254), {}, ["split.max_gt_0.5"]),
    (dict(mean=.000451, p999=.0765, max=.128, share_gt_005=.00467, max_rollout_abs_sum=.254),
     dict(mean=.018), ["content.mean"]),
])
def test_read_rule(monkeypatch, split, content, stops):
    rows, deltas = read_rows([[-0.1, -2.0]] * 8, [[0.01, -0.02]] * 8)
    monkeypatch.setattr(rl.monitor, "c3_stats", lambda rows: dict(mean=0.))
    monkeypatch.setattr(rl_gate, "recompute", lambda *args: deltas)
    base = dict(mean=.0152, p999=.746, max=.825, share_gt_005=.0621, max_rollout_abs_sum=2.21)
    stats = dict(split=dict(split), content=base | content)
    monkeypatch.setattr(rl_gate, "measure", lambda d: copy.deepcopy(stats))
    result = monitor.check_parity(rows, None, None, "cpu", LIMITS, monitor.READ_PARITY_RULE)
    assert result["failures"] == stops
    assert result["rule"] == monitor.READ_PARITY_RULE and result["read_hard"] == dict(mean=0.002, max=0.5)
    assert "split.mean" in result["original_failures"] or split["mean"] <= LIMITS["split"]["mean"]
    rl20 = monitor.check_parity(rows, None, None, "cpu", LIMITS, monitor.PARITY_RULE)
    assert result["amended_failures"] == rl20["failures"]           # the RL rule is unchanged and still recorded
    assert "p_r" not in rl20 and result["p_r"]["n"] == 16


def test_p_r_difference():
    rows, deltas = read_rows([[math.log(.5), math.log(.9)]], [[math.log(.6) - math.log(.5), 0.]])
    d = monitor.p_r_difference(rows, deltas)
    assert d["n"] == 2 and d["max"] == pytest.approx(.1) and d["mean"] == pytest.approx(.05)
    with pytest.raises(ValueError):
        monitor.p_r_difference(rows, [dict(split=[0.], content=[])])


def test_read_rule_never_for_rl():
    # The RL arm's --parity_amend accepts only the 20261213 rule; the read rule is reachable only from the monitor CLI.
    src = Path(arm.__file__).read_text()
    assert "choices=[monitoring.PARITY_RULE]" in src and "READ_PARITY_RULE" not in src
