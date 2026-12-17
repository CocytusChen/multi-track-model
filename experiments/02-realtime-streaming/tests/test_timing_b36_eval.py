"""Detector versioning, restricted query replay and timing boundaries."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from analysis.exp02 import timing_b35_pool as pool, timing_b36_eval as audit
from analysis.exp02 import timing_eval as ev, timing_policy as policy


def test_split_by_spec_seed_zero():
    want = (list("ecb"), list("afdg"))
    assert audit.split_ids("abcdefg") == audit.split_ids("gfedcbaa") == want
    dev, test = audit.split_ids(map(str, range(715)))
    assert (len(dev), len(test)) == (357, 358)
    assert not set(dev).intersection(test)


def test_v2_guards_and_exemption_only_on_n():
    text = "Are you still thinking?"
    assert not ev.checkin_text(text, "")
    assert ev.checkin_text_v2(text, "")
    assert ev.checkin_text_v2("Take your time.", "")
    assert not ev.checkin_text_v2(text + " 42", "")
    assert not ev.checkin_text_v2(text + " now" * 17, "")
    assert ev.checkin_text_v2(text + " now" * 16, "")
    assert not ev.checkin_text_v2(text + " Pineapples?", "Pineapples")
    spec = dict(id="toy", task="dolly", units=["Wait", " please."])
    args = spec, [[0, 0, 0], [650, 0, 1]], {}, [(450, text), (700, text)], 800
    old = ev.score_timing(*args)
    assert old == ev.score_timing(*args, detector="v1")
    assert old["openings"] == [450, 700] and old["mid_sentence"]
    new = ev.score_timing(*args, detector="v2")
    assert new["checkins"] == [450] and new["checkin_present"]
    assert new["openings"] == [700] and not new["mid_sentence"]


@pytest.mark.parametrize("clock,role,covered", [(199, "model", False), (200, "model", True),
                                                (249, "env", False), (250, "model", True)])
def test_sleep_marker_cost_and_wake_tie(clock, role, covered):
    spec = dict(id="wait", task="dolly", units=["Wait", " please."], wait_rule="A", wait_window=[0, 8])
    ctx = dict(spec=spec, arrivals=[[0, 0, 0], [400, 0, 1]], clock=700)
    row = ev.score_timing(spec, ctx["arrivals"], {}, [], 700, threshold=.5)
    row["suite"] = "wait_a"
    trace = dict(ids=[151675], roles=[role], clock_at=[clock], clock=700)
    assert dict(pool.case_events(row, ctx, {}, trace))["sleep_5"] == (clock == 250)
    bins = dict(pool.case_events(row, ctx, {}, trace, sleep_metric="covering"))
    assert bins["sleep_5"] == covered
    assert "sleep_8" not in bins
    assert list(pool.sleep_intervals(dict(ids=[151671], roles=["model"], clock_at=[0]))) == [(0, 401)]


def test_causal_query_steps_exclude_reply_and_mid_thought():
    ids = SimpleNamespace(t=10, r=11, stop=[12])
    trace = dict(ids=[0, 10, 4, 5, 11, 6, 12, 8], clock_at=list(range(8)),
                 roles=["env"] + ["model"] * 7, prompt_len=1)

    def masked(thinking, previous_model, previous):
        return thinking and previous_model and previous == 4

    assert audit.query_steps(trace, ids, masked) == [1, 2, 4, 7]


@pytest.mark.parametrize("offset,by10,by12", [(399, False, False), (400, True, True), (500, True, True),
                                              (501, False, True), (600, False, True), (601, False, False)])
def test_closed_wake_windows_clipped_to_arrival(offset, by10, by12):
    result = audit.wake_window(50, 700, [50 + offset], [(50, 101)])
    assert (result["by_10"], result["by_12"]) == (by10, by12)
    assert result["sleeps"] == [dict(at_s=0, duration_s=1, wake_s=1.02)]
    assert not audit.wake_window(50, 450, [450], [])["by_12"]


def test_raw_mid_uses_nonfinal_unpunctuated_prefix_and_gate_horizon():
    spec = dict(id="toy", task="dolly", units=["Start?", " Another", " word"])
    arrivals = [[0, 0, 0], [100, 0, 1], [400, 0, 2]]
    labels = {"Start? Another": 1.0}
    steps = [50, 110, 125, 410]
    # Eval N includes the unlabelled, punctuated prefix. Raw also counts incomplete labelled R.
    assert audit.raw_mid(spec, arrivals, 500, labels, steps, {50, 110, 410}) == [False, True, False, False]
    score = ev.score_timing(spec, arrivals, labels, [(50, "answer")], 500, threshold=.5)
    assert score["mid_sentence"]
    # No final R in this trace. The last observed R sets the inclusive gate cutoff.
    cutoff = 100 + policy.draw("toy", 1, "open") + 75
    assert audit.raw_mid(spec, arrivals, 350, labels, [cutoff, cutoff + 1], {cutoff, cutoff + 1}) == [True, False]


def test_v1_published_metrics(tmp_path, monkeypatch, capsys):
    """Run on hosts with the B35h artifacts. Only write to pytest's private directory."""
    b35 = Path(os.environ.get("RTSTREAM_ROOT", ".")) / "runs/timing/b35"
    read, checks = b35 / "A_rqb/read_restricted", b35 / "b35h_checks"
    if not (checks / "pool/pooled.md").is_file():
        pytest.skip("B35h reads unavailable")
    gate = subprocess.check_output([sys.executable, "scripts/timing_rl_gate.py", read, "--full"])
    assert b'rule_comparison: "unrounded"' in gate
    assert gate.splitlines()[-1] == (read / "keep_rule.txt").read_bytes().splitlines()[-1]
    for ref, flags in [(checks / "dry_run/pool", ["--dry-run"]), (checks / "pool", [])]:
        monkeypatch.setattr(sys, "argv", ["timing_b35_pool", "--out", str(tmp_path), *flags])
        pool.main()
        assert capsys.readouterr().out == (tmp_path / "pooled.md").read_text()
        current = json.loads((tmp_path / "pooled.json").read_bytes())
        archived = json.loads((ref / "pooled.json").read_bytes())
        assert current.pop("rule_comparison") == "unrounded"
        for key, text in archived.pop("gates").items():
            m = current["columns"][key]
            assert pool.gate.render(pool.gate_values(m), m["punct_too_late"]["n"], historical=True) == text
        current.pop("gates")
        assert current == archived
