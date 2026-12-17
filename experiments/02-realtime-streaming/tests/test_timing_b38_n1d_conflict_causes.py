"""CPU checks for the N1d-c conflict replay."""
from collections import Counter
import json
import os
from pathlib import Path

import pytest

from analysis.exp02 import decision_head_h1 as h1, n1d_conflict_causes as causes
from smodel import joint_head_native as native
from tests.test_decision_head_h1 import MARKERS as m


def points(trace):
    return h1.listening_positions(trace, m, lambda t: t == 6, lambda t: t < 100, {"Half": 1.})


@pytest.mark.parametrize("cause, spec, arrivals, prefix, clock, delay", [
    ("mid-sentence", dict(units=["Half", " done?"]), [(0, 0, 0), (50, 0, 1)], [], 30, .9),
    ("short silence", {}, [(0, 0, 0)], [], 24, .02),
    ("correction not final", dict(events=[dict(label="correction")]),
     [(0, 0, 0), (10, 1, 0), (40, 1, 1)], [], 30, .7),
    ("wait window", dict(wait_window=[0, 2], wait_rule="A"), [(0, 0, 0)], [], 30, None),
    ("wait window", dict(wait_window=[0, 10], wait_rule="B", checkin_text="OK?"), [(0, 0, 0)], [], 390, .2),
    ("remark / null context", dict(events=[dict(label="irrelevant")]),
     [(0, 0, 0), (40, 1, 0)], [m.r, m.end], 42, None),
    ("no active R state", dict(incomplete_request=True), [(0, 0, 0)], [], 30, None),
    # A null remark window begins only when the last unit has arrived.
    ("no active R state", dict(events=[dict(label="filler")]),
     [(0, 0, 0), (40, 1, 0), (60, 1, 1)], [m.r, m.end], 42, None),
    ("native mid-thought", {}, [(0, 0, 0)], [m.t, 9], 25, None),
    ("native mid-thought", {}, [(0, 0, 0)], [m.t, 9], 76, None),
    ("within-turn", {}, [(0, 0, 0)], [m.r, m.end], 90, None),
    # Conversion must not take credit for targets that were already SURVIVE.
    ("short silence", {}, [(0, 0, 0)], [m.t, 9], 24, .02),
    # A final response overrides the retired main state and restarts the timer.
    ("short silence", dict(events=[dict(response_needed=True)]),
     [(0, 0, 0), (20, 1, 0)], [m.r, m.end], 20, .5),
    # No projected timer may cross a different input event.
    ("short silence", dict(events=[dict(label="correction")]),
     [(0, 0, 0), (20, 1, 0)], [], 15, None),
])
def test_conflict_branch(cause, spec, arrivals, prefix, clock, delay):
    trace = dict(ids=[1, *prefix, m.r], roles=["env"] + ["model"] * (len(prefix) + 1),
                 clock_at=[*range(len(prefix) + 1), clock], prompt_len=1, arrivals=arrivals, clock=500,
                 spec={"id": "test", "units": ["Done?"], **spec})
    raw = points(trace)
    p = raw[-1]
    ctx = h1.contexts(trace, m, raw)[p["index"]][0]
    assert native.native_targets(raw)[0][-1][2] == h1.SURVIVE
    result = causes.explain(trace, p, m, {"Half": 1.}, ctx)
    assert result["cause"] == cause
    assert result["silence_s"] == (clock - max(a[0] for a in arrivals if a[0] <= clock)) / h1.RATE
    assert causes.later_window(raw, p) is None
    assert causes.if_listening(trace, p, result["event"], m, points) == delay


def test_window_must_be_later_and_in_same_episode():
    opening = dict(clock=50, episode=1)
    windows = [dict(clock=t, episode=e, target=h1.WINDOW) for t, e in [(30, 1), (50, 1), (51, 2), (60, 1), (70, 1)]]
    assert causes.later_window(windows, opening) == .2


@pytest.mark.skipif(os.getenv("N1D_REAL") != "1", reason="requires the N1d CPU reports")
def test_real_conflict_identity_and_totals():
    root = Path(os.environ["RTSTREAM_ROOT"]) / "runs/timing/b38/N1d"
    labels = json.loads((root / "labels_report.json").read_text())
    result = json.loads((root / "conflict_causes.json").read_text())
    cases = result["cases"]
    assert causes.verify(cases, labels) == result["heldout_initial"]
    assert causes.markdown(result) == (root / "conflict_causes.md").read_text()
    for arm, total in ((causes.AFTER, 644), (causes.BEFORE, 1067)):
        summary = result["summary"][arm]
        assert causes.summarize(cases[arm]) == summary
        assert sum(c["n"] for c in summary["counts"]) == sum(s["n"] for s in summary["by_cause"].values()) == total
        assert all(c["time_to_window_s"] is None for c in cases[arm])
        assert Counter(c["cause"] for c in causes.examples(cases[arm])) == {
            cause: 3 for cause, stats in summary["by_cause"].items() if stats["n"]}

    def keys(group):
        return Counter((c["row"], c["index"], c["episode"]) for c in group)

    assert keys(cases[causes.AFTER]) == keys(labels["n1d_conflicts"])
    cases[causes.AFTER][0]["episode"] += 1
    with pytest.raises(ValueError, match="identities"):
        causes.verify(cases, labels)
