import pytest

from analysis.exp02 import decision_head_floor as floor, timing_eval as ev, timing_policy as policy
from analysis.exp02.decision_head_h1 import SURVIVE, WINDOW
from rtstream.format import Ids

MARKERS = Ids(t=101, r=102, sleep=103, end=104, sleep_k={1: 105}, in_d={}, wake_k={}, now_s={})


def synthetic(clocks, *, incomplete=False, checkin=False):
    spec = dict(id="toy", task="dolly", units=["Question?"], incomplete_request=incomplete)
    tokens = [7, MARKERS.t, MARKERS.sleep_k[1], 9, 10][:len(clocks) + 1]
    trace = dict(spec=spec, ids=tokens, roles=["env"] + ["model"] * len(clocks), clock_at=[0, *clocks],
                 clock=max(clocks) + 100, arrivals=[(0, 0, 0)], prompt_len=1)
    states = list(policy.states(spec, trace["arrivals"], {}, end=trace["clock"], threshold=.5))
    flags = list(ev.opening_flags(spec, trace["arrivals"], states, [], [(t, "") for t in clocks],
                                  include_context=True))
    positions = [dict(index=i, clock=t, episode=0, target=WINDOW if checkin and t >= 400 else SURVIVE,
                      r_elapsed=-1 if incomplete else t, mid_sentence=False, immediate_after_reply=False)
                 for i, t in enumerate(clocks, 1)]
    row = dict(item=spec["id"], source="rollout", positions=positions)
    return floor.score_trace(row, trace, flags, {}, MARKERS)


@pytest.mark.parametrize("clocks, expected_open, late, physical_steps", [
    ([0, 20, 25, 26], 25, False, 2),
    ([0, 20, 76, 80], 76, True, 0),
    ([0, 20], None, True, 0),
])
def test_floor_opens_at_first_available_decision(clocks, expected_open, late, physical_steps):
    score, candidates, gaps = synthetic(clocks)
    candidate, = candidates
    assert candidate["first_opening"] == expected_open
    assert candidate["physical_steps_in_window"] == physical_steps
    assert (score["too_early"], score["too_late"], score["mid"]) == (False, late, False)
    assert score["openings"] == int(expected_open is not None)
    if expected_open == 25:
        assert dict(gaps) == {"thought": [20], "sleep_1": [5]}


def test_floor_n_only_and_checkin():
    score, candidates, _ = synthetic([0, 20, 25], incomplete=True)
    assert score["openings"] == score["checkins"] == 0
    assert candidates == []
    score, candidates, _ = synthetic([399, 400, 450], incomplete=True, checkin=True)
    assert score["checkins"] == 1
    assert score["openings"] == 0 and not score["too_early"]
    assert candidates == []


def test_reopening_requires_a_new_r_onset():
    spec = dict(id="toy", task="dolly", units=["First?", " More?"])
    trace = dict(spec=spec, ids=[7, MARKERS.t, MARKERS.r, 6, MARKERS.end, MARKERS.t, MARKERS.t, 9],
                 roles=["env"] + ["model"] * 7, clock_at=[0, 10, 30, 31, 32, 90, 110, 125],
                 clock=200, arrivals=[(0, 0, 0), (100, 0, 1)], prompt_len=1)
    labels = {"First?": 1.0}
    indices = [1, 2, 5, 6, 7]
    clocks = [trace["clock_at"][i] for i in indices]
    positions = [dict(index=i, clock=t, episode=int(i >= 5), target=SURVIVE, r_elapsed=-1,
                      mid_sentence=False, immediate_after_reply=False) for i, t in zip(indices, clocks, strict=True)]
    states = list(policy.states(spec, trace["arrivals"], labels, end=200, threshold=.5))
    flags = list(ev.opening_flags(spec, trace["arrivals"], states, [], [(t, "") for t in clocks],
                                  include_context=True))
    score, candidates, _ = floor.score_trace(
        dict(item="toy", source="rollout", positions=positions), trace, flags, labels, MARKERS)
    assert [(r["episode"], r["onset"], r["first_opening"]) for r in candidates] == [(0, 0, 30), (1, 100, 125)]
    assert score["openings"] == 2 and not score["too_late"]
