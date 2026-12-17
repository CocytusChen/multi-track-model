from collections import defaultdict

import numpy as np
import pytest
from scipy.special import logit

from analysis.exp02 import decision_head_arrival as arrival, decision_head_check_r as check
from analysis.exp02 import decision_head_floor as floor, decision_head_joint as joint
from analysis.exp02 import timing_eval as ev, timing_policy as policy
from analysis.exp02.decision_head_h1 import PROBE, SURVIVE
from tests.test_decision_head_floor import MARKERS


def test_mid_thought_has_zero_hazard_and_probe_is_kept():
    columns = dict(item=["n", "n", "r", "r", "r"], policy=["N", "N", "R", "R", "N"],
                   clock=[20, 21, 55, 60, 100], silence=[30, 31, 55, 60, 100],
                   t_open=[-1, -1, 25, 25, -1], r_start=[-1, -1, 0, 0, -1],
                   mid_sentence=[True, True, False, False, False], at_wake=[True, False, True, False, False],
                   before_first_open=[True, True, True, True, False],
                   before_post_r_open=[True, True, True, True, False],
                   gate_step=[True, True, True, True, False], immediate_after_reply=[False] * 4 + [True],
                   p_bt=[.1] * 5, is_opening=[False] * 5, end=[150] * 5,
                   target=[SURVIVE] * 4 + [PROBE], kind=["N", "N", "R", "R", "N"], onset=[0] * 5,
                   state_present=[True] * 5, checkin=[False] * 5)
    columns = {k: np.array(v) for k, v in columns.items()}
    types = ["wake", "mid_thought", "wake", "mid_thought", "after_reply_end"]
    query = check.query_points(types)
    logits = logit([.1, .9, .8, .5, .05])
    unrestricted = arrival.score(columns, logits, ["n", "r"], 0)["metrics"]
    restricted = arrival.score(columns, logits, ["n", "r"], 0, query=query)["metrics"]
    assert unrestricted["too_early"] == pytest.approx(100 / 2 * (1 - .9 * .1))
    assert restricted["too_early"] == pytest.approx(100 / 2 * .1)
    assert restricted["mid"] == pytest.approx(160 / 2 * .1)
    assert unrestricted["too_late"] == pytest.approx(100 * .2 * .5)
    assert restricted["too_late"] == pytest.approx(100 * .2)
    assert unrestricted["reopen_pct"] == restricted["reopen_pct"] == pytest.approx(100 / 2 * .05)
    assert restricted["auc"] == unrestricted["auc"] == 1.
    assert restricted["post_r_wake"] == unrestricted["post_r_wake"] == pytest.approx(.8)
    extra_auc_filter = query & (columns["item"] != "n")
    no_n = arrival.score(columns, logits, ["n", "r"], 0, query=extra_auc_filter)["metrics"]
    assert no_n["auc"] is None and no_n["auc_n_n"] == 0
    assert check.query_points(check.TYPES).tolist() == [True] * 6 + [False]


def test_floor_counts_r_candidate_without_any_query_in_the_opening_window():
    spec = dict(id="toy", task="dolly", units=["Question?"])
    trace = dict(spec=spec, ids=[7, MARKERS.t, 8, 9, 10], roles=["env"] + ["model"] * 4,
                 clock_at=[0, 0, 20, 30, 76], clock=200, arrivals=[(0, 0, 0)], prompt_len=1)
    types = ["wake", "mid_thought", "mid_thought", "thought_boundary"]
    positions = [dict(index=i, clock=t, episode=0, target=SURVIVE, r_elapsed=t, mid_sentence=False,
                      immediate_after_reply=False, type=kind)
                 for i, (t, kind) in enumerate(zip(trace["clock_at"][1:], types, strict=True), 1)]
    row = dict(item="toy", source="rollout", positions=positions)
    states = list(policy.states(spec, trace["arrivals"], {}, end=trace["clock"], threshold=.5))
    flags = list(ev.opening_flags(spec, trace["arrivals"], states, [], [(p["clock"], "") for p in positions],
                                  include_context=True))
    args = row, trace, flags, {}, MARKERS
    before, before_r, before_gaps = floor.score_trace(*args)
    assert floor.summarize([before], before_r, before_gaps)["r_no_physical_window_pct"] == 0.
    full = defaultdict(list)
    after, after_r, after_gaps = floor.score_trace(*args, query=check.query_points(types), full_gaps=full)
    metrics = floor.summarize([after], after_r, after_gaps)
    assert metrics["r_candidates"] == metrics["r_no_physical_window"] == 1
    assert metrics["r_no_physical_window_pct"] == metrics["too_late_pct"] == 100.
    assert after_r[0]["first_opening"] == 76
    assert floor.percentiles(full["thought"])["median_s"] == 76 / 50


def test_unrestricted_summary_comparison_requires_exact_published_cells():
    reports = {}
    for label in (*(f"Trained {arm}" for arm in check.ARMS), *joint.REFERENCES):
        points = [dict(source=source, bias=bias, metrics={k: .875 for k in joint.METRICS})
                  for source in joint.SOURCES for bias in (0., .5)]
        reports[label] = dict(operating_points=points, selected_bias=0., first_post_r_bias=.5, passed=True)
    reference = joint.summary_text(reports, {}, check.ARMS)
    check.assert_unrestricted_summary(reports, reference)
    with pytest.raises(ValueError, match="differs from the published B35 summary"):
        check.assert_unrestricted_summary(reports, reference.replace("0.875", "0.876", 1))
