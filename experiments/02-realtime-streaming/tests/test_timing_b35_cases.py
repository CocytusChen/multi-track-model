"""Small CPU fixtures for the B35i event counts."""

from collections import Counter, defaultdict
import json

import pytest

from analysis.exp02 import timing_b35_cases as cases, timing_b35_pool as pool
from analysis.exp02 import timing_eval as ev, timing_policy as policy
from rtstream.format import Ids


IDS = Ids(t=151669, r=151670, sleep=151671, end=151681, sleep_k={5: 151675},
          in_d={0: 151682}, wake_k={5: 151695}, now_s={})


class Tokenizer:
    def decode(self, tokens, **kwargs):
        return "".join({1: "Rain", 2: "Are you there?", 3: "Hmmm."}.get(t, "") for t in tokens)

    def convert_tokens_to_ids(self, name):
        assert name == "<|rt_r|>"
        return IDS.r


def test_gap_edges_and_arrival_wins_both_ties():
    assert [cases.gap_bin(t) for t in [29, 30, 49, 50]] == ["<0.6", "[0.6,1)", "[0.6,1)", ">=1"]
    assert cases.floors(44, 44) == dict(fixed=False, seeded=False)
    assert cases.floors(45, 45) == dict(fixed=True, seeded=False)
    assert cases.floors(41, 40) == dict(fixed=False, seeded=True)


def test_pool_short_open_totals_and_raw_trace():
    spec = dict(id="fixture", task="dolly", units=["One", " two", " three", " four", " five"])
    labels = dict.fromkeys(policy.prefixes(spec["units"]), 1.)
    tie = 20 + policy.draw(spec["id"], 1, "open")
    arrivals = [[t, 0, i] for i, t in enumerate([0, 20, tie, tie + 30, tie + 90])]
    context = dict(spec=spec, clock=300, arrivals=arrivals)
    trace = dict(ids=[IDS.r] * 3, roles=["model"] * 3, clock_at=[4, 45, tie + 30])
    row = ev.score_timing(spec, arrivals, labels, [(t, "Answer") for t in trace["clock_at"]], 300, threshold=.5)
    row.update(suite="v2", id=spec["id"])
    states = list(policy.states(spec, arrivals, labels, end=300, threshold=.5))
    assert states[0].kind == "N"
    item = defaultdict(Counter)
    for k, event in cases.gap_events(row, states, trace, labels, spec):
        item[k].update(n=1, **event)
    assert item["raw"]["open"] == item["raw_label"]["open"] == 1
    assert item["short"]["n"] == 2 and item["short"]["open"] == 1
    result = cases.bootstrap({"fixture": item})
    for metric, key in [("short_open", "open"), ("short_early", "early")]:
        values = [v for k, v in pool.case_events(row, context, labels, trace) if k == metric]
        assert result["short"][key]["hits"] == sum(values)
        assert result["short"][key]["n"] == len(values)
    assert result["short"]["seeded"]["value"] == 0
    assert result["short"]["open"]["ci"] == [50, 50]


def test_tokenized_checkin_counter_independent_of_detector_and_mask():
    # A masked [r], a late null check-in with no regex hit, then an ordinary answer.
    tokens = [IDS.r, IDS.in_d[0], 1] + [IDS.sleep_k[5], IDS.wake_k[5]] * 8
    mask = [0, 0, 0] + [1, 0] * 8
    row = dict(id="toy", task="null", prompt_len=0, input_ids=tokens + [IDS.r, 3, IDS.end, IDS.in_d[0], 1, IDS.r, 2],
               model=mask + [1, 1, 1, 0, 0, 1, 1])
    first, second = cases.training_openings(row, Tokenizer(), IDS)
    assert first["timed"] and first["delay_s"] == 8.16 and first["heard"] == "Rain"
    assert first["text"] == "Hmmm." and not first["passed"]
    assert not second["timed"] and second["passed"]
    row.update(task="gsm8k", timing_policy=dict(treatment="checkin", checkin=460, window=[20, 600]))
    row["input_ids"][0] = IDS.t
    first, second = cases.training_openings(row, Tokenizer(), IDS)
    assert first["rule_b"] and first["delay_s"] == 8.8 and second is None


def test_unmatched_sleep_uses_original_clock_and_edit(tmp_path):
    source = tmp_path / "source.jsonl"
    episode = dict(spec=dict(id="toy"), ids=[IDS.sleep, IDS.r], roles=["model", "model"],
                   arrivals=[[12, 1, 0]], clock_at=[5, 65])
    source.write_text(json.dumps(episode) + "\n")
    receipt = dict(id="toy", input=str(source), boundary_edits=[dict(ordinal=0, delay_steps=10)])
    row = dict(id="toy", task="null", input_ids=[IDS.in_d[0], 1, IDS.sleep, IDS.sleep_k[5],
                                                IDS.wake_k[5], IDS.r, 2], model=[0, 0, 1, 1, 0, 1, 1])
    opening, = cases.training_openings(row, Tokenizer(), IDS, receipt)
    assert opening["resolved"] and opening["delay_s"] == 1.26 and not opening["timed"]


def test_masked_branch_thought_is_not_heard():
    row = dict(id="toy", task="null", input_ids=[IDS.in_d[0], 1, IDS.t, 3, IDS.r, 2],
               model=[0, 0, 0, 0, 1, 1])
    opening, = cases.training_openings(row, Tokenizer(), IDS)
    assert opening["heard"] == "Rain" and opening["delay_s"] == .04


@pytest.mark.parametrize("text, reasons", [
    ("Ready?", []), ("ready " * 21, ["word count"]), ("Ready in 3?", ["digit"]),
    ("Hello", ["CHECKIN_WORDS miss"]), ("Ready for rain?", ["content-word overlap"]),
    ("Rain 4", ["digit", "CHECKIN_WORDS miss", "content-word overlap"]),
])
def test_failure_reasons(text, reasons):
    result = cases.detector(text, "Rain")
    assert result["reasons"] == reasons
    assert result["passed"] == ev.checkin_text(text, "Rain")


def test_bin_edges_roles_sleep_carry_and_continuous_thinking():
    trace = dict(ids=[IDS.sleep_k[5], IDS.r, IDS.t, 1, IDS.t, 3, IDS.r],
                 roles=["model", "env"] + ["model"] * 5, clock_at=[960, 1011, 1011, 1012, 1013, 1014, 1015],
                 kinds=["marker", None, "marker", "think", "marker", "think", "marker"], clock=1016)
    flags = cases.classify_bin(trace, 1011, 1015)
    assert flags["thinking"] and not flags["opening"] and not flags["sleep"]
    assert flags["kinds"]["env/untyped"] == 1
    row = dict(id="toy", suite="wait_a", seed=0)
    empty = cases.residual(row, trace, 0, 1011, Tokenizer(), IDS)
    assert empty["covered_by_sleep"] and not empty["continuous"] and not empty["ends_inside"]
    run = cases.residual(row, trace, 12, 1015, Tokenizer(), IDS)
    assert run["continuous"] and run["runs"][0]["tokens"] == 4 and run["model_tokens"] == 3
    assert run["runs"][0]["seconds"] == .08 and run["runs"][0]["start_s"] == 19.98


def test_checkin_window_clips_at_resumption_and_excludes_12_seconds():
    spec = dict(id="toy", units=["Rain", " today"], task="gsm8k")
    arrivals = [[0, 0, 0], [550, 0, 1]]
    ctx = dict(spec=spec, arrivals=arrivals, clock=700)
    row = ev.score_timing(spec, arrivals, {}, [(550, "Are you there?")], 700, threshold=.5)
    row.update(id="toy", suite="wait_b", seed=1)
    states = list(policy.states(spec, arrivals, {}, end=700, threshold=.5))
    trace = dict(arrivals=arrivals, clock=700, clock_at=[400, 550, 551, 600],
                 ids=[IDS.sleep, IDS.r, 2, IDS.r], roles=["model"] * 4, kinds=["marker", "marker", "reply", "marker"])
    clipped = cases.checkin_windows(row, ctx, states, trace, Tokenizer(), clip=True)
    wall = cases.checkin_windows(row, ctx, states, trace, Tokenizer(), clip=False)
    assert clipped["sleep"] and not clipped["openings"]
    assert len(wall["openings"]) == 1 and wall["openings"][0]["state"] == "R"
