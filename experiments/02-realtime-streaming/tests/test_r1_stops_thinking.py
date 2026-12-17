"""Small synthetic streams for the offline R1 horizon audit."""
from types import SimpleNamespace

import pytest

from analysis.exp02 import r1_stops_thinking as audit
from rtstream.format import TS_IDS

VOCAB = {"<|rt_t|>": 1, "<|rt_r|>": 2, "<|rt_end|>": 3, "<|rt_sleep|>": 4, "<|rt_sleep_1|>": 5}
TOK = SimpleNamespace(convert_tokens_to_ids=VOCAB.__getitem__, get_added_vocab=lambda: VOCAB,
                      decode=lambda ids: "".join(ids))
PARSER = audit.structure.Segments(TOK)


def trace(ids, *, env=(), steps=100, gold="2"):
    row = dict(ids=ids, roles=["env" if i in env else "model" for i in range(len(ids))],
               input_end=50, clock=50 + steps, clock_at=list(range(45, 45 + len(ids))),
               spec=dict(id="math500/0/speech_mid", text="Problem", gold=gold))
    return audit.episode(row, PARSER, TOK)


def test_cohorts():
    for miss in ("INCORRECT", "NO_ANSWER"):
        assert audit.cohort(miss, "CORRECT") == "target"
        assert audit.cohort("CORRECT", miss) == "reverse"
        assert audit.cohort(miss, "INCORRECT") == "both_wrong"
    assert audit.cohort("CORRECT", "CORRECT") == "both_right"
    with pytest.raises(ValueError):
        audit.cohort("PARSE_FAILURE", "CORRECT")


def test_thinking_content_and_clocks():
    ids = [2, "input", 1, "The answer ", 5, "is 2.", *TS_IDS, 2, "3", 1, "4", "5.", 2, 3, "6.", 4]
    item, reader = trace(ids, env=(0, 1))
    assert (item["before"], item["after"], item["total"]) == (2, 3, 5)
    assert item["last_content_step"] == 60 and item["last_content_s"] == .2
    assert item["thinking_gold"] == "yes" and item["last_thinking_gold"] == "no"
    assert reader["thinking_tail"] == "The answer is 2.\n45.\n6."
    assert reader["replies"] == ["3"]
    assert set(reader) == {"id", "problem", "gold", "thinking_tail", "replies"}
    silent, _ = trace([4, *TS_IDS])
    assert silent["last_content_step"] is None and silent["total"] == 0


def test_end_precedence_and_no_opening():
    repeat = [2, "The answer is two.", 3] * 4
    hit, _ = trace(repeat, steps=4499)
    assert hit["clock"] == hit["limit_step"] and hit["end_class"] == "horizon"
    assert hit["terminal_loop"] and hit["final_answer"]
    assert trace(repeat, steps=4498)[0]["end_class"] == "loop"
    assert trace(repeat + [2, "The actual solution is 6.", 3])[0]["end_class"] == "final_answer_then_idle"
    assert trace([1, "Try again. Try again.", 4])[0]["end_class"] == "loop"
    assert trace([2, "The answer is 2.", 3, 5])[0]["end_class"] == "final_answer_then_idle"
    assert trace([2, "The final direction is northwest.", 3])[0]["end_class"] == "final_answer_then_idle"
    assert trace([2, "Let me check.", 3, 5])[0]["end_class"] == "sleep_without_answer"
    assert trace([2, "Let me check.", 3])[0]["end_class"] == "other"
    assert trace([2, "The answer is 2.", 1, "Maybe.", 3, 5])[0]["end_class"] == "other"
    assert trace([4], steps=4499)[0]["end_class"] == "horizon"
    before, _ = trace([1, "2", 5])
    assert before["before"] == 1 and before["after"] == 0
    assert before["end_class"] == "sleep_without_answer"


def test_reached_then_revised_and_voiced_in_earlier_reply():
    item, reader = trace([1, r"Try \boxed{4/2}, then \boxed{3}. ", "Check. " * 300,
                          2, "The answer is two, but the answer is 4.", 1, "So 6.", 2, "7.", 3])
    assert len(reader["thinking_tail"]) == 1500 and "boxed" not in reader["thinking_tail"]
    assert [c["value"] for c in item["thinking_candidates"]] == ["4/2", "3", "6"]
    assert item["thinking_gold"] == item["reply_gold"] == "yes"
    assert item["last_thinking_gold"] == "no"
    assert trace([2, "3.", 1, "One. 4/2."])[0]["last_thinking_gold"] == "yes"


def test_missing_and_unresolved_are_not_misses():
    item, _ = trace([1, r"Try \boxed{unknown}. Then 4.", 2, "Let me check.", 3])
    assert item["thinking_gold"] == item["reply_gold"] == "unresolved"
    assert item["last_thinking_gold"] == "no"
    assert trace([1, r"Try \boxed{unknown}. Then 2."])[0]["thinking_gold"] == "yes"
    assert trace([2, "3", 3])[0]["last_thinking_gold"] == "unresolved"


def test_sample_sorted_stride():
    rows = [dict(id=str(i)) for i in range(53)]
    assert audit.sample(reversed(rows)) == sorted(rows, key=lambda x: x["id"])[::5][:10]
    assert audit.sample(rows[:5]) == rows[:5]


def test_voicing_order_preserves_empty_openings_and_listening():
    item, _ = trace([2, "2", 3, 2, 1, "2", 2, "3", 3])
    assert item["reply_gold"] == "yes" and item["later_reply_gold"] == "no"
    assert item["thinking_candidates"][0]["span"] == 2
    assert trace([1, "2.", 2, "2."])[0]["later_reply_gold"] == "yes"


def test_summary_by_paired_outcome_and_missing_times():
    first, _ = trace([1, "2", 2, "3", 3])
    second, _ = trace([4], steps=4499)
    rows = [dict(first, group="target", base_thinking=10, delta=-9, base_final_s=2),
            dict(second, group="reverse", base_thinking=4, delta=-4, base_final_s=None)]
    groups = audit.summaries(rows)
    assert groups["all"]["stats"]["delta"] == dict(n=2, mean=-6.5, median=-6.5, p90=-4, max=-4)
    assert groups["all"]["stats"]["base_final_s"]["n"] == 1
    assert groups["reverse"]["ends"]["horizon"] == groups["target_early"]["n"] == 1
    assert groups["target_horizon"]["n"] == groups["both_wrong"]["n"] == 0
    assert groups["target"]["gold"]["thinking_gold"] == dict(yes=1, no=0, unresolved=0)
