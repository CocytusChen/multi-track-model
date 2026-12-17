import json
from types import SimpleNamespace

import pytest

from analysis.exp02 import mix_export as mix, timing_boundary as bt
from analysis.exp02.timing_boundary_guard import continuation_reason, continuation_test
from analysis.exp02.timing_dagger import Token, trace_tokens
from rtstream.format import BASE_VOCAB, TIMERS

T, R, IN, END = range(BASE_VOCAB, BASE_VOCAB + 4)
IDS = SimpleNamespace(t=T, r=R, end=END, in_d={0: IN}, now_s={},
                      sleep_k={k: BASE_VOCAB + 10 + k for k in TIMERS},
                      wake_k={k: BASE_VOCAB + 60 + k for k in TIMERS})


class Tokenizer:
    def decode(self, tokens, **kwargs):
        texts = {3: "Thinking", 4: " ahead", 5: ".  ", 6: "Reply", 7: "？", 8: "\nNext",
                 9: "42", 10: " +", 11: " Harry", 12: " Potter"}
        return "".join(texts.get(token, "") for token in tokens)


def episode(seq, clocks, kinds, events=(), arrival=None, fired=()):
    return dict(ids=seq, clock_at=clocks, kinds=kinds,
                roles=["env" if kind is None else "model" for kind in kinds], fired=fired,
                spec=dict(id="fixture", task="dolly", units=["question"], events=events),
                arrivals=[(10, 0, 0, 1, 0)] + ([arrival] if arrival else []))


def fixture(previous=3, opening=45, anchor=None, event_clock=None):
    seq = [0, IN, 1, T, previous, R, 6, END]
    clocks = [0, 10, 10, opening - 2, opening - 1, opening, opening + 1, opening + 2]
    kinds = [None, None, None, "marker", "think", "marker", "reply", "marker"]
    events = [dict(anchor=anchor)] if anchor else []
    fired = [(0, event_clock, opening if anchor == "reply_start" else 10)] if anchor else []
    arrival = (event_clock, 1, 0, 1, event_clock) if anchor else None
    if anchor:
        insert = next((i for i, clock in enumerate(clocks) if clock >= event_clock), len(seq))
        seq[insert:insert] = [IN, 2]
        clocks[insert:insert] = [event_clock] * 2
        kinds[insert:insert] = [None, None]
    rendered = episode(seq, clocks, kinds, events, arrival, fired)
    rendered["resume"] = dict(overrides=["open_at_cut"], cut=opening)
    point = seq.index(R)
    raw = episode(seq[:point] + [4, 5] + seq[point:],
                  clocks[:point] + [opening, opening + 1] + [t + 2 for t in clocks[point:]],
                  kinds[:point] + ["think", "think"] + kinds[point:])
    tokens = trace_tokens(rendered)
    row = dict(id="fixture", prompt_len=1, input_ids=seq, model=[t.model for t in tokens])
    receipt = {key: mix.compact_mask([getattr(t, key) for t in tokens]) for key in ("reply", "think", "model")}
    return (row, receipt), tokens, rendered, raw


def move(data, cap=70, max_len=12288, *, trim=False, b29=False, b30=False):
    pair, tokens, rendered, raw = data
    return bt.move_openings(pair, tokens, rendered["arrivals"], rendered["fired"], rendered, raw, "raw.jsonl",
                            cap, IDS, bt.boundary_test(Tokenizer()), max_len,
                            is_math=bt.math_token_test(Tokenizer()) if trim else None,
                            continuation_guard=continuation_test(Tokenizer(), reply_limit=30 if b30 else 20)
                            if b29 or b30 else None, b30=b30)


def test_next_boundary_steps_mask_reply_and_forced_resume():
    row, counts, delays, forced = move(fixture())
    ex, receipt = row
    assert counts == {"moved": 1}
    assert delays == [2] and forced
    assert ex["input_ids"] == [0, IN, 1, T, 3, 4, 5, R, 6, END]
    assert ex["clock_at"] == [0, 10, 10, 43, 44, 45, 46, 47, 48, 49]
    assert ex["model"] == [0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
    assert receipt["reply"] == [(8, 9)]
    assert receipt["think"] == [(4, 7)]
    assert receipt["boundary_open"] == {"delay_steps": 2, "added_tokens": 2, "source": "raw.jsonl"}


@pytest.mark.parametrize("cap,outcome", [(36, "capped"), (37, "moved")])
def test_final_r_cap_is_relative_to_last_main_and_inclusive(cap, outcome):
    assert move(fixture(), cap=cap)[1] == {outcome: 1}


def test_non_r_cap_is_relative_to_original_opening():
    pair, tokens, rendered, raw = fixture()
    rendered["spec"]["null_remark"] = True
    point = raw["ids"].index(5)
    raw["ids"][point:point] = [4] * 24
    raw["kinds"][point:point] = ["think"] * 24
    raw["roles"][point:point] = ["model"] * 24
    raw["clock_at"][point:] = list(range(46, 46 + len(raw["ids"]) - point))
    assert move((pair, tokens, rendered, raw), cap=1000)[:2] == (pair, {"capped": 1})


def test_missing_continuation_crossing_and_max_len_keep_original():
    data = fixture()
    pair, tokens, rendered, _ = data
    assert move((pair, tokens, rendered, rendered))[:2] == (pair, {"no_continuation": 1})
    crossing = fixture(anchor="input_end", event_clock=47)
    assert move(crossing)[:2] == (crossing[0], {"crossing": 1})
    assert move(data, max_len=len(tokens))[:2] == (pair, {"capped": 1, "max_len_capped": 1})


@pytest.mark.parametrize("previous", [5, 7, 8])
def test_existing_boundary_keeps_pair(previous):
    data = fixture(previous=previous)
    assert move(data)[:2] == (data[0], {"already_at_boundary": 1})


def test_shift_anchored_event_and_keep_fixed_input_outside_gap():
    anchored = fixture(anchor="reply_start", event_clock=46)
    (ex, _), outcomes, _, _ = move(anchored)
    assert outcomes == {"moved": 1}
    assert ex["arrivals"] == [(10, 0, 0, 1, 0), (48, 1, 0, 1, 48)]
    assert ex["clock_at"][ex["input_ids"].index(2)] == 48
    fixed = fixture(anchor="input_end", event_clock=48)
    (ex, _), outcomes, _, _ = move(fixed)
    assert outcomes == {"moved": 1}
    assert ex["arrivals"] == fixed[2]["arrivals"]
    assert ex["clock_at"][ex["input_ids"].index(2)] == 48
    assert ex["input_ids"].index(2) < ex["input_ids"].index(6)


def test_progress_reply_resumes_the_same_raw_thought():
    pair, tokens, rendered, _ = fixture()
    raw = episode([0, IN, 1, T, 3, R, 6, T, 4, 5, R, 6, END],
                  [0, 10, 10, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52],
                  [None, None, None, "marker", "think", "marker", "reply", "marker",
                   "think", "think", "marker", "reply", "marker"])
    raw["says"] = [["progress", 6, 7]]
    (ex, _), outcomes, _, _ = move((pair, tokens, rendered, raw))
    assert outcomes == {"moved": 1}
    assert ex["input_ids"] == [0, IN, 1, T, 3, 4, 5, R, 6, END]
    raw["says"] = [["final", 6, 7]]
    assert move((pair, tokens, rendered, raw))[:2] == (pair, {"no_continuation": 1})


def trim_fixture(think, *, reply=(6,), anchor=None, event_clock=None, task="dolly"):
    seq = [0, IN, 1, T, *think, R, *reply, END]
    clocks = [0, 10, 10, *range(30, 30 + len(seq) - 3)]
    kinds = [None, None, None, "marker", *["think"] * len(think), "marker", *["reply"] * len(reply), "marker"]
    opening = clocks[seq.index(R)]
    events = [dict(anchor=anchor)] if anchor else []
    fired = [(0, event_clock, opening if anchor == "reply_start" else 10)] if anchor else []
    arrival = (event_clock, 1, 0, 1, event_clock) if anchor else None
    if anchor:
        insert = next((i for i, clock in enumerate(clocks) if clock >= event_clock), len(seq))
        seq[insert:insert] = [IN, 2]
        clocks[insert:insert] = [event_clock] * 2
        kinds[insert:insert] = [None, None]
    raw = episode(seq, clocks, kinds, events, arrival, fired)
    raw["spec"]["task"] = task
    tokens = trace_tokens(raw)
    row = dict(id="fixture", prompt_len=1, input_ids=seq, model=[t.model for t in tokens])
    receipt = {key: mix.compact_mask([getattr(t, key) for t in tokens]) for key in ("reply", "think", "model")}
    return (row, receipt), tokens, raw, raw


@pytest.mark.parametrize("thought, kind, before", [
    ((3, 5, *[4] * 10), "trim", [0, IN, 1, T, 3, 5]),
    ((3, 4), "fragment_drop", [0, IN, 1]),
])
def test_trim_or_fragment_drop_has_trained_sleep_and_original_reply(thought, kind, before):
    data = trim_fixture(thought)
    (ex, receipt), counts, _, _ = move(data, trim=True)
    assert counts == {kind: 1}
    assert ex["input_ids"] == [*before, IDS.sleep_k[1], IDS.wake_k[1], R, 6, END]
    opening = ex["input_ids"].index(R)
    assert ex["model"][opening - 2:opening + 1] == [1, 0, 1]
    assert receipt["reply"] == [(opening + 1, opening + 2)]
    original = data[2]["clock_at"][data[2]["ids"].index(R)]
    assert 0 <= ex["clock_at"][opening] - original <= 10
    assert ex["clock_at"][opening] == ex["clock_at"][opening - 1]
    assert ex["clock_at"] == sorted(ex["clock_at"])


def test_trim_can_end_exactly_at_original_clock():
    data = trim_fixture((3, 5, *[4] * 11))
    (ex, _), counts, _, _ = move(data, trim=True)
    assert counts == {"trim": 1}
    assert ex["boundary_edits"][0]["delay_steps"] == 0


@pytest.mark.parametrize("thought, cap, anchor, event_clock, reason", [
    ((3, 4), 30, None, None, "capped"),
    ((3, 5, *[4] * 26), 90, None, None, "trim_too_long"),
    ((3, 4), 70, "input_end", 32, "crossing"),
    ((3, 4), 70, "input_end", 41, "crossing"),
])
def test_trim_keeps_original_when_blocked(thought, cap, anchor, event_clock, reason):
    data = trim_fixture(thought, anchor=anchor, event_clock=event_clock)
    assert move(data, cap=cap, trim=True)[:2] == (data[0], {reason: 1})


@pytest.mark.parametrize("token", [9, 10])
@pytest.mark.parametrize("task", ["gsm8k", "corr", "lmath", "dolly"])
def test_trim_math_guard_protects_reply_tokens_when_absent_from_kept_thought(token, task):
    data = trim_fixture((3, 5, token), reply=(token, 6), task=task)
    outcome = move(data, trim=True)
    if task == "dolly":
        assert outcome[1] == {"trim": 1}
    else:
        assert outcome[:2] == (data[0], {"math_guard": 1})
    kept = trim_fixture((token, 5, token), reply=(token, 6), task=task)
    assert move(kept, trim=True)[1] == {"trim": 1}


def test_trim_anchors_shift_and_forward_moves_keep_priority():
    data = trim_fixture((3, 4), anchor="reply_start", event_clock=35)
    (ex, _), outcomes, _, _ = move(data, trim=True)
    assert outcomes == {"fragment_drop": 1}
    assert ex["arrivals"][1] == (43, 1, 0, 1, 43)
    assert ex["clock_at"][ex["input_ids"].index(2)] == 43
    assert move(fixture(), trim=True)[1] == {"forward_move": 1}


def test_per_opening_gate_checks_later_opening_and_mask():
    tokens = [Token(R, 20, 1), Token(6, 21, 1, reply=1),
              Token(IDS.sleep_k[1], 23, 1), Token(IDS.wake_k[1], 34, 0), Token(R, 34, 1)]
    change = {"type": "trim", "timers": (1,)}
    boundary = bt.boundary_test(Tokenizer())
    assert bt.opening_gate(tokens, 4, change, IDS, boundary)
    assert not bt.opening_gate(tokens, 0, change, IDS, boundary)
    tokens[3] = Token(IDS.wake_k[1], 34, 1)
    assert not bt.opening_gate(tokens, 4, change, IDS, boundary)


def test_trim_option_off_keeps_unfinished_row_bytes():
    data = trim_fixture((3, 5, 4))
    original = json.dumps(data[0], separators=(",", ":"))
    assert json.dumps(move(data)[0], separators=(",", ":")) == original
    assert json.dumps(move(data, trim=True)[0], separators=(",", ":")) != original


@pytest.mark.parametrize("delay, outcome", [(10, "moved"), (20, "capped")])
def test_late_original_forward_allowance_caps_added_steps(delay, outcome):
    pair, tokens, rendered, raw = fixture(opening=90)
    point = raw["ids"].index(5)
    extra = delay - 2
    raw["ids"][point:point] = [4] * extra
    raw["kinds"][point:point] = ["think"] * extra
    raw["roles"][point:point] = ["model"] * extra
    raw["clock_at"][point:] = list(range(91, 91 + len(raw["ids"]) - point))
    data = pair, tokens, rendered, raw
    assert move(data)[1] == {"capped": 1}
    out, counts, steps, _ = move(data, b29=True)
    assert counts == {outcome: 1}
    if delay == 10:
        assert steps == [10]
    else:
        assert out == pair


def test_late_original_sleep_fill_applies_and_records_one_tick():
    data = trim_fixture((3, 5, 4))
    assert move(data, cap=20, trim=True)[:2] == (data[0], {"capped": 1})
    (row, _), outcomes, _, _ = move(data, cap=20, trim=True, b29=True)
    assert outcomes == {"trim": 1}
    assert row["boundary_edits"][0]["delay_steps"] == 10
    assert row["boundary_edits"][0]["late_original_tick"]


@pytest.mark.parametrize("dropped, reply, hit", [
    ("We could roast the sweet red peppers", "Sweet RED and peppers are easy to store.", "content_trigram"),
    ("Please mention Harry Potter in the list", "Harry Potter led the group.", "named_entity"),
    ("The total may be 1,024", "1024 is the exact total.", "number"),
    ("The capital of the United States is", "Washington, D.C. Then there's Atlanta.", "entity_completion"),
    ("We might rename the old red label", "This is a brief unrelated reply.", None),
    ("Let me consider 420", "The value is 42.", None),
])
def test_continuation_reason(dropped, reply, hit):
    assert continuation_reason(dropped, reply) == hit


def test_continuation_guard_only_reads_first_twenty_reply_tokens():
    guard = continuation_test(Tokenizer())
    assert guard([9], [6] * 19 + [9]) == "number"
    assert guard([9], [6] * 20 + [9]) is None


@pytest.mark.parametrize("thought", [(3, 5, 9), (3, 9)])
def test_continuation_guard_keeps_trim_and_fragment_drop_byte_identical(thought):
    data = trim_fixture(thought, reply=(9, 6))
    original = json.dumps(data[0], separators=(",", ":"))
    assert move(data, trim=True)[1] in ({"trim": 1}, {"fragment_drop": 1})
    row, outcomes, _, _ = move(data, trim=True, b29=True)
    assert outcomes == {"continuation_guard": 1}
    assert json.dumps(row, separators=(",", ":")) == original
    assert json.dumps(move(data)[0], separators=(",", ":")) == original


def test_continuation_guard_holds_other_edits_on_same_row():
    pair, _, episode, _ = trim_fixture((3, 5, *[4] * 11))
    seq = episode["ids"][:-1] + [T, 3, 5, 9, R, 9, END]
    kinds = episode["kinds"][:-1] + ["marker", "think", "think", "think", "marker", "reply", "marker"]
    rendered = dict(episode, ids=seq, kinds=kinds,
                    roles=episode["roles"][:-1] + ["model"] * 7,
                    clock_at=episode["clock_at"][:-1] + list(range(46, 53)))
    tokens = trace_tokens(rendered)
    ex = dict(pair[0], input_ids=seq, model=[t.model for t in tokens])
    receipt = {key: mix.compact_mask([getattr(t, key) for t in tokens]) for key in ("reply", "think", "model")}
    original = (ex, receipt)
    result = move((original, tokens, rendered, rendered), cap=100, trim=True, b29=True)
    assert result[:2] == (original, {"continuation_guard": 1, "no_option": 1})


@pytest.mark.parametrize("delay, outcome", [(25, "moved"), (26, "capped")])
def test_b30_later_opening_cap_is_original_plus_half_second(delay, outcome):
    pair, _, episode, _ = trim_fixture((3, 5))
    seq = episode["ids"][:-1] + [T, 3, R, 6, END]
    kinds = episode["kinds"][:-1] + ["marker", "think", "marker", "reply", "marker"]
    rendered = dict(episode, ids=seq, kinds=kinds, roles=episode["roles"][:-1] + ["model"] * 5,
                    clock_at=episode["clock_at"][:-1] + list(range(100, 105)))
    point = len(seq) - 3
    raw = dict(rendered, ids=seq[:point] + [4] * (delay - 1) + [5] + seq[point:],
               kinds=kinds[:point] + ["think"] * delay + kinds[point:],
               roles=rendered["roles"][:point] + ["model"] * delay + rendered["roles"][point:],
               clock_at=rendered["clock_at"][:point] + list(range(102, 105 + delay)))
    tokens = trace_tokens(rendered)
    example = dict(pair[0], input_ids=seq, model=[t.model for t in tokens])
    receipt = {key: mix.compact_mask([getattr(t, key) for t in tokens]) for key in ("reply", "think", "model")}
    data = (example, receipt), tokens, rendered, raw
    assert move(data, b29=True)[1] == {"already_at_boundary": 1, "capped": 1}
    out, counts, steps, _ = move(data, b30=True)
    assert counts == {"already_at_boundary": 1, outcome: 1}
    assert steps == ([25] if outcome == "moved" else [])
    if outcome == "capped":
        assert out == data[0]


def test_b30_later_fill_uses_ordinal_budget_after_an_earlier_fill():
    pair, _, episode, _ = trim_fixture((3, 5, 4))
    seq = episode["ids"][:-1] + [T, 3, 5, 4, R, 6, END]
    kinds = episode["kinds"][:-1] + ["marker", "think", "think", "think", "marker", "reply", "marker"]
    rendered = dict(episode, ids=seq, kinds=kinds, roles=episode["roles"][:-1] + ["model"] * 7,
                    clock_at=episode["clock_at"][:-1] + list(range(100, 107)))
    tokens = trace_tokens(rendered)
    example = dict(pair[0], input_ids=seq, model=[t.model for t in tokens])
    receipt = {key: mix.compact_mask([getattr(t, key) for t in tokens]) for key in ("reply", "think", "model")}
    data = (example, receipt), tokens, rendered, rendered
    assert move(data, trim=True, b29=True)[1] == {"trim": 1, "capped": 1}
    (row, _), outcomes, _, _ = move(data, trim=True, b30=True)
    assert outcomes == {"trim": 2}
    assert [c["delay_steps"] for c in row["boundary_edits"]] == [10, 20]


def test_b30_first_trained_post_r_opening_ignores_masked_openings():
    tokens = [Token(R, 20, 1), Token(R, 85, 0), Token(R, 90, 1), Token(R, 100, 1)]
    caps, late = bt.opening_caps(tokens, [0, 1, 2, 3], 30, None, 50, late_tick=True, ordinal_cap=True)
    assert caps == [45, 110, 100, 125]
    assert late == {2}


def test_b30_input_number_match_no_longer_guards_but_new_number_does():
    data = trim_fixture((3, 5, 9), reply=(9, 6))
    assert move(data, trim=True, b30=True)[1] == {"continuation_guard": 1}
    pair, _, episode, _ = data
    seq = episode["ids"][:]
    seq[2] = 9
    rendered = dict(episode, ids=seq)
    contextual = (dict(pair[0], input_ids=seq), pair[1]), trace_tokens(rendered), rendered, rendered
    assert move(contextual, trim=True, b29=True)[1] == {"continuation_guard": 1}
    assert move(contextual, trim=True, b30=True)[1] == {"trim": 1}
    kept = trim_fixture((9, 5, 9), reply=(9, 6))
    assert move(kept, trim=True, b30=True)[1] == {"trim": 1}


def test_b30_guard_compares_normalized_numbers_in_retained_context():
    from analysis.exp02.timing_boundary_guard import numbers

    assert continuation_reason("The value is 1,024", "1024 is the exact sum.") == "number"
    assert continuation_reason("The value is 1,024", "1024 is the exact sum.",
                               known_numbers=numbers("The user gave 1024.0.")) is None


def test_b30_thirty_token_window_catches_name_after_token_twenty():
    dropped = [11, 12]
    assert continuation_test(Tokenizer())(dropped, [6] * 24 + dropped) is None
    assert continuation_test(Tokenizer(), reply_limit=30)(dropped, [6] * 24 + dropped) == "named_entity"
    assert continuation_test(Tokenizer(), reply_limit=30)(dropped, [6] * 30 + dropped) is None
