from types import SimpleNamespace

import pytest

from analysis.exp02 import loopflag_replylen as audit


VOCAB = {"<|rt_r|>": 1, "<|rt_end|>": 2, "<|rt_t|>": 3}
TOK = SimpleNamespace(get_added_vocab=lambda: VOCAB, convert_tokens_to_ids=VOCAB.__getitem__,
                      decode=lambda ids: "".join(map(chr, ids)))
PARSER = audit.structure.Segments(TOK)


def stream():
    ids = [65, 1, 66, 67, 68, 3, 69, 1, 70, 1]
    return dict(ids=ids, roles=["model"] * len(ids), input_end=0,
                clock_at=[2000, 2500, 2998, 2999, 4499, 4500, 4501, 4502, 4503, 4504],
                spec=dict(id="id", text="problem", gold="gold", verdict="hidden"))


def test_cut_and_blind_schema():
    sample = audit.blind(stream(), PARSER, TOK)
    assert sample == dict(id="id", problem="problem", gold="gold", replies=["BCD", "F"],
                          window_60_90="", window_90_180="E", reply_60_90="C", reply_90_180="D\nF")
    assert audit.suffix(["a", "bc", "d" * 1498]) == ["c", "d" * 1498]


def test_lengths():
    result = audit.lengths(stream(), PARSER, TOK)
    assert result["final_chars"] == 1
    assert result["all_chars"] == result["voiced_tokens"] == 4
    assert result["all_seconds"] == .8
    assert result["all_char_seconds"] == 4 / 15
    assert not any(audit.lengths(dict(ids=[1, 2], roles=["model"] * 2), PARSER, TOK).values())
    assert audit.distribution(list(range(20))) == [9.5, 18, 19]


def test_stream_switch_and_confusion():
    t = ["Yes. Yes. New result."]
    r = ["one two three"] * 3
    assert audit.flags(t, r, "reply", TOK) == dict(thinking=True, reply=False, terminal=False)
    assert audit.flags([], r + r[:1], "reply", TOK)["terminal"]
    rows = [dict(label=l, full=dict(terminal=f)) for l, f in
            [("loop", True), ("loop", False), ("other", True), ("progress", True)]]
    scores = audit.cross(rows, "full", "terminal")
    assert scores["precision"] == [1, 3]
    assert scores["recall"] == [1, 2]


def test_sampling():
    first = {"z": 1, "b": 2, "a": 3}
    second = {"b": 4, "a": 5, "c": 6, "d": 7}
    assert audit.select([first, second], {"z"}, 3)[0] == [3, 2, 6]
    assert audit.select([second], set(), 2)[0] == [5, 6]
    with pytest.raises(ValueError):
        audit.select([first], set(), 4)
