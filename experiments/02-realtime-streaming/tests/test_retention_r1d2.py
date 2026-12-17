"""CPU checks for the R1d2 anchoring diagnosis."""
from collections import Counter
import json
from types import SimpleNamespace

import pytest

from analysis.exp02 import retention_r1_anchoring as a, retention_r1_structure as rs
from rtstream.format import TS_IDS


@pytest.mark.parametrize("text,kind,value", [
    (r"The answer is 7. Check $\boxed{\frac{3}{2}}$. Then 2.", "boxed", r"\frac{3}{2}"),
    ("The final answer is three halves. Done.", "answer_phrase", r"\frac{3}{2}"),
    ("So five pi over four is the answer.", "answer_phrase", r"\frac{5\pi}{4}"),
    ("Answer: -3.25", "answer_phrase", "-3.25"),
    (r"The answer is $\frac{1}{3}$.", "answer_phrase", r"\frac{1}{3}"),
    ("So it is negative seven.", "final_number", "-7"),
    ("Three halves.", "final_number", r"\frac{3}{2}"),
    ("So 128 in base 10.", "final_number", "128"),
    ("The value is thirteen eighteenths.", "final_number", r"\frac{13}{18}"),
    ("So x is the answer.", "answer_phrase", "x"),
    ("That gives 7/8.", "final_number", "7/8"),
    ("It is 3 + 2π.", "final_number", r"3 + 2\pi"),
    ("Start at 3. Let me check.", "none", None),
    ("I will calculate 3 numbers.", "none", None),
    ("", "none", None),
])
def test_extract(text, kind, value):
    assert a.extract_candidate(text) == (kind, value)


@pytest.mark.parametrize("x,y,result", [
    ("three halves", "1.5", True),
    ("15 39/40", r"\frac{639}{40}", True),
    (r"\frac9{19}", "9/19", True),
    (r"\frac{29}4", "29/4", True),
    (r"\frac{1}{4}", "0.2500009", True),
    ("0.2500011", "1/4", False),
    ("five pi over four", "5π/4", True),
    (r"\frac{5\pi}{4}", "5*pi/4", True),
    (r"\left(-\infty,\frac{1}{2}\right]", "(-∞, .5]", True),
    ("[0, 1)", "(0,1)", False),
    (r"\left[0,\pi\right]", "[0,3.14159265]", True),
    (r"\sqrt{8}", "2√2", True),
    ("p minus q", "p-q", True),
    (r"\text{Evelyn}", "Evelyn", True),
    ("unknown answer", "2", None),
    (r"\frac{1}{", "1", None),
    (None, None, None),
])
def test_equivalence(x, y, result):
    assert a.equivalent(x, y) is result


def item(first, post, final, verdict="INCORRECT"):
    return a.analyze(dict(first_reply=first, post_thinking=post, final_reply=final, gold="2",
                          judge_verdict=verdict, later_reply=True, trailing_empty=False))


def test_post_candidate_recency_and_truncation():
    post = "Start. " * 120 + r"\boxed{3}. The answer is 4. Thus 5. " + "Done. " * 150
    row = item("2", post, "5")
    assert row["candidates"]["post"] == {"kind": "final_number", "value": "5"}
    assert row["post_thinking"] == post[:600] + f"\n[… {len(post)-1200} chars omitted …]\n" + post[-600:]
    assert row["equivalent"]["final_post"] is True
    assert a.extract_candidate(r"\boxed{2}, but the answer is 4.", post=True) == ("answer_phrase", "4")
    assert a.extract_candidate(r"The answer is \boxed{5}. Done.", post=True) == ("boxed", "5")


def test_anchoring_and_switch_denominators():
    rows = [item("1", "2", "1"), item("1", "2", "2", "CORRECT"), item("1", "2", "3"),
            item("1", "2", "unsure"), item("1", "2", r"\boxed{unknown}"),
            item("2", "2", "2", "CORRECT"), item("?", "3", "4"), item("1", "", "2")]
    rows[0]["later_reply"] = False
    s = a.summarize(rows)
    assert s["early"] == a.rate(7, 8)
    assert s["early_gold"]["match"] == a.rate(1, 7)
    assert s["anchoring"]["all"]["match"] == a.rate(2, 5)
    assert s["anchoring"]["all"]["confirmed"] == a.rate(2, 6)
    assert s["anchoring"]["all"]["unparseable"] == a.rate(1, 6)
    assert s["anchoring"]["correct"]["match"] == a.rate(1, 2)
    assert s["anchoring"]["incorrect"]["match"] == a.rate(1, 3)
    assert s["anchoring"]["correct"]["match"]["wilson95_pct"] == pytest.approx([9.4531, 90.5469], abs=.0001)
    assert all(v == a.rate(1, 5) for v in s["switch"].values())
    assert s["later_switch"]["early"] == a.rate(0, 4)
    assert a.summarize([], teacher=True)["switch"]["early"]["wilson95_pct"] is None


def test_reader_blind_balanced_reproducible():
    sources = {m: [dict(id=str(i), source=m, problem="p", **item(
        "1", "2", "2", "CORRECT" if i < 7 else "INCORRECT")) for i in range(25)]
               for m in ("A_rqb", "BT", "teacher")}
    rows = a.reader_sample(sources)
    assert rows == a.reader_sample({m: list(reversed(v)) for m, v in sources.items()})
    assert len({(r["source"], r["id"]) for r in rows}) == len(rows) == 30
    assert all(set(r) == {"id", "source", "problem", "gold", "first_reply", "final_reply"} for r in rows)
    assert a.READER_MODELS == ("A_rqb", "BT")
    for m in a.READER_MODELS:
        assert Counter(int(r["id"]) < 7 for r in rows if r["source"] == m) == {True: 5, False: 5}


VOCAB = {"<|rt_t|>": 1, "<|rt_r|>": 2, "<|rt_end|>": 3, "<|rt_sleep|>": 4}
TOK = SimpleNamespace(convert_tokens_to_ids=VOCAB.__getitem__, get_added_vocab=lambda: VOCAB,
                      decode=lambda ids: "".join("[sleep]" if i == 9 else str(i) for i in ids))
PARSER = rs.Segments(TOK)


def test_segments_empty_last_and_ignored_markers():
    ids = [2, 11, 2, 5, 9, 4, *TS_IDS, 1, 6, 2, 7, 3, 8, 2, 3]
    assert a.segments(PARSER, TOK, ids, ["env"] + ["model"] * (len(ids)-1)) == dict(
        first_reply="5", post_thinking="6\n8", final_reply="7", thought_after=True, later_reply=True,
        trailing_empty=True)
    s = a.segments(PARSER, TOK, [2, 1, 9, 2, 7], ["model"] * 5)
    assert not s["first_reply"] and s["final_reply"] == "7" and s["thought_after"]


def test_lmath_selection_and_parent_gold(tmp_path, monkeypatch):
    base = dict(task="lmath", input_ids=[2, 5, 1, 6, 2, 7])
    rows = [dict(base, id="a", model=[1]*6),
            dict(base, id="a#slbranch", model=[0]*4+[1, 1], branch=dict(sleeping_listener=True)),
            dict(id="b", task="gsm8k"), dict(id="c", task="chat", provenance=dict(task="lmath"))]
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    monkeypatch.setattr(rs, "source_episodes", lambda *args: [("a", dict(spec=dict(text="problem", gold="7")))])
    items = list(a.teacher_items(tmp_path, PARSER, TOK))
    assert [(x["id"], x["gold"], x["first_reply"], x["thought_after"]) for x in items] == [
        ("a", "7", "5", True), ("a#slbranch", "7", "7", False)]
