"""the offline-reference answer rule (RT_ANSWER_REF=offline2) for gsm8k / null / corr, and the
full-run attach step (rtstream.fullrun_specs attach).
Run: PYTHONPATH=. python -m pytest -q tests/test_offline_ref.py
"""
import json

import pytest

import rtstream.feature_stats as FS
import rtstream.p2_filter as pf


def spec(task="gsm8k", gold="12", refs=("12", "12"), field=False):
    sp = dict(id=f"{task}/fr_0", task=task, gold=gold, offline_ref=list(refs) if refs is not None else None)
    if field:
        sp["answer_ref"] = "offline2"
    return sp


@pytest.fixture
def offline2(monkeypatch):
    monkeypatch.setattr(pf, "ANSWER_REF", "offline2")
    FS.reset()
    yield
    FS.reset()


def test_gold_rule_without_flag():
    assert pf.answer_ok("12", spec(refs=("9", "9")))
    assert not pf.answer_ok("9", spec(refs=("9", "9")))


@pytest.mark.parametrize("ans,refs,want", [
    ("12", ("12", "12"), True),
    ("9", ("9", "9"), True),            # both wrong vs the gold, consistent teacher: kept
    ("9", ("12", "9"), True),           # either sample counts
    ("9", (None, "9"), True),
    ("7", ("12", "9"), False),          # outside both offline answers
    ("12", (None, None), False),        # no offline answer: rejected
    ("12", None, False),
    ("0.75", ("\\frac{3}{4}", None), True),   # math equivalence (offline answers are \boxed{} payloads)
    ("1,200", ("1200", "1200"), True),
    (None, ("12", "12"), False),
    # prose offline answers count as no answer (number extraction would match a number inside them; gsm8k/fr_24)
    ("4", ("Each heir receives 2 full barrels, 4 half barrels, and 2 empty barrels", "1"), False),
    ("52", ("a) \\text{6 notebooks, 48 Pfennig} \\quad b) \\text{52 Pfennig}", None), False),
    ("52", ("a) \\text{6 notebooks} b) \\text{52 Pfennig}", "52"), True),
    ("12", ("12 \\text{ apples}", None), True),
])
def test_offline2(offline2, ans, refs, want):
    assert pf.answer_ok(ans, spec(refs=refs)) is want


def test_tasks(offline2):
    assert pf.answer_ok("28", spec(task="corr", gold="28", refs=("31", "31"))) is False   # corr: the changed question
    assert pf.answer_ok("31", spec(task="corr", gold="28", refs=("31", "31")))
    assert pf.answer_ok("16", spec(task="null", gold="16", refs=("16", None)))
    assert not pf.uses_offline_ref(dict(task="lmath", offline_ref=["1"]))                 # lmath keeps lmath_ok


def test_spec_field_without_flag():
    assert pf.uses_offline_ref(spec(field=True))
    assert pf.answer_ok("9", spec(refs=("9", "9"), field=True))
    assert not pf.answer_ok("12", spec(refs=("9", "9"), field=True))


def test_counter(offline2):
    pf.answer_ok("12", spec(refs=("12", "12")))
    pf.answer_ok("7", spec(task="null", refs=("12", "12")))
    pf.answer_ok("7", spec(task="corr", refs=(None, None)))
    c = FS.snapshot("filter", 3)["counts"]["answer_ref_offline2"]
    assert (c["applied"], c["matched"], c["mismatched"], c["no_ref"], c["episodes"]) == (3, 1, 1, 1, 3)
    assert FS.FEATURES["answer_ref_offline2"] == ("RT_ANSWER_REF", "offline2", "filter")


def test_attach(tmp_path):
    from rtstream import fullrun_specs as fr
    d = tmp_path
    (d / "offline").mkdir()
    rows = dict(
        gsm8k=[dict(id="gsm8k/fr_0", task="gsm8k", src="aqua/1", gold="5", base_pool="aqua_rat"),
               dict(id="gsm8k/fr_1", task="gsm8k", src="numina/2", gold="7", base_pool="numina_olympiads")],
        null=[dict(id="null/fr_0", task="null", src_item="aqua/1", gold="5", base_pool="aqua_rat")],
        corr=[dict(id="corr/fr_0", task="corr", src_item="aqua/1", gold_pending="offline2", base_pool="aqua_rat"),
              dict(id="corr/fr_1", task="corr", src_item="numina/2", gold_pending="offline2", base_pool="numina_olympiads")])
    for c, xs in rows.items():
        (d / f"fr_{c}_pending.jsonl").write_text("".join(json.dumps(x) + "\n" for x in xs))
    s = lambda a, f="stop": dict(answer=a, finish=f, n_tok=10)   # noqa: E731
    votes = [dict(key="orig|aqua/1", samples=[s("5"), s("6")]),
             dict(key="orig|numina/2", samples=[s(None, "length"), s(None, "length")]),
             dict(key="clean|corr/fr_0", samples=[s(None, "length"), s("9")]),
             dict(key="clean|corr/fr_1", samples=[s("4"), s("4")])]
    (d / "offline" / "votes_0.jsonl").write_text("".join(json.dumps(v) + "\n" for v in votes))
    assert fr.attach(str(d)) == 0
    out = {c: [json.loads(l) for l in open(d / f"fr_{c}.jsonl")] for c in rows}
    assert [x["id"] for x in out["gsm8k"]] == ["gsm8k/fr_0"]           # both samples without an answer: dropped
    assert out["gsm8k"][0]["offline_ref"] == ["5", "6"] and out["gsm8k"][0]["answer_ref"] == "offline2"
    assert out["null"][0]["offline_ref"] == ["5", "6"]
    assert out["corr"][0]["offline_ref"] == [None, "9"] and out["corr"][0]["gold"] == "9"
    assert out["corr"][0]["gold_source"] == "offline_ref_audit_only" and "gold_pending" not in out["corr"][0]
    rep = json.load(open(d / "offline_attach_report_gsm8k_null_corr.json"))
    assert rep["gsm8k_dropped_no_offline_answer"] == 1 and rep["corr_specs"] == 2 and rep["corr_refs_agree"] == 1


@pytest.mark.parametrize("ref,want", [("12", False), ("\\frac{3}{4}", False), ("12 \\text{ apples}", False),
                                      ("x = 5 or x = 7", False), ("Each heir receives 2 barrels", True),
                                      ("a) \\text{6 notebooks} b) \\text{52 Pfennig}", True)])
def test_text_payload(ref, want):
    assert pf.text_payload(ref) is want
