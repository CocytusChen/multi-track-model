"""B6 / B7 (review, 26 Nov). Run: PYTHONPATH=. python -m pytest -q tests/test_review_b6_b7.py"""
import ast


def test_third_person_count_runs(monkeypatch):
    import rtstream.p2_filter as pf
    d = dict(ids=[], kinds=[])
    monkeypatch.setattr(pf, "stream_text",
                        lambda d, tok, kind: "Okay, the user wants a list. The user interface is fine. The user's goal.")
    assert pf.third_person_count(d, None) == 2          # "the user" twice; "the user interface" is not counted
    assert pf.reply_third_person("The user asked for three tips.")


def test_thinksample_bans_markers():
    src = open("analysis/exp02/p3_retention.py").read()
    calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "SamplingParams"]
    sampled = [c for c in calls if any(k.arg == "n" for k in c.keywords)]
    assert sampled and all(any(k.arg == "logit_bias" for k in c.keywords) for c in sampled)
