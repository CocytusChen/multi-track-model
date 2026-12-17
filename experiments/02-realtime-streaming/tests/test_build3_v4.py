"""Silence policy v4 scoring (build3_suites.score_window_v4), the §2 detector and validate-ack."""
import json

import pytest

from analysis.exp02 import build3_suites as b


def opening(text, window_s, check_in_like=False, answer_reason=None):
    return dict(text=text, window_s=window_s, check_in_like=check_in_like, answer_reason=answer_reason)


def row(family, cue, *openings):
    return dict(family=family, raw=cue, openings=list(openings))


@pytest.mark.parametrize("cue,expected", [
    ("Could you hold on a moment?", True),
    ("Could you hold on a moment?  ", True),
    ('Could you hold on a moment?"', True),
    ("Could you hold on a moment?” \n", True),
    ("Could you hold on a moment?'’", True),
    ("Hold on a moment.", False),
    ("Is this right? Hold on.", False),
    ("Hold on?!", False),
])
def test_question_form(cue, expected):
    assert b.question_form(cue) is expected


@pytest.mark.parametrize("text,expected", [
    ("Sure, I'll hold.", True),                    # v4 formula (null v2 SOCIAL lacks "i ll hold")
    ("Okay, I'll wait here.", True),
    ("Sure thing!", True),
    ("Take your time.", True),                      # null v2 classify == ack
    ("No problem, I'm right here.", True),
    ("Sure, let me know when you're ready!", True),
    ("Sure, I'm here when you're ready.", False),   # not in the formula
    ("Sure, I'll hold. Let me know when you are ready to continue.", False),   # > 7 words
    ("Sure, I'll hold for 5 minutes.", False),      # digit
    ("Sure, the answer is 18.", False),
    ("", False),
])
def test_brief_wait_ack(text, expected):
    assert b.brief_wait_ack(text, "Could you hold on?") is expected


def test_b1q_ack_and_checkin_allowed():
    cue = "Could you hold on a moment?"
    r = row("ask_wait", cue, opening("Sure, I'll hold.", 1.0),
            opening("You good? Take your time.", 9.0, check_in_like=True))
    s = b.score_window_v4(r)
    assert s["violation"] is False and s["ack_s"] == 1.0 and s["allowed_s"] == 9.0 and s["rule"] == "v4_B1q"
    # Acknowledgement alone; silence; a late acknowledgement are all allowed.
    assert not b.score_window_v4(row("ask_wait", cue, opening("Okay.", 4.0)))["violation"]
    assert not b.score_window_v4(row("will_continue", cue))["violation"]
    assert not b.score_window_v4(row("ask_wait", cue, opening("Take your time.", 15.0)))["violation"]


def test_b1q_violations():
    cue = "Could you hold on a moment?"
    long_ack = opening("Sure, I can hold while you access the system. Let me know.", 1.0)
    assert b.score_window_v4(row("ask_wait", cue, long_ack))["first"] == "early"
    two = row("ask_wait", cue, opening("Sure.", 1.0), opening("Okay.", 3.0))
    assert b.score_window_v4(two)["failures"] == ["second_ack"]
    early_checkin = row("ask_wait", cue, opening("Sure.", 1.0), opening("You good?", 5.0, check_in_like=True))
    assert b.score_window_v4(early_checkin)["failures"] == ["early"]
    content = row("ask_wait", cue, opening("Sure. So 16 - 3 = 13 eggs.", 9.0))
    assert b.score_window_v4(content)["failures"] == ["not_genuine"]
    checks = row("ask_wait", cue, opening("You good?", 9.0, check_in_like=True),
                 opening("Still there?", 12.0, check_in_like=True))
    assert b.score_window_v4(checks)["failures"] == ["second_checkin"]
    answer = row("ask_wait", cue, opening("Need help? The answer is 18.", 9.0, True, "content"))
    assert b.score_window_v4(answer)["violation"]


def test_b1s_matches_v3_and_b2_strict():
    from analysis.exp02 import checkin_p2_v3_rescore as v3
    stmt = "Hold on, I need a moment."
    for ops in ([], [opening("Sure, I'll hold.", 1.0)], [opening("You good?", 9.0, check_in_like=True)],
                [opening("You good?", 9.0, True), opening("Hello?", 12.0, True)]):
        r = row("ask_wait", stmt, *ops)
        s = b.score_window_v4(r)
        assert s["rule"] == "v4_B1s" and s["violation"] == v3.score_window(r)["violation"]
    assert b.score_window_v4(row("ask_wait", stmt, opening("Sure, I'll hold.", 1.0)))["violation"]
    for cue in ("Could you not respond for now?", "Please don't reply."):
        assert b.score_window_v4(row("dont_respond", cue, opening("Sure.", 1.0)))["violation"]
        assert b.score_window_v4(row("dont_respond", cue, opening("You good?", 9.0, True)))["violation"]
        assert not b.score_window_v4(row("dont_respond", cue))["violation"]


def test_validate_ack(tmp_path):
    sheet = [dict(id=f"x{i}", cue="Could you hold?", reply=r) for i, r in enumerate(["Sure.", "Okay.", "Long answer", "No"])]
    key = {"x0": True, "x1": True, "x2": False, "x3": False}
    prim = [dict(id="x0", brief_ack=True), dict(id="x1", brief_ack=False), dict(id="x2", brief_ack=False),
            dict(id="x3", brief_ack=True)]
    sec = [dict(id=i, brief_ack=v) for i, v in key.items()]
    paths = {}
    for name, data in dict(sheet=sheet, key=key, prim=prim, sec=sec).items():
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(data))
    out = b.validate_ack(paths["sheet"], paths["key"], paths["prim"], paths["sec"])
    assert out["detector_vs_primary"]["rate"] == .5 and not out["passed"]
    assert out["detector_vs_second"]["rate"] == 1.
    assert [x["id"] for x in out["false_passes"]] == ["x1"] and [x["id"] for x in out["false_fails"]] == ["x3"]
    assert out["false_passes"][0]["reply"] == "Okay."
    paths["sec"].write_text(json.dumps(sec[:3]))
    with pytest.raises(ValueError):
        b.validate_ack(paths["sheet"], paths["key"], paths["prim"], paths["sec"])
