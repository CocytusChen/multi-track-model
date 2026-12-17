import pytest

from analysis.exp02.null_v2 import classify, score, words


@pytest.mark.parametrize("reply", ["You’re welcome!", "Glad it helped.", "Sounds good!", "Good luck.",
                                   "You're right, 45 is correct.", "You're right — 45 is correct."])
def test_ack(reply):
    assert classify(reply, "The answer is 45.", "Yes, 45 is right.") == "ack"


@pytest.mark.parametrize("reply", ["45 is correct?", "46 is correct.", "4.5 is correct.", "-45 is correct.",
                                   "45% is correct", "You're welcome, Alvin.", "Let me know if you need help.",
                                   "Yes, 45 apples is correct.", "", "Got it. Good luck with your homework!"])
def test_new_content(reply):
    assert classify(reply, "45 apples.", "Yes, 45 is right.") != "ack"


@pytest.mark.parametrize("reply", ["You're correct — Alvin ate 4 egg rolls.", "$10 per month is $120 per year",
                                   "Let's solve this again.", "First we add the costs."])
def test_repeat(reply):
    assert classify(reply, "Alvin ate 4 egg rolls. $10 per month is $120 per year.", "Yes, 4 is right.") == "restart_or_repeat"


def test_words():
    assert words("[r] You’re right — 45 is correct. ! <|rt_end|>") == 5
    assert words("Got it—good luck with your homework!") == 6


def record(*replies, category="thanks", remark="Thanks!", placement="after_reply", closed=True):
    return dict(category=category, remark=remark, placement=placement, windows=[[1, 10, 410]],
                openings=[dict(clock=10+i, previous="45", closed=closed, reply=r) for i, r in enumerate(replies)])


@pytest.mark.parametrize("options,kind", [
    (dict(category="ask_wait"), "B"), (dict(category="will_continue"), "B"),
    (dict(remark="I'm not done."), "B"), (dict(remark="There's more, I'll tell you soon."), "B"),
    (dict(remark="Wait!"), "B"), (dict(category="aside-to-others"), "C"),
    (dict(category="not addressed"), "C"), (dict(category=None), "D"),
    (dict(placement="inside"), "D"), (dict(placement="after_input"), "D"),
    (dict(placement="in_reply"), "D"), (dict(closed=False), "D")])
def test_strict(options, kind):
    result = score(record("Got it.", **options), 5)
    assert result["v2"] and result["openings"][0]["context"] == kind
    assert not score(record(**options), 5)["v2"]


@pytest.mark.parametrize("category", ["thanks", "confirmation", "backchannel", "aside", "irrelevant"])
def test_one_per_window(category):
    assert not score(record("Got it.", category=category), 2)["v2"]
    assert score(record("Got it.", category=category), 1)["v2"]
    assert score(record("Got it.", "Got it.", category=category), 2)["v2"]
    assert score(record("Here's how.", "Got it.", category=category), 2)["v2"]
    data = record("Got it.", "Got it.", category=category)
    data["windows"].append([2, 410, 810])
    data["openings"][1]["clock"] = 410
    assert not score(data, 2)["v2"]


def test_strict_label_wins_and_empty_prior():
    data = record("Sounds good.", category="irrelevant", remark="I am taking notes.")
    assert not score(data, 7)["v2"]
    for label in ("explicit_wait", "not_addressed", "unknown"):
        assert score(dict(data, remark_class=label), 7)["v2"]
    data["openings"][0]["previous"] = "[r] [/]"
    assert score(data, 7)["v2"]


def test_echo_requires_confirmation_and_exactly_one_value():
    assert classify("You're right, 45 is correct.", "45", "I counted 45.") != "ack"
    assert classify("45 is right.", "45", "Yes, 45 and 46 are right.") != "ack"
    assert classify("You're correct — $4.50 is right.", "$4.50", "Yes, $4.50 is right.") == "ack"
    assert classify("Got it — good luck with your homework!", "42", "For my homework.") == "ack"


def test_reconstructed_windows_and_order():
    data = record("OK", "Sure")
    data["openings"].reverse()
    result = score(data, 7)
    assert [o["exempt"] for o in result["openings"]] == [True, False]
    with pytest.raises(ValueError):
        score(dict(data, recorded=False), 7)
    with pytest.raises(ValueError):
        score(dict(data, windows=[[1, 0, 10]]), 7)
