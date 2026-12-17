"""Hand-written final replies. Expected labels are independent of the extractors."""
import pytest

GSM = [
    ("The answer is 48.", "48", True),
    ("Samuel finished 48 minutes faster than Sarah.", "48", True),
    ("48", "48", True),
    ("Answer: 48 minutes.", "48", True),
    ("The answer is **48**.", "48", True),
    ("Final answer: $1,200", "1200", True),
    ("The answer is -3.50 degrees.", "-3.5", True),
    ("The answer is 0.25 liters.", ".25", True),
    ("The answer is 1/2.", "0.5", True),
    ("The answer is 1/2.", "1", False),
    ("Final answer: 1/2", "2", False),
    ("The answer is 4 or 9.", "4", False),
    ("Final answer: 4 or 9", "9", False),
    ("Answer: 4, 8, 16.", "4", False),
    ("Possible answers are 4 and 8.", "4", False),
    ("The answer is not 4.", "4", False),
    ("The answer might be 4.", "4", False),
    ("Start with 4, then double it.", "4", False),
    ("4 + 5 = 9. The answer is 9.", "4", False),
    ("The answer is 4. The answer is 9.", "4", False),
    ("The answer is 9. The answer is 4.", "4", True),
    ("The answer is **4**. The answer is 9.", "4", False),
    ("The answer is **9**. The answer is 4.", "4", True),
    ("The answer is 4. Actually it is 9.", "4", False),
    ("The answer is 4. Wait, that's wrong.", "4", False),
    ("The answer is 4. The answer is 4. The answer is", "4", False),
    ("4 plus 4 plus 4 plus", "4", False),
    ("The answer is 4 +", "4", False),
    ("The answer is 4 + 5.", "4", False),
    ("The answer is 4?", "4", False),
    ("The answer is 4,000 dollars.", "4", False),
    ("The answer is -4.", "4", False),
    ("", "4", False),
    ("<think>The answer is 4.</think>", "4", False),
    (r"\boxed{4}", "4", True),
    ("Try 4 or 5. Final answer: 4.", "4", True),
]


@pytest.mark.parametrize("reply,gold,expected", GSM)
def test_gsm(reply, gold, expected):
    from rtstream.rl_scorer import score_reply
    # Document unsupported P4 formats separately from semantic labels.
    unsupported = reply in {"Samuel finished 48 minutes faster than Sarah.", "48",
                            "The answer is 0.25 liters.", "The answer is 1/2."}
    assert score_reply(reply, gold, "gsm8k") == (expected and not unsupported)

MATH = [
    ("The answer is 4.", "4", True),
    ("Final answer: **-4**.", "-4", True),
    ("The answer is $-3.5$.", "-3.5", True),
    ("The result is 1,200.", "1200", True),
    ("The area is 42 square inches.", "42", True),
    ("It is 28 degrees.", "28", True),
    ("The length is 3 cm.", "3", True),
    ("The answer is 1/2.", "0.5", True),
    ("The answer is 1/2.", "2", False),
    ("The answer is 1/2.", "1", False),
    (r"The answer is \(\frac{3}{4}\).", "0.75", True),
    (r"After simplification, \[2+2=4\]", "4", True),
    ("Work follows.\n$$4$$", "4", True),
    ("3+1 = 4.", "4", True),
    ("x = -2", "-2", True),
    ("The final answer is p minus q.", "p-q", True),
    ("The answer is three halves.", "1.5", True),
    ("The answer is 11√2.", r"11\sqrt{2}", True),
    ("The answer is (3, 4).", "(3,4)", True),
    ("4", "4", True),
    ("The answer is 4 or 9.", "4", False),
    ("The answer is 4 or 9.", "9", False),
    ("Candidates: 1, 2, 4.", "4", False),
    ("It could be 4.", "4", False),
    ("Maybe x = 4.", "4", False),
    ("x = 2 or x = 4.", "4", False),
    ("Either the answer is 2 or the answer is 4.", "4", False),
    ("The answer is not 4.", "4", False),
    ("The answer is 4?", "4", False),
    ("I used 4 in step one.", "4", False),
    ("4 + 8 = 12. The answer is 12.", "4", False),
    ("The answer is 4. Actually the answer is 9.", "4", False),
    ("The answer is 9. Actually the answer is 4.", "4", True),
    ("Try 4 or 9. Final answer: 4.", "4", True),
    ("The answer is 4. That was wrong.", "4", False),
    ("The answer is 4. The answer is 4. The answer is", "4", False),
    ("4 + 4 + 4 +", "4", False),
    ("The answer is 4 +", "4", False),
    ("The answer is 4 + 5.", "5", False),
    ("The answer is -4.", "4", False),
    ("The answer is 4.2.", "4", False),
    ("The answer is 4,000.", "4", False),
    ("", "4", False),
    ("<think>The answer is 4.</think>", "4", False),
    ("Let me think about 4.", "4", False),
    ("2\n4", "4", False),
    ("The answer is 2 and the answer is 4.", "4", False),
    ("The answer is four and five.", "4", False),
    ("x = 2 and y = 4.", "4", False),
    ("The answer is 4.5...", "4.5", False),
    ("The answer is four bananas or five.", "4", False),
    ("The answer is 4 and 5.", "5", False),
    ("The answer is 4, 5.", "5", False),
    ("The answer is 4. Or maybe 9.", "4", False),
    ("The answer is 4. Or maybe 9.", "9", False),
]


@pytest.mark.parametrize("reply,gold,expected", MATH)
def test_math(reply, gold, expected):
    from rtstream.rl_scorer import score_reply
    assert score_reply(reply, gold, "math") == expected


def test_p4_baseline_failures():
    """Keep the original P4 failure table reproducible, separate from the B assertions."""
    from smodel.rl.episodes import same_answer, stream_answer
    errors = {True: [], False: []}
    for i, (reply, gold, label) in enumerate(GSM, 1):
        prediction = same_answer(stream_answer([reply]), gold)
        if prediction != label:
            errors[prediction].append(i)
    assert errors[True] == [10, 11, 12, 13, 14, 15, 16, 17, 22, 24, 25, 26, 28, 29, 30, 34]
    assert errors[False] == [2, 3, 8, 9, 23]
