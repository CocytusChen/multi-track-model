"""B2 (review 26 Nov): t_ans by the P1 prefix rule, shared (smodel.rl.episodes.answer_prefix_index).
Run: PYTHONPATH=. python -m pytest -q tests/test_answer_prefix.py
"""
from smodel.rl.episodes import answer_prefix_index, stream_answer


def pieces(text):
    out, w = [], text.split(" ")
    for i, x in enumerate(w):
        out.append(x if i == 0 else " " + x)
    return out


def test_restated_number_does_not_stop_the_clock():
    # 20 appears in the question restatement first; the answer statement comes later
    t = "She had 20 apples and gave away 5, so 20 minus 5 is 15. Then she bought 5 more. The answer is 20."
    p = pieces(t)
    ans = stream_answer([t])
    i = answer_prefix_index(p, ans)
    assert ans == "20" and "".join(p[:i + 1]).endswith("The answer is 20.")


def test_boxed_answer():
    t = r"The total is 3 times 4, which is 12. So the final answer is \boxed{12}."
    p = pieces(t)
    i = answer_prefix_index(p, stream_answer([t]))
    assert "\\boxed{12}" in "".join(p[:i + 1])


def test_no_answer():
    assert answer_prefix_index(pieces("I am not sure about this one."), None) is None
