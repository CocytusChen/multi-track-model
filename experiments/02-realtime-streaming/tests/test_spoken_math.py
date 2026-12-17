"""Spoken answers against MATH-style golds : 20 hand-picked cases, 12 right and 8 wrong, through
p2_filter.lmath_ok without a box (the spoken fallback). Reports false accepts / false rejects; the test fails on any.
Run (vLLM venv: math_verify): PYTHONPATH=. python -m pytest -q tests/test_spoken_math.py
"""
import pytest

CASES = [  # (reply, gold, right)
    ("Putting it together, the answer is three quarters.", "\\frac{3}{4}", True),
    ("So the probability comes to two thirds.", "\\frac{2}{3}", True),
    ("The distance is the square root of two.", "\\sqrt{2}", True),
    ("That gives three root two for the side.", "3\\sqrt{2}", True),
    ("So x equals negative five.", "-5", True),
    ("The angle is pi over four.", "\\frac{\\pi}{4}", True),
    ("The total area is two pi.", "2\\pi", True),
    ("The answer is seven halves.", "\\frac{7}{2}", True),
    ("So the sum is one hundred and five.", "105", True),
    ("The ratio comes out to five over seven.", "\\frac{5}{7}", True),
    ("It is three and a half.", "\\frac{7}{2}", True),
    ("The final answer is minus two over three.", "-\\frac{2}{3}", True),
    ("Putting it together, the answer is three quarters.", "\\frac{4}{3}", False),
    ("So the probability comes to two thirds.", "\\frac{1}{3}", False),
    ("The distance is the square root of three.", "\\sqrt{2}", False),
    ("So x equals five.", "-5", False),
    ("The angle is pi over three.", "\\frac{\\pi}{4}", False),
    ("The answer is seven halves.", "7", False),
    ("So the sum is one hundred and fifty.", "105", False),
    ("The ratio comes out to seven over five.", "\\frac{5}{7}", False),
]


@pytest.fixture(scope="module")
def pf():
    import rtstream.p2_filter as pf
    return pf


def test_spoken_cases(pf):
    fa = [(r, g) for r, g, ok in CASES if not ok and pf.lmath_ok(r, g)]
    fr = [(r, g) for r, g, ok in CASES if ok and not pf.lmath_ok(r, g)]
    print(f"false accepts {len(fa)} / 8, false rejects {len(fr)} / 12", fa, fr)
    assert not fa and not fr


def test_box_still_authoritative(pf):
    assert pf.lmath_ok("It is two thirds, I think. \\boxed{\\frac{3}{4}}", "\\frac{3}{4}")
    assert not pf.lmath_ok("It is three quarters. \\boxed{\\frac{2}{3}}", "\\frac{3}{4}")


def test_spoken_boxed_agree(pf):
    assert pf.spoken_boxed_agree("So it comes to three quarters. \\boxed{\\frac{3}{4}}") is True
    assert pf.spoken_boxed_agree("So it comes to two thirds. \\boxed{\\frac{3}{4}}") is False
    assert pf.spoken_boxed_agree("No spoken value here. \\boxed{5}") in (None, True, False)
