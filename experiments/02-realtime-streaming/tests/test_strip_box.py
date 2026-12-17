"""B4 (review 26 Nov): strip_box never just deletes a box inside a sentence.
Run: RT_STRIP_BOX=1 PYTHONPATH=. python -m pytest -q tests/test_strip_box.py
"""
import os

import pytest

os.environ.setdefault("RT_STRIP_BOX", "1")
from rtstream.p2_clean import strip_box  # noqa: E402


@pytest.mark.parametrize("text,want,flag", [
    (" So his father is currently \\boxed{39} years old.", " So his father is currently 39 years old.", None),
    (" he has 21 marbles left. \\boxed{21}", " he has 21 marbles left.", None),
    (" he has 21 marbles left.\n\n\\boxed{21}", " he has 21 marbles left.", None),
    (" The final answer is \\boxed{8}.", " The final answer is 8.", None),
    (" So the total is 12, so \\boxed{12}.", " So the total is 12.", None),
    (" We need \\boxed{\\frac{3}{4}} of the cake.", " We need three quarters of the cake.", None),
    (" Thus \\boxed{5} apples remain.", " Thus 5 apples remain.", None),
    (" The answer is \\boxed{(1, 7)}.", None, "unspeakable"),
    (" The area is \\boxed{x^2+1} square units.", None, "unspeakable"),
])
def test_strip_box(text, want, flag):
    info = {}
    got = strip_box(text, info)
    if want is not None:
        assert got == want, got
    if flag:
        assert info.get(flag)
    else:
        assert not info.get("unspeakable")


def test_strip_gate_p2v2_specs():
    """P2v2 specs (base_pool) are stripped; old P2 specs only with RT_STRIP_BOX_ALL (the gate tested a 'cell' field
    that no spec has until 26 Nov)."""
    import rtstream.p2_clean as pc
    t = "So the total is 12. \\boxed{12}"
    assert pc.strip_applies(dict(task="gsm8k", base_pool="gsm8k_train"), "gsm8k", t)
    assert pc.strip_applies(dict(task="lmath", base_pool="math_l4", lmath_v2=True), "lmath", t)
    assert not pc.strip_applies(dict(task="dolly", base_pool="dolly"), "dolly", t)
    assert not pc.strip_applies(dict(task="gsm8k", base_pool="gsm8k_train"), "gsm8k", "So the total is 12.")
    assert pc.strip_applies(dict(task="gsm8k"), "gsm8k", t) == pc.STRIP_ALL
