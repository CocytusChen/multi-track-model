"""B3 (review 26 Nov): a hard spoken-answer set (tests/data/spoken_hard.json): 65 real reply endings from the P2v2
pilot runs (box removed; the box value is the gold) and 30 constructed cases (multi-clause sentences, restated
numbers, units, mixed and negative numbers, percent, pi, roots, large numbers). accept: the first spoken candidate
equals the expected value (spoken_math.equal, percent-insensitive). reject: the answer is only in the box, or the
sentence restates a number from the question: no first candidate may equal the box value (no false accept).
Run: PYTHONPATH=. python -m pytest -q tests/test_spoken_hard.py
"""
import json

import pytest

from analysis.interaction.rescore_last import math_ok
from rtstream.spoken_math import equal, spoken_answers

CASES = json.load(open("tests/data/spoken_hard.json"))


@pytest.mark.parametrize("c", [c for c in CASES if c["kind"] == "accept"], ids=lambda c: c["cat"])
def test_accept(c):
    got = spoken_answers(c["text"])
    assert got and equal(got[0], c["expect"], math_ok), (got, c["expect"], c["text"][-160:])


@pytest.mark.parametrize("c", [c for c in CASES if c["kind"] == "reject"], ids=lambda c: c["cat"])
def test_reject(c):
    got = spoken_answers(c["text"])
    assert not (got and equal(got[0], c["box"], math_ok)), (got, c["box"], c["text"][-160:])
