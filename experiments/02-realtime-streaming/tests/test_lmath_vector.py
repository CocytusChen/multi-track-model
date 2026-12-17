"""lmath_ok vector / tuple / pmatrix equivalence (lmath/p2v2_3 answered <-1/2, 5/2, 1> against a pmatrix
gold and was scored wrong). Run: PYTHONPATH=. python -m pytest -q tests/test_lmath_vector.py
"""
import pytest

from rtstream.p2_filter import lmath_ok

COL = r"\begin{pmatrix} -1/2 \\ 5/2 \\ 1 \end{pmatrix}"


@pytest.mark.parametrize("reply", [
    r"The final answer is \boxed{\left\langle -\frac{1}{2}, \frac{5}{2}, 1 \right\rangle}.",   # the p2v2_3 case
    r"So \boxed{\langle -1/2, 5/2, 1 \rangle}",
    "The vector is \\boxed{\u27e8-1/2, 5/2, 1\u27e9}.",
    r"\boxed{\left( -\frac{1}{2}, \frac{5}{2}, 1 \right)}",
    r"\boxed{\begin{pmatrix} -\frac12 \\ \frac52 \\ 1 \end{pmatrix}}",
    r"\boxed{\begin{pmatrix} -1/2 & 5/2 & 1 \end{pmatrix}}",                                    # row vs column
    r"\boxed{\begin{bmatrix} -0.5 \\ 2.5 \\ 1 \end{bmatrix}}",
])
def test_vector_equal(reply):
    assert lmath_ok(reply, COL)


@pytest.mark.parametrize("reply", [
    r"\boxed{\langle -1/2, 5/2, 2 \rangle}",            # a wrong component
    r"\boxed{\langle 5/2, -1/2, 1 \rangle}",            # the order matters
    r"\boxed{\langle -1/2, 5/2 \rangle}",               # a wrong length
    r"\boxed{\begin{pmatrix} -1/2 \\ 5/2 \end{pmatrix}}",
])
def test_vector_not_equal(reply):
    assert not lmath_ok(reply, COL)


def test_matrix_shape():
    gold = r"\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}"
    assert lmath_ok(r"\boxed{\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}}", gold)
    assert not lmath_ok(r"\boxed{\begin{pmatrix} 1 & 3 \\ 2 & 4 \end{pmatrix}}", gold)   # transposed
    assert not lmath_ok(r"\boxed{\begin{pmatrix} 1 \\ 2 \\ 3 \\ 4 \end{pmatrix}}", gold)


def test_pairs_and_numbers_unchanged():
    # no matrix / angle bracket on either side: math_ok's own rules (ordered pairs, intervals, numbers)
    assert lmath_ok(r"The answer is \boxed{(1, 7)}.", "(1,7)")
    assert not lmath_ok(r"The answer is \boxed{(7, 1)}.", "(1,7)")
    assert lmath_ok(r"\boxed{\frac{3}{4}}", r"\frac{3}{4}")
    assert not lmath_ok(r"\boxed{130}", "128")
