import numpy as np
import pytest
import sympy as sp

from annotator.brain import verify_equation_pair
from annotator.ink.diagrams import _safe_eval_expr
from annotator.safe_math import parse_math


@pytest.mark.parametrize(("text", "expected"), [
    ("(x−2)(x+1)=x^2−x−2", sp.Eq((sp.Symbol("x")-2)*(sp.Symbol("x")+1), sp.Symbol("x")**2-sp.Symbol("x")-2)),
    ("Eq(sqrt(3^2+4^2), 5)", sp.true),
    ("Eq(diff(6t^2-t^3,t),12t-3t^2)", sp.true),
    ("7 ÷ 2", sp.Rational(7, 2)),
    ("Eq(8×5, 56)", sp.false),
])
def test_math_arithmetic_and_equations(text, expected):
    assert parse_math(text) == expected


@pytest.mark.parametrize("text", [
    "unknown(2)", "x.real", "sin(x=1)", "sum([1,2])", "lambda x: x",
    "1//2", "1 % 2", "2^(2^10)", "(x+y+z)^31",
    "9" * 513, "Eq(1,2,3)", "1=2=3",
])
def test_nonmath_and_unbounded_forms_are_rejected(text):
    assert parse_math(text) is None


def test_trace_and_checker():
    xs = np.array([0.0, 1.0, 2.0])
    assert np.allclose(_safe_eval_expr("2x+1", xs), [1, 3, 5])
    assert _safe_eval_expr("x+y", xs) is None
    assert _safe_eval_expr("x=1", xs) is None
    assert verify_equation_pair("x^2−x−2", "(x−2)(x+1)")[0]
