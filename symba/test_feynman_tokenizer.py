"""Tests for the AI Feynman tokenizer. Run: python -m pytest symba -q"""

import os
from pathlib import Path

import pytest
import sympy as sp

from feynman_tokenizer import encode_int, from_prefix, to_prefix, tokenize_all

x1, x2, x3 = sp.symbols("x1 x2 x3", real=True)
SYMS = {s.name: s for s in (x1, x2, x3)}


@pytest.mark.parametrize("expr, expected", [
    (x1 * x2, "mul x1 x2"),
    (x2 - x1, "sub x2 x1"),
    (x1 / x2, "div x1 x2"),
    (sp.sqrt(x1), "sqrt x1"),
    (x1**2, "pow x1 INT+ 2"),
    (-x1, "neg x1"),
    (sp.asin(x1 * sp.sin(x2)), "asin mul x1 sin x2"),
])
def test_known_encodings(expr, expected):
    assert " ".join(to_prefix(expr)) == expected


def test_integers_are_digit_tokens():
    assert encode_int(120) == ["INT+", "1", "2", "0"]
    assert encode_int(-3) == ["INT-", "3"]


@pytest.mark.parametrize("expr", [
    x1 * x2 / (x3 + 1),
    sp.exp(-x1**2 / 2) / sp.sqrt(2 * sp.pi),
    sp.Rational(3, 20) * x1**sp.Rational(-1, 2) - sp.cos(x2) * x3,
    sp.tanh(x1) + sp.log(x2) - 4,
])
def test_round_trip(expr):
    assert sp.simplify(from_prefix(to_prefix(expr), SYMS) - expr) == 0


def test_leftover_tokens_are_rejected():
    with pytest.raises(ValueError):
        from_prefix(["x1", "x2"], SYMS)


CSV = Path(os.environ.get("FEYNMAN_CSV", "~/ml4sci-data/aifeynman/FeynmanEquations.csv")).expanduser()


@pytest.mark.skipif(not CSV.exists(), reason="FeynmanEquations.csv not downloaded")
def test_all_100_equations_round_trip_and_fix_six_rows():
    equations = tokenize_all(CSV)  # raises if any round trip fails
    assert len(equations) == 100
    assert sum(bool(eq.metadata_fixed) for eq in equations) == 6
