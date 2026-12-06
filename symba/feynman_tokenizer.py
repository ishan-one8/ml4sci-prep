"""SYMBA Common Task 1.1: preprocess and tokenize the AI Feynman target equations.

Each formula in FeynmanEquations.csv is parsed with SymPy, its variables are
renamed to x1..xn in the order of the CSV columns, and the expression tree is
written out in prefix (Polish) notation. Every tokenized equation is decoded
back into SymPy and checked against the original, so the encoding is lossless.

Usage:
    python symba/feynman_tokenizer.py --csv ~/ml4sci-data/aifeynman/FeynmanEquations.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr

# Unary and binary operators that appear in the 100 equations.
UNARY = {"sin": sp.sin, "cos": sp.cos, "exp": sp.exp, "log": sp.log,
         "sqrt": sp.sqrt, "tanh": sp.tanh, "asin": sp.asin, "neg": lambda a: -a}
BINARY = {"add": sp.Add, "sub": lambda a, b: a - b, "mul": sp.Mul,
          "div": lambda a, b: a / b, "pow": sp.Pow}
SYMPY_TO_TOKEN = {sp.sin: "sin", sp.cos: "cos", sp.exp: "exp", sp.log: "log",
                  sp.tanh: "tanh", sp.asin: "asin"}


@dataclass
class Equation:
    name: str
    formula: str
    variables: list[str]      # original names, in x1..xn order
    tokens: list[str]
    metadata_fixed: str       # empty when the CSV row was consistent


# ---------------------------------------------------------------- loading

def load_equations(csv_path: Path) -> list[tuple[str, str, list[str], str]]:
    """Read the CSV and return (name, formula, variables, fix_note) per row.

    Six rows of the official file list fewer (or empty) variable names than
    the formula uses. The formula is the ground truth, so missing symbols are
    appended after the listed ones and the fix is recorded.
    """
    rows = [r for r in csv.DictReader(open(csv_path, encoding="utf-8-sig"))
            if r["Filename"].strip()]
    out = []
    for r in rows:
        n = int(r["# variables"])
        listed = [r[f"v{i}_name"].strip() for i in range(1, n + 1)]
        listed = [v for v in listed if v]
        formula = r["Formula"].replace("arcsin", "asin")
        used = _parse(formula, listed + _extra_names(formula, listed)).free_symbols
        used_names = {s.name for s in used}
        missing = sorted(used_names - set(listed))
        note = ""
        if missing or len(listed) != n:
            note = f"listed {n} variables {listed}, formula uses {sorted(used_names)}"
        out.append((r["Filename"], formula, listed + missing, note))
    return out


def _extra_names(formula: str, known: list[str]) -> list[str]:
    """Names in the formula that are neither listed variables nor functions."""
    # Listed names go in local_dict so names like "gamma" stay symbols
    # instead of becoming SymPy functions.
    local = {v: sp.Symbol(v, real=True) for v in known}
    local["pi"] = sp.pi
    expr = parse_expr(formula, local_dict=local, evaluate=False)
    return sorted(s.name for s in expr.free_symbols if s.name not in known)


def _parse(formula: str, variables: list[str]) -> sp.Expr:
    local = {v: sp.Symbol(v, real=True) for v in variables}
    local["pi"] = sp.pi
    return parse_expr(formula, local_dict=local)


# ---------------------------------------------------------------- encoding

def encode_int(n: int) -> list[str]:
    """Integers as a sign token followed by digits: 12 -> INT+ 1 2."""
    return ["INT+" if n >= 0 else "INT-", *str(abs(n))]


def to_prefix(e: sp.Expr) -> list[str]:
    """Write a SymPy expression in prefix notation with binary operators."""
    if e.is_Symbol:
        return [e.name]
    if e == sp.pi:
        return ["pi"]
    if e.is_Integer:
        return encode_int(int(e))
    if e.is_Rational:
        return ["div", *encode_int(int(e.p)), *encode_int(int(e.q))]
    if e.is_Add:
        terms = list(e.as_ordered_terms())
        # Start from a positive term so "x2 - x1" becomes "sub x2 x1"
        # rather than "add neg x1 x2".
        positive = [t for t in terms if not t.as_coeff_Mul()[0].is_negative]
        if positive:
            terms.remove(positive[0])
            terms.insert(0, positive[0])
        out = to_prefix(terms[0])
        for t in terms[1:]:
            coeff, rest = t.as_coeff_Mul()
            if coeff.is_negative:
                out = ["sub", *out, *to_prefix(-t)]
            else:
                out = ["add", *out, *to_prefix(t)]
        return out
    if e.is_Mul:
        coeff, _ = e.as_coeff_Mul()
        if coeff.is_negative:
            return ["neg", *to_prefix(-e)]
        num, den = sp.fraction(e)
        if den != 1:
            return ["div", *to_prefix(num), *to_prefix(den)]
        factors = list(e.as_ordered_factors())
        out = to_prefix(factors[0])
        for f in factors[1:]:
            out = ["mul", *out, *to_prefix(f)]
        return out
    if e.is_Pow:
        base, exp = e.args
        if exp == sp.Rational(1, 2):
            return ["sqrt", *to_prefix(base)]
        if exp.is_negative:
            return ["div", *encode_int(1), *to_prefix(sp.Pow(base, -exp))]
        return ["pow", *to_prefix(base), *to_prefix(exp)]
    if e.func in SYMPY_TO_TOKEN:
        return [SYMPY_TO_TOKEN[e.func], *to_prefix(e.args[0])]
    raise ValueError(f"no token for {e.func} in {e}")


# ---------------------------------------------------------------- decoding

def from_prefix(tokens: list[str], symbols: dict[str, sp.Symbol]) -> sp.Expr:
    """Inverse of to_prefix. Raises if tokens are left over or missing."""
    pos = 0

    def read() -> sp.Expr:
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok in BINARY:
            a = read()
            b = read()
            return BINARY[tok](a, b)
        if tok in UNARY:
            return UNARY[tok](read())
        if tok in ("INT+", "INT-"):
            digits = ""
            while pos < len(tokens) and tokens[pos].isdigit():
                digits += tokens[pos]
                pos += 1
            return sp.Integer(int(digits) * (1 if tok == "INT+" else -1))
        if tok == "pi":
            return sp.pi
        return symbols[tok]

    expr = read()
    if pos != len(tokens):
        raise ValueError(f"{len(tokens) - pos} tokens left over")
    return expr


# ---------------------------------------------------------------- pipeline

def tokenize_all(csv_path: Path) -> list[Equation]:
    equations = []
    for name, formula, variables, note in load_equations(csv_path):
        expr = _parse(formula, variables)
        rename = {sp.Symbol(v, real=True): sp.Symbol(f"x{i}", real=True)
                  for i, v in enumerate(variables, start=1)}
        renamed = expr.xreplace(rename)
        tokens = to_prefix(renamed)

        # Lossless check: decode and compare with the original expression.
        symbols = {s.name: s for s in rename.values()}
        decoded = from_prefix(tokens, symbols)
        if sp.simplify(decoded - renamed) != 0:
            raise AssertionError(f"{name}: round trip changed the expression")

        equations.append(Equation(name, formula, variables, tokens, note))
    return equations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/symba"))
    args = parser.parse_args()

    equations = tokenize_all(args.csv.expanduser())
    vocab = sorted({t for eq in equations for t in eq.tokens})
    lengths = sorted(len(eq.tokens) for eq in equations)
    fixed = [eq for eq in equations if eq.metadata_fixed]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "feynman_tokens.json").write_text(
        json.dumps([asdict(eq) for eq in equations], indent=1))
    (args.out / "vocab.json").write_text(json.dumps(vocab, indent=1))

    print(f"equations tokenized: {len(equations)} (all round-trip exactly)")
    print(f"vocabulary: {len(vocab)} tokens")
    print(f"sequence length: min {lengths[0]}, median {lengths[len(lengths) // 2]}, max {lengths[-1]}")
    print(f"CSV rows with inconsistent variable lists, fixed from the formula: {len(fixed)}")
    for eq in fixed:
        print(f"  {eq.name}: {eq.metadata_fixed}")
    counts = Counter(t for eq in equations for t in eq.tokens)
    print("most common tokens:", counts.most_common(12))


if __name__ == "__main__":
    main()
