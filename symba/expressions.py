"""Fast NumPy evaluation of prefix token sequences (the Task 1.1 format).

Used by the synthetic data generator, by candidate scoring, and to sample the
AI Feynman benchmark. Evaluation is strict: invalid values become NaN and the
caller decides what to do with them. GP uses its own protected operators.
"""

from __future__ import annotations

import numpy as np

UNARY_NP = {
    "sin": np.sin, "cos": np.cos, "exp": np.exp, "log": np.log,
    "sqrt": np.sqrt, "tanh": np.tanh, "asin": np.arcsin, "neg": np.negative,
}
BINARY_NP = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply,
    "div": np.divide, "pow": np.power,
}
ARITY = {**{k: 1 for k in UNARY_NP}, **{k: 2 for k in BINARY_NP}}
MAX_VARS = 9


def evaluate(tokens: list[str], X: np.ndarray) -> np.ndarray:
    """Evaluate tokens on X with shape (n_points, n_vars); x1 is column 0."""
    pos = 0

    def read() -> np.ndarray | float:
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok in BINARY_NP:
            a = read()
            b = read()
            return BINARY_NP[tok](a, b)
        if tok in UNARY_NP:
            return UNARY_NP[tok](read())
        if tok in ("INT+", "INT-"):
            start = pos
            while pos < len(tokens) and tokens[pos].isdigit():
                pos += 1
            value = float("".join(tokens[start:pos]))
            return value if tok == "INT+" else -value
        if tok == "pi":
            return np.pi
        if tok[0] == "x":
            return X[:, int(tok[1:]) - 1]
        raise ValueError(f"unknown token {tok!r}")

    with np.errstate(all="ignore"):
        out = read()
        if pos != len(tokens):
            raise ValueError("tokens left over")
        return np.broadcast_to(np.asarray(out, dtype=float), (len(X),)).copy()


def is_complete(tokens: list[str]) -> bool:
    """True when tokens form exactly one well-formed prefix expression."""
    need = 1
    i = 0
    while i < len(tokens):
        if need == 0:
            return False
        tok = tokens[i]
        if tok in ("INT+", "INT-"):
            i += 1
            if i >= len(tokens) or not tokens[i].isdigit():
                return False
            while i < len(tokens) and tokens[i].isdigit():
                i += 1
            need -= 1
            continue
        if tok.isdigit():
            return False
        need += ARITY.get(tok, 0) - 1
        i += 1
    return need == 0


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    """Coefficient of determination; -inf for non-finite predictions."""
    if pred.shape != y.shape or not np.all(np.isfinite(pred)):
        return -np.inf
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot == 0:
        return 1.0 if ss_res < 1e-10 else 0.0
    return 1.0 - ss_res / ss_tot
