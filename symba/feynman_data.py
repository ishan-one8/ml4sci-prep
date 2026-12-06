"""The AI Feynman benchmark as (X, y) samples, generated from the CSV ranges.

The official Feynman_with_units.tar.gz is no longer downloadable (the MIT page
returns 404 and the file is not in the Wayback Machine). Those files held
uniform samples of each variable over the ranges in FeynmanEquations.csv, so
the same procedure is reproduced here with a fixed seed per equation.
"""

from __future__ import annotations

import csv
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from expressions import evaluate
from feynman_tokenizer import tokenize_all

DEFAULT_RANGE = (1.0, 5.0)  # most common range; used for the 6 fixed rows


@dataclass
class Benchmark:
    name: str
    tokens: list[str]
    n_vars: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    ranges: list[tuple[float, float]]


def _ranges(csv_path: Path) -> dict[str, dict[str, tuple[float, float]]]:
    out = {}
    for r in csv.DictReader(open(csv_path, encoding="utf-8-sig")):
        if not r["Filename"].strip():
            continue
        out[r["Filename"]] = {
            r[f"v{i}_name"].strip(): (float(r[f"v{i}_low"]), float(r[f"v{i}_high"]))
            for i in range(1, 11) if r.get(f"v{i}_name", "").strip()
        }
    return out


def load_benchmark(csv_path: Path, n_train: int = 200, n_test: int = 1000) -> list[Benchmark]:
    """Sample every equation; resample points where the formula is undefined."""
    ranges = _ranges(csv_path)
    out = []
    for eq in tokenize_all(csv_path):
        rng = np.random.default_rng(zlib.crc32(eq.name.encode()))
        bounds = [ranges[eq.name].get(v, DEFAULT_RANGE) for v in eq.variables]
        lo = np.array([b[0] for b in bounds])
        hi = np.array([b[1] for b in bounds])
        X = np.empty((0, len(bounds)))
        y = np.empty(0)
        while len(y) < n_train + n_test:
            cand = rng.uniform(lo, hi, size=(4 * (n_train + n_test), len(bounds)))
            val = evaluate(eq.tokens, cand)
            ok = np.isfinite(val)
            X = np.vstack([X, cand[ok]])
            y = np.concatenate([y, val[ok]])
        X, y = X[: n_train + n_test], y[: n_train + n_test]
        out.append(Benchmark(eq.name, eq.tokens, len(bounds), X[:n_train], y[:n_train],
                             X[n_train:], y[n_train:], bounds))
    return out
