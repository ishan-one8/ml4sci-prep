"""Random equations for pretraining the seed model, in the Task 1.1 token format.

Trees are built top-down in the style of Lample & Charton (2019): a number of
operators is drawn, each node is unary or binary, and leaves are filled so that
every variable x1..xD appears at least once. Points are drawn from random
positive ranges like those of AI Feynman. Any equation that matches one of the
100 AI Feynman targets on a probe set, under any order of its variables, is
rejected, so the benchmark never appears in training.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import torch

from expressions import MAX_VARS, evaluate

BINARY = {"mul": 4.0, "div": 2.5, "add": 1.5, "sub": 1.0, "pow": 1.5}
UNARY = {"sqrt": 3.0, "sin": 1.5, "cos": 1.5, "exp": 1.5, "log": 0.8,
         "tanh": 0.3, "asin": 0.4, "neg": 0.5}
TRANSCENDENTAL = {"sin", "cos", "exp", "log", "tanh", "asin"}
# Number of variables, weighted like AI Feynman (37 of 100 equations have 3).
N_VARS_WEIGHTS = {1: 4, 2: 16, 3: 30, 4: 25, 5: 13, 6: 7, 7: 2, 8: 2, 9: 1}
CONSTANTS = [["INT+", "1"], ["INT+", "2"], ["INT+", "3"], ["INT+", "4"], ["pi"]]

SPECIALS = ["<pad>", "<bos>", "<eos>"]
VOCAB = SPECIALS + list("0123456789") + ["INT+", "INT-", "pi"] + list(BINARY) + \
    list(UNARY) + [f"x{i}" for i in range(1, MAX_VARS + 1)]
TOKEN_ID = {t: i for i, t in enumerate(VOCAB)}
PAD, BOS, EOS = 0, 1, 2
MAX_TOKENS = 64
N_POINTS = 100  # points shown to the encoder


def _choice(rng: np.random.Generator, weights: dict[str, float]) -> str:
    keys = list(weights)
    p = np.array([weights[k] for k in keys])
    return keys[rng.choice(len(keys), p=p / p.sum())]


def random_skeleton(rng: np.random.Generator, n_ops: int, p_unary: float = 0.25) -> list[str]:
    """A prefix tree with n_ops operators; leaves are the placeholder 'L'."""

    def build(budget: int, inside_transcendental: bool) -> list[str]:
        if budget == 0:
            return ["L"]
        if rng.random() < p_unary:
            weights = {k: v for k, v in UNARY.items()
                       if not (inside_transcendental and k in TRANSCENDENTAL)}
            op = _choice(rng, weights)
            return [op, *build(budget - 1, inside_transcendental or op in TRANSCENDENTAL)]
        op = _choice(rng, BINARY)
        if op == "pow":  # small integer powers, as in AI Feynman
            return ["pow", *build(budget - 1, inside_transcendental), "INT+", str(rng.choice([2, 2, 2, 3, 4]))]
        left = int(rng.integers(0, budget))
        return [op, *build(left, inside_transcendental), *build(budget - 1 - left, inside_transcendental)]

    return build(n_ops, False)


def fill_leaves(rng: np.random.Generator, skeleton: list[str], n_vars: int) -> list[str] | None:
    n_leaves = skeleton.count("L")
    if n_leaves < n_vars:
        return None
    leaves = [[f"x{i}"] for i in range(1, n_vars + 1)]
    for _ in range(n_leaves - n_vars):
        if rng.random() < 0.8:
            leaves.append([f"x{rng.integers(1, n_vars + 1)}"])
        else:
            leaves.append(CONSTANTS[rng.integers(len(CONSTANTS))])
    rng.shuffle(leaves)
    out, it = [], iter(leaves)
    for tok in skeleton:
        out.extend(next(it) if tok == "L" else [tok])
    return out


def sample_points(rng: np.random.Generator, n_vars: int, n: int) -> np.ndarray:
    low = rng.uniform(0.5, 3.0, size=n_vars)
    high = low + rng.uniform(1.0, 9.0, size=n_vars)
    return rng.uniform(low, high, size=(n, n_vars))


@dataclass
class LeakFilter:
    """Rejects equations that equal an AI Feynman target up to variable order."""
    targets: list[tuple[list[str], int]]
    probe: dict[int, np.ndarray] = field(default_factory=dict)
    prints: dict[int, np.ndarray] = field(default_factory=dict)
    rejected: int = 0

    def __post_init__(self) -> None:
        rng = np.random.default_rng(1234)
        for d in range(1, MAX_VARS + 1):
            self.probe[d] = rng.uniform(0.5, 3.0, size=(32, d))
        rows = {d: [] for d in range(1, MAX_VARS + 1)}
        for tokens, d in self.targets:
            # All variable orders for d <= 6; beyond that only the given order.
            perms = itertools.permutations(range(d)) if d <= 6 else [tuple(range(d))]
            for perm in perms:
                y = evaluate(tokens, self.probe[d][:, list(perm)])
                # Formulas like sqrt(1 - v**2/c**2) are undefined on part of
                # the probe; where a formula is undefined is part of its print.
                if np.isfinite(y).sum() >= 4:
                    rows[d].append(y)
        self.prints = {d: np.array(r) for d, r in rows.items() if r}

    def is_leak(self, tokens: list[str], d: int) -> bool:
        if d not in self.prints:
            return False
        y = evaluate(tokens, self.probe[d])
        if np.isfinite(y).sum() < 4:
            return False
        hit = np.all(np.isclose(self.prints[d], y, rtol=1e-6, atol=1e-9, equal_nan=True), axis=1).any()
        self.rejected += int(hit)
        return bool(hit)


def encode_points(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(n, d) inputs and (n,) outputs -> (n, 3 * (MAX_VARS + 1)) features.

    Each of the 9 variable slots and the output slot holds a signed log value,
    a squashed value and a 'present' flag. Unused slots are zero.
    """
    n, d = X.shape
    vals = np.zeros((n, MAX_VARS + 1))
    present = np.zeros((n, MAX_VARS + 1))
    vals[:, :d] = X
    present[:, :d] = 1
    vals[:, MAX_VARS] = y
    present[:, MAX_VARS] = 1
    feats = np.stack([np.sign(vals) * np.log1p(np.abs(vals)) / 5.0,
                      vals / (1.0 + np.abs(vals)), present], axis=-1)
    return feats.reshape(n, -1).astype(np.float32)


def sample_equation(rng: np.random.Generator, leak: LeakFilter | None = None):
    """One valid (tokens, X, y) triple; retries until the sample is usable."""
    keys = list(N_VARS_WEIGHTS)
    p = np.array([N_VARS_WEIGHTS[k] for k in keys], dtype=float)
    while True:
        d = keys[rng.choice(len(keys), p=p / p.sum())]
        n_ops = d - 1 + int(rng.integers(0, 6)) + (1 if d == 1 else 0)
        tokens = fill_leaves(rng, random_skeleton(rng, n_ops), d)
        if tokens is None or len(tokens) > MAX_TOKENS:
            continue
        X = sample_points(rng, d, N_POINTS)
        y = evaluate(tokens, X)
        if not np.all(np.isfinite(y)) or np.abs(y).max() > 1e7 or y.std() < 1e-6 * max(1.0, abs(y.mean())):
            continue
        if leak is not None and leak.is_leak(tokens, d):
            continue
        return tokens, X, y


class SyntheticStream(torch.utils.data.IterableDataset):
    """Endless stream of encoded (points, token ids); one RNG per worker."""

    def __init__(self, seed: int, targets: list[tuple[list[str], int]]):
        self.seed = seed
        self.targets = targets

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker = info.id if info else 0
        rng = np.random.default_rng([self.seed, worker])
        leak = LeakFilter(self.targets)
        while True:
            tokens, X, y = sample_equation(rng, leak)
            ids = [BOS] + [TOKEN_ID[t] for t in tokens] + [EOS]
            yield torch.from_numpy(encode_points(X, y)), torch.tensor(ids)


def collate(batch):
    points = torch.stack([b[0] for b in batch])
    ids = torch.nn.utils.rnn.pad_sequence([b[1] for b in batch], batch_first=True, padding_value=PAD)
    # A fixed length keeps tensor shapes constant, so the Apple GPU (MPS)
    # does not recompile its kernels for every new batch length.
    ids = torch.nn.functional.pad(ids, (0, MAX_TOKENS + 2 - ids.shape[1]), value=PAD)
    return points, ids
