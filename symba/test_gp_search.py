"""Tests for the GP search, the seeding path and the exact-recovery check.

Run from the symba folder:  python -m pytest -q test_gp_search.py
"""

import os
import random
from pathlib import Path

import numpy as np
import pytest
from deap import base, creator, gp, tools

from gp_search import eval_tree, lexicase_select, make_pset, run_gp, tokens_to_deap
from run_benchmark import is_exact

CSV = Path(os.environ.get("FEYNMAN_CSV", "~/ml4sci-data/aifeynman/FeynmanEquations.csv")).expanduser()
needs_csv = pytest.mark.skipif(not CSV.exists(), reason="FeynmanEquations.csv not found")


@pytest.mark.parametrize("clones", [0, 30])
def test_lexicase_matches_deap(clones):
    """Same random state -> the same individuals as DEAP's selAutomaticEpsilonLexicase.

    With clones, half the population shares a few identical error vectors, as
    after seeding; this exercises the early stop.
    """
    rng = np.random.default_rng(0)
    errors = np.abs(rng.normal(size=(60, 25))) * rng.choice([1, 10], size=(60, 1))
    errors = np.round(errors, 1)  # ties within a case, as with exact formulas
    for i in range(clones):
        errors[i] = errors[60 - 1 - i % 3]
    n_cases = errors.shape[1]
    if not hasattr(creator, "FitLex"):
        creator.create("FitLex", base.Fitness, weights=(-1.0,) * n_cases)
        creator.create("IndLex", list, fitness=creator.FitLex)
    pop = []
    for i, row in enumerate(errors):
        ind = creator.IndLex([i])
        ind.fitness.values = tuple(row)
        pop.append(ind)
    random.seed(42)
    theirs = [ind[0] for ind in tools.selAutomaticEpsilonLexicase(pop, 40)]
    random.seed(42)
    ours = lexicase_select(errors, 40)
    assert ours == theirs


def test_numbers_convert_to_terminal_arithmetic():
    pset = make_pset(1)
    X = np.ones((3, 1))
    for k in [1, 2, 4, 5, 8, 12, 20, -3]:
        toks = ["INT+" if k > 0 else "INT-", *str(abs(k))]
        tree = gp.PrimitiveTree.from_string(tokens_to_deap(toks), pset)
        assert np.allclose(eval_tree(tree, X), k)


@needs_csv
def test_every_feynman_equation_converts():
    from feynman_data import load_benchmark
    for b in load_benchmark(CSV):
        tree = gp.PrimitiveTree.from_string(tokens_to_deap(b.tokens), make_pset(b.n_vars))
        err = np.max(np.abs(eval_tree(tree, b.X_test) - b.y_test)) / np.std(b.y_test)
        assert err < 1e-5, b.name


def test_seeding_the_answer_stops_at_generation_zero():
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 5, size=(200, 3))
    y = X[:, 0] * X[:, 1] / X[:, 2] ** 2
    truth = ["div", "mul", "x1", "x2", "pow", "x3", "INT+", "2"]
    res = run_gp(X, y, 3, seed=0, seeds=[truth], max_seeded=1)
    assert res.seeded == 1 and res.generations == 0 and res.train_mse < 1e-20


def test_same_seed_same_result():
    rng = np.random.default_rng(1)
    X = rng.uniform(1, 5, size=(100, 2))
    y = X[:, 0] + np.sin(X[:, 1])
    a = run_gp(X, y, 2, seed=3, generations=5)
    b = run_gp(X, y, 2, seed=3, generations=5)
    assert a.best == b.best and a.evaluations == b.evaluations


@pytest.mark.parametrize("found,truth,expected", [
    ("mul(x2, x1)", "mul(x1, x2)", True),
    ("add(mul(mul(div(x4, x3), x2), x1), sub(x2, x2))", "div(mul(x4, x2), div(x3, x1))", True),
    ("div(x2, div(div(2, 3), x1))", "mul(div(3, 2), mul(x1, x2))", True),
    ("sqrt(mul(x1, x1))", "x1", True),          # positive symbols: |x1| = x1
    ("add(x1, x2)", "mul(x1, x2)", False),
    ("mul(x1, 3)", "mul(x1, pi)", False),       # close numbers are not exact
])
def test_exact_check(found, truth, expected):
    assert is_exact(found, truth, 4) is expected
