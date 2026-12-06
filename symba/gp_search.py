"""Genetic programming (DEAP) that can be seeded with transformer candidates.

The configuration follows SYMBA's PIGP / SymbolicGRPO setup (Jha et al. 2024;
Rathi 2026): population 500, 30 generations, crossover 0.7, mutation 0.2,
half-and-half initialisation of depth 1-3, automatic epsilon-lexicase
selection, one-point crossover, uniform mutation and a height limit of 12.
This is an independent implementation (the SYMBA repository has no licence),
with two additions: `asin` and `neg`, so that every AI Feynman equation is
expressible.

Seeding works like PIGP: the full random population is drawn first, then its
first k individuals are replaced by accepted candidates. Random draws are
therefore identical across seeded and unseeded runs with the same seed.
"""

from __future__ import annotations

import operator
import random
import time
from dataclasses import dataclass

import numpy as np
from deap import base, creator, gp, tools

BIG = 1e7
MAX_HEIGHT = 12


# ------------------------------------------------------------ protected numpy ops

def _div(a, b):
    with np.errstate(all="ignore"):
        return np.where(b == 0, BIG, a / np.where(b == 0, 1.0, b))


def _pow(a, b):
    with np.errstate(all="ignore"):
        r = np.power(np.abs(a), b)
        return np.where(np.abs(r) < BIG, r, BIG)


def _exp(a):
    with np.errstate(all="ignore"):
        return np.exp(np.clip(a, -100, 16))


def _log(a):
    with np.errstate(all="ignore"):
        return np.where(a == 0, -BIG, np.log(np.abs(np.where(a == 0, 1.0, a))))


def _sqrt(a):
    return np.sqrt(np.abs(a))


def _asin(a):
    return np.arcsin(np.clip(a, -1.0, 1.0))


OPS = {  # token name -> (numpy function, arity)
    "add": (np.add, 2), "sub": (np.subtract, 2), "mul": (np.multiply, 2),
    "div": (_div, 2), "pow": (_pow, 2), "exp": (_exp, 1), "log": (_log, 1),
    "sqrt": (_sqrt, 1), "sin": (np.sin, 1), "cos": (np.cos, 1),
    "tanh": (np.tanh, 1), "asin": (_asin, 1), "neg": (np.negative, 1),
}
CONSTS = {"1": 1.0, "2": 2.0, "3": 3.0, "4": 4.0, "pi": float(np.pi)}


def make_pset(n_vars: int) -> gp.PrimitiveSet:
    pset = gp.PrimitiveSet("MAIN", n_vars)
    for name, (fn, arity) in OPS.items():
        pset.addPrimitive(fn, arity, name=name)
    for name, value in CONSTS.items():
        pset.addTerminal(value, name=name)
    pset.renameArguments(**{f"ARG{i}": f"x{i + 1}" for i in range(n_vars)})
    return pset


if not hasattr(creator, "FitnessMSE"):
    # The fitness value is the MSE; lexicase selection reads the per-point
    # absolute errors stored on each individual as `err`.
    creator.create("FitnessMSE", base.Fitness, weights=(-1.0,))
    creator.create("Tree", gp.PrimitiveTree, fitness=creator.FitnessMSE, mse=float, err=None)


# ------------------------------------------------------------ evaluation

def eval_tree(tree: gp.PrimitiveTree, X: np.ndarray) -> np.ndarray:
    """Evaluate a DEAP prefix tree on X without compiling Python code."""
    stack: list = []
    for node in reversed(tree):
        if isinstance(node, gp.Primitive):
            fn = OPS[node.name][0]
            args = [stack.pop() for _ in range(node.arity)]
            stack.append(fn(*args))
        elif node.name in CONSTS:
            stack.append(CONSTS[node.name])
        else:  # arguments keep the internal name ARG0, ARG1, ... after renaming
            stack.append(X[:, int(node.name[3:])])
    with np.errstate(all="ignore"):
        return np.broadcast_to(np.asarray(stack[0], dtype=float), (len(X),))


def tokens_to_deap(tokens: list[str]) -> str:
    """Task 1.1 prefix tokens -> DEAP expression string, e.g. 'mul(x1, x2)'."""
    pos = 0

    def number(k: int) -> str:
        if 1 <= k <= 4:
            return str(k)
        if k == 0:
            return "sub(1, 1)"
        if k < 0:
            return f"neg({number(-k)})"
        q, r = divmod(k, 4)
        out = f"mul(4, {number(q)})" if q > 1 else "4"
        return f"add({out}, {number(r)})" if r else out

    def read() -> str:
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok in OPS:
            args = [read() for _ in range(OPS[tok][1])]
            return f"{tok}({', '.join(args)})"
        if tok in ("INT+", "INT-"):
            start = pos
            while pos < len(tokens) and tokens[pos].isdigit():
                pos += 1
            k = int("".join(tokens[start:pos]))
            return number(k if tok == "INT+" else -k)
        return tok  # x1..x9 or pi

    return read()


def _median(a: np.ndarray) -> float:
    """np.median for a 1-D array without NaN, minus its Python overhead."""
    n = len(a)
    h = n // 2
    if n % 2:
        return float(np.partition(a, h)[h])
    p = np.partition(a, (h - 1, h))
    return float((p[h - 1] + p[h]) / 2)


def lexicase_select(errors: np.ndarray, k: int) -> list[int]:
    """Automatic epsilon-lexicase (La Cava et al. 2016), vectorised.

    Same rule and same random draws as DEAP's selAutomaticEpsilonLexicase:
    cases are visited in a random order and, at each case, the candidates
    within one median absolute deviation (over the remaining candidates) of
    the best error survive. Two shortcuts leave the result unchanged:
    - once every remaining candidate has the same error vector, no later case
      can separate them, so the loop stops (seeded populations fill up with
      clones, and DEAP would otherwise visit all cases for every pick);
    - the median is computed with np.partition directly.
    The test suite checks the picks against DEAP's function.
    """
    n, m = errors.shape
    _, group = np.unique(errors, axis=0, return_inverse=True)
    group = group.ravel()
    chosen = []
    for _ in range(k):
        cand = np.arange(n)
        cases = list(range(m))
        random.shuffle(cases)
        for c in cases:
            if len(cand) == 1 or (group[cand] == group[cand[0]]).all():
                break
            col = errors[cand, c]
            med = _median(col)
            eps = _median(np.abs(col - med))
            cand = cand[col <= col.min() + eps]
        chosen.append(int(random.choice(cand)))
    return chosen


@dataclass
class GPResult:
    best: str
    train_mse: float
    evaluations: int
    generations: int
    seconds: float
    seeded: int


def run_gp(X: np.ndarray, y: np.ndarray, n_vars: int, seed: int,
           seeds: list[list[str]] | None = None, max_seeded: int = 0,
           pop_size: int = 500, generations: int = 30,
           cxpb: float = 0.7, mutpb: float = 0.2) -> GPResult:
    start = time.time()
    random.seed(seed)
    np.random.seed(seed)
    pset = make_pset(n_vars)
    Tree = creator.Tree
    tb = base.Toolbox()
    tb.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    tb.register("individual", tools.initIterate, Tree, tb.expr)
    tb.register("mate", gp.cxOnePoint)
    tb.register("expr_mut", gp.genFull, min_=0, max_=2)
    tb.register("mutate", gp.mutUniform, expr=tb.expr_mut, pset=pset)
    limit = gp.staticLimit(key=operator.attrgetter("height"), max_value=MAX_HEIGHT)
    tb.decorate("mate", limit)
    tb.decorate("mutate", limit)

    evaluations = 0
    var_y = float(np.var(y)) or 1.0

    def evaluate(ind) -> None:
        nonlocal evaluations
        evaluations += 1
        err = np.abs(eval_tree(ind, X) - y)
        err = np.where(np.isfinite(err), np.minimum(err, BIG), BIG)
        ind.err = err
        ind.fitness.values = (float(np.mean(err ** 2)),)
        ind.mse = ind.fitness.values[0]

    population = [tb.individual() for _ in range(pop_size)]
    seeded = 0
    for tokens in (seeds or [])[:max_seeded]:
        try:
            ind = Tree(gp.PrimitiveTree.from_string(tokens_to_deap(tokens), pset))
        except Exception:
            continue
        if ind.height <= MAX_HEIGHT:
            population[seeded] = ind
            seeded += 1

    for ind in population:
        evaluate(ind)
    best = min(population, key=lambda i: i.mse)
    gen = 0
    for gen in range(1, generations + 1):
        if best.mse <= 1e-12 * var_y:  # numerically exact; stop early
            gen -= 1
            break
        errors = np.stack([i.err for i in population])
        offspring = [tb.clone(population[j]) for j in lexicase_select(errors, len(population))]
        for i in range(1, len(offspring), 2):
            if random.random() < cxpb:
                offspring[i - 1], offspring[i] = tb.mate(offspring[i - 1], offspring[i])
                del offspring[i - 1].fitness.values, offspring[i].fitness.values
        for i in range(len(offspring)):
            if random.random() < mutpb:
                offspring[i], = tb.mutate(offspring[i])
                del offspring[i].fitness.values
        for ind in offspring:
            if not ind.fitness.valid:
                evaluate(ind)
        population = offspring
        cand = min(population, key=lambda i: i.mse)
        if cand.mse < best.mse:
            best = tb.clone(cand)
            best.mse = cand.mse
    return GPResult(str(best), best.mse, evaluations, gen, time.time() - start, seeded)
