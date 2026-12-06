"""Benchmark: plain GP vs GP seeded by the transformer, on all 100 AI Feynman equations.

Methods (each run for 3 seeds):
    gp           plain GP, PIGP/SymbolicGRPO configuration
    gp+nn2       top 10 model candidates seeded (2% of 500, the PIGP scale)
    gp+nn20      top 100 model candidates seeded (20%)
    gp+rand20    top 100 of 256 random generator equations seeded (control)
    nn           the best model candidate alone, no GP

Metrics on 1,000 held-out test points:
    functional   R^2 >= 0.99 (the SymbolicGRPO definition)
    exact        symbolically equal to the true equation (SymPy, positive
                 symbols, 20 s limit; a timeout counts as not exact)

Usage:
    python symba/run_benchmark.py --csv ~/ml4sci-data/aifeynman/FeynmanEquations.csv --procs 8
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import signal
import time
from pathlib import Path

import numpy as np
import sympy as sp

from expressions import r2
from feynman_data import load_benchmark
from gp_search import eval_tree, make_pset, run_gp, tokens_to_deap

LEGACY10 = ["I.6.2a", "I.12.5", "I.18.14", "I.39.1", "I.43.16", "I.43.31",
            "II.4.23", "II.21.32", "II.35.21", "II.38.3"]  # SymbolicGRPO test set
METHODS = {"gp": (None, 0), "gp+nn2": ("model", 10), "gp+nn20": ("model", 100),
           "gp+rand20": ("random", 100), "nn": ("model", None)}

_BENCH: dict = {}
_CANDS: dict = {}


def to_sympy(expr: str, n_vars: int) -> sp.Expr:
    """DEAP expression string -> SymPy, with the protected operators' meaning.

    All AI Feynman inputs are positive, so the variables are positive symbols
    and abs() on them simplifies away.
    """
    xs = {f"x{i}": sp.Symbol(f"x{i}", positive=True) for i in range(1, n_vars + 1)}
    ns = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b,
          "mul": lambda a, b: a * b, "div": lambda a, b: a / b,
          "pow": lambda a, b: sp.Abs(a) ** b, "exp": sp.exp,
          "log": lambda a: sp.log(sp.Abs(a)), "sqrt": lambda a: sp.sqrt(sp.Abs(a)),
          "sin": sp.sin, "cos": sp.cos, "tanh": sp.tanh,
          "asin": sp.asin, "neg": lambda a: -a, "pi": sp.pi, **xs}
    # Integers in the string become exact SymPy integers.
    return sp.sympify(eval(expr, {"__builtins__": {}}, ns))


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout


def is_exact(found: str, truth: str, n_vars: int, seconds: int = 20) -> bool:
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(seconds)
    try:
        a, b = to_sympy(found, n_vars), to_sympy(truth, n_vars)
        diff = sp.simplify(a - b)
        if diff == 0:
            return True
        return sp.simplify(a / b) == 1
    except (_Timeout, Exception):
        return False  # fail closed
    finally:
        signal.alarm(0)


def _init(csv: str, cands_path: str) -> None:
    _BENCH.update({b.name: b for b in load_benchmark(Path(csv))})
    if Path(cands_path).exists():  # plain GP runs do not need candidates
        _CANDS.update(json.loads(Path(cands_path).read_text())["equations"])


def run_one(job: tuple[str, int, str]) -> dict:
    name, seed, method = job
    b = _BENCH[name]
    source, k = METHODS[method]
    pool = _CANDS[name][str(seed)][source] if source else []
    start = time.time()
    if method == "nn":
        best_toks = pool[0]["tokens"]
        expr = tokens_to_deap(best_toks)
        from deap import gp as _gp
        tree = _gp.PrimitiveTree.from_string(expr, make_pset(b.n_vars))
        info = {"evaluations": len(pool), "generations": 0, "seeded": 0}
    else:
        res = run_gp(b.X_train, b.y_train, b.n_vars, seed=seed,
                     seeds=[c["tokens"] for c in pool], max_seeded=k)
        expr = res.best
        from deap import gp as _gp
        tree = _gp.PrimitiveTree.from_string(expr, make_pset(b.n_vars))
        # Seeded runs also paid for scoring all sampled candidates.
        info = {"evaluations": res.evaluations + (len(pool) if source else 0),
                "generations": res.generations, "seeded": res.seeded}
    test_r2 = r2(b.y_test, eval_tree(tree, b.X_test).astype(float))
    truth = tokens_to_deap(b.tokens)
    exact = test_r2 > 0.999999 and is_exact(expr, truth, b.n_vars)
    return {"equation": name, "seed": seed, "method": method, "expr": expr,
            "test_r2": test_r2 if np.isfinite(test_r2) else None,
            "functional": bool(np.isfinite(test_r2) and test_r2 >= 0.99),
            "exact": bool(exact), "length": len(tree),
            "seconds": time.time() - start, **info}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, default=Path("results/symba/candidates.json"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", type=Path, default=Path("results/symba/benchmark.jsonl"))
    args = ap.parse_args()

    csv = str(args.csv.expanduser())
    names = [b.name for b in load_benchmark(Path(csv))]
    if args.only:
        names = [n for n in names if n in set(args.only)]
    done = set()
    if args.out.exists():  # resume
        for line in args.out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["equation"], r["seed"], r["method"]))
    jobs = [(n, s, m) for n in names for s in range(args.seeds) for m in args.methods
            if (n, s, m) not in done]
    # Longest first: equations with many variables run slowest.
    jobs.sort(key=lambda j: -len(j[0]))
    print(f"{len(jobs)} runs ({len(done)} already done)", flush=True)
    start = time.time()
    with mp.get_context("fork").Pool(args.procs, _init, (csv, str(args.candidates))) as pool, \
            open(args.out, "a") as f:
        for i, row in enumerate(pool.imap_unordered(run_one, jobs), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}  {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
