"""Sample seed candidates for every AI Feynman equation.

For each equation and seed, the trained model sees 100 of the 200 training
points and draws n samples. Duplicates are removed and the rest are ranked by
R^2 on all 200 training points (the test points are never used). A control
set of the same size is drawn from the synthetic generator alone, so the
benchmark can tell "the model helps" apart from "any seeding helps".

Usage:
    python symba/sample_candidates.py --csv ~/ml4sci-data/aifeynman/FeynmanEquations.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from expressions import evaluate, r2
from feynman_data import load_benchmark
from model import SeedModel, sample
from synthetic import N_POINTS, MAX_TOKENS, encode_points, fill_leaves, random_skeleton


def rank(cands: list[list[str]], X: np.ndarray, y: np.ndarray) -> list[dict]:
    seen, out = set(), []
    for toks in cands:
        key = " ".join(toks)
        if key in seen:
            continue
        seen.add(key)
        with np.errstate(all="ignore"):
            pred = evaluate(toks, X)
        score = r2(y, pred) if np.all(np.isfinite(pred)) else -np.inf
        out.append({"tokens": toks, "train_r2": float(score) if np.isfinite(score) else None})
    out.sort(key=lambda c: -(c["train_r2"] if c["train_r2"] is not None else -np.inf))
    return out


def random_candidates(rng: np.random.Generator, n_vars: int, n: int) -> list[list[str]]:
    """Same generator as pretraining, without the model."""
    out = []
    while len(out) < n:
        n_ops = n_vars - 1 + int(rng.integers(0, 6)) + (1 if n_vars == 1 else 0)
        toks = fill_leaves(rng, random_skeleton(rng, n_ops), n_vars)
        if toks is not None and len(toks) <= MAX_TOKENS:
            out.append(toks)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=Path("results/symba/seed_model.pt"))
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only", nargs="*", help="equation names (default: all 100)")
    ap.add_argument("--out", type=Path, default=Path("results/symba/candidates.json"))
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = SeedModel().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    bench = load_benchmark(args.csv.expanduser())
    if args.only:
        bench = [b for b in bench if b.name in set(args.only)]
    out = {"checkpoint_step": ckpt["step"], "samples": args.samples,
           "temperature": args.temperature, "equations": {}}
    start = time.time()
    for b in bench:
        pts = torch.from_numpy(encode_points(b.X_train[:N_POINTS], b.y_train[:N_POINTS])).to(device)
        per_seed = {}
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            nn = sample(model, pts, b.n_vars, args.samples, temperature=args.temperature)
            rnd = random_candidates(np.random.default_rng([seed, 7]), b.n_vars, args.samples)
            per_seed[str(seed)] = {"model": rank(nn, b.X_train, b.y_train),
                                   "random": rank(rnd, b.X_train, b.y_train)}
        out["equations"][b.name] = per_seed
        best = per_seed["0"]["model"][0]
        print(f"{b.name:10s} best train R2 {best['train_r2']}  {' '.join(best['tokens'])[:70]}", flush=True)
    out["minutes"] = (time.time() - start) / 60
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out))
    print(f"wrote {args.out} in {out['minutes']:.1f} min")


if __name__ == "__main__":
    main()
