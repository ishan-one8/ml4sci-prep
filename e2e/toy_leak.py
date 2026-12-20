"""Toy study: how much does an informed (content-dependent) mask leak?

Synthetic "jets" on a 25 x 25 patch grid: one or two Gaussian energy blobs plus
sparse noise, so about half of the patches are occupied, as in the CMS E2E images.
A hidden patch must be reconstructed (log-energy, MSE), as in our v2 pretraining.

Masks hide every patch at the same expected rate h, but occupied patches are
hidden `ratio` times more often than empty ones (ratio 1 = uniform, no leak):
    p_empty = h / (f * ratio + 1 - f),  p_occ = ratio * p_empty,  f = occupied fraction.

For each ratio we train the same small conv net twice:
  - image: sees the visible patches and the mask (normal masked pretraining);
  - mask-only: sees only the mask (zeros elsewhere).
Leak fraction = (posmean - mask_only) / (posmean - image), where posmean is the
per-position mean of the training jets, ignoring the mask: the share of the
reconstruction gain that needs no image at all. A blind model with no leak can
already reach posmean (jets sit near the centre), so measuring from zero or from
one global constant overstates the leak; under a uniform mask this should be ~0. We also report the exact mutual
information between a patch's occupancy and its own mask bit, I(O; M), a lower
bound on what the mask tells about the content (neighbouring mask bits add more).

CPU only and small, so it can run beside the GPU queue.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

G = 25  # patch grid side, as in the 125 x 125 images with 5 x 5 patches


def make_jets(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(n, 25, 25) log1p patch energies and (n,) prong count (1 or 2)."""
    yy, xx = np.mgrid[0:G, 0:G].astype(np.float32)
    prongs = rng.integers(1, 3, n)
    e = np.zeros((n, G, G), np.float32)
    for i in range(n):
        for k in range(prongs[i]):
            cy, cx = rng.normal(G / 2, 3 if k == 0 else 5, 2)
            s = rng.uniform(1.5, 3.5)
            amp = rng.lognormal(3.0, 0.5) / (k + 1)
            e[i] += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))
        # soft radiation: sparse random deposits, so occupancy is not just a disc
        spots = rng.random((G, G)) < 0.12
        e[i] += spots * rng.exponential(0.6, (G, G)).astype(np.float32)
    e *= rng.lognormal(0, 0.15, (G, G)).astype(np.float32)[None]  # cell response noise
    e[e < 0.35] = 0.0  # zero suppression, like the detector readout
    return np.log1p(e), prongs


def informed_mask(occ: torch.Tensor, h: float, ratio: float, gen: torch.Generator) -> torch.Tensor:
    f = occ.float().mean().item()
    p_empty = h / (f * ratio + 1 - f)
    p = torch.where(occ, torch.full_like(occ, ratio * p_empty, dtype=torch.float),
                    torch.full_like(occ, p_empty, dtype=torch.float))
    return torch.rand(occ.shape, generator=gen) < p.clamp(max=1.0)


def mutual_info_bits(f: float, h: float, ratio: float) -> float:
    """I(O; M) for one patch: O ~ Bernoulli(f), M | O from the informed mask."""
    p_e = h / (f * ratio + 1 - f)
    p_o = min(1.0, ratio * p_e)
    def H(p):
        return 0.0 if p <= 0 or p >= 1 else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
    pm = f * p_o + (1 - f) * p_e
    return H(pm) - (f * H(p_o) + (1 - f) * H(p_e))


class Net(nn.Module):
    """Small fully convolutional reconstructor: input (value, mask) -> value per patch."""

    def __init__(self, width: int = 48):
        super().__init__()
        layers, c = [], 2
        for d in (1, 2, 4, 8, 1):
            layers += [nn.Conv2d(c, width, 3, padding=d, dilation=d), nn.GELU()]
            c = width
        layers += [nn.Conv2d(width, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return self.net(torch.stack([x * (~m), m.float()], 1)).squeeze(1)


def masked_mse(pred, tgt, m):
    return ((pred - tgt) ** 2 * m).sum() / m.sum().clamp(min=1)


def train_eval(X, Xv, Mv, h, ratio, mask_only, seed, steps, batch):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for _ in range(steps):
        idx = torch.randint(0, len(X), (batch,), generator=gen)
        x = X[idx]
        m = informed_mask(x > 0, h, ratio, gen)
        inp = torch.zeros_like(x) if mask_only else x
        loss = masked_mse(net(inp, m), x, m)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        inp = torch.zeros_like(Xv) if mask_only else Xv
        return masked_mse(net(inp, Mv), Xv, Mv).item()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--hidden", type=float, default=0.36, help="expected hidden fraction (0.358 in the E2E runs)")
    ap.add_argument("--ratios", default="1,2,6,20")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--images", type=Path, default=None, help="npz with x = (N, G, G) log energies; default: synthetic jets")
    ap.add_argument("--out", type=Path, default=Path("results/toy_leak"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(0)
    if args.images:  # real jets, e.g. the quark/gluon images from qg_images.py
        x = np.load(args.images.expanduser(), allow_pickle=False)["x"]
        pick = rng.choice(len(x), args.n_train + args.n_val, replace=False)
        x = torch.from_numpy(x[pick].astype(np.float32))
        X, Xv = x[:args.n_train], x[args.n_train:]
    else:
        X = torch.from_numpy(make_jets(args.n_train, rng)[0])
        Xv = torch.from_numpy(make_jets(args.n_val, rng)[0])
    f = float((X > 0).float().mean())
    print(f"occupied fraction {f:.3f}; hidden fraction {args.hidden}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    prev = args.out / "results.json"   # resume: keep finished (ratio, seed) rows
    rows = json.loads(prev.read_text())["rows"] if prev.exists() else []
    done = {(r["ratio"], r["seed"]) for r in rows}
    for ratio in [float(r) for r in args.ratios.split(",")]:
        Mv = informed_mask(Xv > 0, args.hidden, ratio, torch.Generator().manual_seed(999))
        zero = masked_mse(torch.zeros_like(Xv), Xv, Mv).item()
        const = masked_mse(torch.full_like(Xv, float(Xv[Mv].mean())), Xv, Mv).item()
        # per-position mean of the training jets, ignoring the mask: what a blind model
        # with no leak can reach, since jets sit near the centre
        posmean = masked_mse(X.mean(0, keepdim=True).expand_as(Xv), Xv, Mv).item()
        p_occ_hidden = float(((Xv > 0) & Mv).sum() / Mv.sum())
        for seed in range(args.seeds):
            if (ratio, seed) in done:
                continue
            t = time.time()
            img = train_eval(X, Xv, Mv, args.hidden, ratio, False, seed, args.steps, args.batch)
            mo = train_eval(X, Xv, Mv, args.hidden, ratio, True, seed, args.steps, args.batch)
            row = {"ratio": ratio, "seed": seed, "zero": zero, "const": const, "image": img, "mask_only": mo,
                   "posmean": posmean, "leak_fraction_vs_const": (const - mo) / (const - img),
                   "leak_fraction": (posmean - mo) / (posmean - img), "p_occupied_given_hidden": p_occ_hidden,
                   "mi_bits": mutual_info_bits(f, args.hidden, ratio), "minutes": (time.time() - t) / 60}
            rows.append(row)
            print({k: round(v, 4) for k, v in row.items()}, flush=True)
            (args.out / "results.json").write_text(json.dumps({"occupied_fraction": f, "args": {k: str(v) for k, v in vars(args).items()}, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
