"""Turn the Pythia8 quark/gluon jets (Komiske et al., Zenodo 3164691) into jet images.

Each jet is a list of particles (pt, rapidity, phi, pdgid), zero-padded. We centre
on the pt-weighted centroid, wrap phi, and sum pt into a G x G grid over
|dy|, |dphi| < R (R = 0.4, the jet radius). Output: log1p(summed pt) per cell,
float16, plus the quark (1) / gluon (0) label. These play the role of the patch
grid in toy_leak.py, so the same leak test runs on a second, independent dataset.

Usage:
    python -I e2e/qg_images.py ~/ml4sci-data/qg/QG_jets.npz ~/ml4sci-data/qg/QG_jets_1.npz \
        --out ~/ml4sci-data/qg/qg_images_16.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def to_images(X: np.ndarray, grid: int, radius: float) -> np.ndarray:
    pt, y, phi = X[..., 0], X[..., 1], X[..., 2]
    w = pt / pt.sum(1, keepdims=True)
    yc = (w * y).sum(1, keepdims=True)
    # circular mean for phi, then wrap the offsets into (-pi, pi]
    phic = np.arctan2((w * np.sin(phi)).sum(1, keepdims=True), (w * np.cos(phi)).sum(1, keepdims=True))
    dy, dphi = y - yc, np.angle(np.exp(1j * (phi - phic)))
    iy = np.floor((dy + radius) / (2 * radius) * grid).astype(np.int64)
    ip = np.floor((dphi + radius) / (2 * radius) * grid).astype(np.int64)
    ok = (pt > 0) & (iy >= 0) & (iy < grid) & (ip >= 0) & (ip < grid)
    jet = np.broadcast_to(np.arange(len(X))[:, None], pt.shape)
    img = np.zeros((len(X), grid, grid), np.float64)
    np.add.at(img, (jet[ok], iy[ok], ip[ok]), pt[ok])
    return np.log1p(img).astype(np.float16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--radius", type=float, default=0.4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    imgs, labels = [], []
    for p in args.inputs:
        d = np.load(p.expanduser(), allow_pickle=False)
        imgs.append(to_images(d["X"], args.grid, args.radius))
        labels.append(d["y"].astype(np.int8))
    x, y = np.concatenate(imgs), np.concatenate(labels)
    occ = (x > 0).mean()
    np.savez_compressed(args.out.expanduser(), x=x, y=y)
    print(f"{len(x)} jets, grid {args.grid}, occupied fraction {occ:.3f}, quark fraction {y.mean():.3f}")


if __name__ == "__main__":
    main()
