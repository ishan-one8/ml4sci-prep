"""Trivial predictors for the two pretraining targets, on the held-out MIM jets.

A pretraining loss means little on its own: this measures what a model that
ignores the visible context would score, so the trained loss can be read
against it. Uses the same held-out jets and masking as pretrain.py (masks are
drawn on the CPU, so they are a fresh sample of the same distribution).

Usage:
    python e2e/mim_baselines.py      # writes results/e2e/mim_baselines.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import preprocess
from model import PATCH, Backbone, MIMModel
from pretrain import energy_mask


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("~/ml4sci-data/e2e"))
    ap.add_argument("--seed", type=int, default=0, help="same as pretrain.py, to pick the same held-out jets")
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--n-fit", type=int, default=4000, help="jets used to fit the per-position mean")
    ap.add_argument("--out", type=Path, default=Path("results/e2e/mim_baselines_v2.json"))
    args = ap.parse_args()

    d = args.data.expanduser()
    arr = np.load(d / "unlabelled_u8.npy", mmap_mode="r")
    index = np.load(d / "pretrain_index.npy")
    held = np.sort(np.random.default_rng(args.seed).choice(index, args.n_val, replace=False))
    gen = torch.Generator().manual_seed(1234)
    tgt = {k: MIMModel(Backbone(dim=8, depth=2, heads=1), k) for k in ("pixels", "energy")}

    # keep only the small targets (the float images would take 0.5 GB)
    tot = {"pixels_zero": 0.0, "energy_zero": 0.0, "energy_channel_mean": 0.0, "energy_neighbour_mean": 0.0}
    S, M, n = [], [], 0.0
    for i in range(0, len(held), 200):
        x = preprocess(torch.from_numpy(np.ascontiguousarray(arr[held[i:i + 200]])))
        m = energy_mask(x, 0.6, 0.1, gen).float()
        tot["pixels_zero"] += (tgt["pixels"].targets(x).abs().mean(-1) * m).sum().item()
        S.append(tgt["energy"].targets(x)); M.append(m); n += m.sum().item()
    s, m = torch.cat(S), torch.cat(M)
    s_mu = (s * m[..., None]).sum((0, 1)) / n           # best constant for MSE, per channel

    def mse(pred):
        return (((pred - s) ** 2).mean(-1) * m).sum().item()

    tot["energy_zero"] = mse(torch.zeros_like(s))
    tot["energy_channel_mean"] = mse(s_mu.expand_as(s))
    # mean of the visible patches in the 3 x 3 neighbourhood (uses no hidden information)
    b, g = s.shape[0], 125 // PATCH
    grid, vis = s.transpose(1, 2).reshape(b, 8, g, g), (1 - m).reshape(b, 1, g, g)
    num, den = F.avg_pool2d(grid * vis, 3, 1, 1) * 9, F.avg_pool2d(vis, 3, 1, 1) * 9
    tot["energy_neighbour_mean"] = mse((num / den.clamp(min=1)).flatten(2).transpose(1, 2))
    # Per-position mean, fitted on other (non-held) jets. Jets are centred, so position alone
    # predicts a lot; a mask-only encoder learns at least this, with no leak at all.
    # "position_mean" ignores the mask; "position_mean_if_hidden" averages only patches the
    # energy-aware mask hid, so it already uses each patch's own mask bit (part of the leak).
    fit = np.sort(np.random.default_rng(args.seed + 1).choice(np.setdiff1d(index, held), args.n_fit, replace=False))
    acc = acc_h = cnt_h = 0
    for i in range(0, len(fit), 200):
        x = preprocess(torch.from_numpy(np.ascontiguousarray(arr[fit[i:i + 200]])))
        e, mh = tgt["energy"].targets(x), energy_mask(x, 0.6, 0.1, gen).float()
        acc = acc + e.sum(0)
        acc_h, cnt_h = acc_h + (e * mh[..., None]).sum(0), cnt_h + mh.sum(0)
    tot["energy_position_mean"] = mse((acc / len(fit)).expand_as(s))
    tot["energy_position_mean_if_hidden"] = mse((acc_h / cnt_h.clamp(min=1)[:, None]).expand_as(s))
    res = {k: v / n for k, v in tot.items()} | {"jets": len(held), "hidden_patches": int(n), "fit_jets": len(fit)}
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
