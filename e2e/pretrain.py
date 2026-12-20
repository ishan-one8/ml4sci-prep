"""Self-supervised pretraining on the unlabelled jets (masked image modelling).

SimMIM-style: hidden patches are replaced by a learned mask token in the
token grid (so window attention and the convolutions keep working) and a
linear decoder reconstructs their pixels, with an L1 loss on hidden patches.

Masking is energy-aware: 98.8% of pixels are empty, so uniform masking would
mostly ask the model to predict zeros. Each patch that holds any deposit is
hidden with probability 0.6, each empty patch with probability 0.1.

Two controls (Tier 3) test whether the gain comes from the jets or from the
mask:
- `--mask uniform` hides every patch with the same probability, chosen so the
  expected number of hidden patches matches the energy-aware mask. At the end
  the model is also scored on the energy-aware validation masks.
- `--input mask-only` trains the same model on an all-zero image with the
  energy-aware mask: it can only use where the hidden patches are, which is a
  map of where the jet deposited energy. If it came close to the full model,
  the pretext task would be mostly solved from the mask pattern.

Usage:
    python e2e/pretrain.py --epochs 12
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import queue
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import augment, preprocess
from model import PATCH, Backbone, MIMModel, grid_for, n_params, pad_for, recalibrate_bn


def _pad(img: torch.Tensor, patch: int) -> torch.Tensor:
    a, b = pad_for(patch)
    return F.pad(img, (a, b, a, b)) if a or b else img


def occupied_patches(img: torch.Tensor, patch: int = PATCH) -> torch.Tensor:
    """(B, 8, 125, 125) -> bool (B, grid**2): patches with any deposit (625 at patch 5)."""
    return F.max_pool2d(_pad(img, patch).amax(1, keepdim=True), patch).flatten(1) > 0


def uniform_mask(img: torch.Tensor, p: float, gen=None, patch: int = PATCH) -> torch.Tensor:
    return torch.rand((img.shape[0], grid_for(patch) ** 2), device=img.device, generator=gen) < p


def energy_mask(img: torch.Tensor, p_signal: float, p_empty: float, gen=None, patch: int = PATCH) -> torch.Tensor:
    """img (B, 8, 125, 125) -> bool mask (B, grid**2), True = hidden."""
    occupied = occupied_patches(img, patch)
    r = torch.rand(occupied.shape, device=img.device, generator=gen)
    return torch.where(occupied, r < p_signal, r < p_empty)


class Loader:
    """Shuffled batches from the uint8 memmap, read by a background thread."""

    def __init__(self, arr, index, batch, seed, depth=4):
        self.arr, self.index, self.batch = arr, index, batch
        self.rng = np.random.default_rng(seed)
        self.q = queue.Queue(depth)
        threading.Thread(target=self._fill, daemon=True).start()

    def _fill(self):
        while True:
            perm = self.rng.permutation(self.index)
            for s in range(0, len(perm) - self.batch + 1, self.batch):
                idx = np.sort(perm[s:s + self.batch])     # sorted reads are faster on a memmap
                self.q.put(torch.from_numpy(np.ascontiguousarray(self.arr[idx])))

    def __next__(self):
        return self.q.get()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("~/ml4sci-data/e2e"))
    ap.add_argument("--arch", default="l2vit")
    ap.add_argument("--dim", type=int, default=128, help="model width (scaling study; 128 is the 1.26M model)")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--patch", type=int, default=PATCH, help="patch side in pixels (5 -> 625 tokens, 3 -> 2,025)")
    ap.add_argument("--epochs", type=float, default=12)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--micro", type=int, default=None,
                    help="split each batch into chunks of this size (gradient accumulation; masks and "
                         "augmentation are drawn for the whole batch first). Patch 3 needs 32 to fit in 16 GB")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--p-signal", type=float, default=0.6)
    ap.add_argument("--p-empty", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-val", type=int, default=1000, help="held-out unlabelled jets for the MIM loss")
    ap.add_argument("--target", choices=["pixels", "energy"], default="pixels",
                    help="what a hidden patch must predict (see MIMModel)")
    ap.add_argument("--mask", choices=["energy", "uniform"], default="energy")
    ap.add_argument("--p-uniform", type=float, default=None,
                    help="hidden fraction for --mask uniform (default: match the energy-aware mask)")
    ap.add_argument("--occ-weight", type=float, default=1.0,
                    help="loss weight of hidden occupied patches; 6 = p_signal / p_empty (see MIMModel)")
    ap.add_argument("--input", choices=["image", "mask-only"], default="image",
                    help="mask-only: the encoder sees zeros, only the mask positions")
    ap.add_argument("--out", type=Path, default=Path("results/e2e/pretrain"))
    ap.add_argument("--n-pretrain", type=int, default=None,
                    help="pretrain on a random subset of this many unlabelled jets (data-scaling study)")
    ap.add_argument("--steps", type=int, default=None,
                    help="total optimiser steps; overrides --epochs so runs on less data see the same compute")
    ap.add_argument("--resume", action="store_true",
                    help="continue from out/state.pt if it exists (the data order after the restart differs)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    d = args.data.expanduser()
    arr = np.load(d / "unlabelled_u8.npy", mmap_mode="r")
    index = np.load(d / "pretrain_index.npy")
    rng = np.random.default_rng(args.seed)
    held = np.sort(rng.choice(index, args.n_val, replace=False))     # MIM validation jets
    train_idx = np.setdiff1d(index, held)
    if args.n_pretrain is not None:
        if not 0 < args.n_pretrain <= len(train_idx):
            raise SystemExit(f"--n-pretrain must be in 1..{len(train_idx)}")
        train_idx = np.sort(rng.choice(train_idx, args.n_pretrain, replace=False))
    Xv = preprocess(torch.from_numpy(np.ascontiguousarray(arr[held])).to(device))
    gv = torch.Generator(device=device).manual_seed(1234)
    Mv = energy_mask(Xv, args.p_signal, args.p_empty, gv, args.patch)          # fixed validation masks (energy-aware)
    # uniform masking: same expected number of hidden patches as the energy-aware mask
    occ = occupied_patches(preprocess(torch.from_numpy(np.ascontiguousarray(arr[np.sort(train_idx[:2000])])).to(device)), args.patch)
    p_uniform = float(occ.float().mean() * args.p_signal + (1 - occ.float().mean()) * args.p_empty)
    if args.p_uniform is not None:
        p_uniform = args.p_uniform
    if args.mask == "uniform":
        make_mask = lambda x, gen=None: uniform_mask(x, p_uniform, gen, args.patch)                # noqa: E731
        Mv_own = uniform_mask(Xv, p_uniform, torch.Generator(device=device).manual_seed(1234), args.patch)
    else:
        make_mask = lambda x, gen=None: energy_mask(x, args.p_signal, args.p_empty, gen, args.patch)  # noqa: E731
        Mv_own = Mv
    enc = (lambda x: torch.zeros_like(x)) if args.input == "mask-only" else (lambda x: x)  # noqa: E731
    print(f"occupied patches {occ.float().mean():.3f}; hidden fraction {p_uniform:.3f} "
          f"({args.mask} mask, encoder input: {args.input}, occupied weight {args.occ_weight})", flush=True)

    model = MIMModel(Backbone(args.arch, dim=args.dim, depth=args.depth, heads=args.heads, patch=args.patch), args.target).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler(device, enabled=device != "cpu")
    steps = args.steps if args.steps is not None else int(args.epochs * len(train_idx) / args.batch)
    warm = max(1, steps // 12)
    per_epoch = len(train_idx) // args.batch
    eval_every = max(1, (len(index) - args.n_val) // args.batch // 4)   # same cadence whatever the subset size
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"pretraining {n_params(model.backbone) / 1e6:.2f}M backbone on {len(train_idx)} jets, "
          f"{steps} steps", flush=True)

    log, running, start, first = [], [], time.time(), 0
    state_path = args.out / "state.pt"
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        first, log = st["step"], st["log"]
        start -= 60 * log[-1]["minutes"]
        print(f"resumed at step {first}", flush=True)
    loader = Loader(arr, train_idx, args.batch, args.seed + first)
    for step in range(first, steps):
        model.train()
        lr = args.lr * min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * max(0, step - warm) / max(1, steps - warm)))
        for g in opt.param_groups:
            g["lr"] = lr
        xb = augment(preprocess(next(loader).to(device)))
        mask = make_mask(xb)
        opt.zero_grad(set_to_none=True)
        micro, total, xe = args.micro or args.batch, 0.0, enc(xb)
        for xs, ms, es in zip(xb.split(micro), mask.split(micro), xe.split(micro)):
            with torch.autocast(device, dtype=torch.float16, enabled=device != "cpu"):
                part = model(xs, ms, es, args.occ_weight) * len(xs) / len(xb)
            scaler.scale(part).backward()
            total += part.item()
        loss = torch.tensor(total)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        running.append(loss.item())
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            # BatchNorm statistics from 20 fresh training batches, masked as in training
            def bn_batches():
                for _ in range(20):
                    xb = preprocess(next(loader).to(device))
                    yield enc(xb), make_mask(xb)
            with torch.autocast(device, dtype=torch.float16, enabled=device != "cpu"):
                recalibrate_bn(model, bn_batches())
            model.eval()
            with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device != "cpu"):
                vl = np.mean([model(Xv[i:i + 250], Mv_own[i:i + 250], enc(Xv[i:i + 250]), args.occ_weight).item()
                              for i in range(0, len(Xv), 250)])
                # every run is also scored on the energy-aware validation masks, so losses compare
                vl_e = vl if args.mask == "energy" else np.mean(
                    [model(Xv[i:i + 250], Mv[i:i + 250], enc(Xv[i:i + 250])).item() for i in range(0, len(Xv), 250)])
            rec = {"step": step + 1, "epoch": (step + 1) / per_epoch, "train_l1": float(np.mean(running)),
                   "val_l1": float(vl), "val_energy_mask": float(vl_e), "minutes": (time.time() - start) / 60}
            running = []
            log.append(rec)
            print(rec, flush=True)
            torch.save(model.backbone.state_dict(), args.out / "backbone.pt")
            torch.save(model.state_dict(), args.out / "mim_model.pt")
            (args.out / "log.json").write_text(json.dumps(log))
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "step": step + 1, "log": log}, state_path)
    (args.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}
                                                     | {"steps": steps, "hidden_fraction": p_uniform}))


if __name__ == "__main__":
    main()
