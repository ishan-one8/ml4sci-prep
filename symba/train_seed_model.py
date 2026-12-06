"""Pretrain the seed model on synthetic equations only (never on AI Feynman).

Usage:
    python symba/train_seed_model.py --csv ~/ml4sci-data/aifeynman/FeynmanEquations.csv --steps 30000
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from feynman_tokenizer import tokenize_all
from model import SeedModel
from synthetic import PAD, SyntheticStream, collate


def lr_at(step: int, total: int, base: float, warmup: int = 1000) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def loss_and_acc(model, points, ids):
    logits = model(points, ids[:, :-1])
    target = ids[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=PAD)
    mask = target != PAD
    tok_acc = ((logits.argmax(-1) == target) & mask).sum() / mask.sum()
    seq_acc = (((logits.argmax(-1) == target) | ~mask).all(1)).float().mean()
    return loss, tok_acc, seq_acc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--out", type=Path, default=Path("results/symba"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    targets = [(eq.tokens, len(eq.variables)) for eq in tokenize_all(args.csv.expanduser())]

    # Fixed validation set from a separate seed.
    val_iter = iter(SyntheticStream(10_000 + args.seed, targets))
    val = collate([next(val_iter) for _ in range(1024)])
    val = (val[0].to(device), val[1].to(device))

    loader = torch.utils.data.DataLoader(
        SyntheticStream(args.seed, targets), batch_size=args.batch, collate_fn=collate,
        num_workers=args.workers, persistent_workers=args.workers > 0)
    model = SeedModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    # Half precision roughly halves the step time on Apple GPUs; the scaler
    # keeps small fp16 gradients from underflowing.
    use_amp = device in ("mps", "cuda")
    scaler = torch.amp.GradScaler(device, enabled=use_amp)
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "train_log.jsonl", "a")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device {device}, {n_params / 1e6:.2f}M parameters, {args.steps} steps")

    start = time.time()
    running = []
    for step, (points, ids) in enumerate(loader):
        if step >= args.steps:
            break
        model.train()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, args.lr)
        with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
            loss, _, _ = loss_and_acc(model, points.to(device), ids.to(device))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        running.append(loss.item())

        if (step + 1) % args.log_every == 0 or step + 1 == args.steps:
            model.eval()
            with torch.no_grad():
                vl, vt, vs = [], [], []
                for i in range(0, 1024, 256):
                    l, t, s = loss_and_acc(model, val[0][i:i + 256], val[1][i:i + 256])
                    vl.append(l.item()); vt.append(t.item()); vs.append(s.item())
            rec = {"step": step + 1, "train_loss": float(np.mean(running)),
                   "val_loss": float(np.mean(vl)), "val_token_acc": float(np.mean(vt)),
                   "val_seq_acc": float(np.mean(vs)), "minutes": (time.time() - start) / 60}
            running = []
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
            torch.save({"model": model.state_dict(), "step": step + 1, "args": vars(args) | {"csv": str(args.csv), "out": str(args.out)}},
                       args.out / "seed_model.pt")


if __name__ == "__main__":
    main()
