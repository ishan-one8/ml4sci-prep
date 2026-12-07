"""Cost of the token mixers as the number of tokens grows.

Finer patches keep more substructure but give more tokens: 125 x 125 images
with 5 x 5 patches give 625 tokens, 2.5 x 2.5-pixel patches would give 2,500.
This measures forward+backward time and peak memory of one LWA+LGA block pair
(the L²ViT model) and of two global-softmax blocks (the control), at the
model's width, for square token grids from 15 x 15 to 65 x 65.

Usage:
    python e2e/benchmark_cost.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch import nn

from model import Block

GRIDS = [15, 25, 35, 45, 55, 65]   # multiples of the 5 x 5 window


def run(blocks: nn.Module, n: int, batch: int, device: str, reps: int = 5) -> tuple[float, float]:
    x = torch.randn(batch, n, 128, device=device, requires_grad=True)
    for i in range(reps + 2):
        if i == 2:
            torch.mps.synchronize()
            torch.mps.empty_cache()
            base = torch.mps.driver_allocated_memory()
            peak = base
            t = time.time()
        with torch.autocast(device, dtype=torch.float16):
            y = blocks(x)
        y.float().sum().backward()
        if i >= 2:
            peak = max(peak, torch.mps.driver_allocated_memory())
    torch.mps.synchronize()
    return (time.time() - t) / reps * 1000 / batch, (peak - base) / 2 ** 20


def main() -> None:
    device = "mps"
    rows = []
    for g in GRIDS:
        n = g * g
        batch = 16
        for name, kinds in [("L2ViT (LWA + LGA)", ["lwa", "lga"]), ("Softmax ViT", ["softmax", "softmax"])]:
            blocks = nn.Sequential(*[Block(128, 4, k) for k in kinds]).to(device)
            try:
                ms, mb = run(blocks, n, batch, device)
            except RuntimeError as e:   # out of memory
                ms, mb = None, None
                print(name, n, "failed:", str(e)[:80])
            rows.append({"model": name, "grid": g, "tokens": n, "ms_per_image": ms, "extra_mb": mb})
            print(rows[-1], flush=True)
            del blocks
            torch.mps.empty_cache()
    Path("results/e2e").mkdir(parents=True, exist_ok=True)
    Path("results/e2e/cost.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
