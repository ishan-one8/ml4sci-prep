"""Re-run every trained model on the validation and test jets, with and without
flip test-time augmentation (TTA), and save the predictions next to each run.

TTA averages the four flips used in training (identity, vertical, horizontal,
both). Whether to use it is decided on the validation split in stats.py; the
plain predictions are also saved, and must match test_predictions.npz written
by finetune.py (checked here).

Usage:
    python e2e/infer_all.py          # writes results/e2e/runs/*/predictions.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import preprocess
from model import Backbone, JetModel

FLIPS = [(), (2,), (3,), (2, 3)]


@torch.no_grad()
def run(model, X, idx, device, m_mu, m_sd, batch=250) -> dict[str, np.ndarray]:
    """Class probability and mass for each jet, per flip: arrays of shape (4, N)."""
    p, mass = [], []
    for s in range(0, len(idx), batch):
        xb = preprocess(X[idx[s:s + batch]].to(device))
        ps, ms = [], []
        for dims in FLIPS:
            with torch.autocast(device, dtype=torch.float16, enabled=device != "cpu"):
                lo, mz = model(xb.flip(dims) if dims else xb)
            ps.append(torch.sigmoid(lo.float()).cpu()); ms.append((mz.float() * m_sd + m_mu).cpu())
        p.append(torch.stack(ps)); mass.append(torch.stack(ms))
    return {"p": torch.cat(p, 1).numpy(), "mass": torch.cat(mass, 1).numpy()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("~/ml4sci-data/e2e"))
    ap.add_argument("--runs", type=Path, default=Path("results/e2e/runs"))
    ap.add_argument("--splits", type=Path, default=Path("results/e2e/splits.json"))
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    splits = json.loads(args.splits.read_text())
    X = torch.from_numpy(np.load(args.data.expanduser() / "labelled_u8.npy"))
    va, te = torch.tensor(splits["val"]), torch.tensor(splits["test"])

    for d in sorted(p for p in args.runs.iterdir() if (p / "model.pt").exists()):
        if (d / "predictions.npz").exists():
            print("skip", d.name); continue
        ck = torch.load(d / "model.pt", map_location=device)
        a = json.loads((d / "summary.json").read_text())["args"]   # model size lives in the run's args
        size = {k: int(a[k]) for k in ("dim", "depth", "heads") if a.get(k) is not None}
        model = JetModel(Backbone(ck["arch"], patch=ck.get("patch", 5), **size)).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        v, t = run(model, X, va, device, ck["m_mu"], ck["m_sd"]), run(model, X, te, device, ck["m_mu"], ck["m_sd"])
        old = np.load(d / "test_predictions.npz")
        assert np.array_equal(old["index"], te.numpy())
        dp, dm = np.abs(t["p"][0] - old["p"]).max(), np.abs(t["mass"][0] - old["mass"]).max()
        assert dp < 1e-2 and dm < 0.5, (d.name, dp, dm)          # fp16 kernels differ slightly between calls
        np.savez(d / "predictions.npz", val_index=va.numpy(), test_index=te.numpy(),
                 val_p=v["p"], val_mass=v["mass"], test_p=t["p"], test_mass=t["mass"])
        print(f"{d.name}: max |dp| {dp:.1e}, max |dmass| {dm:.2f} GeV vs test_predictions.npz", flush=True)


if __name__ == "__main__":
    main()
