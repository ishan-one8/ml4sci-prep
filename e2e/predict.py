"""Run a trained jet model on any file of jet images.

Takes an HDF5 file with a `jet` array of shape (N, 125, 125, 8), the layout of
the ML4SCI files, and writes the class probability and predicted mass of every
jet. If the file also holds `Y` and `m`, it prints accuracy, AUC and the mass
metrics, so the released weights can be checked on an independent sample.

Usage:
    python e2e/predict.py --weights weights/l2vit_finetune.pt --h5 sample.h5 --out predictions.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from data import preprocess
from finetune import mass_metrics
from model import Backbone, JetModel


def load(weights: Path, device: str) -> tuple[JetModel, float, float]:
    ck = torch.load(weights, map_location=device)
    model = JetModel(Backbone(ck["arch"])).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck["m_mu"], ck["m_sd"]


@torch.no_grad()
def predict(model, m_mu, m_sd, jets, device, batch=256) -> tuple[np.ndarray, np.ndarray]:
    probs, mass = [], []
    for s in range(0, len(jets), batch):
        x = preprocess(torch.from_numpy(np.asarray(jets[s:s + batch], dtype=np.float32)).to(device))
        with torch.autocast(device, dtype=torch.float16, enabled=device != "cpu"):
            lo, mz = model(x)
        probs.append(torch.sigmoid(lo.float()).cpu().numpy())
        mass.append((mz.float() * m_sd + m_mu).cpu().numpy())
    return np.concatenate(probs), np.concatenate(mass)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--h5", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("predictions.npz"))
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model, m_mu, m_sd = load(args.weights, device)
    with h5py.File(args.h5, "r") as f:
        p, m = predict(model, m_mu, m_sd, f["jet"], device)
        y = f["Y"][:].ravel() if "Y" in f else None
        true_m = f["m"][:].ravel() if "m" in f else None
    np.savez(args.out, p=p, mass=m)
    print(f"wrote {len(p)} predictions to {args.out}")
    if y is not None:
        print(f"accuracy {((p > 0.5) == y).mean():.4f}, AUC {roc_auc_score(y, p):.4f}")
    if true_m is not None:
        print({k: round(v, 4) for k, v in mass_metrics(m, true_m).items()})


if __name__ == "__main__":
    main()
