"""Run a trained jet model on any file of jet images.

Takes an HDF5 file with a `jet` array of shape (N, 125, 125, 8), the layout of
the ML4SCI files, and writes the class probability and predicted mass of every
jet. If the file also holds `Y` and `m`, it prints accuracy, AUC and the mass
metrics, so the released weights can be checked on an independent sample.

The input must look like the training data: raw, non-negative pixel values
(integers in [0, 255] in the ML4SCI files), channels last. A wrong layout or
non-finite values stop the run; values that look already normalised, or lie
outside [0, 255], give a warning, because the model was never shown such inputs.

Several --weights are averaged (an ensemble); --tta also averages the four flips.

Usage:
    python e2e/predict.py --weights weights/l2vit_finetune-v2.pt --h5 sample.h5 --out predictions.npz
    python e2e/predict.py --weights weights/l2vit_finetune-v2_s*.pt --tta --h5 sample.h5
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import h5py
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from data import preprocess
from finetune import mass_metrics
from model import Backbone, JetModel


def check_input(x: np.ndarray) -> None:
    """Refuse inputs the model cannot have been trained on; warn on suspicious ones."""
    if x.ndim != 4 or x.shape[1:] != (125, 125, 8):
        raise ValueError(f"expected jets of shape (N, 125, 125, 8), channels last; got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("input has values that are not finite (NaN or inf)")
    if (x < 0).any():
        raise ValueError(f"input has negative values (min {x.min():.3g}); expected raw pixel values >= 0")
    mx = float(x.max())
    if 0 < mx <= 1.0:
        warnings.warn(f"max pixel value is {mx:.3g}: the input looks normalised already; "
                      "the model expects raw values (integers up to 255)", UserWarning, stacklevel=2)
    elif mx > 255:
        warnings.warn(f"max pixel value {mx:.3g} is above 255, the range of the training data", UserWarning, stacklevel=2)
    elif (x != np.round(x)).any():
        warnings.warn("input has non-integer pixel values; the training data had integers only", UserWarning, stacklevel=2)


def load(weights: Path, device: str) -> tuple[JetModel, float, float]:
    ck = torch.load(weights, map_location=device)
    model = JetModel(Backbone(ck["arch"], patch=ck.get("patch", 5))).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck["m_mu"], ck["m_sd"]


@torch.no_grad()
def predict(models, jets, device, tta=False, batch=256) -> tuple[np.ndarray, np.ndarray]:
    """models: list of (model, m_mu, m_sd). Returns the mean probability and mean mass (GeV)."""
    flips = [(), (2,), (3,), (2, 3)] if tta else [()]
    probs, mass = [], []
    for s in range(0, len(jets), batch):
        raw = np.asarray(jets[s:s + batch], dtype=np.float32)
        check_input(raw)
        x = preprocess(torch.from_numpy(raw).to(device))
        ps, ms = [], []
        for model, m_mu, m_sd in models:
            for dims in flips:
                with torch.autocast(device, dtype=torch.float16, enabled=device != "cpu"):
                    lo, mz = model(x.flip(dims) if dims else x)
                ps.append(torch.sigmoid(lo.float())); ms.append(mz.float() * m_sd + m_mu)
        probs.append(torch.stack(ps).mean(0).cpu().numpy()); mass.append(torch.stack(ms).mean(0).cpu().numpy())
    return np.concatenate(probs), np.concatenate(mass)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", type=Path, nargs="+", required=True, help="one checkpoint, or several to average")
    ap.add_argument("--tta", action="store_true", help="also average the four flips")
    ap.add_argument("--h5", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("predictions.npz"))
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    models = [load(w, device) for w in args.weights]
    with h5py.File(args.h5, "r") as f:
        p, m = predict(models, f["jet"], device, args.tta)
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
