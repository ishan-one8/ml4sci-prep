"""Train the jet model (classification + mass regression) from scratch or from
a pretrained backbone.

The best checkpoint is chosen on the validation split (10% of the training
80%); the 20% test split is evaluated once, with that checkpoint.

Usage:
    python e2e/finetune.py --mode scratch  --seed 0
    python e2e/finetune.py --mode finetune --pretrained results/e2e/pretrain/backbone.pt --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from data import augment, preprocess
from model import Backbone, JetModel, n_params, recalibrate_bn


def mass_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    rel = (pred - true) / true
    q16, q50, q84 = np.percentile(rel, [16, 50, 84])
    ss_res, ss_tot = np.sum((pred - true) ** 2), np.sum((true - true.mean()) ** 2)
    return {"mae_gev": float(np.mean(np.abs(pred - true))),
            "resolution": float((q84 - q16) / 2),        # half the central 68% width of (pred-true)/true
            "bias": float(q50),                          # median of (pred-true)/true
            "r2": float(1 - ss_res / ss_tot)}


@torch.no_grad()
def predict(model, X, idx, device, batch=256):
    model.eval()
    logits, mass = [], []
    for s in range(0, len(idx), batch):
        xb = preprocess(X[idx[s:s + batch].cpu()].to(device))
        with torch.autocast(device, dtype=torch.float16):
            lo, mz = model(xb)
        logits.append(lo.float()); mass.append(mz.float())
    return torch.cat(logits), torch.cat(mass)


def recalibrate(model, X, bn_idx, device, batch=128) -> None:
    """Recompute the BatchNorm statistics on fixed training jets (see model.recalibrate_bn)."""
    with torch.autocast(device, dtype=torch.float16, enabled=device != "cpu"):
        recalibrate_bn(model, (preprocess(X[bn_idx[s:s + batch]].to(device)) for s in range(0, len(bn_idx), batch)))


def evaluate(model, X, Y, Mz, idx, device, m_mu, m_sd) -> dict:
    lo, mz = predict(model, X, idx, device)
    y, m = Y[idx], Mz[idx]
    bce = F.binary_cross_entropy_with_logits(lo, y).item()
    hub = F.huber_loss(mz, (m - m_mu) / m_sd).item()
    p = torch.sigmoid(lo).cpu().numpy()
    yt = y.cpu().numpy()
    pm = (mz * m_sd + m_mu).cpu().numpy()
    return {"loss": bce + hub, "bce": bce, "huber": hub, "acc": float(((p > 0.5) == yt).mean()),
            "auc": float(roc_auc_score(yt, p)), **mass_metrics(pm, m.cpu().numpy()),
            "_p": p, "_mass": pm}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("~/ml4sci-data/e2e"))
    ap.add_argument("--mode", choices=["scratch", "finetune"], required=True)
    ap.add_argument("--arch", choices=["l2vit", "softmax", "softmax-lcm"], default="l2vit")
    ap.add_argument("--pretrained", type=Path)
    ap.add_argument("--dim", type=int, default=128, help="model width (scaling study; 128 is the 1.26M model)")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--patch", type=int, default=5, help="patch side in pixels; must match the pretrained backbone")
    ap.add_argument("--subset", default="train", help="train, train_25 or train_10")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="default: ~30 epochs of the subset, at least 450")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--micro", type=int, default=None,
                    help="split each batch into chunks of this size (gradient accumulation, same update); "
                         "the softmax model needs 32 to fit in 16 GB")
    ap.add_argument("--lr", type=float, default=None, help="head LR (scratch: all params)")
    ap.add_argument("--lr-backbone", type=float, default=1e-4, help="fine-tuning backbone LR")
    ap.add_argument("--evals", type=int, default=30)
    ap.add_argument("--tag", default="", help="suffix for the run name, e.g. v2 for the second pretraining")
    ap.add_argument("--splits", type=Path, default=Path("results/e2e/splits.json"))
    ap.add_argument("--out", type=Path, default=Path("results/e2e/runs"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    d = args.data.expanduser()
    splits = json.loads(args.splits.read_text())
    t = np.load(d / "labelled_targets.npz")
    X = torch.from_numpy(np.load(d / "labelled_u8.npy"))    # 1.25 GB uint8, kept in CPU memory; batches move to the GPU
    Y = torch.from_numpy(t["Y"].astype(np.float32)).to(device)
    Mz = torch.from_numpy(t["m"].astype(np.float32)).to(device)
    tr = torch.tensor(splits[args.subset], device=device)
    va = torch.tensor(splits["val"], device=device)
    te = torch.tensor(splits["test"], device=device)
    m_mu, m_sd = Mz[tr].mean().item(), Mz[tr].std().item()   # training subset only

    model = JetModel(Backbone(args.arch, dim=args.dim, depth=args.depth, heads=args.heads, patch=args.patch)).to(device)
    if args.mode == "finetune":
        state = torch.load(args.pretrained, map_location=device)
        missing, unexpected = model.backbone.load_state_dict(state, strict=False)
        assert not unexpected and all("mask_token" not in k for k in missing), (missing, unexpected)
        groups = [{"params": model.backbone.parameters(), "lr": args.lr_backbone},
                  {"params": list(model.cls_head.parameters()) + list(model.reg_head.parameters()),
                   "lr": args.lr or 1e-3}]
    else:
        groups = [{"params": model.parameters(), "lr": args.lr or 1e-3}]
    for g in groups:
        g["base_lr"] = g["lr"]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    scaler = torch.amp.GradScaler(device, enabled=device != "cpu")

    steps = args.steps or max(450, round(30 * len(tr) / args.batch))
    warm = max(1, steps // 20)
    every = max(1, steps // args.evals)
    name = f"{args.arch}{'_p' + str(args.patch) if args.patch != 5 else ''}_{args.mode}{'-' + args.tag if args.tag else ''}_{args.subset}_s{args.seed}"
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"{name}: {n_params(model) / 1e6:.2f}M params, {len(tr)} train jets, {steps} steps", flush=True)

    best, best_state, log = math.inf, None, []
    gen = torch.Generator(device=device).manual_seed(args.seed)
    # up to 2,560 fixed training jets for the BatchNorm statistics
    bn_idx = tr.cpu()[torch.randperm(len(tr), generator=torch.Generator().manual_seed(args.seed))[:2560]]
    start = time.time()
    for step in range(steps):
        model.train()
        f = min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * max(0, step - warm) / max(1, steps - warm)))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f
        bi = tr[torch.randint(len(tr), (args.batch,), device=device, generator=gen)]
        opt.zero_grad(set_to_none=True)
        micro = args.micro or args.batch
        total = 0.0
        for c in bi.split(micro):
            xb = augment(preprocess(X[c.cpu()].to(device)))
            with torch.autocast(device, dtype=torch.float16, enabled=device != "cpu"):
                lo, mz = model(xb)
            part = F.binary_cross_entropy_with_logits(lo.float(), Y[c]) + \
                F.huber_loss(mz.float(), (Mz[c] - m_mu) / m_sd)
            scaler.scale(part * len(c) / len(bi)).backward()
            total += part.item() * len(c) / len(bi)
        loss = torch.tensor(total)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if (step + 1) % every == 0 or step + 1 == steps:
            recalibrate(model, X, bn_idx, device)
            v = evaluate(model, X, Y, Mz, va, device, m_mu, m_sd)
            rec = {"step": step + 1, "train_loss": loss.item(),
                   **{k: v[k] for k in ("loss", "acc", "auc", "mae_gev")}, "minutes": (time.time() - start) / 60}
            log.append(rec)
            if v["loss"] < best:
                best = v["loss"]
                best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
            print(rec, flush=True)

    model.load_state_dict(best_state)
    val = evaluate(model, X, Y, Mz, va, device, m_mu, m_sd)
    test = evaluate(model, X, Y, Mz, te, device, m_mu, m_sd)
    np.savez(out / "test_predictions.npz", index=te.cpu().numpy(), p=test.pop("_p"), mass=test.pop("_mass"))
    val.pop("_p"); val.pop("_mass")
    summary = {"name": name, "args": {k: str(v) for k, v in vars(args).items()}, "steps": steps,
               "params": n_params(model), "mass_norm": [m_mu, m_sd], "best_val_step": min(log, key=lambda r: r["loss"])["step"],
               "val": val, "test": test, "minutes": (time.time() - start) / 60}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "log.json").write_text(json.dumps(log))
    torch.save({"state_dict": model.state_dict(), "arch": args.arch, "patch": args.patch, "m_mu": m_mu, "m_sd": m_sd}, out / "model.pt")
    print("TEST", {k: round(v, 4) for k, v in test.items()}, flush=True)


if __name__ == "__main__":
    main()
