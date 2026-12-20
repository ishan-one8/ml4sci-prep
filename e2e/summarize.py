"""Tables and figures for E2E Task 2h from results/e2e/.

Usage:
    python e2e/summarize.py
"""

from __future__ import annotations

import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

R = Path("results/e2e")
DATA = Path(os.environ.get("DATA", "~/ml4sci-data/e2e")).expanduser()
BLUE, ORANGE, GREY, INK, MUTED, GRID = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
LIGHT_BLUE = "#9cc3ee"
LABEL = {"l2vit_scratch": "L²ViT, from scratch", "l2vit_scratch-long": "L²ViT, from scratch, 60 epochs",
         "softmax_scratch": "Softmax ViT, from scratch",
         "softmax-lcm_scratch": "Softmax ViT + LCM, from scratch",
         "l2vit_finetune": "L²ViT, pretrained (v1: pixels) + fine-tuned",
         "l2vit_finetune-v2": "L²ViT, pretrained (v2: patch energy) + fine-tuned",
         "l2vit_finetune-v2-uniform": "L²ViT, pretrained (v2, uniform masking) + fine-tuned",
         "l2vit_finetune-v2-uw6": "L²ViT, pretrained (v2, uniform masking, occupied weight 6) + fine-tuned",
         "l2vit_finetune-v2-u60w6": "L²ViT, pretrained (v2, uniform masking 0.6, occupied weight 6) + fine-tuned",
         "l2vit_finetune-v2-n20k": "L²ViT, pretrained (v2, 20k unlabelled jets) + fine-tuned",
         "l2vit_finetune-v2-n6k": "L²ViT, pretrained (v2, 6k unlabelled jets) + fine-tuned",
         "l2vit_finetune-p3-u60w6": "L²ViT, 3×3 patches, pretrained (uniform 0.6, occupied weight 6) + fine-tuned",
         "l2vit_scratch-M": "L²ViT-M (6.5M), from scratch",
         "l2vit_finetune-M-u60w6": "L²ViT-M (6.5M), pretrained (uniform 0.6, occupied weight 6) + fine-tuned"}
COLOR = {"l2vit_finetune-v2": BLUE, "l2vit_finetune": LIGHT_BLUE, "l2vit_scratch": ORANGE, "softmax_scratch": GREY,
         "l2vit_scratch-long": "#b85a1f", "softmax-lcm_scratch": "#5f5f5f", "l2vit_finetune-v2-uniform": "#1b5fae",
         "l2vit_finetune-v2-uw6": "#0d3f7a", "l2vit_finetune-v2-u60w6": "#4a8fd6",
         "l2vit_finetune-v2-n20k": "#7a4a0d", "l2vit_finetune-v2-n6k": "#c98a3a",
         "l2vit_finetune-p3-u60w6": "#2e7d5b", "l2vit_scratch-M": "#8a3b12", "l2vit_finetune-M-u60w6": "#123a6b"}
MAIN = ["l2vit_scratch", "softmax_scratch", "l2vit_finetune", "l2vit_finetune-v2"]   # released and plotted
# Tuning runs (scratch learning-rate sweep, e2e/run_tier2.sh) are not models of their own: they are
# summarised in scratch_lr_sweep.json and left out of every table.
PRETRAIN = {"l2vit_finetune": "pretrain", "l2vit_finetune-v2": "pretrain_v2"}   # run key -> pretraining dir
SUBSETS = {"train": 100, "train_25": 25, "train_10": 10}
METRICS = [("acc", "Accuracy", 4), ("auc", "ROC AUC", 4), ("mae_gev", "Mass MAE (GeV)", 2),
           ("resolution", "Mass resolution", 3), ("bias", "Mass bias", 3), ("r2", "Mass R²", 3)]


def style(ax):
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)


def load_runs() -> dict:
    runs = defaultdict(list)
    for f in sorted((R / "runs").glob("*/summary.json")):
        s = json.loads(f.read_text())
        a = s["args"]
        tag = f"-{a['tag']}" if a.get("tag") else ""          # runs made before --tag existed have none
        runs[(f"{a['arch']}_{a['mode']}{tag}", a["subset"])].append(s | {"dir": f.parent})
    return runs


def ms(vals, nd):
    v = np.array(vals)
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{nd}f}"


def roc_mass_figure(runs) -> None:
    t = np.load(DATA / "labelled_targets.npz")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for key in MAIN:
        rs = runs.get((key, "train"))
        if not rs:
            continue
        p = np.load(rs[0]["dir"] / "test_predictions.npz")
        y, m = t["Y"][p["index"]], t["m"][p["index"]]
        fpr, tpr, _ = roc_curve(y, p["p"])
        keep = (tpr >= 0.3) & (fpr > 0)
        axes[0].plot(tpr[keep], 1 / fpr[keep], color=COLOR[key], linewidth=2,
                     label=f"{LABEL[key]} (AUC {rs[0]['test']['auc']:.3f})")
        bins = np.percentile(m, np.linspace(0, 100, 9))
        mid, res, bias = [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (m >= lo) & (m < hi)
            rel = (p["mass"][sel] - m[sel]) / m[sel]
            q16, q50, q84 = np.percentile(rel, [16, 50, 84])
            mid.append(np.median(m[sel])); res.append((q84 - q16) / 2); bias.append(q50)
        axes[1].plot(mid, res, color=COLOR[key], linewidth=2, marker="o", markersize=5, label=LABEL[key])
        axes[2].plot(mid, bias, color=COLOR[key], linewidth=2, marker="o", markersize=5, label=LABEL[key])
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Y = 1 efficiency (true positive rate)", fontsize=9, color=MUTED)
    axes[0].set_ylabel("Y = 0 rejection (1 / false positive rate)", fontsize=9, color=MUTED)
    axes[0].set_title("ROC on the 20% test split (seed 0)", fontsize=10, color=INK, loc="left")
    axes[1].set_title("Mass resolution by true mass", fontsize=10, color=INK, loc="left")
    axes[1].set_ylabel("half width of central 68% of (pred − true)/true", fontsize=8, color=MUTED)
    axes[2].set_title("Mass bias by true mass", fontsize=10, color=INK, loc="left")
    axes[2].set_ylabel("median (pred − true)/true", fontsize=8, color=MUTED)
    axes[2].axhline(0, color=MUTED, linewidth=1)
    for ax in axes[1:]:
        ax.set_xlabel("true jet mass (GeV)", fontsize=9, color=MUTED)
    for ax in axes:
        style(ax)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout(); fig.savefig(R / "roc_mass.png", dpi=160); plt.close(fig)


def release_weights(runs) -> None:
    """For each full-data model, copy the seed with the lowest validation loss to weights/."""
    out = Path("weights")
    out.mkdir(exist_ok=True)
    for key in MAIN:
        rs = runs.get((key, "train"))
        if not rs:
            continue
        best = min(rs, key=lambda r: r["val"]["loss"])          # validation only, never test
        shutil.copy(best["dir"] / "model.pt", out / f"{key}.pt")
        meta = {"run": best["name"], "chosen_by": "lowest validation loss among seeds",
                "val": best["val"], "test": best["test"], "params": best["params"]}
        (out / f"{key}.json").write_text(json.dumps(meta, indent=2))
    ens = out / "ensemble_v2"                                  # all seeds of the main model, for predict.py
    ens.mkdir(exist_ok=True)
    for r in runs.get(("l2vit_finetune-v2", "train"), []):
        shutil.copy(r["dir"] / "model.pt", ens / f"{r['name'].replace('_train_', '_')}.pt")
    for name, src in [("pretrained_backbone.pt", "pretrain"), ("pretrained_backbone_v2.pt", "pretrain_v2")]:
        if (R / src / "backbone.pt").exists():
            shutil.copy(R / src / "backbone.pt", out / name)


def main() -> None:
    runs = load_runs()
    release_weights(runs)
    lines = ["| Model | Labels | Seeds | " + " | ".join(m[1] for m in METRICS) + " |",
             "|---|---|---|" + "---|" * len(METRICS)]
    table = {}
    for key in LABEL:
        for sub, pct in SUBSETS.items():
            rs = runs.get((key, sub))
            if not rs:
                continue
            row = {m: [r["test"][m] for r in rs] for m, _, _ in METRICS}
            table[f"{key}/{sub}"] = row
            lines.append(f"| {LABEL[key]} | {pct}% | {len(rs)} | " +
                         " | ".join(ms(row[m], nd) for m, _, nd in METRICS) + " |")
    md = "\n".join(lines) + "\n"
    (R / "summary.md").write_text(md)
    (R / "summary.json").write_text(json.dumps(table, indent=2))
    print(md)

    # label efficiency: test AUC and mass MAE against labelled fraction
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (m, title) in zip(axes, [("auc", "Test ROC AUC"), ("mae_gev", "Test mass MAE (GeV), lower is better")]):
        for key in ("l2vit_scratch", "l2vit_finetune", "l2vit_finetune-v2"):
            xs, mu, sd = [], [], []
            for sub, pct in SUBSETS.items():
                rs = runs.get((key, sub))
                if rs:
                    v = np.array([r["test"][m] for r in rs])
                    xs.append(pct); mu.append(v.mean()); sd.append(v.std(ddof=1) if len(v) > 1 else 0)
            if xs:
                ax.errorbar(xs, mu, yerr=sd, color=COLOR[key], linewidth=2, marker="o", markersize=6,
                            capsize=3, label=LABEL[key])
        ax.set_xscale("log"); ax.set_xticks([10, 25, 100], ["10%", "25%", "100%"])
        ax.set_xlabel("labelled training jets used", fontsize=9, color=MUTED)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        style(ax)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.tight_layout(); fig.savefig(R / "label_efficiency.png", dpi=160); plt.close(fig)

    # ROC and mass response for the full-data models (seed 0)
    if any((k, "train") in runs for k in MAIN):
        roc_mass_figure(runs)

    # cost against tokens (time only: MPS driver memory readings are dominated by its cache)
    if (R / "cost.json").exists():
        rows = json.loads((R / "cost.json").read_text())
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for name, c in [("L2ViT (LWA + LGA)", BLUE), ("Softmax ViT", GREY)]:
            rr = [r for r in rows if r["model"] == name and r["ms_per_image"] and r["ms_per_image"] < 1000]
            ax.plot([r["tokens"] for r in rr], [r["ms_per_image"] for r in rr], color=c, linewidth=2,
                    marker="o", markersize=5, label=name.replace("L2ViT", "L²ViT"))
        for r in rows:
            if r["model"] == "Softmax ViT" and (r["ms_per_image"] is None or r["ms_per_image"] >= 1000):
                txt = "out of memory" if r["ms_per_image"] is None else f"{r['ms_per_image'] / 1000:.1f} s (swapping)"
                ax.annotate(f"{r['tokens']:,} tokens:\n{txt}", (r["tokens"], 30), fontsize=8, color=MUTED, ha="center")
        ax.axvline(625, color=MUTED, linewidth=1, linestyle="--")
        ax.text(680, 2, "this model:\n625 tokens", fontsize=8, color=MUTED)
        ax.set_ylim(0, 36)
        ax.set_xlabel("tokens per jet image", fontsize=9, color=MUTED)
        ax.set_ylabel("ms per jet, forward + backward", fontsize=9, color=MUTED)
        ax.set_title("Cost of two blocks against tokens (width 128, batch 16, Apple M5 GPU)", fontsize=10, color=INK, loc="left")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        style(ax)
        fig.tight_layout(); fig.savefig(R / "cost.png", dpi=160); plt.close(fig)

    # pretraining curves, read against what a model that ignores the context would score
    base = json.loads((R / "mim_baselines.json").read_text()) if (R / "mim_baselines.json").exists() else {}
    panels = [("pretrain", "v1: pixels of hidden patches (L1)", [("pixels_zero", "predict empty")]),
              ("pretrain_v2", "v2: energy of hidden patches (MSE)",
               [("energy_zero", "predict zero"), ("energy_channel_mean", "channel means"),
                ("energy_neighbour_mean", "mean of visible neighbours")])]
    panels = [p for p in panels if (R / p[0] / "log.json").exists()]
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 3.4), squeeze=False)
        for ax, (src, title, refs) in zip(axes[0], panels):
            log = json.loads((R / src / "log.json").read_text())
            ax.plot([r["epoch"] for r in log], [r["val_l1"] for r in log], color=BLUE, linewidth=2,
                    label="trained encoder")      # the log key says l1; for v2 it holds the MSE
            for (k, lab), ls in zip(refs, ["--", ":", "-."]):
                if k in base:
                    ax.axhline(base[k], color=MUTED, linewidth=1, linestyle=ls)
                    ax.text(log[-1]["epoch"], base[k], f"{lab} {base[k]:.4g}", fontsize=7.5, color=MUTED,
                            ha="right", va="bottom")
            refs_v = [base[k] for k, _ in refs if k in base]
            if refs_v and len(log) > 1:           # the first warm-up point would squash the rest
                ax.set_ylim(top=max(max(refs_v) * 1.08, log[1]["val_l1"] * 1.05))
            ax.set_title(title, fontsize=10, color=INK, loc="left")
            ax.set_xlabel("epoch", fontsize=9, color=MUTED)
            ax.set_ylabel("loss on hidden patches, held-out jets", fontsize=8, color=MUTED)
            style(ax)
        fig.tight_layout(); fig.savefig(R / "pretrain.png", dpi=160); plt.close(fig)

if __name__ == "__main__":
    main()
