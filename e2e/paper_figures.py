"""Figures for paper/draft.md, from saved results only (no training).

fig_leak.png   leak estimate against mask bias, synthetic and quark/gluon jets,
               measured against the per-position mean (ours) and a global constant
fig_models.png test AUC and mass MAE at 10% labels for every pretraining recipe,
               seed-mean with the 95% test-set bootstrap interval

Usage:
    python e2e/paper_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R, OUT = Path("results"), Path("paper")
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1 and 2
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})


def leak_rows(*paths: Path) -> dict:
    rows = [r for p in paths if p.exists() for r in json.loads(p.read_text())["rows"]]
    out = {}
    for r in sorted({r["ratio"] for r in rows}):
        g = [x for x in rows if x["ratio"] == r]
        out[r] = (100 * np.mean([x["leak_fraction"] for x in g]),
                  100 * np.mean([x["leak_fraction_vs_const"] for x in g]))
    return out


def fig_leak() -> None:
    panels = [("Synthetic jets (true leak is 0 at r = 1)",
               leak_rows(R / "toy_leak/results.json", R / "toy_leak_r20/results.json")),
              ("Pythia8 quark/gluon jets", leak_rows(R / "qg_leak/results.json"))]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.1), sharey=True)
    for ax, (title, d) in zip(axes, panels):
        r = np.array(list(d))
        own, const = np.array([v[0] for v in d.values()]), np.array([v[1] for v in d.values()])
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.plot(r, const, color=ORANGE, linewidth=2, marker="o", markersize=5, label="vs global constant")
        ax.plot(r, own, color=BLUE, linewidth=2, marker="o", markersize=5, label="vs per-position mean (ours)")
        ax.annotate(f"{const[0]:.0f}%", (r[0], const[0]), xytext=(6, 4), textcoords="offset points", color=INK)
        ax.annotate(f"{own[0]:.1f}%", (r[0], own[0]), xytext=(6, -13), textcoords="offset points", color=INK)
        ax.set_xscale("log")
        ax.set_xticks(r, [f"{x:g}" for x in r])
        ax.minorticks_off()
        ax.set_xlabel("mask bias r (occupied vs empty)")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_ylim(-16, 105)
    axes[0].set_ylabel("leak estimate (%)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_leak.png", dpi=200)


MODELS = [("l2vit_scratch-M", "6.5M, scratch"), ("l2vit_scratch", "1.26M, scratch"),
          ("l2vit_finetune-p3-u60w6", "1.26M, leak-free, 3×3 patches"),
          ("l2vit_finetune-v2-u60w6", "1.26M, leak-free"), ("l2vit_finetune-v2", "1.26M, v2, 59k jets"),
          ("l2vit_finetune-v2-n6k", "1.26M, v2, 6k jets"), ("l2vit_finetune-v2-n20k", "1.26M, v2, 20k jets"),
          ("l2vit_finetune-M-u60w6", "6.5M, leak-free")]


def fig_models() -> None:
    s = json.loads((R / "e2e/stats.json").read_text())["models"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    y = np.arange(len(MODELS))
    for ax, (m, lab) in zip(axes, [("auc", "test ROC AUC (higher is better)"),
                                   ("mae_gev", "test mass MAE, GeV (lower is better)")]):
        for i, (k, _) in enumerate(MODELS):
            e = s[f"{k}|10"]
            lo, hi = e["single_ci95"][m]
            c = MUTED if "scratch" in k else BLUE
            ax.plot([lo, hi], [i, i], color=c, linewidth=2, solid_capstyle="round")
            ax.plot(e["single"][m], i, "o", color=c, markersize=6, markeredgecolor="white", markeredgewidth=1)
        ax.set_xlabel(lab)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    axes[0].set_yticks(y, [lab for _, lab in MODELS])
    axes[0].set_title("10% labels (720 jets); grey: no pretraining", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_models.png", dpi=200)


if __name__ == "__main__":
    fig_leak()
    fig_models()
