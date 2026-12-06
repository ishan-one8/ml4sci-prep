"""Tables, paired statistics and figures from results/symba/benchmark.jsonl.

Usage:
    python symba/summarize.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from run_benchmark import LEGACY10

OUT = Path("results/symba")
ORDER = ["gp", "gp+rand20", "gp+nn2", "gp+nn20", "nn"]
LABEL = {"gp": "GP (no seeding)", "gp+rand20": "GP + 100 random seeds (control)",
         "gp+nn2": "GP + 10 model seeds (2%)", "gp+nn20": "GP + 100 model seeds (20%)",
         "nn": "Model alone (best of 256)"}
BLUE, GREY, INK, MUTED = "#257de0", "#9c9c9c", "#191919", "#666666"


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def table(rows: list[dict], names: list[str]) -> dict:
    """Per method: mean and min/max over seeds of exact and functional counts."""
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["equation"] in names:
            by[r["method"]][r["seed"]][r["equation"]] = r
    out = {}
    for m in ORDER:
        if m not in by:
            continue
        seeds = sorted(by[m])
        ex = [sum(r["exact"] for r in by[m][s].values()) for s in seeds]
        fn = [sum(r["functional"] for r in by[m][s].values()) for s in seeds]
        ev = [r["evaluations"] for s in seeds for r in by[m][s].values() if r["exact"]]
        out[m] = {"exact": ex, "functional": fn, "n": len(names), "seeds": len(seeds),
                  "median_evaluations_exact": float(np.median(ev)) if ev else None}
    return out


def per_equation(rows: list[dict], metric: str) -> dict[str, dict[str, int]]:
    """method -> equation -> number of seeds (0..3) that succeeded."""
    out = defaultdict(lambda: defaultdict(int))
    for r in rows:
        out[r["method"]][r["equation"]] += int(r[metric])
    return out


def paired(rows: list[dict], a: str, b: str, metric: str) -> dict:
    """Wilcoxon signed-rank test over equations, plus a bootstrap 95% CI."""
    pe = per_equation(rows, metric)
    names = sorted(set(pe[a]) & set(pe[b]))
    d = np.array([pe[a][n] - pe[b][n] for n in names]) / 3.0  # success rate difference
    rng = np.random.default_rng(0)
    boots = [rng.choice(d, len(d)).mean() for _ in range(10_000)]
    nz = d[d != 0]
    p = float(wilcoxon(nz).pvalue) if len(nz) >= 6 else None
    return {"a": a, "b": b, "metric": metric, "mean_diff_equations": float(d.sum()),
            "ci95": [float(np.percentile(boots, 2.5) * len(d)), float(np.percentile(boots, 97.5) * len(d))],
            "a_better": int((d > 0).sum()), "b_better": int((d < 0).sum()), "p_wilcoxon": p}


def fmt(v: list[int]) -> str:
    return f"{np.mean(v):.1f} ({min(v)}–{max(v)})"


def bar_figure(t100: dict, t10: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharey=True)
    methods = [m for m in ORDER if m in t100]
    ypos = np.arange(len(methods))[::-1]
    for row, (tab, title) in enumerate([(t100, "All 100 AI Feynman equations"),
                                        (t10, "SymbolicGRPO's 10 test equations")]):
        for col, metric in enumerate(["exact", "functional"]):
            ax = axes[row, col]
            n = tab[methods[0]]["n"]
            means = [np.mean(tab[m][metric]) for m in methods]
            lo = [np.mean(tab[m][metric]) - min(tab[m][metric]) for m in methods]
            hi = [max(tab[m][metric]) - np.mean(tab[m][metric]) for m in methods]
            colors = [BLUE if "nn" in m else GREY for m in methods]
            ax.barh(ypos, means, height=0.55, color=colors, edgecolor="white", linewidth=2)
            ax.errorbar(means, ypos, xerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
            for y, m, v in zip(ypos, methods, means):
                ax.text(max(tab[m][metric]) + n * 0.02, y, f"{v:.1f}", va="center", ha="left", fontsize=9, color=INK)
            ax.set_xlim(0, n * 1.12)
            ax.set_title(f"{title}\n{'exact recovery' if metric == 'exact' else 'functional recovery (test R² ≥ 0.99)'}",
                         fontsize=10, color=INK, loc="left")
            ax.set_yticks(ypos, [LABEL[m] for m in methods], fontsize=9, color=INK)
            ax.tick_params(axis="x", colors=MUTED, labelsize=8)
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color("#cccccc")
    fig.supxlabel("equations recovered (mean of 3 seeds; whiskers = min and max)", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def budget_figure(rows: list[dict], path: Path) -> None:
    """Share of (equation, seed) runs solved exactly within a given number of evaluations."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    budgets = np.logspace(2, 4.2, 200)
    styles = {"gp": (GREY, "-"), "gp+rand20": (GREY, "--"), "gp+nn2": (BLUE, "--"), "gp+nn20": (BLUE, "-")}
    for m, (c, ls) in styles.items():
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        ev = np.array([r["evaluations"] if r["exact"] else np.inf for r in rs])
        share = [(ev <= b).mean() * 100 for b in budgets]
        ax.plot(budgets, share, color=c, linestyle=ls, linewidth=2, label=LABEL[m])
    ax.set_xscale("log")
    ax.set_xlabel("expression evaluations (including scoring the seed candidates)", fontsize=9, color=MUTED)
    ax.set_ylabel("runs solved exactly (%)", fontsize=9, color=MUTED)
    n_eq = len({r["equation"] for r in rows})
    ax.set_title(f"Exact recovery against compute budget ({n_eq} equations × 3 seeds)", fontsize=10, color=INK, loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8.5)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    fig.tight_layout()
    fig.subplots_adjust(right=0.68)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def training_figure(log: Path, path: Path) -> None:
    recs = [json.loads(line) for line in log.read_text().splitlines()]
    step = [r["step"] for r in recs]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, key, title in [(axes[0], "val_loss", "Validation loss (synthetic equations)"),
                           (axes[1], "val_token_acc", "Validation next-token accuracy")]:
        ax.plot(step, [r[key] for r in recs], color=BLUE, linewidth=2)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("training step", fontsize=9, color=MUTED)
        ax.grid(color="#e6e6e6", linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    rows = load(OUT / "benchmark.jsonl")
    all_names = sorted({r["equation"] for r in rows})
    t100, t10 = table(rows, all_names), table(rows, LEGACY10)
    tests = [paired(rows, a, b, metric)
             for a, b in [("gp+nn20", "gp"), ("gp+nn2", "gp"), ("gp+nn20", "gp+rand20"), ("gp+rand20", "gp")]
             for metric in ("exact", "functional")]
    summary = {"all": t100, "legacy10": t10, "paired_tests": tests}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    lines = ["| Method | Exact (100) | Functional (100) | Exact (10) | Functional (10) | Median evaluations to an exact solve |",
             "|---|---|---|---|---|---|"]
    for m in ORDER:
        if m in t100:
            lines.append(f"| {LABEL[m]} | {fmt(t100[m]['exact'])} | {fmt(t100[m]['functional'])} | "
                         f"{fmt(t10[m]['exact'])} | {fmt(t10[m]['functional'])} | {t100[m]['median_evaluations_exact']:,.0f} |")
    lines += ["", "| Comparison | Metric | Difference (equations) | 95% CI | Better / worse | Wilcoxon p |",
              "|---|---|---|---|---|---|"]
    for t in tests:
        p = "–" if t["p_wilcoxon"] is None else f"{t['p_wilcoxon']:.2g}"
        lines.append(f"| {t['a']} vs {t['b']} | {t['metric']} | {t['mean_diff_equations']:+.1f} | "
                     f"[{t['ci95'][0]:+.1f}, {t['ci95'][1]:+.1f}] | {t['a_better']} / {t['b_better']} | {p} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    bar_figure(t100, t10, OUT / "recovery.png")
    budget_figure(rows, OUT / "budget.png")
    if (OUT / "train_log.jsonl").exists():
        training_figure(OUT / "train_log.jsonl", OUT / "training.png")


if __name__ == "__main__":
    main()
