"""Uncertainties, significance tests, mass baselines and the seed ensemble, all
from saved predictions (no training).

* Test-set sampling error: a paired bootstrap over the 2,000 test jets (every
  model scored on the same resample), for each model's seed-mean metric and for
  the difference between two models. Seed spread (the ± in summary.md) and test
  sampling are separate sources of error; this script measures the second.
* DeLong's test for the AUC difference of two seed ensembles of equal size
  (the first n seeds of each, n = the smaller seed count).
* A seed-level rank test (Mann-Whitney U, one-sided, exact): are A's seeds
  better than B's seeds? This is the "every seed beats every seed" check,
  turned into a p-value; with 5 seeds against 5 it cannot go below 1/252.
* Mass baselines that use the class: does the mass head do more than "say the
  class, then that class's median mass"?
* Flip TTA and the seed ensemble. TTA is kept only if it lowers the mean
  validation loss (the checkpoint-selection criterion); the test split plays no
  part in either choice.

Needs results/e2e/runs/*/predictions.npz from infer_all.py. Tuning runs (the
scratch learning-rate sweep) are not in summarize.LABEL and are skipped.

Usage:
    python e2e/stats.py          # writes results/e2e/stats.json and stats.md
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, norm
from sklearn.metrics import roc_auc_score

from finetune import mass_metrics
from summarize import LABEL, SUBSETS, load_runs

R = Path("results/e2e")
DATA = Path(os.environ.get("DATA", "~/ml4sci-data/e2e")).expanduser()
B = 10_000
PAIRS = [("l2vit_finetune-v2", "l2vit_scratch"), ("l2vit_finetune-v2", "l2vit_finetune"),
         ("l2vit_finetune-v2", "softmax_scratch"), ("l2vit_scratch", "softmax_scratch"),
         ("l2vit_finetune", "l2vit_scratch"), ("l2vit_finetune-v2", "l2vit_scratch-long"),
         ("l2vit_scratch-long", "l2vit_scratch"),
         ("l2vit_scratch", "softmax-lcm_scratch"), ("softmax-lcm_scratch", "softmax_scratch"),
         ("l2vit_finetune-v2", "l2vit_finetune-v2-uniform"), ("l2vit_finetune-v2-uniform", "l2vit_scratch"),
         # study 1: leak-free masking (uniform mask, occupied patches weighted in the loss)
         ("l2vit_finetune-v2-uw6", "l2vit_finetune-v2"), ("l2vit_finetune-v2-uw6", "l2vit_finetune-v2-uniform"),
         ("l2vit_finetune-v2-u60w6", "l2vit_finetune-v2"), ("l2vit_finetune-v2-u60w6", "l2vit_finetune-v2-uniform"),
         # study 3: how much unlabelled data the pretraining needs
         ("l2vit_finetune-v2", "l2vit_finetune-v2-n20k"), ("l2vit_finetune-v2", "l2vit_finetune-v2-n6k"),
         ("l2vit_finetune-v2-n6k", "l2vit_scratch"), ("l2vit_finetune-v2-n20k", "l2vit_finetune-v2-n6k"),
         # patch size and model size, both against the 5x5, 1.26M leak-free recipe
         ("l2vit_finetune-p3-u60w6", "l2vit_finetune-v2-u60w6"),
         ("l2vit_finetune-M-u60w6", "l2vit_finetune-v2-u60w6"), ("l2vit_finetune-M-u60w6", "l2vit_scratch-M"),
         ("l2vit_scratch-M", "l2vit_scratch")]


# ------------------------------------------------------------ weighted (bootstrap) metrics

class Boot:
    """Bootstrap resamples of a fixed set of jets, stored as counts: row b gives how
    many times each jet appears in resample b. Metrics are weighted by the counts,
    so every model is scored on exactly the same resamples (a paired bootstrap)."""

    def __init__(self, y: np.ndarray, m: np.ndarray, n: int = B, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.y, self.m, self.N = y.astype(bool), m, len(y)
        self.C = np.stack([np.bincount(rng.integers(0, self.N, self.N), minlength=self.N)
                           for _ in range(n)]).astype(np.float32)

    def auc(self, s: np.ndarray) -> np.ndarray:
        o = np.argsort(s, kind="stable")
        s, pos = s[o], self.y[o]
        Cn, Cp = self.C[:, o] * ~pos, self.C[:, o] * pos
        cn = np.cumsum(Cn, 1)
        start = np.searchsorted(s, s, "left")                  # first index of each value's tie group
        end = np.searchsorted(s, s, "right") - 1
        below = np.where(start > 0, cn[:, np.maximum(start - 1, 0)], 0)
        tied = cn[:, end] - below
        num = (Cp * (below + 0.5 * tied)).sum(1)
        return num / (Cp.sum(1) * Cn.sum(1))

    def acc(self, p: np.ndarray) -> np.ndarray:
        return self.C @ ((p > 0.5) == self.y).astype(np.float32) / self.N

    def mae(self, mass: np.ndarray) -> np.ndarray:
        return self.C @ np.abs(mass - self.m).astype(np.float32) / self.N

    def resolution(self, mass: np.ndarray) -> np.ndarray:
        rel = (mass - self.m) / self.m
        o = np.argsort(rel)
        cum = np.cumsum(self.C[:, o], 1)
        q = lambda f: rel[o][np.minimum((cum < f * self.N).sum(1), self.N - 1)]
        return (q(0.84) - q(0.16)) / 2

    def all(self, p, mass) -> dict[str, np.ndarray]:
        return {"auc": self.auc(p), "acc": self.acc(p), "mae_gev": self.mae(mass), "resolution": self.resolution(mass)}


def ci(a: np.ndarray) -> list[float]:
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


# ------------------------------------------------------------ DeLong

def delong(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> tuple[float, float, float]:
    """AUC difference of two scores on the same jets, its standard error and the two-sided p-value
    (DeLong, DeLong & Clarke-Pearson 1988)."""
    pos, neg = s1[y == 1], s1[y == 0]

    def comps(s):
        sp, sn = s[y == 1], s[y == 0]
        cmp = (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])
        return cmp.mean(1), cmp.mean(0), cmp.mean()
    (v10a, v01a, a1), (v10b, v01b, a2) = comps(s1), comps(s2)
    s10, s01 = np.cov(np.stack([v10a, v10b])), np.cov(np.stack([v01a, v01b]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / len(pos) + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / len(neg)
    se = float(np.sqrt(var))
    d = float(a1 - a2)
    return d, se, float(2 * norm.sf(abs(d) / se)) if se > 0 else 1.0


# ------------------------------------------------------------ main

def val_loss(p, mass, y, m, mu, sd) -> float:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    bce = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    r = np.abs((mass - m) / sd)
    return float(bce + np.mean(np.where(r < 1, 0.5 * r ** 2, r - 0.5)))


def main() -> None:
    t = np.load(DATA / "labelled_targets.npz")
    Y, M = t["Y"].astype(int), t["m"].astype(np.float64)
    splits = json.loads((R / "splits.json").read_text())
    runs = load_runs()
    preds = {}                                   # (key, subset) -> list of per-seed npz
    for k, rs in runs.items():
        if k[0] not in LABEL:                    # tuning runs
            continue
        preds[k] = [dict(np.load(r["dir"] / "predictions.npz")) | {"norm": r["mass_norm"]}
                    for r in sorted(rs, key=lambda r: r["name"])]
    any_p = next(iter(preds.values()))[0]
    vi, ti = any_p["val_index"], any_p["test_index"]
    yv, mv, yt, mt = Y[vi], M[vi], Y[ti], M[ti]
    out = {}

    # 1. flip TTA: decided on validation loss, all models and label fractions pooled
    gain = []
    for k, ps in preds.items():
        for p in ps:
            mu, sd = p["norm"]
            plain = val_loss(p["val_p"][0], p["val_mass"][0], yv, mv, mu, sd)
            tta = val_loss(p["val_p"].mean(0), p["val_mass"].mean(0), yv, mv, mu, sd)
            gain.append(plain - tta)
    use_tta = bool(np.mean(gain) > 0)
    out["tta"] = {"rule": f"keep TTA if it lowers the mean validation loss over all {len(gain)} runs",
                  "mean_val_loss_drop": float(np.mean(gain)), "runs_improved": int(np.sum(np.array(gain) > 0)),
                  "runs": len(gain), "used": use_tta}
    pick = (lambda a: a.mean(0)) if use_tta else (lambda a: a[0])

    # 2. per model: single-model seed mean (plain, as in summary.md), with TTA, and the seed ensemble
    bt = Boot(yt, mt)
    boots, table = {}, {}
    for (k, sub), ps in sorted(preds.items(), key=lambda kv: (list(LABEL).index(kv[0][0]), -SUBSETS[kv[0][1]])):
        row = {}
        for name, f in [("single", lambda a: a[0]), ("single_tta", lambda a: a.mean(0))]:
            per = [{"auc": roc_auc_score(yt, f(p["test_p"])), "acc": float(((f(p["test_p"]) > 0.5) == yt).mean()),
                    **mass_metrics(f(p["test_mass"]), mt)} for p in ps]
            row[name] = {m: float(np.mean([q[m] for q in per])) for m in per[0]}
            row[name + "_val"] = {
                m: float(np.mean([q[m] for q in [{"auc": roc_auc_score(yv, f(p["val_p"])),
                                                   **mass_metrics(f(p["val_mass"]), mv)} for p in ps]]))
                for m in ("auc", "mae_gev")}
        ep, em = np.mean([pick(p["test_p"]) for p in ps], 0), np.mean([pick(p["test_mass"]) for p in ps], 0)
        evp, evm = np.mean([pick(p["val_p"]) for p in ps], 0), np.mean([pick(p["val_mass"]) for p in ps], 0)
        row["ensemble"] = {"auc": float(roc_auc_score(yt, ep)), "acc": float(((ep > 0.5) == yt).mean()),
                           **mass_metrics(em, mt), "seeds": len(ps)}
        row["ensemble_val"] = {"auc": float(roc_auc_score(yv, evp)), **mass_metrics(evm, mv)}
        # test-sampling CI of the single-model seed mean (plain predictions, as reported)
        b = {m: np.mean([bt.all(p["test_p"][0], p["test_mass"][0])[m] for p in ps], 0)
             for m in ("auc", "acc", "mae_gev", "resolution")}
        boots[(k, sub)] = b
        row["single_ci95"] = {m: ci(v) for m, v in b.items()}
        row["_ens"] = (ep, em)
        row["_seeds"] = [(pick(p["test_p"]), pick(p["test_mass"])) for p in ps]
        row["_per_seed"] = {"auc": [roc_auc_score(yt, p["test_p"][0]) for p in ps],
                            "mae_gev": [mass_metrics(p["test_mass"][0], mt)["mae_gev"] for p in ps]}
        table[(k, sub)] = row

    # 3. paired differences (seed means; test-sampling bootstrap) and DeLong on the ensembles
    diffs = []
    for a, c in PAIRS:
        for sub in SUBSETS:
            if (a, sub) not in boots or (c, sub) not in boots:
                continue
            d = {}
            for m in ("auc", "acc", "mae_gev", "resolution"):
                x = boots[(a, sub)][m] - boots[(c, sub)][m]
                better = x > 0 if m in ("auc", "acc") else x < 0
                d[m] = {"diff": float(table[(a, sub)]["single"][m] - table[(c, sub)]["single"][m]),
                        "ci95": ci(x), "p_not_better": float(1 - better.mean())}
            n = min(len(table[(a, sub)]["_seeds"]), len(table[(c, sub)]["_seeds"]))
            ea, ec = (np.mean([q[0] for q in table[(x, sub)]["_seeds"][:n]], 0) for x in (a, c))
            dl = delong(yt, ea, ec)
            d["delong_ensemble_auc"] = {"diff": dl[0], "se": dl[1], "p": dl[2], "seeds_each": n}
            sa, sc = table[(a, sub)]["_per_seed"], table[(c, sub)]["_per_seed"]
            d["seed_rank"] = {
                "seeds": [len(sa["auc"]), len(sc["auc"])],
                "auc": {"pairs_a_better": int(sum(x > y for x in sa["auc"] for y in sc["auc"])),
                        "p": float(mannwhitneyu(sa["auc"], sc["auc"], alternative="greater", method="exact").pvalue)},
                "mae_gev": {"pairs_a_better": int(sum(x < y for x in sa["mae_gev"] for y in sc["mae_gev"])),
                            "p": float(mannwhitneyu(sa["mae_gev"], sc["mae_gev"], alternative="less", method="exact").pvalue)}}
            diffs.append({"a": a, "b": c, "labels": SUBSETS[sub], **d})
    out["differences"] = diffs

    # 4. mass baselines that use the class
    tr = np.array(splits["train"])
    med = {c: float(np.median(M[tr][Y[tr] == c])) for c in (0, 1)}
    v2 = table.get(("l2vit_finetune-v2", "train"))
    ens_p, ens_m = v2["_ens"]
    base = {"constant_train_median": np.full_like(mt, np.median(M[tr])),
            "class_median_true_class": np.where(yt == 1, med[1], med[0]),
            "class_median_predicted_class": np.where(ens_p > 0.5, med[1], med[0])}
    mb = {k: mass_metrics(v, mt) for k, v in base.items()}
    within = {}
    for c in (0, 1):
        s = yt == c
        within[f"Y={c}"] = {
            "jets": int(s.sum()), "class_median_gev": med[c],
            "class_median_mae": float(np.mean(np.abs(med[c] - mt[s]))),
            **{f"{k}_mae": float(np.mean([np.mean(np.abs(p["test_mass"][0][s] - mt[s])) for p in preds[(k, "train")]]))
               for k in ("l2vit_finetune-v2", "l2vit_scratch")},
            **{f"{k}_r2": float(np.mean([mass_metrics(p["test_mass"][0][s], mt[s])["r2"] for p in preds[(k, "train")]]))
               for k in ("l2vit_finetune-v2", "l2vit_scratch")}}
    out["mass_baselines"] = {"train_class_medians_gev": med, "overall": mb, "within_class": within}
    out["models"] = {f"{k}|{SUBSETS[s]}": {kk: vv for kk, vv in r.items() if not kk.startswith("_")}
                     | {"per_seed_test": {m: [float(x) for x in v] for m, v in r["_per_seed"].items()}}
                     for (k, s), r in table.items()}
    (R / "stats.json").write_text(json.dumps(out, indent=2))
    write_md(out, table)


SHORT = {"l2vit_finetune-v2": "v2 fine-tuned", "l2vit_finetune": "v1 fine-tuned",
         "l2vit_scratch": "L²ViT scratch", "softmax_scratch": "softmax scratch",
         "l2vit_scratch-long": "L²ViT scratch, 60 ep.", "softmax-lcm_scratch": "softmax + LCM scratch",
         "l2vit_finetune-v2-uniform": "v2 uniform-mask fine-tuned",
         "l2vit_finetune-v2-uw6": "v2 uniform + occ. weight 6", "l2vit_finetune-v2-u60w6": "v2 uniform 0.6 + occ. weight 6",
         "l2vit_finetune-v2-n20k": "v2, 20k unlabelled jets", "l2vit_finetune-v2-n6k": "v2, 6k unlabelled jets",
         "l2vit_finetune-p3-u60w6": "3×3 patches, u0.6 + w6", "l2vit_scratch-M": "L²ViT-M scratch",
         "l2vit_finetune-M-u60w6": "L²ViT-M, u0.6 + w6"}


def fp(p: float) -> str:
    """Bootstrap p-values resolve 1e-4 (10,000 resamples), so small ones are shown as a bound."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def write_md(out, table) -> None:
    L = ["## Test-set uncertainty (paired bootstrap over the 2,000 test jets, 10,000 resamples)", "",
         "Seed-mean of single models, plain predictions (the numbers in summary.md), with the 95% interval "
         "from test-set sampling alone.", "",
         "| Model | Labels | Seeds | ROC AUC [95% CI] | Mass MAE, GeV [95% CI] |", "|---|---|---|---|---|"]
    for (k, s), r in table.items():
        a, m = r["single"], r["single_ci95"]
        L.append(f"| {LABEL[k]} | {SUBSETS[s]}% | {r['ensemble']['seeds']} | {a['auc']:.4f} [{m['auc'][0]:.4f}, {m['auc'][1]:.4f}] | "
                 f"{a['mae_gev']:.2f} [{m['mae_gev'][0]:.2f}, {m['mae_gev'][1]:.2f}] |")
    L += ["", "## Paired differences (A − B, seed means)", "",
          "`p` is the fraction of bootstrap resamples in which A is not better than B. DeLong compares two "
          "seed ensembles of equal size (the first n seeds of each). Seeds: how many of the seed pairs A wins, "
          "and the one-sided exact Mann-Whitney p over seeds.", "",
          "| A vs B | Labels | ΔAUC [95% CI], p | ΔMAE GeV [95% CI], p | DeLong ΔAUC (n-seed ensembles), p | "
          "Seeds: AUC wins, p | Seeds: MAE wins, p |",
          "|---|---|---|---|---|---|---|"]
    for d in out["differences"]:
        a, m, dl, sr = d["auc"], d["mae_gev"], d["delong_ensemble_auc"], d["seed_rank"]
        L.append(f"| {SHORT[d['a']]} vs {SHORT[d['b']]} | {d['labels']}% | "
                 f"{a['diff']:+.4f} [{a['ci95'][0]:+.4f}, {a['ci95'][1]:+.4f}], {fp(a['p_not_better'])} | "
                 f"{m['diff']:+.2f} [{m['ci95'][0]:+.2f}, {m['ci95'][1]:+.2f}], {fp(m['p_not_better'])} | "
                 f"{dl['diff']:+.4f} ± {dl['se']:.4f} (n={dl['seeds_each']}), {fp(dl['p'])} | "
                 f"{sr['auc']['pairs_a_better']}/{np.prod(sr['seeds'])}, {sr['auc']['p']:.3f} | "
                 f"{sr['mae_gev']['pairs_a_better']}/{np.prod(sr['seeds'])}, {sr['mae_gev']['p']:.3f} |")
    t = out["tta"]
    L += ["", "## Flip TTA and the seed ensemble", "",
          f"TTA lowered the validation loss in {t['runs_improved']} of {t['runs']} runs (mean drop "
          f"{t['mean_val_loss_drop']:.4f}); used in the ensemble: {'yes' if t['used'] else 'no'}.", "",
          "| Model | Labels | Seeds | Single (seed mean) AUC / MAE | Single + TTA AUC / MAE | Seed ensemble AUC / acc / MAE / res. / R² |",
          "|---|---|---|---|---|---|"]
    for (k, s), r in table.items():
        a, b, e = r["single"], r["single_tta"], r["ensemble"]
        L.append(f"| {LABEL[k]} | {SUBSETS[s]}% | {e['seeds']} | {a['auc']:.4f} / {a['mae_gev']:.2f} | {b['auc']:.4f} / {b['mae_gev']:.2f} | "
                 f"{e['auc']:.4f} / {e['acc']:.3f} / {e['mae_gev']:.2f} / {e['resolution']:.3f} / {e['r2']:.3f} |")
    mb = out["mass_baselines"]
    L += ["", "## Mass baselines that use the class (test split)", "",
          f"Training-split median mass: Y=0 {mb['train_class_medians_gev'][0]:.1f} GeV, "
          f"Y=1 {mb['train_class_medians_gev'][1]:.1f} GeV.", "",
          "| Predictor | MAE (GeV) | Resolution | R² |", "|---|---|---|---|"]
    for k, v in mb["overall"].items():
        L.append(f"| {k.replace('_', ' ')} | {v['mae_gev']:.2f} | {v['resolution']:.3f} | {v['r2']:.3f} |")
    L += ["", "| Class | Jets | Class median, MAE | Scratch MAE / R² | v2 MAE / R² |", "|---|---|---|---|---|"]
    for c, v in mb["within_class"].items():
        L.append(f"| {c} | {v['jets']} | {v['class_median_mae']:.2f} | "
                 f"{v['l2vit_scratch_mae']:.2f} / {v['l2vit_scratch_r2']:.3f} | "
                 f"{v['l2vit_finetune-v2_mae']:.2f} / {v['l2vit_finetune-v2_r2']:.3f} |")
    (R / "stats.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
