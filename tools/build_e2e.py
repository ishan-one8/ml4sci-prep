"""Builds notebooks/e2e_test_2h.ipynb from the cells below.

The notebook explains the approach, looks at the data, and reports every
result. Training runs as scripts in e2e/ (run_all.sh); the notebook reads
their outputs and re-checks the released weights on the test split.
"""

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# E2E Specific Task 2h: linear attention vision transformers for end-to-end mass regression and classification

**Task.** Train a linear-scale attention vision transformer. Fine-tune it with a low learning rate on the labelled
jets for classification, with a regression head as well, and compare it with the same model trained from scratch.
Train on 80% of the labelled jets and evaluate on the other 20%, without overfitting the test split.

**What this notebook shows**

1. The data: 60,000 unlabelled and 10,000 labelled jet images (125 × 125 pixels, 8 channels), the jet mass target,
   and the checks done before training (lossless caching, duplicates, overlap between the two files).
2. The model: an isotropic L²ViT. Local window attention and linear global attention alternate, so the cost grows
   linearly with the number of tokens. A softmax ViT on the same scaffold is the control.
3. Self-supervised pretraining on the unlabelled jets (masked image modelling with energy-aware masking), with two
   pretext targets: the hidden pixels (v1), which turned out to teach almost nothing, and the energy of each hidden
   patch (v2), which works.
4. Fine-tuning against training from scratch, on all labelled training jets and on 25% and 10% of them,
   with 3 seeds each (5 for the two headline rows), plus checks that the scratch baseline is not under-trained.
5. The released weights, re-evaluated here on the test split.

**Protocol.** The 20% test split is fixed and stratified. 10% of the training 80% is a validation split: every
model choice (checkpoint, which seed's weights to release) is made on it, and each model sees the test split once,
at the end of its run.
""")

code(r"""
import json, os, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display

sys.path.insert(0, str(Path("../e2e").resolve()))
from data import preprocess
from model import Backbone, JetModel, MIMModel, n_params
from predict import load, predict
from finetune import mass_metrics
from pretrain import energy_mask
from sklearn.metrics import roc_auc_score

DATA = Path(os.environ.get("DATA", "~/ml4sci-data/e2e")).expanduser()
RES = Path("../results/e2e")
W = Path("../weights")
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
splits = json.loads((RES / "splits.json").read_text())
report = json.loads((RES / "data_report.json").read_text())
t = np.load(DATA / "labelled_targets.npz")
X = np.load(DATA / "labelled_u8.npy", mmap_mode="r")
print("device", device, "| labelled", X.shape, "| splits", {k: len(v) for k, v in splits.items()})
""")

md(r"""
## 1. Data

Every pixel is an integer between 0 and 255 stored as float32, so the images are cached as uint8 (checked chunk by
chunk; nothing is rounded). The labelled file on CERNBox has the class `Y` but no mass; the NERSC copy of the same
file also has the jet mass `m` and `pT`. Its jets and labels are identical, so `m` is taken from it.
""")

code(r"""
print(json.dumps(report, indent=1))
""")

code(r"""
y, m = t["Y"].astype(int), t["m"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
for c, col in [(0, "#9c9c9c"), (1, "#257de0")]:
    axes[0].hist(m[y == c], bins=60, histtype="step", linewidth=2, color=col, label=f"Y = {c} ({(y == c).sum()} jets)")
axes[0].set_xlabel("jet mass m (GeV)"); axes[0].legend(frameon=False); axes[0].set_title("Mass by class", loc="left")
axes[1].hist(t["pT"], bins=60, color="#9c9c9c"); axes[1].set_xlabel("jet pT (GeV)"); axes[1].set_title("Jet pT", loc="left")
for ax in axes: ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.show()
print(f"median mass: Y=0 {np.median(m[y == 0]):.0f} GeV, Y=1 {np.median(m[y == 1]):.0f} GeV; "
      f"fraction of zero pixels {np.mean(X[:500] == 0):.3f}")
""")

code(r"""
# mean image of each class, per channel (log scale, as the model sees it)
mean = {c: preprocess(torch.from_numpy(np.array(X[np.where(y == c)[0][:1000]]))).mean(0) for c in (0, 1)}
fig, axes = plt.subplots(2, 8, figsize=(16, 4.4))
for r, c in enumerate((0, 1)):
    for ch in range(8):
        axes[r, ch].imshow(mean[c][ch], cmap="viridis"); axes[r, ch].axis("off")
        axes[r, ch].set_title(f"Y={c}, channel {ch}", fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
## 2. Model

**Why linear attention.** 125 × 125 images in 5 × 5 patches give 625 tokens. Softmax attention compares every token
with every other, so its cost and memory grow with the square of the token count, and finer patches (more
substructure) quickly become unaffordable. Linear attention replaces softmax(QKᵀ)V with
φ(Q)(φ(K)ᵀV) / (φ(Q)Σφ(K)), with φ = ReLU. Multiplying φ(K)ᵀV first gives a small d × d matrix, so the cost
is linear in the number of tokens.

**L²ViT.** Linear attention alone is weak at local detail, because ReLU kernels spread attention thinly. L²ViT
(Zheng et al., 2025) alternates two blocks:

- **LWA**, local window attention: softmax attention inside 5 × 5 token windows (linear in the image size, sharp locally);
- **LGA**, linear global attention, followed by a **local concentration module** (two 7 × 7 depthwise
  convolutions) that sharpens the spread-out global attention.

Every block starts with a 3 × 3 depthwise convolution as the position encoding, so the model has no fixed-size
position table. The model is isotropic (625 tokens at width 128 throughout, 6 blocks). The first control replaces
every attention layer with global softmax attention and drops the LCM. A second control, softmax + LCM, keeps the LCM
where L²ViT has it, so it differs from L²ViT only in the attention (both 1.28M parameters).

**Heads.** Mean-pooled tokens feed a classification head (one logit) and a regression head (an MLP for the mass,
standardised with the training subset's mean and standard deviation). The loss is BCE + Huber.
""")

code(r"""
for kind in ("l2vit", "softmax"):
    print(f"{kind:8s} {n_params(JetModel(Backbone(kind))) / 1e6:.2f}M parameters")
print(Backbone("l2vit").blocks[:2])
""")

md(r"""
**Cost.** Two blocks, forward and backward, against the number of tokens (same width, batch 16). At 625 tokens the
two are close; from about 1,200 tokens softmax attention costs several times more, and at 3,025 tokens it no longer
fits in the 16 GB of unified memory (6 s per jet while swapping) while L²ViT still takes 12 ms.
""")

code(r"""
display(Image(RES / "cost.png"))
""")

md(r"""
## 3. Self-supervised pretraining

SimMIM-style masked image modelling on the unlabelled jets. Hidden patches are replaced by a learned mask token,
inside the token grid, so window attention and the convolutions still see a full image; a linear decoder predicts a
target for each hidden patch from the encoder output.

98.8% of pixels are empty, so uniform masking would mostly ask the model to predict zeros. The mask is
energy-aware instead: each patch with any deposit is hidden with probability 0.6, each empty patch with probability
0.1. Unlabelled jets that also appear in the labelled file are removed before pretraining.

Two pretext targets were trained, 12 epochs each:

- **v1, pixels:** the 5 × 5 × 8 pixels of each hidden patch, L1 loss.
- **v2, patch energy:** log(1 + energy) summed over each hidden patch, per channel (8 numbers), MSE loss.

A pretraining loss means little on its own, so each curve is read against predictors that ignore the visible
context (`e2e/mim_baselines.py`, on the same held-out jets). v1 ends only 9% below predicting empty pixels
everywhere: an occupied patch holds about 5 hits in its 200 pixels, so for L1 the near-optimal answer is zero, and
v1 first gets below that line after 7 epochs. v2 is below every trivial predictor after a quarter of an epoch and
ends 26% below the mean of the visible neighbouring patches.
""")

code(r"""
display(Image(RES / "pretrain.png"))
base = json.loads((RES / "mim_baselines.json").read_text())
for src in ("pretrain", "pretrain_v2"):
    cfg = json.loads((RES / f"{src}/config.json").read_text())
    final = json.loads((RES / f"{src}/log.json").read_text())[-1]["val_l1"]
    print(src, {k: cfg.get(k, "pixels") for k in ("target", "epochs", "lr", "batch", "p_signal", "p_empty", "steps")},
          f"final held-out loss {final:.5f}")
print({k: round(v, 5) if isinstance(v, float) else v for k, v in base.items()})
""")

md(r"""
**Does the mask give the answer away?** The energy-aware mask hides occupied patches six times as often as empty
ones, so the mask is itself a rough map of where the energy is. Two controls test this: a model that sees only the
mask (an all-zero image), and pretraining with uniform masking (every patch hidden with probability 0.36), scored on
the same energy-aware validation masks.
""")

code(r"""
rows = [("Predict zero everywhere", base["energy_zero"]),
        ("Mean of the visible neighbouring patches", base["energy_neighbour_mean"])]
for src, name in [("pretrain_v2_maskonly", "Mask only (encoder sees zeros)"),
                  ("pretrain_v2_uniform", "Uniform masking"),
                  ("pretrain_v2", "Energy-aware masking (v2)")]:
    last = json.loads((RES / f"{src}/log.json").read_text())[-1]
    rows.append((name, last.get("val_energy_mask", last["val_l1"])))
display(Markdown("| Predictor | Held-out MSE, energy-aware masks |\n|---|---|\n"
                 + "\n".join(f"| {n} | {v:.4f} |" for n, v in rows)))
""")

md(r"""
The mask does leak: without a single pixel, the mask-only model beats the neighbour average, and about three
quarters of v2's fall from predicting zero can be reached from the mask alone. The jets still add to it (v2 ends 17%
below mask-only), and section 5 shows the fine-tuning gain does not depend on the leak.
""")

code(r"""
# one held-out labelled jet: original, what the model sees, and its reconstruction (channel with most energy)
mim = MIMModel(Backbone("l2vit")).to(device)
mim.load_state_dict(torch.load(RES / "pretrain/mim_model.pt", map_location=device))
mim.eval()
i = splits["test"][0]
x = preprocess(torch.from_numpy(np.array(X[i:i + 1])).to(device))
mask = energy_mask(x, 0.6, 0.1, torch.Generator(device=device).manual_seed(0))
with torch.no_grad():
    tokens = mim.backbone(x, mask)
    rec = mim.decoder(tokens)                      # (1, 625, 5*5*8)
rec = torch.nn.functional.fold(rec.transpose(1, 2), 125, 5, stride=5)[0].cpu()
ch = int(x[0].sum((1, 2)).argmax())
shown = x[0].clone().cpu()
mpix = mask.reshape(1, 1, 25, 25).float().repeat_interleave(5, 2).repeat_interleave(5, 3)[0, 0].cpu().bool()
shown[:, mpix] = float("nan")
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, img, title in zip(axes, [x[0, ch].cpu(), shown[ch], torch.where(mpix, rec[ch], x[0, ch].cpu())],
                          ["jet (channel %d)" % ch, "input: hidden patches blank", "v1: hidden pixels reconstructed"]):
    ax.imshow(img, cmap="viridis", vmin=0, vmax=float(x[0, ch].max())); ax.set_title(title, fontsize=9); ax.axis("off")
plt.tight_layout(); plt.show()
""")

code(r"""
# the same jet and mask for v2: energy per patch, summed over channels, true against predicted for hidden patches
mim2 = MIMModel(Backbone("l2vit"), target="energy").to(device)
mim2.load_state_dict(torch.load(RES / "pretrain_v2/mim_model.pt", map_location=device))
mim2.eval()
with torch.no_grad():
    true_e = mim2.targets(x)[0].sum(-1).reshape(25, 25).cpu()
    pred_e = mim2.decoder(mim2.backbone(x, mask))[0].float().sum(-1).reshape(25, 25).cpu()
hid = mask.reshape(25, 25).cpu()
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
vmax = float(true_e.max())
for ax, img, title in zip(axes, [true_e, torch.where(hid, float("nan"), true_e), torch.where(hid, pred_e, true_e)],
                          ["patch energy (all channels)", "input: hidden patches blank", "v2: hidden patches predicted"]):
    ax.imshow(img, cmap="viridis", vmin=0, vmax=vmax); ax.set_title(title, fontsize=9); ax.axis("off")
plt.tight_layout(); plt.show()
""")

md(r"""
## 4. Fine-tuning against training from scratch

Both start from the same architecture and the same training jets, batches and augmentation (random flips in η and φ).

- **Scratch:** all weights random, learning rate 1e-3.
- **Fine-tuned:** the backbone starts from the pretrained weights (v1 or v2) and trains with a low learning rate,
  1e-4; the two new heads use 1e-3.

AdamW (weight decay 0.05), cosine schedule with 5% warm-up, about 30 epochs (at least 450 steps). The checkpoint with
the lowest validation loss is kept. Mean ± standard deviation over the seeds (5 for scratch and v2 with all labels,
3 otherwise), on the 20% test split:
""")

code(r"""
display(Markdown((RES / "summary.md").read_text()))
""")

code(r"""
display(Image(RES / "roc_mass.png"))
""")

code(r"""
# validation curves of the full-data runs (seed 0)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
for name, col in [("l2vit_scratch", "#f47230"), ("l2vit_finetune", "#9cc3ee"), ("l2vit_finetune-v2", "#257de0"),
                  ("softmax_scratch", "#9c9c9c")]:
    f = RES / f"runs/{name}_train_s0/log.json"
    if f.exists():
        log = json.loads(f.read_text())
        axes[0].plot([r["step"] for r in log], [r["auc"] for r in log], color=col, linewidth=2, label=name)
        axes[1].plot([r["step"] for r in log], [r["mae_gev"] for r in log], color=col, linewidth=2, label=name)
axes[0].set_title("validation AUC", loc="left"); axes[1].set_title("validation mass MAE (GeV)", loc="left")
for ax in axes: ax.set_xlabel("step"); ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False); plt.tight_layout(); plt.show()
""")

md(r"""
## 5. Label efficiency

The same comparison with 25% and 10% of the labelled training jets (nested subsets, same validation and test
splits). This is where pretraining on unlabelled jets is expected to matter most.
""")

code(r"""
summ = json.loads((RES / "summary.json").read_text())
rows = []
for sub, pct in [("train_10", "10%"), ("train_25", "25%"), ("train", "100%")]:
    cells_ = [pct]
    for key in ("l2vit_scratch", "l2vit_finetune", "l2vit_finetune-v2", "l2vit_finetune-v2-uniform"):
        r = summ.get(f"{key}/{sub}")
        cells_.append(f"{np.mean(r['auc']):.4f} / {np.mean(r['mae_gev']):.2f}" if r else "–")
    rows.append("| " + " | ".join(cells_) + " |")
display(Markdown("| Labels | Scratch (AUC / MAE GeV) | v1 pretrained | v2 pretrained | v2, uniform masking |\n|---|---|---|---|---|\n" + "\n".join(rows)))
""")

code(r"""
display(Image(RES / "label_efficiency.png"))
""")

md(r"""
## 6. Released weights

For each model the released weights are the seed with the lowest **validation** loss (never chosen on the test
split). `e2e/predict.py` runs them on any HDF5 file with a `jet` array, which is how they can be checked on an
independent sample. Here they are re-evaluated on the test split and compared with what the training run recorded.
""")

code(r"""
test = np.array(splits["test"])
jets = X[test]
for f in sorted(W.glob("*.pt")):
    if f.name.startswith("pretrained_backbone"):
        continue
    model, mu, sd = load(f, device)
    p, mass = predict([(model, mu, sd)], jets, device)
    mm = mass_metrics(mass, t["m"][test])
    meta = json.loads(f.with_suffix(".json").read_text())
    print(f"{f.name:22s} acc {((p > 0.5) == t['Y'][test]).mean():.4f}  AUC {roc_auc_score(t['Y'][test], p):.4f}  "
          f"mass MAE {mm['mae_gev']:.2f} GeV  resolution {mm['resolution']:.3f}   "
          f"(run {meta['run']}: AUC {meta['test']['auc']:.4f}, MAE {meta['test']['mae_gev']:.2f})")
""")

md(r"""
## 7. Is the gain real? Test-set uncertainty and baselines

The ± above is the spread over seeds. The test split itself is a sample of 2,000 jets, which adds its own error.
`e2e/stats.py` measures it from the saved predictions with a **paired bootstrap** (10,000 resamples of the test
jets, every model scored on the same resample), compares seed ensembles of equal size with **DeLong's test**,
and turns "every seed beats every seed" into a p-value with a one-sided exact **Mann-Whitney test over seeds**.

It also asks whether the mass head does more than the obvious shortcut: say the class, then that class's median
training mass.
""")

code(r"""
txt_stats = (RES / "stats.md").read_text()
display(Markdown(txt_stats.split("## Flip TTA")[0].replace("## ", "#### ")
                 + "#### Mass baselines" + (RES / "stats.md").read_text().split("## Mass baselines")[1].split("\n", 1)[1]))
""")

md(r"""
### Is the scratch baseline under-trained?

A pretraining gain means little if the model it is compared with was not given a fair chance. Two checks, both
decided on the validation split (`e2e/run_tier2.sh`):

- **Learning rate.** Scratch was rerun at half and double its learning rate (seed 0). 1e-3, the value used
  throughout, has the lowest validation loss of the three, so it was kept.
- **Schedule length.** Scratch was rerun for 60 epochs instead of 30, at that learning rate, with 3 seeds.

Two more seeds (3 and 4) were also added to both headline rows, so they compare 5 seeds with 5.
""")

code(r"""
sweep = json.loads((RES / "scratch_lr_sweep.json").read_text())
print("validation loss by scratch learning rate (seed 0):",
      {k: round(v, 4) for k, v in sweep["val_loss"].items()}, "-> chosen:", sweep["chosen"])
rows = [l for l in (RES / "summary.md").read_text().splitlines()[:2]] + [
    l for l in (RES / "summary.md").read_text().splitlines()
    if l.startswith(("| L²ViT, from scratch |", "| L²ViT, from scratch, 60", "| L²ViT, pretrained (v2")) and "| 100% |" in l]
display(Markdown("\n".join(rows)))
pairs = [l for l in txt_stats.splitlines() if "60 ep." in l]
display(Markdown("\n".join(txt_stats.split("## Paired differences")[1].split("\n")[4:6] + pairs)))
""")

md(r"""
## 8. Flip TTA and a seed ensemble

Two standard inference-time additions, reported **next to** the single-model numbers, not instead of them.
Averaging the four training flips (TTA) was kept only because it lowered the validation loss; the ensemble averages
all seeds of each setting. The ensemble's weights are in `weights/ensemble_v2/`; `predict.py` takes several
`--weights` and `--tta`. Below, `predict.py` itself rebuilds the v2 ensemble's test numbers from those files.
""")

code(r"""
st = json.loads((RES / "stats.json").read_text())
print("TTA:", st["tta"])
txt = (RES / "stats.md").read_text()
display(Markdown(txt.split("## Flip TTA and the seed ensemble")[1].split("## Mass baselines")[0]))
ens = [load(f, device) for f in sorted((W / "ensemble_v2").glob("*.pt"))]
p, mass = predict(ens, jets, device, tta=True)
mm = mass_metrics(mass, t["m"][test])
print(f"v2 ensemble via predict.py: acc {((p > 0.5) == t['Y'][test]).mean():.4f}  AUC {roc_auc_score(t['Y'][test], p):.4f}  "
      f"MAE {mm['mae_gev']:.2f} GeV  resolution {mm['resolution']:.3f}  R² {mm['r2']:.3f}")
""")

md(r"""
## 9. Discussion

- **Pretraining with the right target helps at every label fraction.** With all labels, fine-tuning from the v2
  backbone lowers the mass MAE from 17.96 to 16.63 GeV and raises the AUC from 0.956 to 0.964 (5 seeds each).
  At every fraction, each v2 seed beats each scratch seed on both AUC and mass MAE.
- **The baseline was given a fair chance.** Scratch's learning rate was the best of three on validation, and
  doubling its schedule to 60 epochs moved it by +0.001 AUC and −0.17 GeV, neither significant. v2 still beats
  the 60-epoch scratch model by +0.007 AUC and −1.16 GeV.
- **It saves labels.** With 25% of the labels, v2 matches the scratch model trained on all of them in AUC and
  accuracy; with 10% it scores about what scratch does with 25%.
- **The pretext target decides whether pretraining helps.** v1 (pixels) used the same data, architecture, masking
  and schedule and gave nothing: on images this sparse, predicting empty pixels is almost optimal for L1, so its
  falling loss curve was mostly the model learning to output zeros. Reading the loss against trivial predictors
  exposed this, and pointed to the dense patch-energy target. v2 was designed after the v1 results were known, from
  that diagnostic on unlabelled jets alone, and run once with every other setting unchanged.
- **The target, not the mask, drives the pretraining gain.** Uniform masking, where the mask holds no information
  about the jet, gives the same gain with all labels (AUC 0.963, MAE 16.54 GeV); energy-aware masking is ahead only
  with 10% of the labels (+0.004 AUC, −0.57 GeV).
- **Linear attention matches softmax at the same size, and costs far less.** L²ViT's mass advantage over the plain
  softmax ViT comes from the LCM: softmax + LCM reaches 17.83 GeV, and against it L²ViT shows no significant
  difference on either metric. The case for linear attention is cost: 3.7 times faster at 2,025 tokens, and softmax
  does not fit in 16 GB from 3,025 tokens.
- **Limitations.** Three seeds for most settings and one pretraining run per setting; the fine-tuning recipe was not tuned
  for v2; the mass response is pulled towards the mean of the training masses. The README lists the next steps.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/e2e_test_2h.ipynb")
print("wrote notebooks/e2e_test_2h.ipynb")
