"""Builds notebooks/deeplense_common_test_1.ipynb from the cells below."""

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# DeepLense Common Test I: multi-class classification of strong lensing images

**Task.** Classify simulated strong gravitational lensing images into three classes:
`no` (no substructure), `sphere` (subhalo substructure) and `vort` (vortex substructure).
The metric is the ROC curve and its AUC (one-vs-rest, one per class).

**Strategy in short**

1. **Data.** 30,000 training and 7,500 validation images, each 1×150×150 and min-max normalized.
   As the task asks, the training set is split 90:10 into train and validation; the validation set is used to pick the best epoch.
   The official `val` folder is never used for any decision. It is kept as a held-out **test set** and reported at the end.
2. **Augmentation from the physics.** Whether a lens has substructure does not depend on how the image is oriented on the sky.
   Rotating the image by 90°, 180° or 270°, or flipping it, gives an equally valid lens of the same class
   (the 8 symmetries of the square, the dihedral group D4). These are the only augmentations used.
   No colour or contrast changes, because pixel intensities carry the physical signal.
3. **Model.** ResNet-18 pretrained on ImageNet, with the first convolution changed to take 1 channel
   (initialized from the mean of the RGB filters) and a 3-class head. The substructure signal is small and local,
   which suits residual CNNs. Pretraining speeds up convergence even though the images are not natural images.
4. **Training.** AdamW, one-cycle learning-rate schedule, light label smoothing, 20 epochs.
   The checkpoint with the best validation macro AUC is kept.
5. **Evaluation.** ROC curves and AUC per class plus the macro average, a confusion matrix,
   and test-time augmentation (averaging predictions over the 8 D4 transforms).
""")

code(r"""
import os, time, json, random
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DATA = Path(os.environ.get("DEEPLENSE_DATA", Path.home() / "ml4sci-data/deeplense-common/dataset"))
OUT = Path("../results/common_test_1"); OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["no", "sphere", "vort"]
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print("torch", torch.__version__, "| device", device)
""")

md("## 1. Load the data\nEach `.npy` file is one image of shape (1, 150, 150), stored as float64 in [0, 1]. Everything is loaded once and cached as float16 (enough precision for [0, 1] data, and half the memory).")

code(r"""
def load_split(split):
    cache = DATA.parent / f"{split}_f16.npz"
    if cache.exists():
        z = np.load(cache)
        return z["x"], z["y"]
    xs, ys = [], []
    for label, cls in enumerate(CLASSES):
        files = sorted((DATA / split / cls).glob("*.npy"), key=lambda p: int(p.stem))
        for f in files:
            xs.append(np.load(f, allow_pickle=False).astype(np.float16))
            ys.append(label)
    x, y = np.stack(xs), np.array(ys, dtype=np.int64)
    np.savez(cache, x=x, y=y)
    return x, y

t = time.time()
x_all, y_all = load_split("train")
x_test, y_test = load_split("val")
print(f"loaded in {time.time()-t:.0f}s | train {x_all.shape} | held-out test {x_test.shape}")
print("class counts (train):", np.bincount(y_all), "| (test):", np.bincount(y_test))
print("pixel range:", float(x_all.min()), float(x_all.max()), "| mean", float(x_all[:2000].astype(np.float32).mean()))
""")

code(r"""
fig, axes = plt.subplots(3, 5, figsize=(12, 7.5))
for r, cls in enumerate(CLASSES):
    idx = np.where(y_all == r)[0][:5]
    for c, i in enumerate(idx):
        axes[r, c].imshow(x_all[i, 0].astype(np.float32), cmap="inferno")
        axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
    axes[r, 0].set_ylabel(cls, fontsize=13)
fig.suptitle("Five samples per class")
plt.tight_layout(); plt.savefig(OUT / "samples.png", dpi=110); plt.show()
""")

md("The three classes look almost the same to the eye: the substructure is a faint perturbation of the arc. That is why this is a hard problem, and why the model needs enough resolution and depth to see small local distortions.")

md("## 2. Train / validation split (90:10) and data pipeline")

code(r"""
idx_tr, idx_va = train_test_split(np.arange(len(y_all)), test_size=0.10, stratify=y_all, random_state=SEED)
print(len(idx_tr), "train |", len(idx_va), "validation |", len(y_test), "held-out test")

MEAN, STD = float(x_all[idx_tr[:5000]].astype(np.float32).mean()), float(x_all[idx_tr[:5000]].astype(np.float32).std())

class LensDataset(torch.utils.data.Dataset):
    def __init__(self, x, y, augment):
        self.x, self.y, self.augment = x, y, augment
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        img = torch.from_numpy(self.x[i].astype(np.float32))
        if self.augment:  # a random element of D4: rotation by k*90 degrees, then an optional flip
            img = torch.rot90(img, int(np.random.randint(4)), dims=(1, 2))
            if np.random.rand() < 0.5:
                img = torch.flip(img, dims=(2,))
        return (img - MEAN) / STD, self.y[i]

BATCH = 128
train_dl = torch.utils.data.DataLoader(LensDataset(x_all[idx_tr], y_all[idx_tr], True), batch_size=BATCH, shuffle=True, num_workers=0, drop_last=True)
val_dl = torch.utils.data.DataLoader(LensDataset(x_all[idx_va], y_all[idx_va], False), batch_size=256)
test_dl = torch.utils.data.DataLoader(LensDataset(x_test, y_test, False), batch_size=256)
""")

md("## 3. Model: ResNet-18 with a 1-channel stem")

code(r"""
def build_model():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    w = m.conv1.weight.data.mean(dim=1, keepdim=True)  # average the RGB filters -> one grayscale filter bank
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    m.conv1.weight.data = w
    m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    return m

model = build_model().to(device)
print(f"{sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")
""")

md("## 4. Training")

code(r"""
EPOCHS = int(os.environ.get("EPOCHS", 20))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCHS * len(train_dl), pct_start=0.15)
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

@torch.no_grad()
def predict(dl, tta=False):
    model.eval(); probs = []
    for x, _ in dl:
        x = x.to(device)
        if tta:  # average softmax over all 8 D4 transforms
            p = 0
            for k in range(4):
                xr = torch.rot90(x, k, dims=(2, 3))
                p = p + F.softmax(model(xr), 1) + F.softmax(model(torch.flip(xr, dims=(3,))), 1)
            probs.append((p / 8).cpu())
        else:
            probs.append(F.softmax(model(x), 1).cpu())
    return torch.cat(probs).numpy()

history, best_auc = [], 0.0
for epoch in range(1, EPOCHS + 1):
    model.train(); t = time.time(); total = 0.0
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward(); opt.step(); sched.step()
        total += loss.item() * len(y)
    p = predict(val_dl)
    auc = roc_auc_score(y_all[idx_va], p, multi_class="ovr", average="macro")
    acc = accuracy_score(y_all[idx_va], p.argmax(1))
    history.append(dict(epoch=epoch, loss=total / (len(train_dl) * BATCH), val_auc=auc, val_acc=acc))
    if auc > best_auc:
        best_auc = auc; torch.save(model.state_dict(), OUT / "best_resnet18.pt")
    print(f"epoch {epoch:2d} | loss {history[-1]['loss']:.4f} | val macro AUC {auc:.4f} | val acc {acc:.4f} | {time.time()-t:.0f}s", flush=True)
json.dump(history, open(OUT / "history.json", "w"), indent=1)
""")

code(r"""
h = history
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot([r["epoch"] for r in h], [r["loss"] for r in h]); ax[0].set_title("training loss"); ax[0].set_xlabel("epoch")
ax[1].plot([r["epoch"] for r in h], [r["val_auc"] for r in h], label="macro AUC")
ax[1].plot([r["epoch"] for r in h], [r["val_acc"] for r in h], label="accuracy"); ax[1].legend(); ax[1].set_title("validation"); ax[1].set_xlabel("epoch")
plt.tight_layout(); plt.savefig(OUT / "training_curves.png", dpi=110); plt.show()
""")

md("## 5. Evaluation: ROC curves and AUC\nThe best checkpoint (by validation macro AUC) is evaluated on the validation split and on the held-out test set, with and without test-time augmentation.")

code(r"""
model.load_state_dict(torch.load(OUT / "best_resnet18.pt", map_location=device))
results = {}
for name, dl, y in [("validation", val_dl, y_all[idx_va]), ("held-out test", test_dl, y_test)]:
    for tta in (False, True):
        p = predict(dl, tta)
        key = f"{name}{' + TTA' if tta else ''}"
        per_class = {c: roc_auc_score(y == i, p[:, i]) for i, c in enumerate(CLASSES)}
        results[key] = dict(macro_auc=roc_auc_score(y, p, multi_class="ovr", average="macro"),
                            accuracy=accuracy_score(y, p.argmax(1)), **{f"auc_{c}": v for c, v in per_class.items()})
        if name == "held-out test" and tta:
            p_test, y_ref = p, y
json.dump(results, open(OUT / "metrics.json", "w"), indent=1)
print(f"{'':24}{'macro AUC':>10}{'acc':>8}" + "".join(f"{'AUC '+c:>12}" for c in CLASSES))
for k, r in results.items():
    print(f"{k:24}{r['macro_auc']:>10.4f}{r['accuracy']:>8.4f}" + "".join(f"{r['auc_'+c]:>12.4f}" for c in CLASSES))
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for i, c in enumerate(CLASSES):
    fpr, tpr, _ = roc_curve(y_ref == i, p_test[:, i])
    ax[0].plot(fpr, tpr, label=f"{c} (AUC = {roc_auc_score(y_ref == i, p_test[:, i]):.4f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate")
ax[0].set_title("ROC, held-out test set (with TTA)"); ax[0].legend(loc="lower right")
cm = confusion_matrix(y_ref, p_test.argmax(1), normalize="true")
ax[1].imshow(cm, cmap="Blues", vmin=0, vmax=1)
for (r, c), v in np.ndenumerate(cm):
    ax[1].text(c, r, f"{v:.3f}", ha="center", va="center", color="white" if v > 0.5 else "black")
ax[1].set_xticks(range(3), CLASSES); ax[1].set_yticks(range(3), CLASSES)
ax[1].set_xlabel("predicted"); ax[1].set_ylabel("true"); ax[1].set_title("confusion matrix (row-normalized)")
plt.tight_layout(); plt.savefig(OUT / "roc_confusion.png", dpi=110); plt.show()
""")

md(open("tools/discussion.md").read())

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "notebooks/deeplense_common_test_1.ipynb")
print("written")
