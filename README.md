# ML4SCI evaluation tasks

My solutions to the [ML4SCI](https://ml4sci.org/) evaluation tests, done as preparation for Google Summer of Code.
Each task is a self-contained Jupyter notebook that explains the approach, trains the model and reports the required metrics.

| Task | Notebook | Result |
|---|---|---|
| DeepLense, Common Test I: multi-class classification of strong lensing images | [deeplense_common_test_1.ipynb](notebooks/deeplense_common_test_1.ipynb) | **macro AUC 0.9952**, accuracy 96.7% on the held-out set |

---

## DeepLense Common Test I

Classify simulated strong gravitational lensing images (1×150×150) into three classes: no substructure (`no`), subhalo substructure (`sphere`) and vortex substructure (`vort`). The metric is ROC AUC, computed one-vs-rest.

### Approach

- **Splits.** The 30,000 training images are split 90:10 into train and validation (stratified), and the validation split is used to choose the best epoch. The official `val` folder (7,500 images) is used only once, at the end, as a held-out test set.
- **Physics-motivated augmentation.** The class of a lens does not depend on its orientation on the sky. Training therefore samples a random element of the dihedral group D4 (rotations by multiples of 90° and flips) for each image. Intensities are not altered, because they carry the signal.
- **Model.** ResNet-18 pretrained on ImageNet. The first convolution is adapted to one channel by averaging the RGB filters, and the head is replaced by a 3-class layer.
- **Training.** AdamW, a one-cycle learning-rate schedule, label smoothing of 0.05, batch size 128, 25 epochs (about 2 minutes per epoch on an Apple M5 GPU).
- **Inference.** Test-time augmentation averages the softmax over all 8 D4 transforms.

### Results

| Split | Macro AUC | Accuracy | AUC no | AUC sphere | AUC vort |
|---|---|---|---|---|---|
| Validation (3,000) | 0.9940 | 0.959 | 0.9954 | 0.9903 | 0.9964 |
| Validation + TTA | 0.9960 | 0.966 | 0.9968 | 0.9935 | 0.9978 |
| Held-out test (7,500) | 0.9931 | 0.958 | 0.9943 | 0.9880 | 0.9970 |
| **Held-out test + TTA** | **0.9952** | **0.967** | **0.9956** | **0.9918** | **0.9981** |

![ROC curves and confusion matrix](results/common_test_1/roc_confusion.png)

![Training curves](results/common_test_1/training_curves.png)

- Validation and held-out results agree to within 0.001 AUC, so choosing the epoch on the validation split did not overfit.
- `sphere` is the hardest class, and its errors go mostly to `no`. Weak subhalo perturbations far from the Einstein ring can look like a smooth lens.
- Next steps: a rotation-equivariant CNN (built-in D4/C8 symmetry), keeping full resolution in the stem, and a longer schedule.

### Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# dataset.zip from the DeepLense test page, unzipped so that dataset/train/{no,sphere,vort} exist
export DEEPLENSE_DATA=/path/to/dataset
cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace deeplense_common_test_1.ipynb
```

The trained weights (`best_resnet18.pt`, 45 MB) are attached to the [v0.1 release](../../releases/tag/v0.1).
