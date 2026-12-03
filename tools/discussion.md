## 6. Discussion

**Results** (best checkpoint, chosen by validation macro AUC; the held-out test set is the official `val` folder, never used for any decision):

| Split | Macro AUC | Accuracy | AUC no | AUC sphere | AUC vort |
|---|---|---|---|---|---|
| Validation (3,000) | 0.9940 | 0.959 | 0.9954 | 0.9903 | 0.9964 |
| Validation + TTA | 0.9960 | 0.966 | 0.9968 | 0.9935 | 0.9978 |
| Held-out test (7,500) | 0.9931 | 0.958 | 0.9943 | 0.9880 | 0.9970 |
| **Held-out test + TTA** | **0.9952** | **0.967** | **0.9956** | **0.9918** | **0.9981** |

**Observations**

- Validation and held-out test agree to within 0.001 AUC, so model selection on the 10% split did not overfit.
- **Test-time augmentation over D4** adds about +0.002 AUC and +1% accuracy for free. This is consistent with the rotation and flip invariance of the problem.
- **`sphere` is the hardest class.** The confusion matrix shows its errors go mostly to `no` (4.8%), not to `vort` (1.8%). Subhalo perturbations can be very weak when the subhalos sit far from the Einstein ring, so some of these images look like smooth lenses. Vortices produce a more extended, coherent distortion that is easier to see.
- The validation AUC was still rising slowly at epoch 25, so a longer schedule would likely help a little.

**What I would try next**

1. **Rotation-equivariant CNNs** (e.g. `escnn`, a C8 or D4 group-equivariant ResNet). The symmetry would be built into the architecture instead of being learned from augmentation. This should help most on the faint `sphere` signal.
2. **Keep full resolution in the stem** (stride 1 in the first convolution, no max-pool). Small subhalo distortions are only a few pixels wide.
3. **Longer training and a small ensemble** (different seeds or architectures, averaged).
