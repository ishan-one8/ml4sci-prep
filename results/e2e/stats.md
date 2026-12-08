## Test-set uncertainty (paired bootstrap over the 2,000 test jets, 10,000 resamples)

Seed-mean of single models, plain predictions (the numbers in summary.md), with the 95% interval from test-set sampling alone.

| Model | Labels | ROC AUC [95% CI] | Mass MAE, GeV [95% CI] |
|---|---|---|---|
| L²ViT, from scratch | 100% | 0.9562 [0.9483, 0.9637] | 18.06 [17.28, 18.93] |
| L²ViT, from scratch | 25% | 0.9440 [0.9346, 0.9528] | 20.60 [19.71, 21.54] |
| L²ViT, from scratch | 10% | 0.9270 [0.9158, 0.9378] | 22.15 [21.22, 23.16] |
| Softmax ViT, from scratch | 100% | 0.9566 [0.9486, 0.9640] | 19.02 [18.18, 19.97] |
| L²ViT, pretrained (v1: pixels) + fine-tuned | 100% | 0.9539 [0.9453, 0.9621] | 18.51 [17.68, 19.39] |
| L²ViT, pretrained (v1: pixels) + fine-tuned | 25% | 0.9407 [0.9309, 0.9499] | 21.41 [20.49, 22.42] |
| L²ViT, pretrained (v1: pixels) + fine-tuned | 10% | 0.9287 [0.9177, 0.9391] | 22.11 [21.16, 23.16] |
| L²ViT, pretrained (v2: patch energy) + fine-tuned | 100% | 0.9633 [0.9559, 0.9701] | 16.66 [15.92, 17.45] |
| L²ViT, pretrained (v2: patch energy) + fine-tuned | 25% | 0.9567 [0.9483, 0.9646] | 18.70 [17.88, 19.55] |
| L²ViT, pretrained (v2: patch energy) + fine-tuned | 10% | 0.9436 [0.9339, 0.9527] | 20.82 [19.92, 21.80] |

## Paired differences (A − B, seed means)

`p` is the fraction of bootstrap resamples in which A is not better than B. DeLong compares the two 3-seed ensembles.

| A vs B | Labels | ΔAUC [95% CI], p | ΔMAE GeV [95% CI], p | DeLong ΔAUC (ensembles), p |
|---|---|---|---|---|
| v2 fine-tuned vs L²ViT scratch | 100% | +0.0071 [+0.0037, +0.0105], < 0.001 | -1.40 [-1.77, -1.04], < 0.001 | +0.0055 ± 0.0016, < 0.001 |
| v2 fine-tuned vs L²ViT scratch | 25% | +0.0128 [+0.0086, +0.0172], < 0.001 | -1.90 [-2.31, -1.49], < 0.001 | +0.0105 ± 0.0021, < 0.001 |
| v2 fine-tuned vs L²ViT scratch | 10% | +0.0167 [+0.0113, +0.0223], < 0.001 | -1.32 [-1.73, -0.92], < 0.001 | +0.0112 ± 0.0027, < 0.001 |
| v2 fine-tuned vs v1 fine-tuned | 100% | +0.0093 [+0.0054, +0.0134], < 0.001 | -1.85 [-2.28, -1.43], < 0.001 | +0.0100 ± 0.0020, < 0.001 |
| v2 fine-tuned vs v1 fine-tuned | 25% | +0.0160 [+0.0109, +0.0213], < 0.001 | -2.71 [-3.19, -2.24], < 0.001 | +0.0158 ± 0.0026, < 0.001 |
| v2 fine-tuned vs v1 fine-tuned | 10% | +0.0150 [+0.0093, +0.0208], < 0.001 | -1.29 [-1.70, -0.88], < 0.001 | +0.0112 ± 0.0028, < 0.001 |
| v2 fine-tuned vs softmax scratch | 100% | +0.0067 [+0.0033, +0.0102], < 0.001 | -2.36 [-2.82, -1.91], < 0.001 | +0.0065 ± 0.0017, < 0.001 |
| L²ViT scratch vs softmax scratch | 100% | -0.0004 [-0.0036, +0.0029], 0.601 | -0.96 [-1.35, -0.58], < 0.001 | +0.0010 ± 0.0016, 0.546 |
| v1 fine-tuned vs L²ViT scratch | 100% | -0.0023 [-0.0056, +0.0009], 0.915 | +0.45 [+0.09, +0.80], 0.992 | -0.0045 ± 0.0016, 0.005 |
| v1 fine-tuned vs L²ViT scratch | 25% | -0.0033 [-0.0076, +0.0011], 0.930 | +0.81 [+0.44, +1.19], 1.000 | -0.0053 ± 0.0021, 0.012 |
| v1 fine-tuned vs L²ViT scratch | 10% | +0.0017 [-0.0043, +0.0078], 0.291 | -0.04 [-0.44, +0.37], 0.433 | +0.0000 ± 0.0029, 0.998 |

## Flip TTA and the 3-seed ensemble

TTA lowered the validation loss in 27 of 30 runs (mean drop 0.0042); used in the ensemble: yes.

| Model | Labels | Single (seed mean) AUC / MAE | Single + TTA AUC / MAE | 3-seed ensemble AUC / acc / MAE / res. / R² |
|---|---|---|---|---|
| L²ViT, from scratch | 100% | 0.9562 / 18.06 | 0.9576 / 17.83 | 0.9606 / 0.892 / 17.32 / 0.150 / 0.744 |
| L²ViT, from scratch | 25% | 0.9440 / 20.60 | 0.9462 / 20.34 | 0.9491 / 0.879 / 19.83 / 0.170 / 0.674 |
| L²ViT, from scratch | 10% | 0.9270 / 22.15 | 0.9306 / 21.92 | 0.9356 / 0.867 / 21.33 / 0.188 / 0.627 |
| Softmax ViT, from scratch | 100% | 0.9566 / 19.02 | 0.9577 / 18.92 | 0.9596 / 0.889 / 18.53 / 0.160 / 0.706 |
| L²ViT, pretrained (v1: pixels) + fine-tuned | 100% | 0.9539 / 18.51 | 0.9546 / 18.40 | 0.9561 / 0.888 / 18.10 / 0.159 / 0.727 |
| L²ViT, pretrained (v1: pixels) + fine-tuned | 25% | 0.9407 / 21.41 | 0.9406 / 21.31 | 0.9438 / 0.873 / 21.07 / 0.179 / 0.641 |
| L²ViT, pretrained (v1: pixels) + fine-tuned | 10% | 0.9287 / 22.11 | 0.9301 / 21.98 | 0.9356 / 0.856 / 21.62 / 0.187 / 0.618 |
| L²ViT, pretrained (v2: patch energy) + fine-tuned | 100% | 0.9633 / 16.66 | 0.9642 / 16.52 | 0.9661 / 0.906 / 16.06 / 0.133 / 0.783 |
| L²ViT, pretrained (v2: patch energy) + fine-tuned | 25% | 0.9567 / 18.70 | 0.9575 / 18.54 | 0.9596 / 0.899 / 18.09 / 0.155 / 0.727 |
| L²ViT, pretrained (v2: patch energy) + fine-tuned | 10% | 0.9436 / 20.82 | 0.9446 / 20.67 | 0.9468 / 0.879 / 20.19 / 0.172 / 0.659 |

## Mass baselines that use the class (test split)

Training-split median mass: Y=0 102.8 GeV, Y=1 179.9 GeV.

| Predictor | MAE (GeV) | Resolution | R² |
|---|---|---|---|
| constant train median | 42.12 | 0.423 | -0.005 |
| class median true class | 27.07 | 0.248 | 0.427 |
| class median predicted class | 25.74 | 0.242 | 0.499 |

| Class | Jets | Class median, MAE | Scratch MAE / R² | v2 MAE / R² |
|---|---|---|---|---|
| Y=0 | 1024 | 26.78 | 15.70 / 0.667 | 14.16 / 0.717 |
| Y=1 | 976 | 27.36 | 20.54 / 0.375 | 19.29 / 0.476 |
