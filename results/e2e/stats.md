## Test-set uncertainty (paired bootstrap over the 2,000 test jets, 10,000 resamples)

Seed-mean of single models, plain predictions (the numbers in summary.md), with the 95% interval from test-set sampling alone.

| Model | Labels | Seeds | ROC AUC [95% CI] | Mass MAE, GeV [95% CI] |
|---|---|---|---|---|
| L²ViT, from scratch | 100% | 5 | 0.9558 [0.9478, 0.9632] | 17.96 [17.19, 18.82] |
| L²ViT, from scratch | 25% | 3 | 0.9440 [0.9346, 0.9528] | 20.60 [19.71, 21.54] |
| L²ViT, from scratch | 10% | 3 | 0.9270 [0.9158, 0.9378] | 22.15 [21.22, 23.16] |
| L²ViT, from scratch, 60 epochs | 100% | 3 | 0.9568 [0.9490, 0.9641] | 17.79 [17.01, 18.64] |
| Softmax ViT, from scratch | 100% | 3 | 0.9566 [0.9486, 0.9640] | 19.02 [18.18, 19.97] |
| Softmax ViT + LCM, from scratch | 100% | 3 | 0.9579 [0.9499, 0.9653] | 17.83 [17.05, 18.70] |
| L²ViT, pretrained (v1: pixels) + fine-tuned | 100% | 3 | 0.9539 [0.9453, 0.9621] | 18.51 [17.68, 19.39] |
| L²ViT, pretrained (v1: pixels) + fine-tuned | 25% | 3 | 0.9407 [0.9309, 0.9499] | 21.41 [20.49, 22.42] |
| L²ViT, pretrained (v1: pixels) + fine-tuned | 10% | 3 | 0.9287 [0.9177, 0.9391] | 22.11 [21.16, 23.16] |
| L²ViT, pretrained (v2: patch energy) + fine-tuned | 100% | 5 | 0.9637 [0.9565, 0.9704] | 16.63 [15.90, 17.40] |
| L²ViT, pretrained (v2: patch energy) + fine-tuned | 25% | 3 | 0.9567 [0.9483, 0.9646] | 18.70 [17.88, 19.55] |
| L²ViT, pretrained (v2: patch energy) + fine-tuned | 10% | 3 | 0.9436 [0.9339, 0.9527] | 20.82 [19.92, 21.80] |
| L²ViT, pretrained (v2, uniform masking) + fine-tuned | 100% | 3 | 0.9633 [0.9558, 0.9702] | 16.54 [15.83, 17.31] |
| L²ViT, pretrained (v2, uniform masking) + fine-tuned | 10% | 3 | 0.9397 [0.9295, 0.9491] | 21.39 [20.47, 22.38] |

## Paired differences (A − B, seed means)

`p` is the fraction of bootstrap resamples in which A is not better than B. DeLong compares two seed ensembles of equal size (the first n seeds of each). Seeds: how many of the seed pairs A wins, and the one-sided exact Mann-Whitney p over seeds.

| A vs B | Labels | ΔAUC [95% CI], p | ΔMAE GeV [95% CI], p | DeLong ΔAUC (n-seed ensembles), p | Seeds: AUC wins, p | Seeds: MAE wins, p |
|---|---|---|---|---|---|---|
| v2 fine-tuned vs L²ViT scratch | 100% | +0.0079 [+0.0047, +0.0113], < 0.001 | -1.33 [-1.67, -1.00], < 0.001 | +0.0058 ± 0.0016 (n=5), < 0.001 | 25/25, 0.004 | 25/25, 0.004 |
| v2 fine-tuned vs L²ViT scratch | 25% | +0.0128 [+0.0086, +0.0172], < 0.001 | -1.90 [-2.31, -1.49], < 0.001 | +0.0105 ± 0.0021 (n=3), < 0.001 | 9/9, 0.050 | 9/9, 0.050 |
| v2 fine-tuned vs L²ViT scratch | 10% | +0.0167 [+0.0113, +0.0223], < 0.001 | -1.32 [-1.73, -0.92], < 0.001 | +0.0112 ± 0.0027 (n=3), < 0.001 | 9/9, 0.050 | 9/9, 0.050 |
| v2 fine-tuned vs v1 fine-tuned | 100% | +0.0098 [+0.0058, +0.0140], < 0.001 | -1.88 [-2.31, -1.46], < 0.001 | +0.0100 ± 0.0020 (n=3), < 0.001 | 15/15, 0.018 | 15/15, 0.018 |
| v2 fine-tuned vs v1 fine-tuned | 25% | +0.0160 [+0.0109, +0.0213], < 0.001 | -2.71 [-3.19, -2.24], < 0.001 | +0.0158 ± 0.0026 (n=3), < 0.001 | 9/9, 0.050 | 9/9, 0.050 |
| v2 fine-tuned vs v1 fine-tuned | 10% | +0.0150 [+0.0093, +0.0208], < 0.001 | -1.29 [-1.70, -0.88], < 0.001 | +0.0112 ± 0.0028 (n=3), < 0.001 | 9/9, 0.050 | 9/9, 0.050 |
| v2 fine-tuned vs softmax scratch | 100% | +0.0071 [+0.0037, +0.0106], < 0.001 | -2.39 [-2.86, -1.93], < 0.001 | +0.0065 ± 0.0017 (n=3), < 0.001 | 15/15, 0.018 | 15/15, 0.018 |
| L²ViT scratch vs softmax scratch | 100% | -0.0008 [-0.0039, +0.0023], 0.698 | -1.06 [-1.44, -0.69], < 0.001 | +0.0010 ± 0.0016 (n=3), 0.546 | 5/15, 0.804 | 15/15, 0.018 |
| v1 fine-tuned vs L²ViT scratch | 100% | -0.0019 [-0.0050, +0.0013], 0.875 | +0.55 [+0.21, +0.89], 0.999 | -0.0045 ± 0.0016 (n=3), 0.005 | 2/15, 0.964 | 4/15, 0.875 |
| v1 fine-tuned vs L²ViT scratch | 25% | -0.0033 [-0.0076, +0.0011], 0.930 | +0.81 [+0.44, +1.19], 1.000 | -0.0053 ± 0.0021 (n=3), 0.012 | 1/9, 0.950 | 0/9, 1.000 |
| v1 fine-tuned vs L²ViT scratch | 10% | +0.0017 [-0.0043, +0.0078], 0.291 | -0.04 [-0.44, +0.37], 0.433 | +0.0000 ± 0.0029 (n=3), 0.998 | 5/9, 0.500 | 5/9, 0.500 |
| v2 fine-tuned vs L²ViT scratch, 60 ep. | 100% | +0.0069 [+0.0033, +0.0107], < 0.001 | -1.16 [-1.53, -0.80], < 0.001 | +0.0049 ± 0.0016 (n=3), 0.003 | 15/15, 0.018 | 15/15, 0.018 |
| L²ViT scratch, 60 ep. vs L²ViT scratch | 100% | +0.0010 [-0.0007, +0.0028], 0.122 | -0.17 [-0.39, +0.05], 0.064 | +0.0006 ± 0.0011 (n=3), 0.570 | 10/15, 0.286 | 13/15, 0.071 |
| L²ViT scratch vs softmax + LCM scratch | 100% | -0.0021 [-0.0044, +0.0002], 0.963 | +0.13 [-0.10, +0.36], 0.868 | -0.0014 ± 0.0011 (n=3), 0.201 | 2/15, 0.964 | 6/15, 0.714 |
| softmax + LCM scratch vs softmax scratch | 100% | +0.0013 [-0.0016, +0.0042], 0.195 | -1.19 [-1.55, -0.84], < 0.001 | +0.0024 ± 0.0014 (n=3), 0.090 | 7/9, 0.200 | 8/9, 0.100 |
| v2 fine-tuned vs v2 uniform-mask fine-tuned | 100% | +0.0004 [-0.0016, +0.0025], 0.339 | +0.08 [-0.16, +0.33], 0.744 | +0.0003 ± 0.0010 (n=3), 0.760 | 9/15, 0.393 | 8/15, 0.500 |
| v2 fine-tuned vs v2 uniform-mask fine-tuned | 10% | +0.0039 [+0.0007, +0.0073], 0.010 | -0.57 [-0.82, -0.31], < 0.001 | +0.0033 ± 0.0016 (n=3), 0.037 | 9/9, 0.050 | 9/9, 0.050 |
| v2 uniform-mask fine-tuned vs L²ViT scratch | 100% | +0.0075 [+0.0040, +0.0111], < 0.001 | -1.42 [-1.78, -1.06], < 0.001 | +0.0052 ± 0.0017 (n=3), 0.003 | 15/15, 0.018 | 15/15, 0.018 |
| v2 uniform-mask fine-tuned vs L²ViT scratch | 10% | +0.0127 [+0.0070, +0.0186], < 0.001 | -0.76 [-1.16, -0.36], < 0.001 | +0.0079 ± 0.0029 (n=3), 0.007 | 9/9, 0.050 | 9/9, 0.050 |

## Flip TTA and the seed ensemble

TTA lowered the validation loss in 41 of 46 runs (mean drop 0.0052); used in the ensemble: yes.

| Model | Labels | Seeds | Single (seed mean) AUC / MAE | Single + TTA AUC / MAE | Seed ensemble AUC / acc / MAE / res. / R² |
|---|---|---|---|---|---|
| L²ViT, from scratch | 100% | 5 | 0.9558 / 17.96 | 0.9577 / 17.72 | 0.9611 / 0.892 / 16.98 / 0.146 / 0.749 |
| L²ViT, from scratch | 25% | 3 | 0.9440 / 20.60 | 0.9462 / 20.34 | 0.9491 / 0.879 / 19.83 / 0.170 / 0.674 |
| L²ViT, from scratch | 10% | 3 | 0.9270 / 22.15 | 0.9306 / 21.92 | 0.9356 / 0.867 / 21.33 / 0.188 / 0.627 |
| L²ViT, from scratch, 60 epochs | 100% | 3 | 0.9568 / 17.79 | 0.9580 / 17.43 | 0.9612 / 0.893 / 16.84 / 0.145 / 0.752 |
| Softmax ViT, from scratch | 100% | 3 | 0.9566 / 19.02 | 0.9577 / 18.92 | 0.9596 / 0.889 / 18.53 / 0.160 / 0.706 |
| Softmax ViT + LCM, from scratch | 100% | 3 | 0.9579 / 17.83 | 0.9597 / 17.49 | 0.9620 / 0.892 / 16.96 / 0.148 / 0.752 |
| L²ViT, pretrained (v1: pixels) + fine-tuned | 100% | 3 | 0.9539 / 18.51 | 0.9546 / 18.40 | 0.9561 / 0.888 / 18.10 / 0.159 / 0.727 |
| L²ViT, pretrained (v1: pixels) + fine-tuned | 25% | 3 | 0.9407 / 21.41 | 0.9406 / 21.31 | 0.9438 / 0.873 / 21.07 / 0.179 / 0.641 |
| L²ViT, pretrained (v1: pixels) + fine-tuned | 10% | 3 | 0.9287 / 22.11 | 0.9301 / 21.98 | 0.9356 / 0.856 / 21.62 / 0.187 / 0.618 |
| L²ViT, pretrained (v2: patch energy) + fine-tuned | 100% | 5 | 0.9637 / 16.63 | 0.9648 / 16.46 | 0.9669 / 0.909 / 15.95 / 0.135 / 0.788 |
| L²ViT, pretrained (v2: patch energy) + fine-tuned | 25% | 3 | 0.9567 / 18.70 | 0.9575 / 18.54 | 0.9596 / 0.899 / 18.09 / 0.155 / 0.727 |
| L²ViT, pretrained (v2: patch energy) + fine-tuned | 10% | 3 | 0.9436 / 20.82 | 0.9446 / 20.67 | 0.9468 / 0.879 / 20.19 / 0.172 / 0.659 |
| L²ViT, pretrained (v2, uniform masking) + fine-tuned | 100% | 3 | 0.9633 / 16.54 | 0.9639 / 16.30 | 0.9658 / 0.906 / 15.86 / 0.137 / 0.790 |
| L²ViT, pretrained (v2, uniform masking) + fine-tuned | 10% | 3 | 0.9397 / 21.39 | 0.9398 / 21.29 | 0.9434 / 0.882 / 20.60 / 0.180 / 0.649 |

## Mass baselines that use the class (test split)

Training-split median mass: Y=0 102.8 GeV, Y=1 179.9 GeV.

| Predictor | MAE (GeV) | Resolution | R² |
|---|---|---|---|
| constant train median | 42.12 | 0.423 | -0.005 |
| class median true class | 27.07 | 0.248 | 0.427 |
| class median predicted class | 25.62 | 0.239 | 0.500 |

| Class | Jets | Class median, MAE | Scratch MAE / R² | v2 MAE / R² |
|---|---|---|---|---|
| Y=0 | 1024 | 26.78 | 15.67 / 0.666 | 14.14 / 0.719 |
| Y=1 | 976 | 27.36 | 20.36 / 0.385 | 19.24 / 0.484 |
