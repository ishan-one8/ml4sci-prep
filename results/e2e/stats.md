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
| L²ViT, pretrained (v2, uniform masking, occupied weight 6) + fine-tuned | 100% | 3 | 0.9635 [0.9562, 0.9702] | 16.96 [16.22, 17.75] |
| L²ViT, pretrained (v2, uniform masking, occupied weight 6) + fine-tuned | 10% | 3 | 0.9340 [0.9236, 0.9437] | 22.04 [21.10, 23.04] |
| L²ViT, pretrained (v2, uniform masking 0.6, occupied weight 6) + fine-tuned | 100% | 3 | 0.9644 [0.9572, 0.9711] | 16.63 [15.89, 17.42] |
| L²ViT, pretrained (v2, uniform masking 0.6, occupied weight 6) + fine-tuned | 10% | 3 | 0.9428 [0.9330, 0.9520] | 20.72 [19.79, 21.74] |
| L²ViT, pretrained (v2, 20k unlabelled jets) + fine-tuned | 10% | 3 | 0.9495 [0.9405, 0.9580] | 20.62 [19.73, 21.60] |
| L²ViT, pretrained (v2, 6k unlabelled jets) + fine-tuned | 100% | 3 | 0.9636 [0.9563, 0.9704] | 16.73 [16.00, 17.52] |
| L²ViT, pretrained (v2, 6k unlabelled jets) + fine-tuned | 10% | 3 | 0.9464 [0.9371, 0.9552] | 20.82 [19.92, 21.80] |
| L²ViT, 3×3 patches, pretrained (uniform 0.6, occupied weight 6) + fine-tuned | 100% | 3 | 0.9633 [0.9559, 0.9702] | 17.45 [16.69, 18.27] |
| L²ViT, 3×3 patches, pretrained (uniform 0.6, occupied weight 6) + fine-tuned | 10% | 3 | 0.9412 [0.9315, 0.9501] | 21.04 [20.13, 22.03] |
| L²ViT-M (6.5M), from scratch | 100% | 3 | 0.9562 [0.9483, 0.9638] | 18.27 [17.49, 19.12] |
| L²ViT-M (6.5M), from scratch | 10% | 3 | 0.9206 [0.9094, 0.9311] | 23.14 [22.18, 24.15] |
| L²ViT-M (6.5M), pretrained (uniform 0.6, occupied weight 6) + fine-tuned | 100% | 3 | 0.9658 [0.9590, 0.9723] | 16.81 [16.12, 17.54] |
| L²ViT-M (6.5M), pretrained (uniform 0.6, occupied weight 6) + fine-tuned | 10% | 3 | 0.9496 [0.9405, 0.9581] | 20.56 [19.69, 21.53] |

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
| v2 uniform + occ. weight 6 vs v2 fine-tuned | 100% | -0.0003 [-0.0023, +0.0017], 0.609 | +0.33 [+0.09, +0.58], 0.996 | +0.0001 ± 0.0009 (n=3), 0.896 | 7/15, 0.607 | 4/15, 0.875 |
| v2 uniform + occ. weight 6 vs v2 fine-tuned | 10% | -0.0097 [-0.0131, -0.0063], 1.000 | +1.21 [+0.92, +1.50], 1.000 | -0.0088 ± 0.0017 (n=3), < 0.001 | 0/9, 1.000 | 0/9, 1.000 |
| v2 uniform + occ. weight 6 vs v2 uniform-mask fine-tuned | 100% | +0.0002 [-0.0016, +0.0019], 0.425 | +0.42 [+0.17, +0.67], 1.000 | +0.0004 ± 0.0008 (n=3), 0.591 | 5/9, 0.500 | 2/9, 0.900 |
| v2 uniform + occ. weight 6 vs v2 uniform-mask fine-tuned | 10% | -0.0058 [-0.0089, -0.0026], 1.000 | +0.65 [+0.39, +0.90], 1.000 | -0.0054 ± 0.0014 (n=3), < 0.001 | 3/9, 0.800 | 2/9, 0.900 |
| v2 uniform 0.6 + occ. weight 6 vs v2 fine-tuned | 100% | +0.0007 [-0.0012, +0.0025], 0.235 | -0.00 [-0.23, +0.23], 0.502 | +0.0006 ± 0.0008 (n=3), 0.433 | 10/15, 0.286 | 9/15, 0.393 |
| v2 uniform 0.6 + occ. weight 6 vs v2 fine-tuned | 10% | -0.0008 [-0.0036, +0.0019], 0.721 | -0.10 [-0.38, +0.17], 0.244 | -0.0006 ± 0.0013 (n=3), 0.626 | 3/9, 0.800 | 4/9, 0.650 |
| v2 uniform 0.6 + occ. weight 6 vs v2 uniform-mask fine-tuned | 100% | +0.0011 [-0.0011, +0.0033], 0.161 | +0.08 [-0.17, +0.34], 0.740 | +0.0009 ± 0.0010 (n=3), 0.344 | 7/9, 0.200 | 3/9, 0.800 |
| v2 uniform 0.6 + occ. weight 6 vs v2 uniform-mask fine-tuned | 10% | +0.0031 [-0.0000, +0.0064], 0.027 | -0.67 [-0.97, -0.36], < 0.001 | +0.0027 ± 0.0015 (n=3), 0.077 | 7/9, 0.200 | 8/9, 0.100 |
| v2 fine-tuned vs v2, 20k unlabelled jets | 10% | -0.0059 [-0.0092, -0.0027], 1.000 | +0.21 [-0.07, +0.49], 0.927 | -0.0058 ± 0.0015 (n=3), < 0.001 | 0/9, 1.000 | 3/9, 0.800 |
| v2 fine-tuned vs v2, 6k unlabelled jets | 100% | +0.0001 [-0.0020, +0.0022], 0.465 | -0.10 [-0.36, +0.15], 0.211 | -0.0008 ± 0.0010 (n=3), 0.396 | 7/15, 0.607 | 9/15, 0.393 |
| v2 fine-tuned vs v2, 6k unlabelled jets | 10% | -0.0027 [-0.0055, +0.0000], 0.974 | +0.00 [-0.27, +0.27], 0.501 | -0.0031 ± 0.0013 (n=3), 0.019 | 0/9, 1.000 | 3/9, 0.800 |
| v2, 6k unlabelled jets vs L²ViT scratch | 100% | +0.0078 [+0.0044, +0.0114], < 0.001 | -1.23 [-1.60, -0.87], < 0.001 | +0.0063 ± 0.0017 (n=3), < 0.001 | 15/15, 0.018 | 15/15, 0.018 |
| v2, 6k unlabelled jets vs L²ViT scratch | 10% | +0.0194 [+0.0141, +0.0251], < 0.001 | -1.33 [-1.72, -0.94], < 0.001 | +0.0143 ± 0.0027 (n=3), < 0.001 | 9/9, 0.050 | 9/9, 0.050 |
| v2, 20k unlabelled jets vs v2, 6k unlabelled jets | 10% | +0.0031 [-0.0000, +0.0064], 0.026 | -0.21 [-0.48, +0.06], 0.069 | +0.0027 ± 0.0014 (n=3), 0.061 | 8/9, 0.100 | 6/9, 0.350 |
| 3×3 patches, u0.6 + w6 vs v2 uniform 0.6 + occ. weight 6 | 100% | -0.0011 [-0.0039, +0.0016], 0.794 | +0.82 [+0.49, +1.15], 1.000 | -0.0010 ± 0.0012 (n=3), 0.417 | 2/9, 0.900 | 0/9, 1.000 |
| 3×3 patches, u0.6 + w6 vs v2 uniform 0.6 + occ. weight 6 | 10% | -0.0016 [-0.0056, +0.0023], 0.794 | +0.32 [-0.01, +0.67], 0.971 | +0.0020 ± 0.0020 (n=3), 0.330 | 3/9, 0.800 | 2/9, 0.900 |
| L²ViT-M, u0.6 + w6 vs v2 uniform 0.6 + occ. weight 6 | 100% | +0.0014 [-0.0008, +0.0037], 0.106 | +0.19 [-0.10, +0.48], 0.893 | +0.0021 ± 0.0011 (n=3), 0.044 | 8/9, 0.100 | 2/9, 0.900 |
| L²ViT-M, u0.6 + w6 vs v2 uniform 0.6 + occ. weight 6 | 10% | +0.0068 [+0.0032, +0.0105], < 0.001 | -0.16 [-0.46, +0.13], 0.144 | +0.0066 ± 0.0018 (n=3), < 0.001 | 9/9, 0.050 | 5/9, 0.500 |
| L²ViT-M, u0.6 + w6 vs L²ViT-M scratch | 100% | +0.0096 [+0.0056, +0.0137], < 0.001 | -1.46 [-1.89, -1.03], < 0.001 | +0.0082 ± 0.0020 (n=3), < 0.001 | 9/9, 0.050 | 9/9, 0.050 |
| L²ViT-M, u0.6 + w6 vs L²ViT-M scratch | 10% | +0.0290 [+0.0216, +0.0364], < 0.001 | -2.57 [-3.09, -2.06], < 0.001 | +0.0177 ± 0.0037 (n=3), < 0.001 | 9/9, 0.050 | 9/9, 0.050 |
| L²ViT-M scratch vs L²ViT scratch | 100% | +0.0004 [-0.0020, +0.0029], 0.363 | +0.31 [+0.07, +0.55], 0.994 | +0.0001 ± 0.0012 (n=3), 0.964 | 9/15, 0.393 | 5/15, 0.804 |
| L²ViT-M scratch vs L²ViT scratch | 10% | -0.0064 [-0.0105, -0.0022], 0.998 | +0.99 [+0.69, +1.29], 1.000 | -0.0005 ± 0.0019 (n=3), 0.793 | 0/9, 1.000 | 0/9, 1.000 |

## Flip TTA and the seed ensemble

TTA lowered the validation loss in 75 of 85 runs (mean drop 0.0050); used in the ensemble: yes.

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
| L²ViT, pretrained (v2, uniform masking, occupied weight 6) + fine-tuned | 100% | 3 | 0.9635 / 16.96 | 0.9644 / 16.77 | 0.9662 / 0.901 / 16.33 / 0.137 / 0.776 |
| L²ViT, pretrained (v2, uniform masking, occupied weight 6) + fine-tuned | 10% | 3 | 0.9340 / 22.04 | 0.9338 / 21.94 | 0.9380 / 0.872 / 21.01 / 0.185 / 0.634 |
| L²ViT, pretrained (v2, uniform masking 0.6, occupied weight 6) + fine-tuned | 100% | 3 | 0.9644 / 16.63 | 0.9651 / 16.43 | 0.9667 / 0.905 / 16.00 / 0.136 / 0.783 |
| L²ViT, pretrained (v2, uniform masking 0.6, occupied weight 6) + fine-tuned | 10% | 3 | 0.9428 / 20.72 | 0.9439 / 20.60 | 0.9462 / 0.882 / 20.19 / 0.173 / 0.649 |
| L²ViT, pretrained (v2, 20k unlabelled jets) + fine-tuned | 10% | 3 | 0.9495 / 20.62 | 0.9505 / 20.49 | 0.9526 / 0.891 / 19.79 / 0.171 / 0.667 |
| L²ViT, pretrained (v2, 6k unlabelled jets) + fine-tuned | 100% | 3 | 0.9636 / 16.73 | 0.9649 / 16.57 | 0.9669 / 0.910 / 16.11 / 0.135 / 0.780 |
| L²ViT, pretrained (v2, 6k unlabelled jets) + fine-tuned | 10% | 3 | 0.9464 / 20.82 | 0.9469 / 20.76 | 0.9499 / 0.878 / 20.40 / 0.178 / 0.662 |
| L²ViT, 3×3 patches, pretrained (uniform 0.6, occupied weight 6) + fine-tuned | 100% | 3 | 0.9633 / 17.45 | 0.9642 / 17.39 | 0.9657 / 0.901 / 16.86 / 0.145 / 0.760 |
| L²ViT, 3×3 patches, pretrained (uniform 0.6, occupied weight 6) + fine-tuned | 10% | 3 | 0.9412 / 21.04 | 0.9427 / 20.94 | 0.9481 / 0.887 / 20.27 / 0.179 / 0.658 |
| L²ViT-M (6.5M), from scratch | 100% | 3 | 0.9562 / 18.27 | 0.9576 / 18.00 | 0.9606 / 0.895 / 17.23 / 0.148 / 0.746 |
| L²ViT-M (6.5M), from scratch | 10% | 3 | 0.9206 / 23.14 | 0.9251 / 22.71 | 0.9351 / 0.861 / 22.18 / 0.203 / 0.607 |
| L²ViT-M (6.5M), pretrained (uniform 0.6, occupied weight 6) + fine-tuned | 100% | 3 | 0.9658 / 16.81 | 0.9665 / 16.58 | 0.9688 / 0.908 / 15.88 / 0.138 / 0.798 |
| L²ViT-M (6.5M), pretrained (uniform 0.6, occupied weight 6) + fine-tuned | 10% | 3 | 0.9496 / 20.56 | 0.9503 / 20.49 | 0.9528 / 0.889 / 19.84 / 0.177 / 0.674 |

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
