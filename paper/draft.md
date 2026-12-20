# Where does masked pretraining help on calorimeter jet images? Energy targets, a masking leak, and label efficiency

**Ishan Kumar** (Newton School of Technology, Bengaluru)

*Working draft, 19 Dec 2026. Every number below comes from `results/e2e/` in this repository. All runs are in (20 Dec 2026). Not for circulation until related work is written and the text is final.*

---

## Abstract

We study self-supervised pretraining for end-to-end (E2E) boosted-jet images from the CMS Open Data: 125 × 125 images with 8 detector channels. The downstream tasks are top-versus-QCD classification and jet-mass regression, and the backbone is a 1.26 M-parameter linear-attention vision transformer (L²ViT). Masked image modelling (MIM) with pixel reconstruction, as in SimMIM, does not help: fine-tuned models are no better than training from scratch. Changing the target to the log-energy of each hidden 5 × 5 patch does help. AUC improves from 0.9558 to 0.9637 and mass MAE from 17.96 to 16.63 GeV (5 seeds each, paired bootstrap p < 0.001, every pretrained seed beats every scratch seed). With 25% of the labels, the pretrained model matches scratch trained on all of them.

We then audit our own masking. The energy-aware mask hides occupied patches 6× more often than empty ones, so the mask pattern itself encodes where the jet is. Jets sit near the image centre, so a blind model can already predict a lot from position alone; measured against that per-position prior, an encoder that sees only the mask, with no image, recovers about 28% of v2's reconstruction gain. Naive references overstate this leak by up to 2.7× (77% against zero, 63% against a global constant). Replacing the mask with a jet-independent uniform mask keeps the full-label gain (+0.0075 AUC over scratch, p < 0.001) but loses part of the low-label gain (−0.0039 AUC at 10% labels, p = 0.010). Moving the emphasis on occupied patches into the loss, with a jet-independent mask that hides 60% of patches, recovers the low-label gain in full: at 10% labels it is indistinguishable from the leaky mask (−0.0008 AUC, p = 0.72; −0.10 GeV, p = 0.24) and better than the plain uniform mask (+0.0031 AUC, p = 0.027; −0.67 GeV, p < 0.001). The energy-aware mask's edge came from how hard and where the task is, not from the leak. Two leak-free recipes with the same pretext loss (0.0774) differ by 0.009 AUC at 10% labels, so pretext loss alone does not rank representations. On synthetic jets with a known answer, the leak estimate is 0.4% under a uniform mask and rises to 72% and 91% as the mask is biased 2× and 6× towards the jet. On simulated quark/gluon jet images from an independent public dataset, the same estimate is −0.1% under a uniform mask, where a global-constant reference would report a 70% leak that cannot exist. A tenth of the unlabelled data (6,000 jets) gives the full gain. A 6.5M-parameter backbone overfits from scratch but, pretrained, is our best model (AUC 0.9496 at 10% labels, +0.0068 over the 1.26M model, p < 0.001), while 3 × 3 patches cost 3.2 times the tokens and do not help.

## 1. Introduction

- E2E jet images keep the full detector information, but labelled simulation is expensive, and real collision data is unlabelled. Pretraining on unlabelled jets is the natural lever, so the useful question is what to pretrain on and how to verify that it works.
- Vision MIM recipes (MAE, SimMIM) reconstruct pixels. Calorimeter images are roughly 50% empty at the 5 × 5 patch scale, and the occupied pixels have a heavy-tailed energy spectrum. Pixel reconstruction then spends its capacity on zeros and on per-pixel noise.
- Contributions:
  1. A patch-energy MIM target that improves classification and mass regression over scratch and over pixel MIM, with seed-level and test-set significance.
  2. A label-efficiency curve (10%, 25% and 100% of labels).
  3. A leak audit of non-uniform masking, with a mask-only control. To our knowledge this control is not standard in MIM-for-physics work, and we argue it should be.
  4. A leak-free recipe (uniform mask, 60% hidden, loss weight on occupied patches) that matches the leaky mask downstream, and evidence that pretext loss does not rank representations: two leak-free recipes with equal pretext loss differ by 0.009 AUC at 10% labels.

## 2. Data and setup

- **Labelled set:** 10,000 jets, split into train (7,200), validation (800) and test (2,000). Label-efficiency subsets are nested and stratified: 720 jets (10%) and 1,800 jets (25%). The test set is touched only for the final numbers.
- **Unlabelled set:** 60,000 jets, none duplicated in the labelled set (checked by image hash). 1,000 jets are held out to validate pretraining, leaving 59,000.
- **Backbone:** L²ViT with 6 blocks alternating local-window and global linear attention, width 128, 4 heads, conditional position encoding, and 5 × 5 patches (625 tokens). 1.26 M parameters.
- **Heads:** one logit for class, one standardised mass output. Loss is BCE + Huber.
- **Fine-tuning:** AdamW, backbone learning rate 1e-4, head 1e-3, about 30 epochs, with the checkpoint chosen on validation loss.
- **Statistics:** paired bootstrap over the 2,000 test jets (10,000 resamples), DeLong for seed ensembles, and exact Mann–Whitney over seed pairs.

## 3. Pretraining targets

| Pretraining | Target for a hidden patch |
|---|---|
| v1 (pixels) | the patch's 8 × 25 pixel values, L1 |
| v2 (patch energy) | log(1 + total energy) per channel, 8 numbers, MSE |

Mask: each occupied patch is hidden with p = 0.6 and each empty patch with p = 0.1 (the "energy-aware" mask). Pretraining runs 12 epochs (5,531 steps).

Reconstruction baselines on 1,000 held-out jets (energy target, error on hidden patches):

| Predictor | Error |
|---|---|
| zero | 0.144 |
| per-channel mean | 0.118 |
| mean of visible neighbours | 0.103 |
| per-position mean (fitted on 4,000 other jets, ignores the mask) | 0.098 |
| per-position mean of hidden patches (uses each patch's own mask bit) | 0.095 |
| **v2 model** | **0.076** |

## 4. Main results

Test set, seed means (single models, no TTA), 95% bootstrap intervals:

| Model | Labels | Seeds | AUC | Mass MAE (GeV) |
|---|---|---|---|---|
| L²ViT, scratch | 100% | 5 | 0.9558 [0.9478, 0.9632] | 17.96 [17.19, 18.82] |
| Softmax ViT + LCM, scratch | 100% | 3 | 0.9579 | 17.83 |
| v1 pixel MIM + FT | 100% | 3 | 0.9539 | 18.51 |
| **v2 energy MIM + FT** | 100% | 5 | **0.9637 [0.9565, 0.9704]** | **16.63 [15.90, 17.40]** |
| L²ViT, scratch | 25% | 3 | 0.9440 | 20.60 |
| **v2 energy MIM + FT** | 25% | 3 | **0.9567** | **18.70** |
| L²ViT, scratch | 10% | 3 | 0.9270 | 22.15 |
| **v2 energy MIM + FT** | 10% | 3 | **0.9436** | **20.82** |

- v2 vs scratch: +0.0079 AUC and −1.33 GeV at 100% labels; +0.0128 and −1.90 GeV at 25%; +0.0167 and −1.32 GeV at 10% (all p < 0.001).
- The gap holds against a 60-epoch scratch baseline (+0.0069 AUC, p < 0.001), so it is not a matter of total training compute.
- v1 pixel MIM is no better than scratch at any label fraction. The target, not the act of pretraining, is what matters.
- With 25% of the labels, v2 (0.9567) exceeds scratch trained on all of them (0.9558).
- Seed ensemble (5 seeds) with flip TTA: AUC 0.9669, MAE 15.95 GeV.
- Mass, by class: v2 reduces MAE for both classes (Y=0: 15.67 → 14.14 GeV; Y=1: 20.36 → 19.24 GeV), so it is not only re-using the class decision. A class-median predictor that uses the true class scores 27.07 GeV.

## 5. Auditing the mask

**The leak.** At the 5 × 5 scale, 51.5% of patches are occupied. The energy-aware mask therefore hides 0.6 × 0.515 + 0.1 × 0.485 ≈ 36% of patches, and a hidden patch is occupied with probability 0.86, against 0.52 for a random patch. The set of hidden positions is a noisy map of the jet.

**Mask-only control.** Pretrain with the encoder input replaced by zeros, so the model sees only which patches are hidden.

| Pretraining (scored on the same energy-aware validation masks) | Error |
|---|---|
| zero predictor | 0.144 |
| best constant (per-channel mean of hidden patches) | 0.118 |
| per-position mean, ignoring the mask (no leak possible) | 0.098 |
| per-position mean of hidden patches (own mask bit only) | 0.095 |
| mask only (no image) | 0.092 |
| uniform mask, image visible | 0.083 |
| uniform mask + occupied-patch weight 6 | 0.077 |
| energy-aware mask (v2) | 0.076 |

**Choosing the reference matters.** A leak is what the mask tells the model beyond what it could know without the mask. A blind model can always learn where jets usually are, so the right reference is the per-position mean that ignores the mask (0.098), not zero or a global constant. Against it, the mask alone takes the error from 0.098 to 0.092: (0.098 − 0.092) / (0.098 − 0.076) ≈ 28% of v2's improvement needs no image. About half of that (≈16%) comes from each patch's own mask bit; the rest from the pattern of neighbouring mask bits. The same numbers read against a global constant give 63%, and against zero 77%: naive references overstate the leak by up to 2.7×. Our own earlier notes used the 77% and 63% figures before we found this. The toy study below checks the method where the true leak is known.

**Checking the method on synthetic jets.** We generate 22,000 synthetic jet images (20,000 to train, 2,000 to score; 37% of pixels occupied), hide 36% of pixels, and bias the mask towards occupied pixels by a ratio r. For r = 1 the mask is uniform and carries no information, so the true leak is zero. For each r we train the same small network twice, once on the image and once on the mask alone, and measure the leak exactly as for the E2E data (3 seeds, 3,000 steps each).

| Bias r | P(occupied \| hidden) | Mask information, bits/pixel | Leak vs per-position mean | Leak vs global constant |
|---|---|---|---|---|
| 1 (uniform) | 0.371 | 0.000 | 0.4% | 36% |
| 2 | 0.542 | 0.050 | 72% | 82% |
| 6 | 0.781 | 0.301 | 91% | 92% |
| 20 | 0.923 | 0.593 | 94% | 93% |

Under the uniform mask the per-position reference gives 0.4%, consistent with zero, while the global-constant reference reports a 36% "leak" that cannot exist: the mask-only model has simply learned where jets usually are. The leak then grows with the bias, as it should. On these dense synthetic jets a 6× bias leaks far more (91%) than the same bias on the E2E images (28%), where the image carries much more than the mask pattern can.

**A second, independent dataset: simulated quark/gluon jets.** We repeat the test on the public Pythia8 quark/gluon jets of Komiske et al. [13] (Zenodo 3164691), binned into 16×16 jet images (log of summed pT per cell, centred on the pT-weighted centroid, R = 0.4). We draw 22,000 of the 200,000 jets (20,000 to train, 2,000 to score); 9.8% of cells are occupied, and we hide 15%. Everything else is as above (3 seeds, 3,000 steps).

| Bias r | P(occupied \| hidden) | Mask information, bits/cell | Leak vs per-position mean | Leak vs global constant |
|---|---|---|---|---|
| 1 (uniform) | 0.099 | 0.000 | −0.1% | 70% |
| 2 | 0.180 | 0.008 | 13% | 76% |
| 6 | 0.395 | 0.090 | 63% | 87% |
| 12 | 0.568 | 0.217 | 90% | 96% |

The picture is the same on these jets. Under a uniform mask the per-position reference reports no leak (−0.1%, all three seeds within ±0.2%), while the global-constant reference reports 70%, an artefact twice the size of the one on synthetic jets because these jet images are sparser and more sharply centred. The true leak rises smoothly with the bias and with the mask's information content. Seeds agree to within 0.3 points at every ratio.

![Leak estimate against mask bias](fig_leak.png)

*Figure 1. The leak estimate depends on the reference. Against the per-position mean (blue) it is zero under a uniform mask and rises with the bias; against a global constant (orange) it reports 36% and 70% leaks under a uniform mask, where none can exist. Means of 3 seeds; seed spread is under 0.3 points everywhere.*

**Leak-free pretraining.** A uniform mask with the same expected hidden fraction (0.358):

| A vs B | Labels | ΔAUC [95% CI], p | ΔMAE (GeV), p |
|---|---|---|---|
| uniform vs scratch | 100% | +0.0075 [+0.0040, +0.0111], < 0.001 | −1.42, < 0.001 |
| uniform vs scratch | 10% | +0.0127 [+0.0070, +0.0186], < 0.001 | −0.76, < 0.001 |
| v2 (energy mask) vs uniform | 100% | +0.0004, 0.339 | +0.08, 0.744 |
| v2 (energy mask) vs uniform | 10% | +0.0039 [+0.0007, +0.0073], 0.010 | −0.57, < 0.001 |

The pretraining gain survives without the leak. At full labels the two masks are indistinguishable. At 10% labels the energy-aware mask keeps a small, significant edge.

**Study 1: putting the emphasis in the loss instead of the mask.** A uniform mask, with hidden occupied patches weighted 6 (= 0.6 / 0.1), gives occupied patches the same expected share of the loss as the energy-aware mask, without the mask carrying any information.

- Pretext loss: 0.0774, against 0.0832 for uniform and 0.0762 for v2. 83% of the gap is closed.
- Downstream, 10% labels (3 seeds): AUC 0.9339, MAE 22.04 GeV. This is below both v2 (0.9436, 20.82) and the unweighted uniform mask (0.9397, 21.39).
- Downstream, 100% labels (3 seeds): AUC 0.9635, MAE 16.96 GeV. Same AUC as v2 (−0.0003, p = 0.61) but a worse mass (+0.33 GeV, p = 0.996).

Reading: weighting the loss towards occupied patches makes the pretext task easier to score well on, but it doesn't produce better features. Lower pretext loss, from a different objective, did not mean a better representation.

**Study 1B: a harder leak-free task.** The same uniform mask and weight 6, but hiding 60% of patches: the energy-aware mask's rate on occupied patches. If v2's low-label edge comes from hiding most of each jet, rather than from the leak, this should recover it.

| Labels | v2 (energy mask) | uniform, 0.36 | uniform 0.36, weight 6 | **uniform 0.6, weight 6** |
|---|---|---|---|---|
| 100%, AUC / MAE GeV | 0.9637 / 16.63 | 0.9633 / 16.54 | 0.9635 / 16.96 | **0.9644 / 16.63** |
| 10%, AUC / MAE GeV | 0.9436 / 20.82 | 0.9397 / 21.39 | 0.9340 / 22.04 | **0.9428 / 20.72** |

Seed means; 5 seeds for v2 at 100% labels, 3 otherwise.

- Against v2 at 10% labels: −0.0008 AUC [−0.0036, +0.0019], p = 0.72; −0.10 GeV [−0.38, +0.17], p = 0.24. No detectable difference.
- Against the plain uniform mask at 10% labels: +0.0031 AUC [−0.0000, +0.0064], p = 0.027; −0.67 GeV [−0.97, −0.36], p < 0.001.
- At 100% labels all four pretrained models are within 0.0011 AUC of each other, and none differs from v2 (p ≥ 0.23).
- Pretext loss, scored on the energy-aware validation mask: 0.0774, the same as study 1 (0.0774), against 0.0762 for v2.

Reading: the leak-free recipe matches the leaky one. v2's low-label edge over the uniform mask came from the masking ratio on occupied patches, not from the mask revealing the jet. Studies 1 and 1B also have the same pretext loss but differ by 0.0088 AUC and 1.32 GeV at 10% labels: the pretext loss does not rank them. We recommend uniform masking at a high ratio with a loss weight on occupied patches as the default for sparse detector images: it gives the same downstream result with nothing for the model to read off the mask.

## 6. How much unlabelled data? (study 3)

v2's recipe, the same 5,531 steps of batch 128, but pretraining on 6,000 or 20,000 of the 59,000 unlabelled jets. Fixed steps isolate data diversity from compute: the 6,000-jet run sees each jet about 118 times, the full run about 12 times. We fine-tune at 10% labels (3 seeds each) and, for the 6,000-jet run, at 100% (3 seeds). The 6,000- and 20,000-jet runs were trained on a Kaggle T4 GPU; to separate hardware from data, we also repeated the 6,000-jet pretraining and its fine-tunes on the Apple-silicon GPU used everywhere else.

| Unlabelled jets | Pretext loss (held-out) | 10% labels: AUC / MAE (GeV) | 100% labels: AUC / MAE (GeV) |
|---|---|---|---|
| none (scratch) | | 0.9270 / 22.15 | 0.9562 / 18.06 |
| 6,000 | 0.0766 | 0.9464 / 20.82 | 0.9636 / 16.73 |
| 6,000, repeated on the Apple GPU | 0.0763 | 0.9438 / 21.21 | 0.9635 / 16.76 (2 seeds) |
| 20,000 | 0.0765 | 0.9495 / 20.62 | not run |
| 59,000 (v2) | 0.0762 | 0.9436 / 20.82 | 0.9633 / 16.66 |

| A vs B | Labels | ΔAUC [95% CI], p | ΔMAE (GeV), p |
|---|---|---|---|
| 6k vs 59k | 100% | −0.0001 [−0.0022, +0.0020], 0.54 | +0.10 [−0.15, +0.36], 0.79 |
| 6k vs 59k | 10% | +0.0027 [−0.0000, +0.0055], 0.026 | −0.00 [−0.27, +0.27], 0.50 |
| 20k vs 59k | 10% | +0.0059 [+0.0027, +0.0092], < 0.001 | −0.21 [−0.49, +0.07], 0.073 |
| 20k vs 6k | 10% | +0.0031 [−0.0000, +0.0064], 0.026 | −0.21 [−0.48, +0.06], 0.069 |
| 6k vs scratch | 10% | +0.0194 [+0.0141, +0.0251], < 0.001 | −1.33 [−1.72, −0.94], < 0.001 |

*p is one-sided for A better, from the paired bootstrap over test jets; it does not include the variation between pretraining runs.*

- **A tenth of the unlabelled data gives the full benefit.** Pretraining on 6,000 jets matches 59,000 at 100% labels (ΔAUC −0.0001, ΔMAE +0.10 GeV, both inside the test-set noise) and gives the full low-label gain over scratch (+0.0194 AUC, −1.33 GeV at 10% labels).
- **More data did not help, and we do not claim that less helps.** At 10% labels the 20,000-jet run scored 0.0059 AUC above the full run. But each row is one pretraining run, and the bootstrap only measures test-set sampling. Repeating the identical 6,000-jet pretraining on different hardware moved the 10%-label AUC by 0.0026 and the MAE by 0.39 GeV, which is as large as the 6k-versus-59k gap. The 20k gap is about twice that spread; with one pretraining run per size we treat it as unresolved, not as an effect.
- **No overfitting of the pretext task.** The held-out reconstruction loss is the same within 0.0004 for 6,000, 20,000 and 59,000 jets, even though the 6,000-jet run repeats each jet about 118 times.
- **Practical reading.** For this task and model size, the unlabelled sample is not the bottleneck. A collaboration with a few thousand unlabelled events can expect the same gain.

## 7. Model size and patch size

Both use the leak-free recipe of section 5 (uniform mask hiding 60% of patches, occupied-patch loss weight 6), fine-tuned at 10% and 100% labels with 3 seeds. Both were trained on a Kaggle T4 GPU with the same code, splits and seeds. Re-running every saved model on the Apple GPU reproduced its stored test predictions to within 0.002 in probability and 0.2 GeV in mass.

**A larger backbone (L²ViT-M: width 256, 8 layers, 8 heads, 6.5M parameters, against 1.26M).**

| Model | 10% labels: AUC / MAE (GeV) | 100% labels: AUC / MAE (GeV) |
|---|---|---|
| 1.26M, scratch | 0.9270 / 22.15 | 0.9562 / 18.06 |
| 6.5M, scratch | 0.9206 / 23.14 | 0.9562 / 18.27 |
| 1.26M, pretrained | 0.9428 / 20.72 | 0.9644 / 16.63 |
| 6.5M, pretrained | **0.9496** / **20.56** | **0.9658** / 16.81 |

| A vs B | Labels | ΔAUC [95% CI], p | ΔMAE (GeV), p |
|---|---|---|---|
| 6.5M pretrained vs 6.5M scratch | 10% | +0.0290 [+0.0216, +0.0364], < 0.001 | −2.57 [−3.09, −2.06], < 0.001 |
| 6.5M pretrained vs 6.5M scratch | 100% | +0.0096 [+0.0056, +0.0137], < 0.001 | −1.46 [−1.89, −1.03], < 0.001 |
| 6.5M pretrained vs 1.26M pretrained | 10% | +0.0068 [+0.0032, +0.0105], < 0.001 | −0.16 [−0.46, +0.13], 0.14 |
| 6.5M pretrained vs 1.26M pretrained | 100% | +0.0014 [−0.0008, +0.0037], 0.11 | +0.19 [−0.10, +0.48], 0.89 |
| 6.5M scratch vs 1.26M scratch | 10% | −0.0064 [−0.0105, −0.0022], 0.998 | +0.99 [+0.69, +1.29], 1.000 |

- **Without pretraining, the larger model is no better, and with 720 labelled jets it is worse** (−0.0064 AUC, +0.99 GeV): it overfits.
- **With pretraining, it is the best model we trained.** At 10% labels the pretraining gain on the 6.5M model (+0.0290 AUC, −2.57 GeV) is 1.8 times the gain from the same recipe on the 1.26M model (+0.0158 AUC, −1.43 GeV), and the pretrained 6.5M model beats the pretrained 1.26M model by 0.0068 AUC (p < 0.001, all 9 seed pairs). At 100% labels the gap shrinks to +0.0014 AUC (not significant), and the mass error does not improve.
- **Reading.** Pretraining is what lets the extra capacity be used when labels are scarce. This is the low-label regime that motivates self-supervision for detector data.

**Finer patches (3 × 3 pixels, 2,025 tokens, against 5 × 5 and 625).** The linear attention keeps the cost linear in the number of tokens, so 3 × 3 patches are affordable (about 3.2 times the tokens). The question is whether finer tokens help a sparse image.

| Patch | 10% labels: AUC / MAE (GeV) | 100% labels: AUC / MAE (GeV) |
|---|---|---|
| 5 × 5 | 0.9428 / 20.72 | 0.9644 / 16.63 |
| 3 × 3 | 0.9412 / 21.04 | 0.9633 / 17.45 |

Finer patches do not help. Classification is unchanged (−0.0016 and −0.0011 AUC, neither significant), and the mass error is 0.82 GeV worse at 100% labels ([+0.49, +1.15]). At the 3 × 3 scale most tokens are empty, so the model spends its capacity on more, emptier tokens. We report this negative result because linear attention makes the finer grid tempting.

![Every recipe at 10% labels](fig_models.png)

*Figure 2. Test AUC and mass MAE at 10% labels (720 labelled jets), seed-mean with the 95% bootstrap interval over test jets. The intervals are for each model alone and overlap; the comparisons in the tables are paired (every model scored on the same resampled jets), which removes the shared test-set noise and is what the p-values use.*

## 8. Related work

**Masked image modelling.** MAE [1] and SimMIM [2] pretrain vision transformers by hiding random patches and regressing their pixels. MAE showed that a high masking ratio (75%) works best on natural images; our leak-free recipe likewise needs a high ratio (60%) to match the energy-aware mask. Several methods choose *which* patches to hide from the image content, for example from a teacher's attention (AttMask [3]) or from a predicted reconstruction loss (hard patches mining [4]). Any such content-dependent mask makes the mask pattern a function of the image, which is the situation our mask-only control is designed to measure. Our energy-aware mask is the simplest case: it depends on the image through patch occupancy alone.

**Self-supervised learning for jets.** JetCLR [5] learns jet representations contrastively, with symmetry and infrared-and-collinear-safe augmentations. Masked particle modelling [6] and its tokenizer-free follow-up [7] mask particles in an unordered set and predict them; OmniJet-α [8] transfers from autoregressive jet generation to tagging; J-JEPA [9] predicts the representations of masked subjets. These work on particle sets. We work on detector-level E2E images [10], where an image-native masked-modelling recipe applies directly but the images are sparse, which is what motivates the energy target and the leak audit.

**Linear attention.** Our backbone follows L²ViT [11], which pairs linear global attention with a local concentration module and local window attention, keeping the cost linear in the number of tokens. This is what makes the 3 × 3-patch experiment (2,025 tokens) affordable on one GPU.

**Concurrent work in the same repository.** The ML4SCI/CMS repository has a GSoC 2026 project on linear-attention ViTs for E2E jet classification with MAE pretraining (ML4SCI/CMS PR #31). Its reported best AUC is 0.9236 on its own split and task. The numbers are not comparable to ours until that model is reproduced on our split, which we leave to future work.

**The leak audit.** We could not find a mask-only control, or a per-position reference for it, in the masked-modelling work for particle physics that we reviewed. We do not claim the idea is new in general: in attribution evaluation, pixel-removal scores are known to be driven by information leaking through the shape of the removed region rather than its values [12].

### References

1. K. He, X. Chen, S. Xie, Y. Li, P. Dollár, R. Girshick. Masked Autoencoders Are Scalable Vision Learners. CVPR 2022. arXiv:2111.06377.
2. Z. Xie et al. SimMIM: A Simple Framework for Masked Image Modeling. CVPR 2022. arXiv:2111.09886.
3. I. Kakogeorgiou et al. What to Hide from Your Students: Attention-Guided Masked Image Modeling. ECCV 2022. arXiv:2203.12719.
4. H. Wang, K. Song, J. Fan, Y. Wang, J. Xie, Z. Zhang. Hard Patches Mining for Masked Image Modeling. CVPR 2023. arXiv:2304.05919.
5. B. M. Dillon, G. Kasieczka, H. Olischläger, T. Plehn, P. Sorrenson, L. Vogel. Symmetries, Safety, and Self-Supervision. SciPost Phys. 12, 188 (2022). arXiv:2108.04253.
6. T. Golling, L. Heinrich, M. Kagan et al. Masked Particle Modeling on Sets: Towards Self-Supervised High Energy Physics Foundation Models. Mach. Learn.: Sci. Technol. 5, 035074 (2024). arXiv:2401.13537.
7. M. Leigh, S. Klein, F. Charton, T. Golling, L. Heinrich, M. Kagan, I. Ochoa, M. Osadchy. Is Tokenization Needed for Masked Particle Modelling? Mach. Learn.: Sci. Technol. 6, 025075 (2025). arXiv:2409.12589.
8. J. Birk, A. Hallin, G. Kasieczka. OmniJet-α: The First Cross-Task Foundation Model for Particle Physics. Mach. Learn.: Sci. Technol. (2024). arXiv:2403.05618.
9. S. Katel, H. Li, Z. Zhao, F. Mokhtar, J. Duarte. Learning Symmetry-Independent Jet Representations via Jet-Based Joint Embedding Predictive Architecture. arXiv:2412.05333.
10. M. Andrews et al. End-to-End Jet Classification of Quarks and Gluons with the CMS Open Data. Nucl. Instrum. Meth. A 977, 164304 (2020). arXiv:1902.08276.
11. C. Zheng. The Linear Attention Resurrection in Vision Transformer. arXiv:2501.16182 (2025).
12. Y. Rong, T. Leemann, V. Borisov, G. Kasneci, E. Kasneci. A Consistent and Efficient Evaluation Strategy for Attribution Methods. ICML 2022, PMLR 162:18770–18795. arXiv:2202.00449.
13. P. T. Komiske, E. M. Metodiev, J. Thaler. Energy Flow Networks: Deep Sets for Particle Jets. JHEP 01 (2019) 121. arXiv:1810.05165. Dataset: Zenodo 3164691.

## 9. Limitations

- One labelled dataset: 10,000 labelled and 60,000 unlabelled jets (the leak test alone also uses quark/gluon jets). Two backbone sizes, 1.26M and 6.5M.
- 3–5 fine-tuning seeds per row, but one pretraining run per recipe. The bootstrap measures test-set sampling only; repeating one pretraining on other hardware moved the 10%-label AUC by 0.0026, so differences of that size between pretraining recipes are not resolved.
- Training on one Apple-silicon GPU and a free Kaggle T4, so no hyperparameter sweep for the pretraining stage.
- Simulation only. No study of domain shift to real data.

## Reproducibility

Code and results: https://github.com/ishan-one8/ml4sci-prep. Code: `e2e/` (pretraining `pretrain.py`, fine-tuning `finetune.py`, statistics `stats.py`). Every run is written to `results/e2e/runs/<name>/summary.json`, with its config and log. Leak tests: `e2e/toy_leak.py`; figures: `e2e/paper_figures.py`. Pretraining runs used an Apple-silicon GPU (Apple M5) or a Kaggle Tesla T4 (sections 6 and 7 say which).
