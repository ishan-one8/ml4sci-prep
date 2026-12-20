# ML4SCI evaluation tasks

My solutions to the [ML4SCI](https://ml4sci.org/) evaluation tests, done as preparation for Google Summer of Code.
Each task is a self-contained Jupyter notebook that explains the approach, trains the model and reports the required metrics.

| Task | Notebook | Result |
|---|---|---|
| DeepLense, Common Test I: multi-class classification of strong lensing images | [deeplense_common_test_1.ipynb](notebooks/deeplense_common_test_1.ipynb) | **macro AUC 0.9952**, accuracy 96.7% on the held-out set |
| SYMBA, Common Task 1.1: tokenize the AI Feynman equations | [symba_test_2_6.ipynb](notebooks/symba_test_2_6.ipynb), [feynman_tokenizer.py](symba/feynman_tokenizer.py) | 100/100 equations round-trip exactly, 32-token vocabulary |
| SYMBA, Specific Test 2.6: transformer-seeded genetic programming | [symba_test_2_6.ipynb](notebooks/symba_test_2_6.ipynb), [symba/](symba/) | exact recovery **48/100 vs 18/100** for plain GP (p < 1e-8), 28/100 for a random-seed control |
| E2E, Specific Task 2h: linear attention ViT, pretrained, for mass regression and classification | [e2e_test_2h.ipynb](notebooks/e2e_test_2h.ipynb), [e2e/](e2e/) | fine-tuned: **AUC 0.964, mass MAE 16.6 GeV** vs 0.956 and 18.0 GeV from scratch (5 seeds each, every v2 seed beats every scratch seed, paired bootstrap p < 0.001); the gap holds against a tuned, 60-epoch scratch baseline; with 25% of the labels it matches scratch trained on all of them; 5-seed ensemble with flip TTA: AUC 0.967, MAE 16.0 GeV |

## Paper

The E2E work grew into a preprint: **Where does masked pretraining help on calorimeter jet images? Energy targets, a masking leak, and label efficiency** (Ishan Kumar, 2026).

- Zenodo: [doi:10.5281/zenodo.25445625](https://doi.org/10.5281/zenodo.25445625)
- PDF and LaTeX source: [paper/](paper/)

```bibtex
@misc{kumar2026maskedpretraining,
  author    = {Kumar, Ishan},
  title     = {Where does masked pretraining help on calorimeter jet images? Energy targets, a masking leak, and label efficiency},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25445625},
  url       = {https://doi.org/10.5281/zenodo.25445625}
}
```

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

---

## SYMBA Common Task 1.1: tokenizing the AI Feynman equations

**Data.** `FeynmanEquations.csv` (100 equations). The MIT AI Feynman page now returns 404, so the file comes from the Internet Archive snapshot of 30 June 2025 (sha256 `54d5de8c…af0e4e`).

**Format: prefix (Polish) notation.** `m*v**2/2` becomes `div mul x1 pow x2 INT+ 2 INT+ 2`.

- An operator comes before its arguments, so no brackets are needed and every sequence has exactly one parse tree.
- Prefix order is the order in which a tree is built top-down. A decoder can therefore track how many subtrees are still open, and constrain its sampling with that count (used in Test 2.6).
- **Variables become `x1 … xn`** in the order the CSV lists them. The model learns structure, not physics names, and the vocabulary stays fixed across equations.
- **Integers are a sign token plus digits** (`INT+ 1 2` = 12). Ten digit tokens cover any integer, where one token per number would not.
- **Normal forms:** rationals become `div`, `x**(1/2)` becomes `sqrt`, `x**-k` becomes `div 1 …`, a negative coefficient becomes `neg`, and a sum starts from a positive term (`x2 - x1` → `sub x2 x1`).
- Binary `add`/`mul` only, so sequence length grows linearly with the expression.

**Checks.** Each token sequence is decoded back to SymPy and compared with the original (`simplify(decoded − original) == 0`): **100/100** match. The vocabulary is **32 tokens**. Lengths run from 3 to 39 tokens, median 13. 14 unit tests cover the encoder, the decoder and every equation (`symba/test_feynman_tokenizer.py`).

**Data problems found and fixed.** Six rows list fewer variables than their formula uses, or more:

| Equation | Problem | Fix |
|---|---|---|
| I.18.12, I.18.14 | `theta` used but not listed | added from the formula |
| I.38.12, III.19.51 | `epsilon` used but not listed | added |
| III.10.19 | `Bz` used but not listed | added |
| II.37.1 | 6 variables listed, formula uses 3 | kept the 3 used |

Variables added this way are sampled from [1, 5], the most common range in the file.

## SYMBA Specific Test 2.6: a transformer that seeds genetic programming

### Idea

Genetic programming (GP) starts from random expressions. Earlier ML4SCI work seeded DEAP GP with a language model's guesses: PIGP / SymbolicDPO (2024) and SymbolicGRPO (2026). This test builds the same pipeline from scratch:

1. **A seed model** reads the data points and writes candidate equations in the Task 1.1 token format.
2. **GP** starts from a population in which the best-ranked candidates replace random individuals, and evolves them.

### Seed model ([model.py](symba/model.py), [synthetic.py](symba/synthetic.py))

- **Encoder.** Each data point (up to 9 inputs and the output) becomes 30 features: signed log, squashed value and a present flag per slot. A 3-layer Transformer encoder **without positional encodings** reads the 100 points as a set, so their order does not matter.
- **Decoder.** A 4-layer Transformer (d = 256, 8 heads) writes the prefix tokens. The model has 6.7 M parameters.
- **Grammar-constrained sampling.**
  - Digits are allowed only after `INT+` and `INT-`.
  - Only the dataset's own variables can appear.
  - `<eos>` is allowed exactly when the prefix tree is complete, and length is capped at 64 tokens.
  - As a result, every sample is a valid equation.
- **Training data: synthetic equations only.**
  - Random trees in the style of Lample & Charton.
  - Operator weights favour `mul`, `div` and `sqrt`, as in AI Feynman. Powers are small integers. A transcendental function is never nested inside another.
  - Variable counts follow the AI Feynman distribution, and ranges are random positive intervals.
- **No leakage.** A filter evaluates every synthetic equation on a fixed probe set and compares it with the 100 targets under every order of their variables. It rejects any match (about 4% of samples). The filter catches 100/100 targets when they are fed in directly. The model therefore never trains on a benchmark equation, even with its variables renamed.
- **Training.** 20,000 steps × 128 equations, AdamW, cosine schedule, fp16 on an Apple M5 GPU (109 minutes). Final validation loss is 1.32, next-token accuracy 54%.

![Training curves](results/symba/training.png)

### Genetic programming ([gp_search.py](symba/gp_search.py))

**Configuration.** Same as PIGP / SymbolicGRPO:

- population 500, 30 generations;
- half-and-half initialisation of depth 1 to 3;
- automatic ε-lexicase selection;
- one-point crossover (0.7) and uniform mutation (0.2);
- height limit 12;
- protected `div`, `pow`, `exp`, `log` and `sqrt`.

`asin` and `neg` are added so that every AI Feynman equation can be expressed. A run stops early once the training error is numerically zero.

**Seeding.** Same as PIGP: the full random population is drawn first, then its first *k* individuals are replaced by the top-*k* candidates. Seeded and unseeded runs with the same seed therefore share all other random draws.

**An independent implementation.** The SYMBA repository has no licence, so no code is copied; only the configuration is matched.

**Faster selection.** DEAP's `selAutomaticEpsilonLexicase` loops over Python lists and took about 50 s per generation (500 individuals × 200 cases). It also becomes slow once seeding fills the population with clones, because no case can separate them. The vectorised version applies the same rule with the same random draws, and stops once the remaining candidates are identical. A unit test checks that it picks exactly the same individuals as DEAP's function, with and without clones. 13 benchmark runs were re-run after the change and gave bit-identical results.

### Benchmark ([run_benchmark.py](symba/run_benchmark.py))

- **Data.** For each equation, 200 training points and 1,000 test points are drawn uniformly from the CSV ranges with a fixed seed per equation. The test points are used only for scoring.
- **Candidates.** 256 model samples per equation and seed, conditioned on 100 of the training points, de-duplicated and ranked by training R². Scoring them is counted in the evaluation budget.
- **Methods.**

  | Method | What it does |
  |---|---|
  | `gp` | plain GP |
  | `gp+nn2` | top 10 model candidates seeded (2% of the population, PIGP's scale) |
  | `gp+nn20` | top 100 model candidates seeded (20%) |
  | `gp+rand20` | **control:** the top 100 of 256 equations from the same random generator, without the model. It separates "the model helps" from "any seeding helps". |
  | `nn` | the best model candidate alone, no GP |

- **Metrics.**
  - **Exact recovery:** the result is symbolically equal to the true equation. SymPy with positive symbols, a 20 s limit, and a timeout counts as a failure.
  - **Functional recovery:** test R² ≥ 0.99, SymbolicGRPO's definition.
- **Scale.** All 100 equations × 3 seeds × 5 methods = 1,500 runs. SymbolicGRPO's 10 test equations are reported separately.

### Results

| Method | Exact (100) | Functional (100) | Exact (10) | Functional (10) | Median evaluations to an exact solve |
|---|---|---|---|---|---|
| GP (no seeding) | 18.3 (16–20) | 47.3 (46–50) | 3.7 (3–5) | 6.0 (4–8) | 2,387 |
| GP + 100 random seeds (control) | 28.0 (25–33) | 63.3 (61–65) | 5.7 (5–7) | 7.3 (7–8) | 1,888 |
| GP + 10 model seeds (2%) | **48.0** (46–50) | 74.3 (71–78) | 7.3 (7–8) | **8.7** (8–9) | 744 |
| GP + 100 model seeds (20%) | **48.0** (47–49) | **74.7** (71–79) | **7.7** (7–8) | **8.7** (8–9) | 744 |
| Model alone (best of 256) | 38.0 (38–38) | 47.3 (46–48) | 7.0 (7–7) | 7.0 (7–7) | 221 |

Each cell is the mean over 3 seeds, with the minimum and maximum in brackets.

Paired comparisons over the 100 equations use the per-equation success rate across seeds: a Wilcoxon signed-rank test and a bootstrap 95% CI.

| Comparison | Metric | Difference (equations) | 95% CI | Better / worse | p |
|---|---|---|---|---|---|
| model seeds (20%) vs plain GP | exact | +29.7 | [+22.3, +37.0] | 44 / 0 | 4e-9 |
| model seeds (20%) vs plain GP | functional | +27.3 | [+20.7, +34.0] | 50 / 2 | 8e-10 |
| model seeds (20%) vs random seeds | exact | +20.0 | [+13.7, +26.3] | 34 / 1 | 3e-7 |
| model seeds (20%) vs random seeds | functional | +11.3 | [+5.0, +17.7] | 28 / 7 | 0.001 |
| random seeds vs plain GP | exact | +9.7 | [+5.0, +14.7] | 21 / 3 | 2e-4 |

![Recovery by method](results/symba/recovery.png)

![Exact recovery against compute](results/symba/budget.png)

### What the results show

- **Seeding with the model multiplies exact recovery by 2.6** (18 → 48 of 100). No equation that plain GP solved in any seed was lost; 44 equations improved and none got worse.
- **The control matters.** Seeding with random expressions also helps (+10 exact, +16 functional): extra diversity alone makes GP fit better. The model adds +20 exact on top of that, so most of the gain comes from what it learned. For approximate fits (functional) the gap to the control is smaller (+11), because GP can often reach R² ≥ 0.99 from any reasonable start. Getting the **right formula** is where the model makes the difference.
- **Ten seeds are enough.** 2% and 20% seeding give the same result. The useful information is in the model's top few guesses.
- **Model and GP complement each other.**
  - The model alone recovers 38 equations from 256 samples. It finds the structure but cannot repair a nearly-right guess.
  - GP alone rarely finds structure with more than three variables.
  - Together they recover 48. In the budget plot, the seeded runs solve 38% of runs within about 800 evaluations, and GP then adds about 10 more points.
- **Difficulty grows with the number of variables.** With model seeding, exact recovery is 82% for equations with 2 variables, 55% with 3, 38% with 4–5, and 11% with 6. 44 equations were not solved exactly by any method. They are mostly long: a median of 19 tokens, against 9 for the solved ones. Examples are I.32.17, I.41.16 (Planck's law), III.9.52, II.6.15a and the relativistic formulas I.48.2 and I.15.3x.
- **Against SymbolicGRPO's 10 equations.** SymbolicGRPO reports 20/30 exact and 24/30 functional recoveries, against 16/30 and 21/30 for PIGP + SymbolicDPO. Here, seeded GP reaches 23/30 and 26/30, and plain GP 11/30 and 18/30. The data sampling and the operator set differ, so this is context, not a head-to-head comparison.

### Limitations and next steps

- **No fitted real-valued constants.** Every AI Feynman constant is an integer, a rational or π, so this did not matter here. Real data would need constant fitting (BFGS on placeholder constants, as in NeSymReS).
- **Data drawn from the CSV ranges.** The official AI Feynman data files are no longer online, so points are drawn from the CSV ranges. Noise-free data makes exact recovery easier than on measured data.
- **Next steps:**
  1. Feed GP's best individuals back to the model, alternating search and generation, the way SymbolicGRPO uses GP feedback as a reward.
  2. Fine-tune the model with GRPO on synthetic tasks, using GP-refined equations as rewards.
  3. Train longer, on more points, with noise added.

### Reproduce

```bash
.venv/bin/pip install -r requirements.txt
CSV=~/ml4sci-data/aifeynman/FeynmanEquations.csv
python symba/feynman_tokenizer.py --csv $CSV                     # Task 1.1 -> results/symba/feynman_tokens.json
python symba/train_seed_model.py --csv $CSV --steps 20000        # ~2 h on an Apple M5 GPU
python symba/sample_candidates.py --csv $CSV                     # ~5 min
python symba/run_benchmark.py --csv $CSV --procs 9               # 1,500 runs, resumable
python symba/summarize.py                                        # tables and figures
cd symba && python -m pytest -q                                  # 26 tests
```

---

## E2E Specific Task 2h: linear attention vision transformers for mass regression and classification

Train a linear-scale attention vision transformer on jet images, fine-tune it with a low learning rate for classification (with a mass-regression head as well), and compare it with the same model trained from scratch. 80% of the labelled jets are for training and 20% for testing.

### Data ([data.py](e2e/data.py))

- **Unlabelled:** 60,000 jets (125 × 125 pixels, 8 channels), used for pretraining. **Labelled:** 10,000 jets with the class `Y`, balanced (48.8% `Y = 1`).
- **Mass target.** The CERNBox labelled file has no mass. Its NERSC copy, `Dataset_Specific_labelled_full_only_for_2i.h5` (the file the task names for fine-tuning), also holds the jet mass `m` and `pT`. Its jets and labels are byte-identical, so `m` comes from it. `Y = 1` jets have a median mass of 180 GeV and `Y = 0` jets 103 GeV.
- **Lossless cache.** Every pixel is an integer from 0 to 255 stored as float32, so the images are cached as uint8, checked chunk by chunk. 98.8% of pixels are zero.
- **No leakage.** Each jet is hashed. The 10,000 labelled jets are all distinct. Unlabelled jets that also appear in the labelled file are removed from pretraining.
- **Splits.** A stratified 20% test split (2,000 jets). 10% of the remaining 8,000 is a validation split (800), leaving 7,200 for training. Nested subsets of 25% (1,800) and 10% (720) of the training jets measure label efficiency.
- **Every choice is made on the validation split:** the checkpoint, and which seed's weights are released. Each model sees the test split once, at the end of its run.

### Model ([model.py](e2e/model.py))

An isotropic **L²ViT** (Zheng et al., 2025): 5 × 5 patches give 625 tokens, width 128, 6 blocks, 4 heads, 1.28M parameters.

- **Linear global attention (LGA).** φ(Q)(φ(K)ᵀV) / (φ(Q)Σφ(K)) with φ = ReLU. Multiplying φ(K)ᵀV first gives a d × d matrix, so the cost is linear in the number of tokens. The denominator is computed in fp32 and clamped at 1, so empty tokens are safe.
- **Local window attention (LWA).** Softmax attention inside 5 × 5 token windows. LWA and LGA blocks alternate: LWA keeps local detail sharp, LGA gives global context.
- **Local concentration module (LCM).** Two 7 × 7 depthwise convolutions around GELU and BatchNorm, after every LGA block. It concentrates the spread-out linear attention.
- **Position encoding.** A 3 × 3 depthwise convolution at the start of every block (CPE), so there is no fixed-size position table.
- **Heads.** Mean-pooled tokens feed a classification head (one logit) and a mass-regression head (MLP). The mass is standardised with the training subset's mean and standard deviation. The loss is BCE + Huber.
- **Control: Softmax ViT.** The same scaffold with global softmax attention in every block and no LCM (1.24M parameters).
- **Control: Softmax ViT + LCM.** The softmax ViT with the LCM after every second block, where L²ViT has it (1.28M parameters, the same as L²ViT). The only difference from L²ViT is then the attention.

**Where this differs from the paper.** L²ViT was designed for 224 × 224 natural images. These choices adapt it to 125 × 125 jet images; the paper ablates some of them, so they are listed rather than hidden.

| | L²ViT paper (L²ViT-T) | Here | Why |
|---|---|---|---|
| Layout | hierarchical, 4 stages (strides 4 to 32) | isotropic, one 25 × 25 token grid | a 4-stage pyramid on a 25 × 25 grid would end at about 3 × 3 tokens |
| Window size (LWA) | 7 × 7 | 5 × 5 | 25 is divisible by 5, not by 7, so 5 × 5 windows tile the grid with no padding |
| Linear-attention denominator | clamped at 1e2, with a learnable scale *s* | clamped at 1, no scale | on sparse images many tokens give φ(K) ≈ 0; the clamp only guards the division. Not ablated here |
| Size | ImageNet-scale models | 1.28M parameters | 8,000 labelled jets; the cost benchmark below uses the same width |
| LCM | LN → DWConv 7 × 7 → GELU → BN → DWConv 7 × 7 | same | |
| Position encoding | CPE (3 × 3 depthwise convolution) | same | |

The plain softmax control drops the LCM as well as linear attention, so a difference against it can come from either. The softmax + LCM control separates the two: it differs from L²ViT only in the attention.

**BatchNorm on sparse images.** In the first run the validation AUC was 0.93 but the accuracy swung between 0.49 and 0.88 from one evaluation to the next. The cause was the LCM's BatchNorm: on images that are 98.8% empty, some of its channels have a running variance near 4e-4, so a small lag in the running mean is amplified about 50 times at evaluation. With batch statistics the accuracy was a steady 0.87. Two fixes were tried:
- LayerNorm in place of BatchNorm removed the swing but learned several times more slowly;
- **precise BatchNorm** (Wu & Johnson, 2021) keeps the paper's BatchNorm and recomputes its statistics on 2,560 fixed training jets before every evaluation. This is the fix used.

### Cost against tokens ([benchmark_cost.py](e2e/benchmark_cost.py))

Two blocks, forward and backward, at the model's width (batch 16, Apple M5 GPU, 16 GB):

| Tokens | 625 | 1,225 | 2,025 | 3,025 | 4,225 |
|---|---|---|---|---|---|
| L²ViT (ms per jet) | 2.7 | 5.0 | 7.8 | 12.0 | 17.8 |
| Softmax ViT (ms per jet) | 3.4 | 12.0 | 28.6 | 6,121 (swapping) | out of memory |

At this dataset's 625 tokens the two cost about the same. Finer patches, which keep more substructure, are affordable only with linear attention.

![Cost against tokens](results/e2e/cost.png)

### Pretraining ([pretrain.py](e2e/pretrain.py))

- **Masked image modelling (SimMIM style).** Hidden patches are replaced by a learned mask token inside the token grid, so window attention and the convolutions still see a full image. A linear decoder predicts a target for each hidden patch, and the loss covers hidden patches only.
- **Energy-aware masking.** Uniform masking would mostly ask the model to predict empty pixels. Instead, each patch with any deposit is hidden with probability 0.6 and each empty patch with probability 0.1 (about 220 of 625 patches per jet).
- **Two pretext targets**, each trained for 12 epochs on 59,000 unlabelled jets (5,531 steps, about 100 minutes):
  - **v1, pixels:** the 5 × 5 × 8 pixels of each hidden patch, L1 loss.
  - **v2, patch energy:** log(1 + energy) summed over each hidden patch, per channel, so 8 numbers per patch, MSE loss.

**Why v1 failed, and how v2 was chosen.** Fine-tuning from v1 did not beat training from scratch at any label fraction (table below). Reading the pretraining loss against predictors that ignore the context ([mim_baselines.py](e2e/mim_baselines.py), on the same 1,000 held-out jets) shows why:

| Held-out loss on hidden patches | v1 (L1, pixels) | v2 (MSE, patch energy) |
|---|---|---|
| Predict zero everywhere | 0.0114 | 0.144 |
| Constant per channel | – | 0.118 |
| Mean of the visible neighbouring patches | – | 0.103 |
| **Trained encoder, after 12 epochs** | **0.0104** | **0.0762** |

An occupied patch holds about 5 hits in its 200 pixels. For an L1 loss the best guess for a pixel that is more likely empty than not is zero, so predicting empty patches everywhere is almost optimal: v1 first gets below that line after 7 epochs and ends only 9% below it. The large fall in its loss curve was mostly the model learning to output zeros. The patch energy is dense, and it is the energy flow the mass is computed from. A simple average of the visible neighbours already beats a constant, so the context holds information to learn, and v2 ends 26% below that average.

**In order of events.** All v1 runs, including their single test evaluation, finished before v2 was designed. The v1 failure did not need the test split to be seen: on the validation split, mean over 3 seeds, v1 was already worse than scratch at every label fraction except a tie at 10%:

| Validation split (800 jets) | Scratch AUC / MAE | v1 AUC / MAE | v2 AUC / MAE |
|---|---|---|---|
| 100% labels | 0.9564 / 18.05 | 0.9523 / 18.66 | 0.9637 / 16.86 |
| 25% labels | 0.9489 / 20.28 | 0.9393 / 21.22 | 0.9562 / 19.34 |
| 10% labels | 0.9352 / 21.60 | 0.9362 / 21.99 | 0.9457 / 21.12 |

The v2 target was then chosen from the diagnostic above, on unlabelled jets alone. v2 was run once with every other setting unchanged (same masking, schedule, fine-tuning recipe and seeds), so no choice was tuned on the test split. v2's validation gains match its test gains.

![Pretraining against trivial predictors](results/e2e/pretrain.png)

**Does the mask give the answer away?** ([run_tier3.sh](e2e/run_tier3.sh)) The energy-aware mask hides occupied patches six times as often as empty ones, so the mask itself is a rough map of where the jet deposited energy. Two controls, each pretrained once with every other setting unchanged:
- **Mask only.** The same model and target, but the encoder sees an all-zero image: it can use only where the hidden patches are.
- **Uniform masking.** Every patch is hidden with the same probability (0.36, the same expected number of hidden patches), so the mask carries no information about the jet. It is scored on the energy-aware validation masks too.

| Held-out MSE on hidden patches (energy-aware masks, same 1,000 jets) | v2 target |
|---|---|
| Predict zero everywhere | 0.144 |
| Mean of the visible neighbouring patches | 0.103 |
| Mask only, trained 12 epochs | 0.0918 |
| Uniform masking, trained 12 epochs | 0.0832 |
| **Energy-aware masking (v2)** | **0.0762** |

- **The mask does leak.** The mask-only model beats the neighbour average without seeing a single pixel. Of v2's fall from 0.144 to 0.0762, about three quarters can be reached from the mask pattern alone, so the pretraining loss overstates how much was learned from the jets.
- **The jets still add to it.** v2 ends 17% below the mask-only model.
- **The fine-tuning gain does not come from the leak.** Pretraining with uniform masking, where the mask holds nothing, gives the same gain with all labels (AUC 0.9633 against 0.9637, MAE 16.54 against 16.63 GeV; no significant difference). With 10% of the labels energy-aware masking is ahead (+0.004 AUC, −0.57 GeV, p < 0.05). The target is what makes pretraining work; the masking scheme helps a little when labels are scarce.

### Fine-tuning against training from scratch ([finetune.py](e2e/finetune.py))

- **Shared setup.** Both runs use the same architecture, training jets, batches and augmentation (random flips in η and φ). Optimiser: AdamW (weight decay 0.05), cosine schedule with 5% warm-up, about 30 epochs (at least 450 steps). The checkpoint with the lowest validation loss is kept. 3 seeds each, 5 for the two headline rows (scratch and v2 with all labels).
- **Scratch.** Random weights, learning rate 1e-3.
- **Fine-tuned.** The pretrained backbone (v1 or v2) trains with a low learning rate, 1e-4; the new heads use 1e-3.

### Results

Mean ± standard deviation over the seeds (5 for scratch and v2 with all labels, 3 otherwise), on the 2,000-jet test split. Mass resolution is half the width of the central 68% of (predicted − true) / true.

| Model | Labels | Accuracy | ROC AUC | Mass MAE (GeV) | Mass resolution | Mass R² |
|---|---|---|---|---|---|---|
| L²ViT, from scratch | 100% | 0.885 ± 0.005 | 0.9558 ± 0.0020 | 17.96 ± 0.26 | 0.154 ± 0.004 | 0.728 ± 0.007 |
| L²ViT, from scratch, 60 epochs | 100% | 0.887 ± 0.003 | 0.9568 ± 0.0011 | 17.79 ± 0.22 | 0.154 ± 0.005 | 0.731 ± 0.007 |
| Softmax ViT, from scratch | 100% | 0.888 ± 0.004 | 0.9566 ± 0.0014 | 19.02 ± 0.40 | 0.164 ± 0.003 | 0.694 ± 0.016 |
| Softmax ViT + LCM, from scratch | 100% | 0.890 ± 0.002 | 0.9579 ± 0.0009 | 17.83 ± 0.80 | 0.156 ± 0.009 | 0.732 ± 0.021 |
| L²ViT, pretrained (v1: pixels) + fine-tuned | 100% | 0.887 ± 0.006 | 0.9539 ± 0.0016 | 18.51 ± 0.64 | 0.162 ± 0.006 | 0.717 ± 0.024 |
| **L²ViT, pretrained (v2: patch energy) + fine-tuned** | 100% | **0.902 ± 0.004** | **0.9637 ± 0.0013** | **16.63 ± 0.44** | **0.142 ± 0.002** | **0.772 ± 0.016** |
| L²ViT, pretrained (v2, uniform masking) + fine-tuned | 100% | 0.903 ± 0.004 | 0.9633 ± 0.0012 | 16.54 ± 0.45 | 0.143 ± 0.004 | 0.777 ± 0.012 |
| L²ViT, from scratch | 25% | 0.876 ± 0.004 | 0.9440 ± 0.0012 | 20.60 ± 0.18 | 0.181 ± 0.004 | 0.654 ± 0.011 |
| L²ViT, pretrained (v1) + fine-tuned | 25% | 0.870 ± 0.008 | 0.9407 ± 0.0033 | 21.41 ± 0.32 | 0.184 ± 0.005 | 0.632 ± 0.006 |
| **L²ViT, pretrained (v2) + fine-tuned** | 25% | **0.895 ± 0.004** | **0.9567 ± 0.0024** | **18.70 ± 0.24** | **0.160 ± 0.003** | **0.713 ± 0.010** |
| L²ViT, from scratch | 10% | 0.859 ± 0.003 | 0.9270 ± 0.0026 | 22.15 ± 0.38 | 0.195 ± 0.008 | 0.606 ± 0.007 |
| L²ViT, pretrained (v1) + fine-tuned | 10% | 0.856 ± 0.009 | 0.9287 ± 0.0057 | 22.11 ± 0.32 | 0.194 ± 0.005 | 0.605 ± 0.009 |
| **L²ViT, pretrained (v2) + fine-tuned** | 10% | **0.876 ± 0.003** | **0.9436 ± 0.0007** | **20.82 ± 0.13** | **0.181 ± 0.003** | **0.643 ± 0.004** |
| L²ViT, pretrained (v2, uniform masking) + fine-tuned | 10% | 0.874 ± 0.003 | 0.9397 ± 0.0020 | 21.39 ± 0.35 | 0.186 ± 0.003 | 0.629 ± 0.015 |

![Label efficiency](results/e2e/label_efficiency.png)

![ROC and mass response](results/e2e/roc_mass.png)

### Is the scratch baseline under-trained? ([run_tier2.sh](e2e/run_tier2.sh))

A pretraining gain means little if the model it is compared with was not given a fair chance. Scratch originally used the heads' learning rate and the same 30-epoch schedule, so both were checked, with every choice made on the validation split:

| Check (scratch, all labels) | Seeds | Validation loss | Test AUC | Test MAE (GeV) |
|---|---|---|---|---|
| Learning rate 5e-4, 30 epochs | 1 (seed 0) | 0.3786 | 0.9543 | 18.31 |
| **Learning rate 1e-3, 30 epochs (used throughout)** | 1 (seed 0) | **0.3582** | 0.9538 | 18.25 |
| Learning rate 2e-3, 30 epochs | 1 (seed 0) | 0.3753 | 0.9577 | 18.45 |
| Learning rate 1e-3, **60 epochs** | 3 | 0.3814 (mean) | 0.9568 | 17.79 |
| Learning rate 1e-3, 30 epochs | 5 | 0.3724 (mean, seeds 0–2) | 0.9558 | 17.96 |
| *v2 fine-tuned, 30 epochs* | 5 | *0.3391 (mean, seeds 0–2)* | *0.9637* | *16.63* |

- **Learning rate.** 1e-3 has the lowest validation loss of the three, so it stayed. 2e-3 happens to score a little higher on test AUC with seed 0, but choosing it for that reason would use the test split; its mass MAE is also worse.
- **Schedule.** Doubling the schedule moves scratch by +0.0010 AUC and −0.17 GeV, neither significant (paired bootstrap p = 0.12 and 0.06), while its validation loss gets worse: the training loss keeps falling and the model starts to overfit, so the best checkpoint comes early anyway. 30 epochs was not too short.
- **v2 against the 60-epoch scratch model:** +0.0069 AUC and −1.16 GeV, p < 0.001 for both, and each of the three long scratch seeds is beaten by each v2 seed on both metrics.

### Is the gain real? ([stats.py](e2e/stats.py))

The ± above is the spread over seeds. The test split is itself a sample of 2,000 jets, and its sampling error is larger: about ±0.007 on AUC and ±0.8 GeV on MAE (95% intervals). Because every model is scored on the same jets, the *difference* between two models is far better determined than either number alone. A **paired bootstrap** (10,000 resamples of the test jets, every model scored on the same resample, seed-mean metrics) measures it, **DeLong's test** compares seed ensembles of equal size, and a one-sided exact **Mann-Whitney test over seeds** turns "every seed beats every seed" into a p-value (with 5 seeds against 5, the smallest possible is 1/252 = 0.004; with 3 against 3 it is 0.05).

| A vs B | Labels | Seeds | ΔAUC [95% CI] | ΔMass MAE, GeV [95% CI] | DeLong (ensembles) | Seeds won (AUC / MAE), Mann-Whitney p |
|---|---|---|---|---|---|---|
| v2 fine-tuned vs scratch | 100% | 5 vs 5 | +0.0079 [+0.0047, +0.0113] | −1.33 [−1.67, −1.00] | p < 0.001 | 25/25 and 25/25, p = 0.004 |
| v2 fine-tuned vs scratch | 25% | 3 vs 3 | +0.0128 [+0.0086, +0.0172] | −1.90 [−2.31, −1.49] | p < 0.001 | 9/9 and 9/9, p = 0.05 |
| v2 fine-tuned vs scratch | 10% | 3 vs 3 | +0.0167 [+0.0113, +0.0223] | −1.32 [−1.73, −0.92] | p < 0.001 | 9/9 and 9/9, p = 0.05 |
| v2 fine-tuned vs scratch, 60 epochs | 100% | 5 vs 3 | +0.0069 [+0.0033, +0.0107] | −1.16 [−1.53, −0.80] | p = 0.003 | 15/15 and 15/15, p = 0.018 |
| v2 vs v1 fine-tuned | 100% | 5 vs 3 | +0.0098 [+0.0058, +0.0140] | −1.88 [−2.31, −1.46] | p < 0.001 | 15/15 and 15/15, p = 0.018 |
| L²ViT scratch vs softmax scratch | 100% | 5 vs 3 | −0.0008 [−0.0039, +0.0023] | −1.06 [−1.44, −0.69] | p = 0.55 | 5/15 and 15/15 |
| L²ViT scratch vs softmax + LCM scratch | 100% | 5 vs 3 | −0.0021 [−0.0044, +0.0002] | +0.13 [−0.10, +0.36] | p = 0.20 | 2/15 and 6/15 |
| softmax + LCM vs softmax scratch | 100% | 3 vs 3 | +0.0013 [−0.0016, +0.0042] | −1.19 [−1.55, −0.84] | p = 0.09 | 7/9 and 8/9 |
| v2 vs v2 with uniform masking | 100% | 5 vs 3 | +0.0004 [−0.0016, +0.0025] | +0.08 [−0.16, +0.33] | p = 0.76 | 9/15 and 8/15 |
| v2 vs v2 with uniform masking | 10% | 3 vs 3 | +0.0039 [+0.0007, +0.0073] | −0.57 [−0.82, −0.31] | p = 0.037 | 9/9 and 9/9, p = 0.05 |
| v2 with uniform masking vs scratch | 100% | 3 vs 5 | +0.0075 [+0.0040, +0.0111] | −1.42 [−1.78, −1.06] | p = 0.003 | 15/15 and 15/15, p = 0.018 |
| v1 fine-tuned vs scratch | 100% | 3 vs 5 | −0.0019 [−0.0050, +0.0013] | +0.55 [+0.21, +0.89] | p = 0.005 (v1 worse) | 2/15 and 4/15 |

Every interval for v2 against scratch excludes zero: v2 is behind in none of the 10,000 resamples, on either metric, at any label fraction. All rows, with the per-model intervals, are in [stats.md](results/e2e/stats.md).

**Does the mass head only learn the class?** A shortcut would be to tell the class apart and output that class's median mass (103 GeV for `Y = 0`, 180 GeV for `Y = 1`, from the training split).

| Mass predictor (test split) | MAE (GeV) | Resolution | R² |
|---|---|---|---|
| Training median, one constant | 42.12 | 0.423 | −0.005 |
| Class median, true class | 27.07 | 0.248 | 0.427 |
| Class median, class predicted by the v2 model | 25.62 | 0.239 | 0.500 |
| **L²ViT, v2 fine-tuned (seed mean)** | **16.63** | **0.142** | **0.772** |

Within each class, where the class median is the best constant, the model still explains much of the mass spread:

| Class (test jets) | Class median, MAE | Scratch MAE / R² | v2 MAE / R² |
|---|---|---|---|
| `Y = 0` (1,024) | 26.78 | 15.67 / 0.666 | 14.14 / 0.719 |
| `Y = 1` (976) | 27.36 | 20.36 / 0.385 | 19.24 / 0.484 |

### Flip TTA and a seed ensemble

Two standard additions at inference time, reported **next to** the single-model numbers above, not instead of them. Test-time augmentation (TTA) averages the four flips used in training. It was kept because it lowered the validation loss in 41 of the 46 runs. The ensemble averages all seeds of a setting (5 for scratch and v2 with all labels, 3 otherwise). Neither choice looked at the test split.

| Model | Labels | Single model (seed mean) AUC / MAE | + TTA | Seed ensemble + TTA: AUC / accuracy / MAE / resolution / R² |
|---|---|---|---|---|
| L²ViT, from scratch (5 seeds) | 100% | 0.9558 / 17.96 | 0.9577 / 17.72 | 0.9611 / 0.892 / 16.98 / 0.146 / 0.749 |
| L²ViT, from scratch, 60 epochs (3 seeds) | 100% | 0.9568 / 17.79 | 0.9580 / 17.43 | 0.9612 / 0.893 / 16.84 / 0.145 / 0.752 |
| Softmax ViT, from scratch | 100% | 0.9566 / 19.02 | 0.9577 / 18.92 | 0.9596 / 0.889 / 18.53 / 0.160 / 0.706 |
| Softmax ViT + LCM, from scratch | 100% | 0.9579 / 17.83 | 0.9597 / 17.49 | 0.9620 / 0.892 / 16.96 / 0.148 / 0.752 |
| L²ViT, pretrained (v1) + fine-tuned | 100% | 0.9539 / 18.51 | 0.9546 / 18.40 | 0.9561 / 0.888 / 18.10 / 0.159 / 0.727 |
| **L²ViT, pretrained (v2) + fine-tuned (5 seeds)** | 100% | **0.9637 / 16.63** | **0.9648 / 16.46** | **0.9669 / 0.909 / 15.95 / 0.135 / 0.788** |
| L²ViT, pretrained (v2, uniform masking) + fine-tuned | 100% | 0.9633 / 16.54 | 0.9639 / 16.30 | 0.9658 / 0.906 / 15.86 / 0.137 / 0.790 |
| L²ViT, from scratch | 25% | 0.9440 / 20.60 | 0.9462 / 20.34 | 0.9491 / 0.879 / 19.83 / 0.170 / 0.674 |
| **L²ViT, pretrained (v2) + fine-tuned** | 25% | **0.9567 / 18.70** | **0.9575 / 18.54** | **0.9596 / 0.899 / 18.09 / 0.155 / 0.727** |
| L²ViT, from scratch | 10% | 0.9270 / 22.15 | 0.9306 / 21.92 | 0.9356 / 0.867 / 21.33 / 0.188 / 0.627 |
| **L²ViT, pretrained (v2) + fine-tuned** | 10% | **0.9436 / 20.82** | **0.9446 / 20.67** | **0.9468 / 0.879 / 20.19 / 0.172 / 0.659** |
| L²ViT, pretrained (v2, uniform masking) + fine-tuned | 10% | 0.9397 / 21.39 | 0.9398 / 21.29 | 0.9434 / 0.882 / 20.60 / 0.180 / 0.649 |

The ensemble helps every setting (AUC +0.002 to +0.009, MAE −0.3 to −1.0 GeV) and leaves the ranking unchanged. It helps the weaker models a little more, so the v2 gain over scratch narrows (100% labels, 5-seed ensembles: ΔAUC +0.0058, ΔMAE −1.03 GeV) and stays significant (DeLong p < 0.001). The v2 ensemble is five 1.28M-parameter models, 6.4M parameters in all.

### What the results show

- **Pretraining with the right target helps at every label fraction.** With all labels, fine-tuning from v2 lowers the mass MAE from 17.96 to 16.63 GeV (7%), sharpens the resolution from 0.154 to 0.142, and raises the AUC from 0.956 to 0.964 (5 seeds each). At every fraction, each v2 seed beats each scratch seed on both AUC and mass MAE (25 of 25 seed pairs with all labels, Mann-Whitney p = 0.004), and the paired bootstrap puts every gain well outside the test-set sampling error (p < 0.001).
- **The baseline was given a fair chance.** Scratch's learning rate was the best of three on validation, and a 60-epoch schedule changed it by +0.001 AUC and −0.17 GeV, neither significant. The pretraining gain is not an artefact of an under-trained baseline.
- **It saves labels.** With 25% of the labels (1,800 jets), v2 matches the scratch model trained on all 7,200 in AUC (0.957 against 0.956) and accuracy (0.895 against 0.885), and comes within 0.8 GeV of it on mass. With 10% (720 jets) it scores about what scratch does with 25%.
- **The pretext target decides whether pretraining helps.** v1 used the same data, architecture, masking and schedule and gave nothing. A loss curve that falls steeply is not evidence of learning on images this sparse; it has to be read against a predictor that ignores the context.
- **The mass head learns more than the class.** Telling the class apart and quoting its median mass gives an MAE of 25.6 GeV at best; the model reaches 16.6, and within each class it still explains 48–72% of the mass variance.
- **Linear attention matches softmax attention at the same size, and costs far less.** L²ViT regresses the mass better than the plain softmax ViT (17.96 against 19.02 GeV, p < 0.001), but the LCM explains that: adding it to the softmax ViT gives 17.83 GeV, and L²ViT against softmax + LCM, both 1.28M parameters, shows no significant difference on either metric (ΔAUC −0.002, ΔMAE +0.13 GeV). At 625 tokens they cost about the same; at 2,025 tokens L²ViT is 3.7 times faster, and from 3,025 tokens softmax attention does not fit in 16 GB. The case for linear attention here is cost, not accuracy.
- **The target, not the mask, drives the pretraining gain.** The energy-aware mask leaks where the energy is, but uniform masking gives the same fine-tuning gain with all labels.
- **Where the mass is hard.** Every model over-predicts light jets (+12 to +19% at 75 GeV) and under-predicts heavy ones (−8 to −11% at 210 GeV), the usual pull towards the mean of the training masses. The resolution is worst near 130 GeV, where the two classes overlap; v2 narrows it (0.17 against 0.21 from scratch, seed 0).

### Limitations and next steps

- Five seeds for the headline rows, three elsewhere, and one pretraining run per target. The gains are significant against test-set sampling (paired bootstrap) and across seeds, but the pretraining itself was not repeated with other seeds.
- The scratch learning-rate sweep used one seed, and the schedule check stopped at 60 epochs. Neither moved scratch much, so a wider search is unlikely to close the gap, but it was not run.
- The pretraining loss is inflated by the energy-aware mask: about three quarters of its fall can be reached from the mask alone. The fine-tuning gain does not depend on it (uniform masking gives the same gain), but the pretraining loss should be read against the mask-only line, not against zero.
- The cost advantage of linear attention was measured, but no model was trained above 625 tokens, where it would matter.
- The fine-tuning recipe (backbone learning rate 1e-4, 30 epochs) was fixed in advance and not tuned for v2. Layer-wise learning-rate decay or a longer schedule may help further.
- The mass response is biased towards the mean. A calibration fitted on the validation split, or a loss that weights the mass range evenly, would address it.
- **Next:** use the cost advantage of linear attention for finer patches (2,025 or more tokens) that keep more jet substructure; combine the energy target with a hit-occupancy target; pretrain longer and on more unlabelled jets; check the released weights on the independent sample.

### Weights and an independent sample

- **Released weights.** [`weights/`](weights) holds, for each model trained on all labels, the seed with the lowest validation loss: `l2vit_finetune-v2.pt` (the main model), `l2vit_finetune.pt` (v1), `l2vit_scratch.pt` and `softmax_scratch.pt`. Each checkpoint carries the mass normalisation, so predictions come out in GeV. The two pretrained backbones are `pretrained_backbone_v2.pt` and `pretrained_backbone.pt`.
- **The ensemble.** [`weights/ensemble_v2/`](weights/ensemble_v2) holds all five seeds of the main model.
- **Running them on new data.** [`predict.py`](e2e/predict.py) runs them on any HDF5 file with a `jet` array of shape (N, 125, 125, 8). If the file also holds `Y` and `m`, it prints the metrics. The input must look like the training data: raw, non-negative pixel values, channels last. A wrong shape, NaN or negative values stop the run, and inputs that look already normalised give a warning.

```bash
python e2e/predict.py --weights weights/l2vit_finetune-v2.pt --h5 independent_sample.h5             # single model
python e2e/predict.py --weights weights/ensemble_v2/*.pt --tta --h5 independent_sample.h5          # ensemble + TTA
```

The notebook re-evaluates the released weights on the test split, compares them with the numbers each training run recorded, and rebuilds the ensemble's numbers with `predict.py`.

### Reproduce

```bash
.venv/bin/pip install -r requirements.txt
# Dataset_Specific_Unlabelled.h5 and Dataset_Specific_labelled.h5 in ~/ml4sci-data/e2e
python e2e/data.py                    # caches, checks, splits (m and pT are read from the NERSC copy)
bash e2e/run_all.sh                   # v1 pretraining and 21 runs, resumable
bash e2e/run_v2.sh                    # v2 pretraining and its 9 runs (about 13 h in all on an Apple M5 GPU)
bash e2e/run_tier2.sh                 # scratch LR sweep, 60-epoch scratch, seeds 3 and 4 for the headline rows
bash e2e/run_tier3.sh                 # softmax + LCM control, uniform-mask and mask-only pretraining
python e2e/mim_baselines.py           # trivial predictors for the pretraining losses
python e2e/infer_all.py && python e2e/stats.py   # predictions with TTA, bootstrap, DeLong, baselines, ensemble
python e2e/benchmark_cost.py          # cost against tokens
python tools/build_e2e.py && cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace e2e_test_2h.ipynb
cd e2e && python -m pytest -q         # 17 tests
```
