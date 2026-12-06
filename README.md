# ML4SCI evaluation tasks

My solutions to the [ML4SCI](https://ml4sci.org/) evaluation tests, done as preparation for Google Summer of Code.
Each task is a self-contained Jupyter notebook that explains the approach, trains the model and reports the required metrics.

| Task | Notebook | Result |
|---|---|---|
| DeepLense, Common Test I: multi-class classification of strong lensing images | [deeplense_common_test_1.ipynb](notebooks/deeplense_common_test_1.ipynb) | **macro AUC 0.9952**, accuracy 96.7% on the held-out set |
| SYMBA, Common Task 1.1: tokenize the AI Feynman equations | [symba_test_2_6.ipynb](notebooks/symba_test_2_6.ipynb), [feynman_tokenizer.py](symba/feynman_tokenizer.py) | 100/100 equations round-trip exactly, 32-token vocabulary |
| SYMBA, Specific Test 2.6: transformer-seeded genetic programming | [symba_test_2_6.ipynb](notebooks/symba_test_2_6.ipynb), [symba/](symba/) | exact recovery **48/100 vs 18/100** for plain GP (p < 1e-8), 28/100 for a random-seed control |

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
