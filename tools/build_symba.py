"""Builds notebooks/symba_test_2_6.ipynb from the cells below.

The notebook walks through Task 1.1 and Test 2.6 on small examples and shows the
full benchmark results. The heavy steps (training, the 1,500-run benchmark) are
scripts in symba/; the notebook reads their outputs.
"""

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# SYMBA evaluation: Common Task 1.1 and Specific Test 2.6

**Task 1.1.** Tokenize the target equations of the AI Feynman dataset (`FeynmanEquations.csv`) and explain the choices.

**Test 2.6.** Use a transformer to seed a generative symbolic-regression method, building on earlier ML4SCI work
(PIGP, 2024, and SymbolicGRPO, 2026, both of which seed DEAP genetic programming).

**What this notebook does**

1. Tokenizes all 100 equations and checks that every one decodes back to the same expression.
2. Shows the seed model (a set encoder over the data points and a transformer decoder) and samples equations for a test case.
3. Seeds genetic programming with those samples and compares it with plain GP on one equation.
4. Loads the full benchmark (100 equations, 5 methods, 3 seeds) and its paired statistics.

The model is trained only on random synthetic equations. Any synthetic equation that equals an AI Feynman target, under any order of its variables, is rejected, so the benchmark is never seen in training.
""")

code(r"""
import json, os, sys
from pathlib import Path
import numpy as np
import torch
from IPython.display import Image, Markdown, display

sys.path.insert(0, str(Path("../symba").resolve()))
from feynman_tokenizer import tokenize_all
from feynman_data import load_benchmark
from gp_search import run_gp, tokens_to_deap
from model import SeedModel, sample
from synthetic import N_POINTS, VOCAB, encode_points
from sample_candidates import rank

CSV = Path(os.environ.get("FEYNMAN_CSV", "~/ml4sci-data/aifeynman/FeynmanEquations.csv")).expanduser()
RES = Path("../results/symba")
device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
print("device", device)
""")

md(r"""
## 1. Task 1.1: tokenization

Choices, in short (the README has the full rationale):

- **Prefix (Polish) notation.** An operator comes before its arguments, so no brackets are needed and every sequence has exactly one parse tree. It is also the order in which a tree is generated top-down, which suits an autoregressive decoder.
- **Variables renamed to `x1 … xn`** in the order the CSV lists them. The model learns structure, not physics symbol names, and the vocabulary stays fixed.
- **Integers as a sign token plus digits** (`INT+ 1 2` = 12). A small closed vocabulary covers any integer.
- **Rationals become `div`**, `x**(1/2)` becomes `sqrt`, a negative coefficient becomes `neg`.
- **Lossless.** Every token sequence is decoded back and compared with SymPy.
""")

code(r"""
eqs = tokenize_all(CSV)
lengths = [len(e.tokens) for e in eqs]
vocab = sorted({t for e in eqs for t in e.tokens})
print(f"{len(eqs)} equations, vocabulary {len(vocab)} tokens, length min {min(lengths)} / median {int(np.median(lengths))} / max {max(lengths)}")
for e in eqs[:3] + [e for e in eqs if e.name in ("I.48.2", "II.11.27")]:
    print(f"\n{e.name}: {e.formula}\n  -> {' '.join(e.tokens)}")
""")

md(r"""
## 2. The seed model

- **Encoder:** each data point (up to 9 inputs and the output) becomes 30 features (signed log, squashed value, present flag per slot). A Transformer encoder **without positional encodings** reads the 100 points as a set, so their order does not matter.
- **Decoder:** a 4-layer Transformer writes the equation in the Task 1.1 token format.
- **Grammar-constrained sampling:** digits only after `INT+`/`INT-`, only the variables the dataset has, and `<eos>` exactly when the prefix tree is complete. Every sample is a valid equation.
- **Training:** 20,000 steps × 128 random synthetic equations (Lample & Charton-style trees), AdamW, cosine schedule, about 2 hours on an Apple M5 GPU.
""")

code(r"""
display(Image(RES / "training.png"))
ckpt = torch.load(RES / "seed_model.pt", map_location=device)
model = SeedModel().to(device); model.load_state_dict(ckpt["model"]); model.eval()
print(f"checkpoint step {ckpt['step']}, {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
""")

code(r"""
bench = {b.name: b for b in load_benchmark(CSV)}
b = bench["II.38.3"]   # Young's modulus: F = Y A x / d
pts = torch.from_numpy(encode_points(b.X_train[:N_POINTS], b.y_train[:N_POINTS])).to(device)
torch.manual_seed(0)
cands = rank(sample(model, pts, b.n_vars, 256), b.X_train, b.y_train)
print("true:", " ".join(b.tokens))
for c in cands[:5]:
    print(f"train R2 {c['train_r2']:.6f}   {' '.join(c['tokens'])}")
""")

md(r"""
## 3. Seeding genetic programming

The GP follows the PIGP / SymbolicGRPO configuration: population 500, 30 generations, half-and-half initialisation of depth 1 to 3,
automatic ε-lexicase selection, one-point crossover (0.7), uniform mutation (0.2), height limit 12.
Seeding replaces the first *k* individuals of the random population with the best-ranked model samples, as PIGP does.
""")

code(r"""
b = bench["I.43.16"]
pts = torch.from_numpy(encode_points(b.X_train[:N_POINTS], b.y_train[:N_POINTS])).to(device)
torch.manual_seed(0)
cands = rank(sample(model, pts, b.n_vars, 256), b.X_train, b.y_train)
plain = run_gp(b.X_train, b.y_train, b.n_vars, seed=0)
seeded = run_gp(b.X_train, b.y_train, b.n_vars, seed=0, seeds=[c["tokens"] for c in cands], max_seeded=100)
print("true   :", tokens_to_deap(b.tokens))
for name, r in [("plain", plain), ("seeded", seeded)]:
    print(f"{name:7s}: MSE {r.train_mse:.3g}, {r.evaluations} evaluations, {r.generations} generations -> {r.best}")
""")

md("## 4. Full benchmark: 100 equations × 5 methods × 3 seeds")

code(r"""
display(Markdown((RES / "summary.md").read_text()))
display(Image(RES / "recovery.png"))
display(Image(RES / "budget.png"))
""")

md("## 5. Discussion\n\nSee the README for the discussion, limitations and next steps.")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/symba_test_2_6.ipynb")
print("wrote notebooks/symba_test_2_6.ipynb")
