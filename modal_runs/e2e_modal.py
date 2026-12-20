"""Run the E2E pretraining studies on Modal GPUs.

Data: the compressed upload (labelled_u8.npz, unlabelled_u8.npz, targets, index, splits)
lives in the volume under /upload. Each container unpacks it to local disk once, so the
uint8 memmap reads are local, not network reads.
Results: results/e2e on the volume, the same layout as the local repo, so the existing
stats/summarize scripts work on a download of it.

  modal run modal_runs/e2e_modal.py::smoke            # time S/M/L on the GPU (a few minutes)
  modal run modal_runs/e2e_modal.py::study --groups study3,scale_m,scale_l,patch3
  modal volume get ml4sci-e2e results/e2e ./modal_results   # pull results back
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
VOL = "/vol"
WORK = "/root/ml4sci"
DATA = "/tmp/data"
GPU = os.environ.get("E2E_GPU", "A10G")

app = modal.App("ml4sci-e2e")
vol = modal.Volume.from_name("ml4sci-e2e", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "numpy", "scipy", "scikit-learn", "h5py")
    .add_local_dir(REPO / "e2e", f"{WORK}/e2e", ignore=["__pycache__"])
)

SIZES = {"S": (128, 6, 4), "M": (256, 8, 8), "L": (384, 12, 12)}
LEAK_FREE = ["--mask", "uniform", "--occ-weight", "6", "--p-uniform", "0.6"]   # study 1B recipe


def _setup() -> None:
    """Unpack the data to local disk and point results/e2e at the volume."""
    t = time.time()
    os.makedirs(DATA, exist_ok=True)
    import numpy as np
    for f in os.listdir(f"{VOL}/upload"):
        src = f"{VOL}/upload/{f}"
        if f.endswith("_u8.npz"):
            dst = f"{DATA}/{f[:-4]}.npy"
            if not os.path.exists(dst):
                np.save(dst, np.load(src)["x"])
        elif f not in ("dataset-metadata.json", "splits.json"):
            shutil.copy(src, DATA)
    res = Path(f"{VOL}/results/e2e")
    (res / "logs").mkdir(parents=True, exist_ok=True)
    if not (res / "splits.json").exists():
        shutil.copy(f"{VOL}/upload/splits.json", res / "splits.json")
    Path(f"{WORK}/results").mkdir(parents=True, exist_ok=True)
    link = Path(f"{WORK}/results/e2e")
    if not link.exists():
        link.symlink_to(res)
    print(f"data ready in {time.time() - t:.0f}s", flush=True)


def _py(args: list[str], log: str) -> int:
    with open(f"{WORK}/results/e2e/logs/{log}.log", "a") as fh:
        p = subprocess.run([sys.executable, *args], cwd=WORK, stdout=fh, stderr=subprocess.STDOUT)
    vol.commit()
    return p.returncode


@app.function(image=image, gpu=GPU, volumes={VOL: vol}, timeout=6 * 3600, memory=32768)
def pretrain(out: str, args: list[str]) -> dict:
    _setup()
    vol.reload()
    if Path(f"{WORK}/{out}/config.json").exists():
        return {"out": out, "skipped": True}
    t = time.time()
    rc = _py(["e2e/pretrain.py", "--data", DATA, "--target", "energy", "--out", out, "--resume", *args],
             Path(out).name)
    return {"out": out, "rc": rc, "min": round((time.time() - t) / 60, 1)}


@app.function(image=image, gpu=GPU, volumes={VOL: vol}, timeout=4 * 3600, memory=32768)
def finetune(name: str, args: list[str]) -> dict:
    _setup()
    vol.reload()
    if Path(f"{WORK}/results/e2e/runs/{name}/summary.json").exists():
        return {"name": name, "skipped": True}
    t = time.time()
    rc = _py(["e2e/finetune.py", "--data", DATA, *args], name)
    ok = Path(f"{WORK}/results/e2e/runs/{name}/summary.json").exists()
    return {"name": name, "rc": rc, "ok": ok, "min": round((time.time() - t) / 60, 1)}


@app.function(image=image, gpu=GPU, volumes={VOL: vol}, timeout=3600, memory=32768)
def time_sizes() -> dict:
    """Short timed runs per size, to budget the real ones."""
    _setup()
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    out = {}
    for tag, (d, L, h) in SIZES.items():
        size = ["--dim", str(d), "--depth", str(L), "--heads", str(h)]
        for kind, cmd in [
            ("pretrain", ["e2e/pretrain.py", "--data", DATA, "--target", "energy", "--steps", "200",
                          "--n-val", "256", "--out", f"/tmp/smoke_pre_{tag}"]),
            ("finetune", ["e2e/finetune.py", "--data", DATA, "--mode", "scratch", "--subset", "train_10",
                          "--steps", "200", "--evals", "2", "--tag", f"smoke{tag}", "--out", "/tmp/smoke_runs"]),
        ]:
            t = time.time()
            p = subprocess.run([sys.executable, *cmd, *size], cwd=WORK, capture_output=True, text=True)
            out[f"{kind}_{tag}"] = {"sec_200_steps": round(time.time() - t, 1), "rc": p.returncode,
                                   "tail": (p.stdout + p.stderr)[-300:]}
            print(kind, tag, out[f"{kind}_{tag}"]["sec_200_steps"], "s rc", p.returncode, flush=True)
    return out


def _ft_name(mode: str, tag: str, subset: str, seed: int) -> str:
    sfx = "" if subset == "train" else "_" + subset.removeprefix("train_")
    return f"l2vit_{mode}-{tag}_train{sfx}_s{seed}"


def _group(pre_out: str | None, pre_args: list[str], ft_mode: str, tag: str, subsets: list[str],
           ft_extra: list[str]) -> tuple[str | None, list[str], list[tuple[str, list[str]]]]:
    jobs = []
    for sub in subsets:
        for s in (0, 1, 2):
            a = ["--mode", ft_mode, "--tag", tag, "--subset", sub, "--seed", str(s), *ft_extra]
            if pre_out:
                a += ["--pretrained", f"{pre_out}/backbone.pt"]
            jobs.append((_ft_name(ft_mode, tag, sub, s), a))
    return pre_out, pre_args, jobs


def _size(t: str) -> list[str]:
    d, L, h = SIZES[t]
    return ["--dim", str(d), "--depth", str(L), "--heads", str(h)]


GROUPS = {
    # Study 3: v2 recipe, fixed 5,531 steps, fewer unlabelled jets.
    "study3": [
        _group("results/e2e/pretrain_v2-n6k", ["--n-pretrain", "6000", "--steps", "5531"],
               "finetune", "v2-n6k", ["train_10", "train"], []),
        _group("results/e2e/pretrain_v2-n20k", ["--n-pretrain", "20000", "--steps", "5531"],
               "finetune", "v2-n20k", ["train_10"], []),
    ],
    # Model scaling with the leak-free recipe, and a scratch baseline of the same size.
    "scale_m": [
        _group("results/e2e/pretrain_M-u60w6", LEAK_FREE + _size("M"), "finetune", "M-u60w6",
               ["train_10", "train"], _size("M")),
        _group(None, [], "scratch", "M", ["train_10", "train"], _size("M")),
    ],
    "scale_l": [
        _group("results/e2e/pretrain_L-u60w6", LEAK_FREE + _size("L"), "finetune", "L-u60w6",
               ["train_10", "train"], _size("L")),
        _group(None, [], "scratch", "L", ["train_10", "train"], _size("L")),
    ],
    # Finer patches: 3x3 (2,025 tokens), leak-free recipe, S size.
    "patch3": [
        _group("results/e2e/pretrain_p3-u60w6", LEAK_FREE + ["--patch", "3", "--micro", "32"], "finetune", "p3-u60w6",
               ["train_10", "train"], ["--patch", "3", "--micro", "32"]),
    ],
}


@app.local_entrypoint()
def smoke():
    r = time_sizes.remote()
    print(json.dumps(r, indent=1))
    Path(REPO / "modal_runs" / "smoke.json").write_text(json.dumps(r, indent=1))


@app.local_entrypoint()
def study(groups: str = "study3,scale_m,scale_l,patch3"):
    chains = [g for name in groups.split(",") for g in GROUPS[name]]

    def run_chain(chain):
        pre_out, pre_args, jobs = chain
        if pre_out:
            r = pretrain.remote(pre_out, pre_args)
            print("pretrain", r, flush=True)
            if r.get("rc", 0) != 0:
                return [r]
        results = list(finetune.starmap(jobs))
        for r in results:
            print("finetune", r, flush=True)
        return results

    with ThreadPoolExecutor(len(chains)) as ex:
        allres = [r for rs in ex.map(run_chain, chains) for r in rs]
    Path(REPO / "modal_runs" / f"results_{groups.replace(',', '_')}.json").write_text(json.dumps(allres, indent=1))
    print("DONE", groups)
