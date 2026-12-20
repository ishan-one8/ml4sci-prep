"""Run the GPU study queue on this Mac, one job at a time, resumable.

Same jobs and run names as the Kaggle kernels (GROUPS in e2e_modal.py), so a run
finished on either machine is skipped on the other once its folder is copied in.

  .venv/bin/python modal_runs/mac_queue.py study3,patch3,scale_m
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = str(Path("~/ml4sci-data/e2e").expanduser())
LOGS = REPO / "results/e2e/logs"

spec = importlib.util.spec_from_file_location("jobs", REPO / "modal_runs/e2e_modal.py")
jobs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jobs)


def run(cmd: list[str], log: str) -> int:
    with open(LOGS / f"{log}.log", "a") as fh:
        return subprocess.run([sys.executable, *cmd], cwd=REPO, stdout=fh, stderr=subprocess.STDOUT).returncode


def main(groups: list[str]) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for g in groups:
        for pre_out, pre_args, fts in jobs.GROUPS[g]:
            if pre_out and not (REPO / pre_out / "config.json").exists():
                t = time.time()
                rc = run(["e2e/pretrain.py", "--data", DATA, "--target", "energy", "--out", pre_out, "--resume",
                          *pre_args], Path(pre_out).name)
                print(json.dumps({"job": pre_out, "rc": rc, "min": round((time.time() - t) / 60, 1)}), flush=True)
                if rc:
                    print(f"pretrain failed, skipping its fine-tunes: {pre_out}", flush=True)
                    continue
            for name, args in fts:
                if (REPO / "results/e2e/runs" / name / "summary.json").exists():
                    continue
                t = time.time()
                rc = run(["e2e/finetune.py", "--data", DATA, *args], name)
                print(json.dumps({"job": name, "rc": rc, "min": round((time.time() - t) / 60, 1)}), flush=True)
        print(f"GROUP_DONE {g} after {(time.time() - t0) / 3600:.1f} h", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1].split(","))
