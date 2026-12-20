#!/usr/bin/env bash
# Study 3: how much unlabelled data does the pretraining need?
# Same recipe as v2 (energy target, energy-aware mask), same 5,531 optimiser steps,
# but drawn from 6,000 or 20,000 unlabelled jets instead of all 59,000. Holding the
# steps fixed means the only change is data diversity, not compute.
# The 59,000-jet point is v2 itself. Fine-tune on 10% of the labels (where
# pretraining matters most), 3 seeds; then 100% for the smallest subset (does even a little data help at full labels?).
# One GPU job at a time; resumable (finished steps are skipped).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
DATA=${DATA:-~/ml4sci-data/e2e}; RUNS=results/e2e/runs
mkdir -p results/e2e/logs

run() {   # name, then finetune.py arguments
  local name=$1; shift
  if [[ -f "$RUNS/$name/summary.json" ]]; then echo "skip $name"; return; fi
  python e2e/finetune.py --data "$DATA" "$@" 2>&1 | tee "results/e2e/logs/$name.log" | grep -E "params|TEST" || true
  [[ -f "$RUNS/$name/summary.json" ]] || { echo "FAILED $name"; exit 1; }
  echo "done $name $(date +%H:%M)"
}

pretrain() {   # out dir, then pretrain.py arguments
  local out=$1; shift
  if [[ -f "$out/config.json" ]]; then echo "skip $out"; return; fi
  python e2e/pretrain.py --data "$DATA" --target energy --out "$out" --resume "$@" 2>&1 \
    | tee -a "results/e2e/logs/$(basename "$out").log" | grep -E "occupied|pretraining" || true
  [[ -f "$out/config.json" ]] || { echo "FAILED $out"; exit 1; }
  echo "done $out $(date +%H:%M): $(python -c 'import json, sys; r = json.load(open(sys.argv[1]))[-1]; print({k: round(v, 4) for k, v in r.items()})' "$out/log.json")"
}


study3() {   # n unlabelled jets, then label subsets
  local n=$1; shift
  local tag="v2-n$((n / 1000))k"
  pretrain "results/e2e/pretrain_$tag" --n-pretrain "$n" --steps 5531
  for sub in "$@"; do
    for s in 0 1 2; do
      sfx=$([[ $sub == train ]] && echo "" || echo "_${sub#train_}")
      run "l2vit_finetune-${tag}_train${sfx}_s$s" --mode finetune --tag "$tag" --subset "$sub" --seed "$s" \
        --pretrained "results/e2e/pretrain_$tag/backbone.pt"
    done
  done
}

study3 6000 train_10
study3 20000 train_10
study3 6000 train
echo STUDY3_DONE
