#!/usr/bin/env bash
# Study 1: leak-free masking. The energy-aware mask hides occupied patches 6x more
# often, so the mask pattern itself maps the jet. Here the mask is uniform (independent
# of the jet, so it carries nothing) and the emphasis on occupied patches moves into
# the loss: weight p_signal / p_empty = 6, which gives occupied patches the same
# expected share of the loss as the energy-aware mask.
#   A. uniform, hidden fraction matched to the energy-aware mask (0.358), weight 6
#   B. uniform, hidden fraction 0.6 (the energy mask's rate on occupied patches), weight 6
# Each: pretrain, then fine-tune on 10% and 100% of the labels, 3 seeds.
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

variant() {   # tag, then pretrain.py arguments
  local tag=$1; shift
  pretrain "results/e2e/pretrain_$tag" --mask uniform --occ-weight 6 "$@"
  for sub in train_10 train; do
    for s in 0 1 2; do
      sfx=$([[ $sub == train ]] && echo "" || echo "_${sub#train_}")
      run "l2vit_finetune-${tag}_train${sfx}_s$s" --mode finetune --tag "$tag" --subset "$sub" --seed "$s" \
        --pretrained "results/e2e/pretrain_$tag/backbone.pt"
    done
  done
}

variant v2-uw6
variant v2-u60w6 --p-uniform 0.6
echo STUDY1_DONE
