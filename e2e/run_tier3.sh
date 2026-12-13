#!/usr/bin/env bash
# Tier 3: controls for two claims in the README.
#   A. Is "L²ViT beats softmax on mass" about attention, or about the LCM the
#      softmax control lacks? Softmax ViT with the same LCMs, from scratch, 3 seeds.
#   B. Does the pretraining gain come from the jets or from the energy-aware mask
#      (which marks the occupied patches)?
#      B1. v2 pretraining with uniform masking (same expected number of hidden
#          patches), then fine-tuning on all labels and on 10%, 3 seeds each.
#      B2. a mask-only predictor: same model and target, encoder sees zeros.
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
  echo "done $name"
}

pretrain() {   # out dir, then pretrain.py arguments
  local out=$1; shift
  if [[ -f "$out/config.json" ]]; then echo "skip $out"; return; fi
  python e2e/pretrain.py --data "$DATA" --target energy --out "$out" "$@" 2>&1 \
    | tee "results/e2e/logs/$(basename "$out").log" | grep -E "occupied|pretraining" || true
  [[ -f "$out/config.json" ]] || { echo "FAILED $out"; exit 1; }
  echo "done $out: $(python -c 'import json, sys; r = json.load(open(sys.argv[1]))[-1]; print({k: round(v, 4) for k, v in r.items()})' "$out/log.json")"
}

# A. softmax + LCM, from scratch
for s in 0 1 2; do
  run "softmax-lcm_scratch_train_s$s" --arch softmax-lcm --mode scratch --seed "$s" --micro 32   # as run_all.sh: fits in 16 GB
done

# B1. uniform masking
pretrain results/e2e/pretrain_v2_uniform --mask uniform
for sub in train train_10; do
  for s in 0 1 2; do
    sfx=$([[ $sub == train ]] && echo "" || echo "_${sub#train_}")
    run "l2vit_finetune-v2-uniform_train${sfx}_s$s" --mode finetune --tag v2-uniform --subset "$sub" --seed "$s" \
      --pretrained results/e2e/pretrain_v2_uniform/backbone.pt
  done
done

# B2. mask-only predictor (pretraining loss only)
pretrain results/e2e/pretrain_v2_maskonly --input mask-only
echo TIER3_DONE
