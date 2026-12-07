#!/usr/bin/env bash
# Every training run behind the Task 2h results, in order. Run from the repo root:
#     bash e2e/run_all.sh
# A run whose summary.json already exists is skipped, so the script can be
# restarted after an interruption.
set -euo pipefail
source .venv/bin/activate

DATA=${DATA:-~/ml4sci-data/e2e}
RUNS=results/e2e/runs
SEEDS=${SEEDS:-"0 1 2"}

run() {   # run <arch> <mode> <subset> <seed> [extra args]
  local name="$1_$2_$3_s$4"
  if [[ -f "$RUNS/$name/summary.json" ]]; then echo "skip $name"; return; fi
  python e2e/finetune.py --data "$DATA" --arch "$1" --mode "$2" --subset "$3" --seed "$4" ${FT_ARGS:-} "${@:5}" \
    2>&1 | tee "results/e2e/logs/$name.log" | grep -E "params|TEST" || true
  [[ -f "$RUNS/$name/summary.json" ]] || { echo "FAILED $name"; exit 1; }
}

mkdir -p results/e2e/logs
PT=results/e2e/pretrain/backbone.pt

# 1. supervised baselines on all labelled training jets
for s in $SEEDS; do run l2vit scratch train "$s"; done
for s in $SEEDS; do run softmax scratch train "$s" --micro 32; done   # same batch of 128, in chunks of 32 to fit in memory

# 2. self-supervised pretraining on the unlabelled jets
until [[ -f $DATA/pretrain_index.npy ]]; do echo "waiting for the unlabelled cache"; sleep 300; done
if [[ ! -f results/e2e/pretrain/config.json ]]; then
  python e2e/pretrain.py --data "$DATA" ${PT_ARGS:-} 2>&1 | tee results/e2e/logs/pretrain.log | grep -E "pretraining|'epoch': [0-9]+\.0," || true
  [[ -f results/e2e/pretrain/config.json ]] || { echo "FAILED pretrain"; exit 1; }
fi

# 3. fine-tuning, then label efficiency (25% and 10% of the labelled training jets)
for s in $SEEDS; do run l2vit finetune train "$s" --pretrained $PT; done
for sub in train_25 train_10; do
  for s in $SEEDS; do run l2vit scratch "$sub" "$s"; done
  for s in $SEEDS; do run l2vit finetune "$sub" "$s" --pretrained $PT; done
done

DATA="$DATA" python e2e/summarize.py
echo ALL_DONE
