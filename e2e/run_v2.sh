#!/usr/bin/env bash
# Second pretraining (patch-energy target, see MIMModel) and its fine-tuning runs.
# Waits for run_all.sh to finish so only one GPU job runs at a time.
# Skips anything already done; re-run it to resume.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
DATA=${DATA:-~/ml4sci-data/e2e}; RUNS=results/e2e/runs; SEEDS=${SEEDS:-"0 1 2"}
mkdir -p results/e2e/logs

while pgrep -f "e2e/run_all.sh" >/dev/null; do sleep 60; done

if [[ ! -f results/e2e/pretrain_v2/config.json ]]; then
  python e2e/pretrain.py --data "$DATA" --target energy --out results/e2e/pretrain_v2 \
    2>&1 | tee results/e2e/logs/pretrain_v2.log
fi
[[ -f results/e2e/pretrain_v2/config.json ]] || { echo "FAILED pretrain_v2"; exit 1; }

for sub in train_10 train_25 train; do
  for s in $SEEDS; do
    name="l2vit_finetune-v2_${sub}_s${s}"
    if [[ -f "$RUNS/$name/summary.json" ]]; then echo "skip $name"; continue; fi
    python e2e/finetune.py --data "$DATA" --arch l2vit --mode finetune --tag v2 --subset "$sub" --seed "$s" \
      --pretrained results/e2e/pretrain_v2/backbone.pt 2>&1 | tee "results/e2e/logs/$name.log" | grep -E "params|TEST" || true
    [[ -f "$RUNS/$name/summary.json" ]] || { echo "FAILED $name"; exit 1; }
  done
done
DATA="$DATA" python e2e/summarize.py
echo V2_DONE
