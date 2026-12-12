#!/usr/bin/env bash
# Tier 2: is the scratch baseline under-trained, and do more seeds change the headline?
#   A. scratch learning-rate sweep (5e-4, 2e-3 next to the 1e-3 already run), seed 0, 30 epochs
#   B. scratch at the best of the three by validation loss, 60 epochs, 3 seeds
#   C. two more seeds (3, 4) for the two headline rows: scratch and v2 fine-tuned, all labels
# Every choice reads the validation split only. One GPU job at a time; resumable.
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

# A. learning-rate sweep
run l2vit_scratch-lr5e-4_train_s0 --mode scratch --lr 5e-4 --tag lr5e-4 --seed 0
run l2vit_scratch-lr2e-3_train_s0 --mode scratch --lr 2e-3 --tag lr2e-3 --seed 0
LR=$(python - <<'EOF'
import json
runs = {"1e-3": "l2vit_scratch_train_s0", "5e-4": "l2vit_scratch-lr5e-4_train_s0", "2e-3": "l2vit_scratch-lr2e-3_train_s0"}
loss = {lr: json.load(open(f"results/e2e/runs/{n}/summary.json"))["val"]["loss"] for lr, n in runs.items()}
best = min(loss, key=loss.get)
json.dump({"val_loss": loss, "chosen": best, "rule": "lowest validation loss, seed 0"},
          open("results/e2e/scratch_lr_sweep.json", "w"), indent=2)
print(best)
EOF
)
echo "scratch LR chosen on validation: $LR"

# B. longer schedule: 60 epochs of 7,200 jets at batch 128
for s in 0 1 2; do
  run "l2vit_scratch-long_train_s$s" --mode scratch --lr "$LR" --steps 3375 --tag long --seed "$s"
done

# C. extra seeds for the headline rows
for s in 3 4; do
  run "l2vit_finetune-v2_train_s$s" --mode finetune --tag v2 --seed "$s" --pretrained results/e2e/pretrain_v2/backbone.pt
  run "l2vit_scratch_train_s$s" --mode scratch --seed "$s"
done
echo TIER2_DONE
