#!/usr/bin/env bash
# Final Part-B TEST evaluation (run once, after every validation config). Run from midterm_b/.
# Needs runs/b3_final_*, results/b1_losses and the validation fine-tuning run (results/b5_finetune/selected/).
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
for cfg in b4_eval_losses_test.yaml b4_eval_final_test.yaml b5_finetune_test.yaml; do
  echo "============================================================"
  echo "FINAL TEST: $cfg"
  python train.py --config "configs/$cfg"
done
echo "All Part-B final-test tasks completed. Results: results/final_test/"
