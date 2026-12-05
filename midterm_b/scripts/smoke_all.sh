#!/usr/bin/env bash
# End-to-end smoke test of every Part B config (validation AND final-test) through train.py, in README order.
# Synthetic data, one epoch / tiny subsets, no downloads. Writes only to runs_smoke/ and results_smoke/.
#   SSL_TINY_BACKBONE=1 bash scripts/smoke_all.sh      # CPU (tiny CNN instead of ResNet-18)
#   bash scripts/smoke_all.sh                          # GPU, real ResNet-18
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export SSL_FAKE_DATA=1
TMP_CFG="$(mktemp -d)"
LOGS="$(mktemp -d)"
rm -rf runs_smoke results_smoke

# Copy every config, redirecting outputs (runs/ -> runs_smoke/, results/ -> results_smoke/) and config links to the copies.
for f in configs/*.yaml; do
  sed "s#runs/#runs_smoke/#g; s#results/#results_smoke/#g; s#extends: configs/#extends: ${TMP_CFG}/#g; s#base_config: configs/#base_config: ${TMP_CFG}/#g" \
    "$f" > "${TMP_CFG}/$(basename "$f")"
done

run() {
  local name="$1"
  echo "=== ${name} ==="
  if ! python train.py --config "${TMP_CFG}/${name}" --smoke --set trainer.progress=false >"${LOGS}/${name%.yaml}.log" 2>&1; then
    echo "FAILED: ${name}. Last 80 log lines:" >&2
    tail -n 80 "${LOGS}/${name%.yaml}.log" >&2
    return 1
  fi
  tail -n 3 "${LOGS}/${name%.yaml}.log"
}

for c in b1_losses.yaml b1_batch64.yaml b1_analysis.yaml \
         b2_aug_grid.yaml b2_aug_greedy.yaml b2_analysis.yaml \
         b3_final_best.yaml b3_final_default.yaml \
         b4_eval_losses.yaml b4_eval_final.yaml b5_finetune.yaml \
         b4_eval_losses_test.yaml b4_eval_final_test.yaml b5_finetune_test.yaml; do
  run "$c"
done

echo "ALL PART-B SMOKE TESTS PASSED. Figures:"
find results_smoke runs_smoke -maxdepth 3 -name '*.png' -type f | sort
