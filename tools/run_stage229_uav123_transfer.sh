#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
run="${STAGE229_ROOT:-$repo/output/stage229/frozen_uav123_transfer_v1}"
python -u -B tools/stage229_uav123_transfer.py \
 --stage226-root "${STAGE226_ROOT:-$repo/output/stage226/adapter_placement_v1}" \
 --stage226-bundle "${STAGE226_BUNDLE:-$repo/docs/experiments/06_sgla_uav_tracking/results/stage226_results_20261129T161503Z_1143927.txt}" \
 --dataset-root "${UAV123_ROOT:-/home/u25600003160604/workspace/datasets/UAV123}" \
 --checkpoint "${CHECKPOINT:-$repo/output/checkpoints/train/sglatrack/deit_distilled/sglatrack_ep0297.pth.tar}" \
 --gpu "${STAGE229_GPU:-0}" --output-dir "$run" "$@"
bundle="$run/stage229_results_$(date -u +%Y%m%dT%H%M%SZ)_$$.txt"
files=(stage229_decision.json manifest.json stage229_roster.csv stage229_model_scope.csv stage229_smoke.csv
 stage229_seed_video.csv stage229_source_model.csv stage229_group_metrics.csv stage229_summary.csv
 stage229_paired.csv stage229_sequence_equal.csv stage229_model_summary.csv stage229_execution.csv)
{
 for name in "${files[@]}"; do
  printf '\n===== %s =====\n' "$name"
  cat -- "$run/$name"
 done
} > "$bundle"
printf '[Stage-229] result bundle: %s\n' "$bundle"
