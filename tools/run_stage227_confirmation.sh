#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
run="${STAGE227_ROOT:-$repo/output/stage227/frozen_confirmation_v1}"
python -u -B tools/stage227_confirmation.py \
 --stage226-root "${STAGE226_ROOT:-$repo/output/stage226/adapter_placement_v1}" \
 --stage226-bundle "${STAGE226_BUNDLE:-$repo/docs/experiments/06_sgla_uav_tracking/results/stage226_results_20261129T161503Z_1143927.txt}" \
 --dataset-root "${VISDRONE_SOT_ROOT:-/home/u25600003160604/workspace/datasets/VisDrone-SOT/VisDrone2019-SOT-train}" \
 --checkpoint "${CHECKPOINT:-$repo/output/checkpoints/train/sglatrack/deit_distilled/sglatrack_ep0297.pth.tar}" \
 --exposure-record "${STAGE227_EXPOSURE_RECORD:-$repo/output/stage227/confirmation_exposure.json}" \
 --gpu "${STAGE227_GPU:-0}" --workers "${STAGE227_WORKERS:-2}" --output-dir "$run" "$@"
bundle="$run/stage227_results_$(date -u +%Y%m%dT%H%M%SZ)_$$.txt"
files=(stage227_decision.json manifest.json stage227_roster.csv stage227_model_scope.csv stage227_identity.csv
 stage227_smoke.csv stage227_control_replay.csv stage227_seed_video.csv stage227_group_metrics.csv
 stage227_policy_summary.csv stage227_paired.csv stage227_model_summary.csv stage227_calls.csv
 stage227_recovery_events.csv stage227_execution.csv)
{
 for name in "${files[@]}"; do
  printf '\n===== %s =====\n' "$name"
  cat -- "$run/$name"
 done
} > "$bundle"
printf '[Stage-227] result bundle: %s\n' "$bundle"
