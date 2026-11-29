#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
run="${STAGE226_ROOT:-$repo/output/stage226/adapter_placement_v1}"
python -u -B tools/stage226_adapter_placement.py \
  --stage208-root "${STAGE208_ROOT:-$repo/output/stage208/paired_state_interaction_v1}" \
  --stage194-root "${STAGE194_ROOT:-$repo/output/stage194/module_ablation_v1}" \
  --stage225-root "${STAGE225_ROOT:-$repo/output/stage225/training_state_feedback_v1}" \
  --stage207-bundle "${STAGE207_BUNDLE:-$repo/docs/experiments/06_sgla_uav_tracking/results/stage207_results_20261126T070603Z_1751488.txt}" \
  --stage208-bundle "${STAGE208_BUNDLE:-$repo/docs/experiments/06_sgla_uav_tracking/results/stage208_results_20261126T095430Z_1911332.txt}" \
  --stage225-bundle "${STAGE225_BUNDLE:-$repo/docs/experiments/06_sgla_uav_tracking/results/stage225_results_20261129T150257Z_1056301.txt}" \
  --stage76-root "${STAGE76_ROOT:-$repo/output/stage76/matched_four_candidate_horizon_v1}" \
  --stage89-root "${STAGE89_ROOT:-$repo/output/stage89/conflict_sampled_write_support_v1}" \
  --stage93-root "${STAGE93_ROOT:-$repo/output/stage93/appearance_closed_loop_v1}" \
  --stage121-root "${STAGE121_ROOT:-$repo/output/stage121/alternate_search_state_v1}" \
  --stage170-root "${STAGE170_ROOT:-$repo/output/stage170/full_video_cooldown_v1}" \
  --stage188-root "${STAGE188_ROOT:-$repo/output/stage188/temporal_support_v1}" \
  --stage191-root "${STAGE191_ROOT:-$repo/output/stage191/grid_writeback_v1}" \
  --checkpoint "${CHECKPOINT:-$repo/output/checkpoints/train/sglatrack/deit_distilled/sglatrack_ep0297.pth.tar}" \
  --gpu "${STAGE226_GPU:-0}" --workers "${STAGE226_WORKERS:-2}" --output-dir "$run" "$@"
bundle="$run/stage226_results_$(date -u +%Y%m%dT%H%M%SZ)_$$.txt"
files=(stage226_decision.json manifest.json stage226_source_support.csv stage226_scope.csv stage226_training.csv
 stage226_fit_pool.csv stage226_identity.csv stage226_smoke.csv stage226_source_replay.csv stage226_seed_video.csv
 stage226_policy_summary.csv stage226_paired.csv stage226_calls.csv stage226_recovery_events.csv
 stage226_latency.csv stage226_latency_summary.csv stage226_execution.csv)
{
 for name in "${files[@]}"; do
  printf '\n===== %s =====\n' "$name"
  cat -- "$run/$name"
 done
} > "$bundle"
printf '[Stage-226] result bundle: %s\n' "$bundle"
