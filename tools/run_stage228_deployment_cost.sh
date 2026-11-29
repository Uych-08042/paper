#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
run="${STAGE228_ROOT:-$repo/output/stage228/frozen_deployment_cost_v1}"
python -u -B tools/stage228_deployment_cost.py \
 --stage226-root "${STAGE226_ROOT:-$repo/output/stage226/adapter_placement_v1}" \
 --stage226-bundle "${STAGE226_BUNDLE:-$repo/docs/experiments/06_sgla_uav_tracking/results/stage226_results_20261129T161503Z_1143927.txt}" \
 --stage76-root "${STAGE76_ROOT:-$repo/output/stage76/matched_four_candidate_horizon_v1}" \
 --stage89-root "${STAGE89_ROOT:-$repo/output/stage89/conflict_sampled_write_support_v1}" \
 --stage93-root "${STAGE93_ROOT:-$repo/output/stage93/appearance_closed_loop_v1}" \
 --stage121-root "${STAGE121_ROOT:-$repo/output/stage121/alternate_search_state_v1}" \
 --stage170-root "${STAGE170_ROOT:-$repo/output/stage170/full_video_cooldown_v1}" \
 --stage188-root "${STAGE188_ROOT:-$repo/output/stage188/temporal_support_v1}" \
 --stage191-root "${STAGE191_ROOT:-$repo/output/stage191/grid_writeback_v1}" \
 --checkpoint "${CHECKPOINT:-$repo/output/checkpoints/train/sglatrack/deit_distilled/sglatrack_ep0297.pth.tar}" \
 --gpu "${STAGE228_GPU:-0}" --output-dir "$run" "$@"
bundle="$run/stage228_results_$(date -u +%Y%m%dT%H%M%SZ)_$$.txt"
files=(stage228_decision.json manifest.json stage228_model_scope.csv stage228_correctness.csv
 stage228_call_probe.csv stage228_latency.csv stage228_source_latency.csv stage228_summary.csv
 stage228_paired.csv stage228_resources.csv stage228_execution.csv)
{
 for name in "${files[@]}"; do
  printf '\n===== %s =====\n' "$name"
  cat -- "$run/$name"
 done
} > "$bundle"
printf '[Stage-228] result bundle: %s\n' "$bundle"
