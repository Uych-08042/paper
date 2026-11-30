#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
case "${STAGE230_COHORT:-both}" in
 both) cohorts=(dev uav123) ;;
 dev) cohorts=(dev) ;;
 uav123) cohorts=(uav123) ;;
 *) printf 'STAGE230_COHORT must be both, dev or uav123\n' >&2; exit 2 ;;
esac
for cohort in "${cohorts[@]}"; do
 run="${STAGE230_ROOT:-$repo/output/stage230/fixed_post_strength_v1}/$cohort"
 python -u -B tools/stage230_adapter_strength.py \
  --cohort "$cohort" \
  --stage226-root "${STAGE226_ROOT:-$repo/output/stage226/adapter_placement_v1}" \
  --stage226-bundle "${STAGE226_BUNDLE:-$repo/docs/experiments/06_sgla_uav_tracking/results/stage226_results_20261129T161503Z_1143927.txt}" \
  --stage229-root "${STAGE229_ROOT:-$repo/output/stage229/frozen_uav123_transfer_v1}" \
  --stage229-bundle "${STAGE229_BUNDLE:-$repo/docs/experiments/06_sgla_uav_tracking/results/stage229_results_20261130T054709Z_1438909.txt}" \
  --uav123-root "${UAV123_ROOT:-/home/u25600003160604/workspace/datasets/UAV123}" \
  --stage76-root "${STAGE76_ROOT:-$repo/output/stage76/matched_four_candidate_horizon_v1}" \
  --stage89-root "${STAGE89_ROOT:-$repo/output/stage89/conflict_sampled_write_support_v1}" \
  --stage93-root "${STAGE93_ROOT:-$repo/output/stage93/appearance_closed_loop_v1}" \
  --stage121-root "${STAGE121_ROOT:-$repo/output/stage121/alternate_search_state_v1}" \
  --stage170-root "${STAGE170_ROOT:-$repo/output/stage170/full_video_cooldown_v1}" \
  --stage188-root "${STAGE188_ROOT:-$repo/output/stage188/temporal_support_v1}" \
  --stage191-root "${STAGE191_ROOT:-$repo/output/stage191/grid_writeback_v1}" \
  --checkpoint "${CHECKPOINT:-$repo/output/checkpoints/train/sglatrack/deit_distilled/sglatrack_ep0297.pth.tar}" \
  --gpu "${STAGE230_GPU:-0}" --output-dir "$run" "$@"
 bundle="$run/stage230_${cohort}_results_$(date -u +%Y%m%dT%H%M%SZ)_$$.txt"
 files=(stage230_decision.json manifest.json stage230_model_scope.csv stage230_identity.csv
  stage230_source_replay.csv stage230_seed_video.csv stage230_source_model.csv stage230_group_metrics.csv
  stage230_summary.csv stage230_paired.csv stage230_sequence_equal.csv stage230_model_summary.csv stage230_execution.csv)
 {
  for name in "${files[@]}"; do
   printf '\n===== %s =====\n' "$name"
   cat -- "$run/$name"
  done
 } > "$bundle"
 printf '[Stage-230 %s] result bundle: %s\n' "$cohort" "$bundle"
done
