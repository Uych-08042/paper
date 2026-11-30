#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
case "${STAGE231_COHORT:-both}" in
 both) cohorts=(dev uav123) ;;
 dev) cohorts=(dev) ;;
 uav123) cohorts=(uav123) ;;
 *) printf 'STAGE231_COHORT must be both, dev or uav123\n' >&2; exit 2 ;;
esac
base="${STAGE231_ROOT:-$repo/output/stage231/native_response_selectability_v1}"
for cohort in "${cohorts[@]}"; do
 run="$base/$cohort"
 if [[ "$cohort" == dev ]]; then
  bundle="${STAGE230_DEV_BUNDLE:-$repo/docs/experiments/06_sgla_uav_tracking/results/stage230_dev_results_20261130T072325Z_1632910.txt}"
 else
  bundle="${STAGE230_UAV123_BUNDLE:-$repo/docs/experiments/06_sgla_uav_tracking/results/stage230_uav123_results_20261130T103649Z_1632910.txt}"
 fi
 python -u -B tools/stage231_selectability.py \
  --cohort "$cohort" --stage230-root "${STAGE230_ROOT:-$repo/output/stage230/fixed_post_strength_v1}/$cohort" \
  --stage230-bundle "$bundle" --probe-root "${STAGE231_PROBE_ROOT:-$base/dev}" \
  --stage226-root "${STAGE226_ROOT:-$repo/output/stage226/adapter_placement_v1}" \
  --stage226-bundle "${STAGE226_BUNDLE:-$repo/docs/experiments/06_sgla_uav_tracking/results/stage226_results_20261129T161503Z_1143927.txt}" \
  --uav123-root "${UAV123_ROOT:-/home/u25600003160604/workspace/datasets/UAV123}" \
  --stage76-root "${STAGE76_ROOT:-$repo/output/stage76/matched_four_candidate_horizon_v1}" \
  --stage89-root "${STAGE89_ROOT:-$repo/output/stage89/conflict_sampled_write_support_v1}" \
  --stage93-root "${STAGE93_ROOT:-$repo/output/stage93/appearance_closed_loop_v1}" \
  --stage121-root "${STAGE121_ROOT:-$repo/output/stage121/alternate_search_state_v1}" \
  --stage170-root "${STAGE170_ROOT:-$repo/output/stage170/full_video_cooldown_v1}" \
  --stage188-root "${STAGE188_ROOT:-$repo/output/stage188/temporal_support_v1}" \
  --stage191-root "${STAGE191_ROOT:-$repo/output/stage191/grid_writeback_v1}" \
  --checkpoint "${CHECKPOINT:-$repo/output/checkpoints/train/sglatrack/deit_distilled/sglatrack_ep0297.pth.tar}" \
  --gpu "${STAGE231_GPU:-0}" --output-dir "$run" "$@"
 out="$run/stage231_${cohort}_results_$(date -u +%Y%m%dT%H%M%SZ)_$$.txt"
 files=(stage231_decision.json manifest.json stage231_probe_scope.csv stage231_source_replay.csv
  stage231_seed_video.csv stage231_source_model.csv stage231_group_metrics.csv stage231_summary.csv
  stage231_paired.csv stage231_sequence_equal.csv stage231_execution.csv)
 {
  for name in "${files[@]}"; do
   printf '\n===== %s =====\n' "$name"
   cat -- "$run/$name"
  done
 } > "$out"
 printf '[Stage-231 %s] result bundle: %s\n' "$cohort" "$out"
done
