#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
case "${STAGE233_COHORT:-both}" in
 both) cohorts=(dev uav123) ;;
 dev) cohorts=(dev) ;;
 uav123) cohorts=(uav123) ;;
 *) printf 'STAGE233_COHORT must be both, dev or uav123\n' >&2; exit 2 ;;
esac
base="${STAGE233_ROOT:-$repo/output/stage233/native_relative_loss_protection_v1}"
for cohort in "${cohorts[@]}"; do
 run="$base/$cohort"
 python -u -B tools/stage233_loss_protection.py \
  --cohort "$cohort" \
  --stage194-root "${STAGE194_ROOT:-$repo/output/stage194/module_ablation_v1}" \
  --stage226-root "${STAGE226_ROOT:-$repo/output/stage226/adapter_placement_v1}" \
  --stage226-bundle "${STAGE226_BUNDLE:-$repo/docs/experiments/06_sgla_uav_tracking/results/stage226_results_20261129T161503Z_1143927.txt}" \
  --stage207-bundle "${STAGE207_BUNDLE:-$repo/docs/experiments/06_sgla_uav_tracking/results/stage207_results_20261126T070603Z_1751488.txt}" \
  --stage229-root "${STAGE229_ROOT:-$repo/output/stage229/frozen_uav123_transfer_v1}" \
  --stage229-bundle "${STAGE229_BUNDLE:-$repo/docs/experiments/06_sgla_uav_tracking/results/stage229_results_20261130T054709Z_1438909.txt}" \
  --stage233-dev-root "$base/dev" \
  --uav123-root "${UAV123_ROOT:-/home/u25600003160604/workspace/datasets/UAV123}" \
  --stage76-root "${STAGE76_ROOT:-$repo/output/stage76/matched_four_candidate_horizon_v1}" \
  --stage89-root "${STAGE89_ROOT:-$repo/output/stage89/conflict_sampled_write_support_v1}" \
  --stage93-root "${STAGE93_ROOT:-$repo/output/stage93/appearance_closed_loop_v1}" \
  --stage121-root "${STAGE121_ROOT:-$repo/output/stage121/alternate_search_state_v1}" \
  --stage170-root "${STAGE170_ROOT:-$repo/output/stage170/full_video_cooldown_v1}" \
  --stage188-root "${STAGE188_ROOT:-$repo/output/stage188/temporal_support_v1}" \
  --stage191-root "${STAGE191_ROOT:-$repo/output/stage191/grid_writeback_v1}" \
  --checkpoint "${CHECKPOINT:-$repo/output/checkpoints/train/sglatrack/deit_distilled/sglatrack_ep0297.pth.tar}" \
  --gpu "${STAGE233_GPU:-0}" --output-dir "$run" "$@"
 bundle="$run/stage233_${cohort}_results_$(date -u +%Y%m%dT%H%M%SZ)_$$.txt"
 files=(stage233_decision.json manifest.json stage233_source_support.csv stage233_scope.csv
  stage233_training.csv stage233_fit_pool.csv stage233_identity.csv stage233_call_probe.csv
  stage233_source_replay.csv stage233_seed_video.csv stage233_source_model.csv stage233_group_metrics.csv
  stage233_summary.csv stage233_paired.csv stage233_sequence_equal.csv stage233_model_summary.csv
  stage233_recovery_events.csv stage233_execution.csv)
 {
  for name in "${files[@]}"; do
   printf '\n===== %s =====\n' "$name"
   cat -- "$run/$name"
  done
 } > "$bundle"
 printf '[Stage-233 %s] result bundle: %s\n' "$cohort" "$bundle"
done
