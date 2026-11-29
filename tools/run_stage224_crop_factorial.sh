#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
run="${STAGE224_ROOT:-$repo/output/stage224/crop_stability_visible_anchor_probe_v3}"
feature_args=()
if [[ -n "${STAGE224_FEATURE_SOURCE:-}" ]]; then
  feature_args=(--feature-source "$STAGE224_FEATURE_SOURCE")
fi
python -u -B tools/stage224_crop_experiment.py \
  --stage194-root "${STAGE194_ROOT:-$repo/output/stage194/module_ablation_v1}" \
  --stage76-root "${STAGE76_ROOT:-$repo/output/stage76/matched_four_candidate_horizon_v1}" \
  --stage89-root "${STAGE89_ROOT:-$repo/output/stage89/conflict_sampled_write_support_v1}" \
  --stage93-root "${STAGE93_ROOT:-$repo/output/stage93/appearance_closed_loop_v1}" \
  --stage121-root "${STAGE121_ROOT:-$repo/output/stage121/alternate_search_state_v1}" \
  --stage170-root "${STAGE170_ROOT:-$repo/output/stage170/full_video_cooldown_v1}" \
  --stage188-root "${STAGE188_ROOT:-$repo/output/stage188/temporal_support_v1}" \
  --stage191-root "${STAGE191_ROOT:-$repo/output/stage191/grid_writeback_v1}" \
  --checkpoint "${CHECKPOINT:-$repo/output/checkpoints/train/sglatrack/deit_distilled/sglatrack_ep0297.pth.tar}" \
  --gpu "${STAGE224_GPU:-0}" --workers "${STAGE224_WORKERS:-2}" --output-dir "$run" "${feature_args[@]}" "$@"
bundle="$run/stage224_results_$(date -u +%Y%m%dT%H%M%SZ)_$$.txt"
files=(stage224_decision.json manifest.json stage224_sampling.csv stage224_source_replay.csv
       stage224_scope.csv stage224_training.csv stage224_fit_pool.csv stage224_cells.csv
       stage224_group_metrics.csv stage224_readout_summary.csv stage224_readout_paired.csv
       stage224_parallel_smoke.csv stage224_seed_video.csv stage224_policy_summary.csv
       stage224_paired.csv stage224_execution.csv)
{
  for name in "${files[@]}"; do
    printf '\n===== %s =====\n' "$name"
    cat -- "$run/$name"
  done
} > "$bundle"
printf '[Stage-224] result bundle: %s\n' "$bundle"
