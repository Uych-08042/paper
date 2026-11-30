#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
run="${STAGE232_ROOT:-$repo/output/stage232/cached_gain_diagnostic_v1}"
python -u -B tools/stage232_gain_diagnostic.py \
 --stage230-dev-root "${STAGE230_ROOT:-$repo/output/stage230/fixed_post_strength_v1}/dev" \
 --stage230-uav123-root "${STAGE230_ROOT:-$repo/output/stage230/fixed_post_strength_v1}/uav123" \
 --stage231-dev-root "${STAGE231_ROOT:-$repo/output/stage231/native_response_selectability_v1}/dev" \
 --stage231-uav123-root "${STAGE231_ROOT:-$repo/output/stage231/native_response_selectability_v1}/uav123" \
 --uav123-root "${UAV123_ROOT:-/home/u25600003160604/workspace/datasets/UAV123}" \
 --output-dir "$run" "$@"
bundle="$run/stage232_results_$(date -u +%Y%m%dT%H%M%SZ)_$$.txt"
files=(stage232_decision.json manifest.json stage232_probe_reconstruction.csv stage232_source_replay.csv
 stage232_case_metrics.csv stage232_gain_errors.csv stage232_gain_error_source.csv stage232_gain_error_summary.csv
 stage232_oracle_decomposition.csv stage232_oracle_source.csv stage232_oracle_summary.csv
 stage232_feature_shift.csv stage232_feature_summary.csv stage232_calibration.csv stage232_calibration_summary.csv
 stage232_paired.csv stage232_execution.csv)
{
 for name in "${files[@]}"; do
  printf '\n===== %s =====\n' "$name"
  cat -- "$run/$name"
 done
} > "$bundle"
printf '[Stage-232] result bundle: %s\n' "$bundle"
