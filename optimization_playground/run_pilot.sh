#!/usr/bin/env bash
# Source checkout + matching SDK Python; run this under research.jobs start remotely.
set -euo pipefail
if (( $# < 3 )); then
  echo 'usage: run_pilot.sh REPORT_DIR DATA_DIR MODEL_DIR [collect options...]' >&2
  exit 2
fi
report_dir=$1
data_dir=$2
model_dir=$3
dataset_file=${PLAYGROUND_DATASET_FILE:-$data_dir/dataset.jsonl}
shift 3
playground_python=${PLAYGROUND_PYTHON:-python3}
if [[ -e "$report_dir" ]]; then
  echo "report already exists; choose a new report directory" >&2
  exit 2
fi
mkdir -p "$report_dir" "$data_dir"
export PLAYGROUND_COMPILER_CACHE_ROOT="$data_dir/compiler_cache"
export TPL_COLLECTION_STOP_FILE="$data_dir/STOP.json"
"$playground_python" -m optimization_playground collect --output "$data_dir/measurements" "$@" > "$report_dir/collection.json"
"$playground_python" -m optimization_playground diagnose --input "$data_dir/measurements" --output "$report_dir/collection-diagnostics.json" > "$report_dir/diagnostic-summary.json"
"$playground_python" -m optimization_playground prepare --input "$data_dir/measurements" --output "$dataset_file" > "$report_dir/dataset.json"
"$playground_python" -m optimization_playground train --data "$dataset_file" --output "$model_dir" > "$report_dir/training.json"
"$playground_python" -m optimization_playground compare --data "$dataset_file" --models "$model_dir" --output "$report_dir/comparison.json" > "$report_dir/result.json"

"$playground_python" -m optimization_playground diagnose --input "$data_dir/measurements" --comparison "$report_dir/comparison.json" --output "$report_dir/diagnostics.json" > "$report_dir/diagnostic-summary.json"
