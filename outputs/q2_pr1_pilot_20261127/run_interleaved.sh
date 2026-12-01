#!/usr/bin/env bash
set -euo pipefail

q2_source=$1
pilot_dir=$2
cohort=$3
python_bin=$4
endpoint=$5
runner="$(dirname -- "$0")/run_cohort.sh"

export Q2_REQUEST_SLOTS="$pilot_dir/$cohort-request-slots"
export Q2_CONCURRENCY=1
mkdir -p "$Q2_REQUEST_SLOTS"

pids=()
for policy in direct random_check confidence_check; do
  Q2_POLICY_FILTER="$policy" bash "$runner" "$q2_source" "$pilot_dir" "$cohort" "$python_bin" "$endpoint" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
if [[ $status != 0 ]]; then
  exit "$status"
fi

bash "$runner" "$q2_source" "$pilot_dir" "$cohort" "$python_bin" "$endpoint"
