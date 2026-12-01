#!/usr/bin/env bash
set -euo pipefail

q2_source=$1
pilot_dir=$2
cohort=$3
python_bin=$4
endpoint=$5

export NO_PROXY=127.0.0.1,localhost
export no_proxy=$NO_PROXY
export MPLBACKEND=Agg
export MPLCONFIGDIR="$pilot_dir/matplotlib"
export PYTHONUNBUFFERED=1
export Q2_SOURCE="$q2_source"
: "${Q2_THERMAL_HEALTH:?set the shared request-gate state path}"

role=development
if [[ $cohort == heldout ]]; then
  role=formal-test
fi

mkdir -p "$pilot_dir/results/$cohort"
out="$pilot_dir/results/$cohort"
cd "$q2_source"
policies=(direct random_check confidence_check)
if [[ -n ${Q2_POLICY_FILTER-} ]]; then
  case "$Q2_POLICY_FILTER" in
    direct|random_check|confidence_check) policies=("$Q2_POLICY_FILTER") ;;
    *) exit 2 ;;
  esac
fi
for policy in "${policies[@]}"; do
  budget=4
  if [[ $policy == direct ]]; then
    budget=0
  fi
  if test -e "$out/$policy.jsonl.summary.json" && "$python_bin" -c 'import json, sys; raise SystemExit(not json.load(open(sys.argv[1]))["complete"])' "$out/$policy.jsonl.summary.json"; then
    continue
  fi
  "$python_bin" "$pilot_dir/run_gated_q2.py" \
    --endpoints "$endpoint" --model Qwen3-8B --concurrency "${Q2_CONCURRENCY:-2}" \
    --data-dir "$pilot_dir/$cohort" --split test --experiment-role "$role" \
    --task-manifest "$pilot_dir/$cohort/manifest.json" \
    --verify-policy "$policy" --verifier critic --verify-budget "$budget" \
    --max-checks-per-task 1 --random-check-rate 0.5 --confidence-cooldown 1 \
    --seed 0 --temperature 0 --max-steps 8 --distractors 0 --feedback-mode realistic \
    --out "$out/$policy.jsonl" |& tee "$out/$policy.log"
  "$python_bin" - "$out/$policy.jsonl" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as source:
    rows = [json.loads(line) for line in source]
errors = [row for row in rows if row["config"]["stop_reason"].startswith("model_error:")]
if errors:
    sys.exit(f"Actor API errors in {len(errors)}/{len(rows)} tasks. Review the isolated run before continuing.")
PY
done

if [[ -n ${Q2_POLICY_FILTER-} ]]; then
  exit 0
fi

if test -f "$out/paired_confidence_vs_random.json"; then
  exit 0
fi

analysis_work="$(mktemp -d "$out/.analysis.XXXXXX")"
"$python_bin" code/analyze_verification.py \
  "$out/direct.jsonl" "$out/random_check.jsonl" "$out/confidence_check.jsonl" \
  --require-complete-pairs --bootstrap 2000 --seed 0 \
  --json-out "$analysis_work/analysis.json" --plot-out "$analysis_work/comparison.png" \
  --corrections-out "$analysis_work/verified_correction_candidates.jsonl" |& tee "$analysis_work/analysis.log"

PYTHONPATH="$q2_source/code" "$python_bin" - "$out" "$analysis_work" <<'PY'
import json
from pathlib import Path
import sys

from analyze_verification import load, paired_delta_ci

out = Path(sys.argv[1])
analysis_work = Path(sys.argv[2])
random = load([str(out / "random_check.jsonl")])
confidence = load([str(out / "confidence_check.jsonl")])
comparison = paired_delta_ci(random, confidence, 2000, 0)
with (analysis_work / "paired_confidence_vs_random.json").open("w", encoding="utf-8") as target:
    json.dump(comparison, target, indent=2, allow_nan=False)
    target.write("\n")
print("Primary paired result (confidence minus random):", comparison)
PY
for name in analysis.json comparison.png verified_correction_candidates.jsonl analysis.log paired_confidence_vs_random.json; do
  mv "$analysis_work/$name" "$out/$name"
done
rmdir "$analysis_work"
