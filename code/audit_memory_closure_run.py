"""Audit a completed closure run against its frozen inputs and raw requests."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from collect_new_signals import read_jsonl, sha, write_json
from memory_experiment_data import _read_json
from report_memory_closure import analyze
from run_memory_closure import ARMS, boundary_cohort, run_guard


def audit(output, cases_path):
    protocol = _read_json(output / "protocol.json")
    if sha(cases_path) != protocol["cases_sha256"]:
        raise ValueError("Cases differ from the frozen protocol")
    if protocol["cohort"] == "boundary":
        splits, _, score = boundary_cohort(cases_path)
    else:
        from memory_closure_transfer import transfer_cohort

        splits, _, score = transfer_cohort(cases_path)
    results = _read_json(output / "results.json")
    experience = _read_json(output / "experience.json")
    development = _read_json(output / "development_generated.json")
    replay = _read_json(output / "development_replay.json")
    fresh = analyze(protocol, replay, development, experience, results)
    if fresh != _read_json(output / "summary.json"):
        raise ValueError("Report metrics do not match the candidate rows")
    supporters = {row["case"]["task_id"] for row in splits["development"]}
    verified = {(row["task_id"], row["source"]) for row in [*development, *replay]
                if not row["initial"]["correct"] and row["evaluation"]["correct"]}
    for rule in experience:
        for source in rule["source_ids"]:
            if source["task_id"] not in supporters or (source["task_id"], source["source"]) not in verified:
                raise ValueError("An experience used evidence other than a verified development correction")

    by_task = {row["case"]["task_id"]: row for row in splits["test"]}
    for record in results:
        row = by_task[record["task_id"]]
        initial = record["action"]
        final = record["final"]
        expected_final = initial if record["arm"] == "A" else run_guard(row, initial)["final"]
        if expected_final != final or score(row["case"], initial) != record["initial"]:
            raise ValueError(f"Candidate or guard replay changed {record['task_id']}")
        if score(row["case"], final) != record["evaluation"]:
            raise ValueError(f"Final action score changed {record['task_id']}")

    expected_requests = {f"development:{task}:A" for task in supporters}
    expected_requests |= {f"test:{task}:{arm}" for task in by_task for arm in ARMS if arm != "B"}
    logs = read_jsonl(output / "requests.jsonl")
    completed = Counter(row["request_id"] for row in logs if "response" in row)
    if completed != Counter(expected_requests):
        raise ValueError("Model request log does not match expected requests one-to-one")
    banned = ('"answer_key"', '"parameter_sources"', '"expected"', '"oracle"', '"offline_candidates"')
    for row in logs:
        for message in row["request"]["messages"]:
            if any(marker in message["content"] for marker in banned):
                raise ValueError(f"Scoring fields present in model input {row['request_id']}")
    return {"status": "passed", "test_cases": len(by_task), "test_arm_results": len(results),
            "unique_model_requests": len(completed), "recorded_failed_attempts": len(logs) - len(completed),
            "experience_rules": len(experience), "experience_supports_model_generated": sum(
                evidence["source"] == "qwen_generated" for rule in experience for evidence in rule["source_ids"]
            )}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.run, args.cases)
    if args.output:
        write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
