"""Expose the submitted current-request fields in a derived boundary dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from memory_experiment_data import _read_json
from memory_multislot_boundary_data import DEFAULT_MULTISLOT_BOUNDARY_CASES, load_multislot_boundary_cases
from run_memory_experiment import require_frozen


def derive(source, output):
    before = load_multislot_boundary_cases(source)
    data = _read_json(source)
    changed = {}
    for split in ("development", "test"):
        changed[split] = []
        for bundle in data[split]:
            row = bundle["case_input"]
            current_fields = row["known_arguments"]
            if current_fields:
                row["requirement"] += "\nCurrent request details: " + json.dumps(current_fields, ensure_ascii=False)
                changed[split].append(row["task_id"])
    data["provenance"]["current_request_visibility"] = {
        "source": "Show each case_input.known_arguments object with the request.",
        "reason": "These current fields were previously available only to the boundary adapter and the evaluator.",
        "changed_tasks": changed,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    require_frozen(output, data)
    after = load_multislot_boundary_cases(output)
    for old, new in zip(before, after, strict=True):
        for field in ("task_id", "expected", "parameter_sources", "api_documents"):
            if old[field] != new[field]:
                raise ValueError(f"Changing visibility also changed {field} for {old['task_id']}")
    return {split: len(tasks) for split, tasks in changed.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_MULTISLOT_BOUNDARY_CASES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(derive(args.source, args.output))
