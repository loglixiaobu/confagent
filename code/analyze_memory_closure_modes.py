"""Compare think/no-think runs on identical tool-family holdouts."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from collect_new_signals import write_json
from memory_experiment_data import _read_json
from report_memory_closure import paired


def arm_breakdown(results):
    breakdown = {}
    for arm, rows in results.items():
        failures = Counter()
        for row in rows.values():
            if not row["initial"]["correct"]:
                reason = "output_limit" if row["finish_reason"] == "length" else row["initial"]["reason"]
                failures[reason] += 1
        breakdown[arm] = {
            "tasks": len(rows),
            "first_correct": sum(row["initial"]["correct"] for row in rows.values()),
            "final_correct": sum(row["evaluation"]["correct"] for row in rows.values()),
            "finish_length": sum(row["finish_reason"] == "length" for row in rows.values()),
            "total_tokens": sum(row["cost"]["total_tokens"] for row in rows.values()),
            "first_failure_reasons": dict(failures),
        }
    return breakdown


def read_run(run):
    protocol = _read_json(run / "protocol.json")
    arms = {arm: {} for arm in protocol["arms"]}
    for row in _read_json(run / "results.json"):
        arm = arms[row["arm"]]
        if row["task_id"] in arm:
            raise ValueError(f"Duplicate result in {run}: {row['task_id']}")
        arm[row["task_id"]] = row
    for arm in arms.values():
        if len(arm) != protocol["case_counts"]["test"]:
            raise ValueError(f"Incomplete run {run}")
    # Supporting trajectories may change between modes. Only the rendered
    # guidance affects generation.
    guidance = {rule["rule_id"]: rule["handling"] for rule in _read_json(run / "experience.json")}
    return protocol, arms, guidance


def compare(think, fast):
    think_protocol, think_arms, think_guidance = read_run(think)
    fast_protocol, fast_arms, fast_guidance = read_run(fast)
    common = ("cohort", "cases_sha256", "model_metadata_sha256", "case_counts", "arms")
    if any(think_protocol[key] != fast_protocol[key] for key in common):
        raise ValueError("The two modes use different datasets, checkpoints, or arms")
    think_settings, fast_settings = think_protocol["settings"], fast_protocol["settings"]
    if not think_settings["enable_thinking"] or fast_settings["enable_thinking"]:
        raise ValueError("Expected thinking enabled on the first run and disabled on the second")
    if {**think_settings, "enable_thinking": False} != fast_settings:
        raise ValueError("Other inference settings differ")
    comparisons = {}
    for arm in think_arms:
        comparisons[arm] = {
            "first_correct": paired(think_arms[arm], fast_arms[arm], "initial"),
            "final_correct": paired(think_arms[arm], fast_arms[arm], "evaluation"),
        }
    return {"think": arm_breakdown(think_arms), "fast": arm_breakdown(fast_arms),
            "same_rendered_experience": think_guidance == fast_guidance, "paired": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("think", type=Path)
    parser.add_argument("fast", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = compare(args.think, args.fast)
    write_json(args.output, summary)
    print("Same rendered experience:", summary["same_rendered_experience"])
    for arm in summary["think"]:
        first, second = summary["think"][arm], summary["fast"][arm]
        print(arm, "first", first["first_correct"], second["first_correct"],
              "final", first["final_correct"], second["final_correct"],
              "output_limit", first["finish_length"], second["finish_length"],
              "tokens", first["total_tokens"], second["total_tokens"])


if __name__ == "__main__":
    main()
