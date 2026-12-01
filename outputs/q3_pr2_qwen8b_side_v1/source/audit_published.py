"""Validate normalized public evidence without issuing model requests."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(output):
    source = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("q3_side_published", source / "side_qwen8b_compare.py")
    side = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(side)

    manifest = read(source / "publication_provenance.json")
    for row in manifest["files"]:
        require(side.file_digest(source / row["path"]) == row["published_sha256"],
                "Published source changed: " + row["path"])

    suite = read(output / "suite.json")
    protocol = read(output / "side_protocol.json")
    require(side.digest(suite) == protocol["suite_sha256"], "Suite changed from the recorded experiment")
    generations = [
        json.loads(line) for line in (output / "model_predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_key = {row["key"]: row for row in generations}
    require(len(generations) == len(by_key) == 96, "Expected 96 unique normalized model generations")
    for row in generations:
        require(row["finish_reason"] == "stop" and 0 <= row["completion_tokens"] <= 48
                and row["prompt_tokens"] > 0, "Invalid normalized generation or usage")

    experiences = read(output / "source_experiences.json")
    require(len(experiences) == 18
            and {row["task_id"] for row in experiences} == {row["task_id"] for row in suite["construction"]},
            "Construction experience coverage differs")
    require(side.build_memory(experiences) == read(output / "candidate_memory.json"),
            "Candidate memory does not reproduce from construction evidence")
    policy_rows = read(output / "policy_training_rows.json")
    require(len(policy_rows) == 36, "Expected 36 construction observations for the policy")
    policy = side.RidgePolicy.fit(policy_rows)
    require(policy.to_dict() == read(output / "two_action_policy.json"), "Policy refit differs")
    require(policy.counts == {"keep": 18, "memory": 0, "verify": 18}, "Unexpected policy action counts")
    task_by_id = {task["task_id"]: task for tasks in suite.values() for task in tasks}
    for row in policy_rows:
        task = task_by_id[row["task_id"]]
        public = side.TaskWorld(task).prepare()
        require(row["features"] == side.features(public["contract"], row["initial_draft"], False, budget=1),
                "Policy feature differs from the public task contract")
        require(row["assessment"]["success"] == row["success"] and row["reward"] == row["utility"],
                "Policy outcome does not match its assessment")
    selection = read(output / "selection_frozen.json")
    require(side.digest(policy.to_dict()) == selection["policy_sha256"], "Frozen policy hash differs")
    require(selection["accepted_memory"] == read(output / "memory_gate.json")["accepted"],
            "Frozen memory admission differs")
    held_out = suite["source_test"] + suite["chain_test"] + suite["qa_test"]
    held_ids = {task["task_id"] for task in held_out}
    conditions = read(output / "evaluation.json")
    for method, rows in conditions.items():
        require(len(rows) == 18 and {row["task_id"] for row in rows} == held_ids,
                "Held-out coverage differs for " + method)
        for row in rows:
            task = task_by_id[row["task_id"]]
            public = side.TaskWorld(task).prepare()
            environment = side.TaskWorld(task)
            environment.prepare()
            environment.execute(row["prediction"])
            require(environment.history == row["history"] and environment.evaluate() == row["assessment"],
                    "Environment replay differs for " + row["task_id"])
            require(row["assessment"]["success"] == row["success"], "Task success label differs")
            utility = float(row["success"]) - 0.10 * row["verifier_calls"] - 0.02 * row["extra_model_calls"]
            require(row["utility"] == utility, "Utility does not match recorded costs")
            require(row["draft_key"] in by_key and row["generation_key"] in by_key,
                    "Evaluation refers to an unknown normalized prediction")
            if method == "ridge_keep_verify":
                expected = policy.choose(side.features(public["contract"], row["initial_draft"], False, 1),
                                         ["keep", "verify"])
                require(row["action"] == expected, "Ridge selection differs")
            if method == "visible_conversion_rule":
                expected = "verify" if public["contract"]["source_unit"] != public["contract"]["target_unit"] else "keep"
                require(row["action"] == expected, "Visible conversion selection differs")
            expected = (side.computational_verify(public["contract"])["prediction"] if row["verifier_calls"]
                        else by_key[row["generation_key"]]["prediction"])
            require(row["prediction"] == expected, "Dispatched prediction differs")

    recomputed = side.summarize(conditions)
    for method, metrics in recomputed.items():
        metrics["model_cost"] = side.condition_token_cost(conditions[method], by_key)
    require(recomputed == read(output / "summary.json")["conditions"], "Summary or model cost differs")
    return {
        "status": "passed", "normalized_generations": 96, "construction_tasks": 18,
        "held_out_tasks": 18, "conditions": len(conditions),
        "published_sources_verified": True, "memory_rebuilt": True,
        "policy_refitted": True, "environment_histories_replayed": True,
        "controller_choices_recomputed": True, "condition_costs_recomputed": True,
        "original_raw_request_identity_checked": False, "new_model_requests": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(audit(args.output), ensure_ascii=False, indent=2))
