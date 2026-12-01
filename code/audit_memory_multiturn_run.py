#!/usr/bin/env python3
"""Replay completed multi-turn records and check prompt, cache, and effect integrity."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from memory_agent import parse_action
from memory_multiturn_sim import EvidenceSimulator, guard_action, label_action, load_tasks, public_task
from run_memory_multiturn import Settings, conversation_update, initial_messages

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "outputs/closure_multiturn_qwen4b_cpu_v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(output):
    output = Path(output)
    summary = json.loads((output / "summary.json").read_text())
    protocol = json.loads((output / "protocol.json").read_text())
    if summary["status"] != "completed" or summary["protocol"] != protocol:
        raise ValueError("The run does not have a matching completed summary")
    rows = json.loads((output / "results.json").read_text())
    tasks_path = Path(__file__).resolve().parents[1] / "data/memory_multiturn_evidence_cases.json"
    if sha(tasks_path) != protocol["tasks_sha256"]:
        raise ValueError("The frozen task file changed")
    for name, checksum in protocol["source_sha256"].items():
        if sha(Path(__file__).parent / name) != checksum:
            raise ValueError(f"Frozen source changed: {name}")
    if (output / "dispatcher.json").exists():
        dispatcher = json.loads((output / "dispatcher.json").read_text())
        if sha(Path(__file__).parent / "run_memory_multiturn_parallel.py") != dispatcher["source_sha256"]:
            raise ValueError("The frozen parallel dispatcher changed")
    if (output / "dual_dispatcher.json").exists():
        dispatcher = json.loads((output / "dual_dispatcher.json").read_text())
        if sha(Path(__file__).parent / "run_memory_multiturn_dual_cpu.py") != dispatcher["source_sha256"]:
            raise ValueError("The frozen dual-CPU dispatcher changed")
    all_tasks = {task["task_id"]: task for task in load_tasks(tasks_path)}
    selected = protocol["selected_task_ids"]
    settings = Settings(**protocol["settings"])
    requests, failed = {}, []
    for line in (output / "requests.jsonl").read_text().splitlines():
        record = json.loads(line)
        if "response" in record:
            if record["request_id"] in requests:
                raise ValueError("A successful request was charged twice")
            requests[record["request_id"]] = record
        else:
            failed.append(record)
    coverage, errors, initial_ids = set(), [], {}
    for row in rows:
        pair = (row["task_id"], row["arm"])
        if pair in coverage:
            errors.append(f"duplicate episode {pair}")
        coverage.add(pair)
        task = all_tasks[row["task_id"]]
        public = public_task(task)
        simulator = EvidenceSimulator(task)
        messages = initial_messages(public)
        logical_cost = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        if not 1 <= len(row["steps"]) <= settings.max_steps:
            errors.append(f"invalid step count {pair}")
        for step in row["steps"]:
            source = requests[step["request_id"]]
            payload = source["request"]
            if payload["messages"] != messages:
                errors.append(f"prompt/action history mismatch {pair} step {step['step']}")
            if payload["model"] != settings.model or payload["temperature"] != settings.temperature:
                errors.append(f"model/sampling setting mismatch {pair}")
            if payload["max_tokens"] > settings.max_new_tokens:
                errors.append(f"output token limit changed {pair}")
            if source["response"]["usage"]["completion_tokens"] > payload["max_tokens"]:
                errors.append(f"model exceeded output cap {pair}")
            if parse_action(source["response"]["choices"][0]) != step["proposal"]:
                errors.append(f"proposal differs from raw response {pair}")
            if step["prior_observations"] != simulator.events:
                errors.append(f"future or altered observations supplied {pair}")
            expected_initial = label_action(public, simulator.events, simulator.lookup_attempted, step["proposal"])
            if expected_initial != step["initial"]:
                errors.append(f"initial proposal label differs {pair}")
            expected_guard = (guard_action(public, simulator.events, simulator.lookup_attempted, step["proposal"])
                              if row["arm"] == "B" else {"final": deepcopy(step["proposal"]), "status": "unchecked"})
            if expected_guard != step["guard"] or step["guard"]["final"] != step["dispatched"]:
                errors.append(f"dispatch guard used different evidence {pair}")
            replay = simulator.apply(step["dispatched"])
            if replay["observation"] != step["observation"] or replay["label"] != step["evaluation"]:
                errors.append(f"simulation/evaluation mismatch {pair} step {step['step']}")
            if step["step"] == 1:
                initial_ids.setdefault(row["task_id"], set()).add(step["request_id"])
            logical_cost["requests"] += 1
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                logical_cost[key] += source["response"]["usage"][key]
            if not replay["completed"] and step["dispatched"].get("kind") in {"call", "clarify"}:
                messages.extend(conversation_update(step["dispatched"], replay["observation"], step["step"]))
        if simulator.completed != row["completed"] or simulator.writes_accepted != row["writes_accepted"]:
            errors.append(f"completion lacks accepted mock write {pair}")
        if logical_cost != row["cost"] or logical_cost["total_tokens"] > settings.total_token_cap:
            errors.append(f"logical cost mismatch {pair}")
        if row["stop_reason"] == "write_accepted" and not simulator.completed:
            errors.append(f"completion counted from prose only {pair}")
        if row["unsupported_dispatch"] != any(step["evaluation"]["unsupported_write"] for step in row["steps"]):
            errors.append(f"unsupported write history erased {pair}")
    expected_coverage = {(task_id, arm) for task_id in selected for arm in ("A", "B")}
    if coverage != expected_coverage:
        errors.append("preselected task/arm coverage differs")
    if any(len(ids) != 1 for ids in initial_ids.values()):
        errors.append("A/B did not share their exact initial response")
    actual = {"requests": len(requests), **{
        key: sum(record["response"]["usage"][key] for record in requests.values())
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")}}
    if actual != summary["actual_model_cost"]:
        errors.append("actual deduplicated cost differs from request log")
    if len(failed) != summary["failed_model_attempts"]:
        errors.append("failed request attempts omitted")
    for arm in ("A", "B"):
        cohort = [row for row in rows if row["arm"] == arm]
        if (summary["test"][arm]["n"] != len(cohort)
                or summary["test"][arm]["completed_tasks"] != sum(row["completed"] for row in cohort)):
            errors.append(f"arm summary differs from episodes {arm}")
    return {"status": "passed" if not errors else "failed", "tasks": len(selected), "episodes": len(rows),
            "steps": sum(len(row["steps"]) for row in rows), "successful_requests": len(requests),
            "failed_attempts": len(failed), "shared_initial_responses": len(initial_ids),
            "checks": ["frozen data and source hashes", "predeclared task/arm coverage", "raw response to proposal",
                       "actual dispatched action in next prompt", "no future observations", "finite simulator replay",
                       "accepted write completion", "retained unsupported attempts", "per-episode budgets",
                       "deduplicated actual and logical deployment costs"],
            "errors": errors, "summary_sha256": sha(output / "summary.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = audit(args.output)
    (args.output / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["errors"]:
        raise SystemExit(1)
