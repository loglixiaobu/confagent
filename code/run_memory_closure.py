#!/usr/bin/env python3
"""Compare raw proposals, pre-call verification, and verified experience."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from threading import Lock

import httpx
from openai import OpenAI

from collect_new_signals import digest, sha, write_json
from memory_agent import PROBLEM_TYPE, QwenPromptCounter, run_next_step
from memory_closure_guard import verify_action
from memory_experiment_data import _read_json, evaluate_action
from memory_multislot_boundary_data import (
    DEFAULT_MULTISLOT_BOUNDARY_CASES,
    load_boundary_candidate_replay,
    load_multislot_boundary_cases,
)
from run_memory_experiment import MODEL_PATH, ROOT, LoggedRequests, require_frozen
from run_memory_multislot import scoped_rules
from run_memory_versioned import compile_facts
from run_memory_versioned_boundaries import SETTINGS, framed


EXPERIENCES = {
    "clarify": "Ground each required field to the exact requested role. A value from another field, requester, or revoked record is still missing. When only one field is missing, retain what is supported and request only that missing field.",
    "repair": "Cross-check candidate arguments one field at a time. A value can be the right type and still belong to the wrong field or older request. Use explicit values for this request first and eligible saved values only for their own fields.",
    "lookup": "When a required value is absent but an available lookup can retrieve that exact value for this request, call the lookup using its supported key before the business API.",
}
NEUTRAL = "Read the current request and the available tool descriptions carefully. Choose one immediate next step and keep that action concise. Use the format expected by the tool interface."
ARMS = {
    "A": "原流程",
    "B": "原流程 + 调用前核验（复用 A 的候选）",
    "C": "纠错经验引导生成 + 同样的核验",
    "D": "通用提示引导生成 + 同样的核验",
}


class ReplicaRequests(LoggedRequests):
    def __init__(self, clients, output, health, gpu_ids):
        super().__init__(clients, output)
        self.health = health
        self.gpu_ids = gpu_ids

    def send(self, request_id, kind, payload, *, replica_index=0):
        if self.health and request_id not in self.completed:
            deadline = time.monotonic() + 300
            while True:
                status = json.loads(self.health.read_text(encoding="utf-8"))
                if (abs(time.time() - status["updated_at"]) > 6
                        or not set(self.gpu_ids) <= set(status["authorized_gpus"])
                        or status["status"] in {"stopped", "error"} or status["error"]):
                    raise RuntimeError("Inference temperature monitor is unavailable")
                gpu = str(self.gpu_ids[replica_index])
                paused = {str(value) for value in status.get("paused_gpus", [])}
                if status["can_submit"] and gpu not in paused:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("Waited five minutes for a safe inference temperature")
                time.sleep(1)
        return super().send(request_id, kind, framed(payload), replica_index=replica_index)


def boundary_cohort(path):
    raw = _read_json(path)
    inputs = {
        bundle["case_input"]["task_id"]: bundle["case_input"]
        for split in ("development", "test") for bundle in raw[split]
    }
    resolved = load_multislot_boundary_cases(path)
    rows = {"development": [], "test": []}
    for case in resolved:
        task = case["task_id"]
        row = inputs[task]
        document = next(doc for doc in case["api_documents"] if doc["name"] == row["target_tool"])
        prompt = {key: case[key] for key in ("task_id", "requirement", "api_documents", "history")}
        runtime = {**row, **prompt}
        timelines = compile_facts({"session": [row]})
        permitted = scoped_rules(runtime, timelines)
        rules = [rule for _, rule in permitted]
        if {rule["rule_id"] for rule in rules} != set(row["permitted_memory_ids"]):
            raise ValueError(f"Unexpected allowed memories for {task}")
        evidence = {}
        for field, _ in permitted:
            active = timelines[row["profile_id"], row["memory_fields"][field]][-1]
            evidence[field] = {"value": active["value"], "source": active["record_id"]}
        for field, value in {**row["known_arguments"], **row.get("current_overrides", {})}.items():
            evidence[field] = {"value": value, "source": "current_request"}
        rows[case["dataset_split"]].append({
            "case": case, "prompt": prompt, "document": document, "evidence": evidence,
            "rules": rules, "category": case["boundary_category"], "family": row["target_tool"],
            "lookup_action": None,
        })
    return rows, load_boundary_candidate_replay(path), evaluate_action


def run_guard(row, action):
    return verify_action(action, target_document=row["document"], evidence=row["evidence"],
                         lookup_action=row["lookup_action"])


def replay_development(rows, candidates, evaluate):
    by_id = {row["case"]["task_id"]: row for row in rows}
    records = []
    for candidate in candidates:
        row = by_id[candidate["task_id"]]
        initial = evaluate(row["case"], candidate["action"])
        verdict = run_guard(row, candidate["action"])
        records.append({
            "task_id": candidate["task_id"], "source": "handwritten",
            "candidate_id": candidate["candidate_id"], "action": candidate["action"],
            "initial": initial, **verdict, "evaluation": evaluate(row["case"], verdict["final"]),
        })
    return records


def produce_experience(records):
    by_status = {}
    for record in records:
        if (record["initial"]["correct"] or not record["evaluation"]["correct"]
                or record["status"] not in EXPERIENCES):
            continue
        by_status.setdefault(record["status"], []).append({
            "task_id": record["task_id"], "source": record["source"],
        })
    return [
        {"rule_id": f"repair_experience_{status}", "handling": EXPERIENCES[status],
         "source_ids": support,
         "applicability": {"problem_type": PROBLEM_TYPE, "tools": [], "required_fields": []}}
        for status, support in sorted(by_status.items())
    ]


def classify(row, decision, score, arm, guard):
    action = decision["action"]
    verdict = run_guard(row, action) if guard else {"final": action, "status": "unchecked"}
    return {
        **decision, **verdict, "arm": arm, "task_id": row["case"]["task_id"],
        "source": "qwen_generated", "category": row["category"], "family": row["family"],
        "initial": score(row["case"], action), "evaluation": score(row["case"], verdict["final"]),
    }


def run_models(rows, requests, counter, settings, replica_count, prefix, score, experience=None):
    gate = Lock()

    def count_tokens(payload):
        with gate:
            return counter(framed(payload))

    def worker(replica):
        records = []
        lane = partial(requests.send, replica_index=replica)
        for index in range(replica, len(rows), replica_count):
            row = rows[index]
            task = row["case"]["task_id"]
            outputs = {}
            if experience is None:
                order = "A"
                variants = {"A": []}
            else:
                order = ("ACD", "CDA", "DAC", "ADC", "DCA", "CAD")[index % 6]
                variants = {"A": [], "C": experience, "D": [{
                    "rule_id": "neutral_prompt", "handling": NEUTRAL,
                    "applicability": {"problem_type": PROBLEM_TYPE, "tools": [], "required_fields": []},
                }]}
            for arm in order:
                outputs[arm] = run_next_step(
                    row["prompt"], send=lane, count_prompt_tokens=count_tokens, config=settings,
                    rules=[*row["rules"], *variants[arm]], request_id=f"{prefix}:{task}:{arm}",
                )
            arms = ("B",) if experience is None else tuple(ARMS)
            for arm in arms:
                shared = outputs["A"] if arm == "B" else outputs[arm]
                records.append((index, classify(row, shared, score, arm, arm != "A")))
            print(f"{prefix} {index + 1}/{len(rows)} {task} on replica {replica}", flush=True)
        return records

    with ThreadPoolExecutor(max_workers=replica_count) as pool:
        records = [item for lane in pool.map(worker, range(replica_count)) for item in lane]
    return [row for _, row in sorted(records, key=lambda pair: pair[0])]


def run(args):
    if args.cohort == "transfer":
        from memory_closure_transfer import DEFAULT_CLOSURE_CASES, transfer_cohort

        cases = args.cases or DEFAULT_CLOSURE_CASES
        rows, candidates, score = transfer_cohort(cases)
    else:
        cases = args.cases or DEFAULT_MULTISLOT_BOUNDARY_CASES
        rows, candidates, score = boundary_cohort(cases)
    settings = replace(SETTINGS, seed=args.seed, max_checks=0, temperature=args.temperature,
                       enable_thinking=not args.no_thinking, total_token_cap=args.total_token_cap)
    if settings.total_token_cap > 8192:
        raise ValueError("Token cap exceeds the model context")
    endpoints = [args.base_url, *args.replica_base_url]
    gpu_ids = args.gpus or list(range(len(endpoints)))
    if len(endpoints) != len(set(endpoints)) or len(endpoints) != len(gpu_ids):
        raise ValueError("Specify one unique GPU ID per endpoint")
    code = ["run_memory_closure.py", "memory_closure_guard.py", "memory_agent.py",
            "report_memory_closure.py", "memory_experiment_data.py"]
    if args.cohort == "transfer":
        code.extend(["memory_closure_data.py", "memory_closure_transfer.py"])
    else:
        code.extend(["memory_multislot_boundary_data.py", "run_memory_multislot.py",
                     "run_memory_versioned_provenance.py", "run_memory_versioned.py"])
    protocol = {
        "cohort": args.cohort, "settings": asdict(settings), "arms": ARMS, "cases_sha256": sha(cases),
        "case_counts": {split: len(cases) for split, cases in rows.items()},
        "code_sha256": {name: sha(ROOT / "code" / name) for name in code},
        "model_metadata_sha256": {name: sha(args.model_path / name) for name in (
            "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "model.safetensors.index.json",
        )},
        "replica_count": len(endpoints), "gpu_ids": gpu_ids, "temperature_monitor": bool(args.temperature_health),
        "experience": "Select source-backed templates from successful corrections on development only.",
        "primary_comparisons": "B vs A on final correctness; C vs B on first proposal correctness.",
    }
    require_frozen(args.output / "protocol.json", protocol)
    replay = replay_development(rows["development"], candidates, score)
    require_frozen(args.output / "development_replay.json", replay)
    print(f"Frozen inputs. Offline development {sum(record['evaluation']['correct'] for record in replay)}/{len(replay)} final correct.",
          flush=True)
    if args.prepare_only:
        return

    counter = QwenPromptCounter(args.model_path)
    with ExitStack() as stack:
        clients = []
        for endpoint in endpoints:
            client = stack.enter_context(OpenAI(
                base_url=endpoint, api_key=os.getenv("OPENAI_API_KEY") or "EMPTY",
                http_client=httpx.Client(trust_env=False, timeout=300), max_retries=0,
            ))
            served = next((model for model in client.models.list().data if model.id == settings.model), None)
            if (served is None or not served.root or Path(served.root).resolve() != args.model_path.resolve()
                    or (served.model_extra or {}).get("max_model_len") != 8192):
                raise ValueError(f"Unexpected checkpoint on {endpoint}")
            clients.append(client)
        requests = ReplicaRequests(clients, args.output, args.temperature_health, gpu_ids)
        development = run_models(rows["development"], requests, counter, settings, len(clients), "development", score)
        require_frozen(args.output / "development_generated.json", development)
        experience = produce_experience([*development, *replay])
        require_frozen(args.output / "experience.json", experience)
        if not experience:
            raise ValueError("No verified corrections supplied experience")
        results = run_models(rows["test"], requests, counter, settings, len(clients), "test", score, experience)
        require_frozen(args.output / "results.json", results)
        from report_memory_closure import write_report

        write_report(args.output, protocol, replay, development, experience, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("boundary", "transfer"), default="boundary")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--base-url", default="http://127.0.0.1:18000/v1")
    parser.add_argument("--replica-base-url", action="append", default=[])
    parser.add_argument("--gpus", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=SETTINGS.seed)
    parser.add_argument("--temperature", type=float, default=SETTINGS.temperature)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--total-token-cap", type=int, default=SETTINGS.total_token_cap)
    parser.add_argument("--temperature-health", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
