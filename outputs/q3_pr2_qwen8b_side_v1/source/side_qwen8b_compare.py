"""Frozen short-request Qwen3-8B comparison of PR #2's memory and policies."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

SOURCE = Path(__file__).resolve().parent
sys.path.insert(0, str(SOURCE / "code"))
from q3_three_layer.backend import append_json, digest, file_digest, write_json
from q3_three_layer.learning import RidgePolicy, build_memory, features
from q3_three_layer.run import Experiment, admit_memory, compare, score
from q3_three_layer.tasks import TaskWorld, build_suite, computational_verify, parse_prediction

COMMIT = "1503e39ae260a4b9759f90ce0be970920ea2c322"
MODEL = Path(os.environ.get("CONFAGENT_MODEL_PATH") or SOURCE.parents[2] / "models" / "Qwen3-8B").expanduser()
NEUTRAL = (
    "Review the CURRENT quantity and the required output unit, then return only JSON. "
    "Use only the current task's quantity, requirement, shown tool schema and available "
    "measurement. Check the number and output unit carefully before returning your best answer."
)


def frozen(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Frozen artifact changed: {path}")
    else:
        write_json(path, value)


def wait_thermal(path):
    if path is None:
        return
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        health = json.loads(path.read_text())
        if (
            time.time() - health["updated_at"] > 3
            or health.get("error")
            or health["status"] in {"error", "stopped", "stopping"}
            or health["authorized_gpus"] != [0, 1, 2, 3]
        ):
            raise RuntimeError("Local model thermal monitor is unavailable")
        if health["can_submit"]:
            return
        time.sleep(0.5)
    raise TimeoutError("Thermal monitor did not permit requests within 300 seconds")


class OpenAIActor:
    def __init__(self, endpoint, output, thermal_path, identity, *, live):
        self.endpoint = endpoint
        self.output = output
        self.path = output / "requests.jsonl"
        self.thermal_path = thermal_path
        self.identity = identity
        self.live = live
        self.actual_calls = 0
        self.cache_hits = 0
        self.cache = {}
        self.client = None
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                row = json.loads(line)
                if "response" in row:
                    if row["key"] in self.cache:
                        raise ValueError("Repeated successful generation cache key")
                    self.cache[row["key"]] = row

    def connect(self):
        import httpx
        from openai import OpenAI
        self.client = OpenAI(
            base_url=self.endpoint, api_key="EMPTY", max_retries=0,
            http_client=httpx.Client(trust_env=False, timeout=300),
        )
        info = next(item for item in self.client.models.list().data if item.id == "Qwen3-8B")
        if Path(info.root).resolve() != MODEL.resolve() or info.model_extra["max_model_len"] != 8192:
            raise ValueError("Endpoint differs from the frozen checkpoint or context")

    def generate(self, messages, adapter=False):
        if adapter:
            raise ValueError("This comparison uses the unmodified Qwen3-8B actor")
        key = digest({"identity": self.identity, "messages": messages})
        if key in self.cache:
            self.cache_hits += 1
            return {**self.cache[key], "cache_hit": True}
        if not self.live:
            raise RuntimeError("Live generation requires --run")
        if self.client is None:
            self.connect()
        wait_thermal(self.thermal_path)
        payload = {
            "model": "Qwen3-8B", "messages": messages, "max_tokens": 48,
            "temperature": 0, "top_p": 1, "seed": 42,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        began = time.monotonic()
        response = self.client.chat.completions.create(**payload).model_dump()
        choice = response["choices"][0]
        raw = choice["message"].get("content") or ""
        row = {
            "key": key, "identity": self.identity, "messages": messages,
            "raw": raw, "prediction": parse_prediction(raw) if choice["finish_reason"] == "stop" else None,
            "finish_reason": choice["finish_reason"],
            "prompt_tokens": response["usage"]["prompt_tokens"],
            "completion_tokens": response["usage"]["completion_tokens"],
            "latency_s": time.monotonic() - began, "cache_hit": False,
            "request": payload, "response": response,
        }
        append_json(self.path, row)
        self.cache[key] = row
        self.actual_calls += 1
        return row


def cpu_baselines(suite):
    rows = []
    for split, tasks in suite.items():
        for task in tasks:
            public = TaskWorld(task).prepare()
            copy = {"value": public["contract"]["source_value"],
                    "unit": public["contract"]["target_unit"]}
            for method in ("copy_public_value", "always_verify", "visible_conversion_rule"):
                checked = method == "always_verify" or (
                    method == "visible_conversion_rule"
                    and public["contract"]["source_unit"] != public["contract"]["target_unit"]
                )
                prediction = computational_verify(public["contract"])["prediction"] if checked else copy
                world = TaskWorld(task)
                world.prepare()
                world.execute(prediction)
                assessment = world.evaluate()
                rows.append({
                    "split": split, "task_id": task["task_id"], "method": method,
                    "success": assessment["success"], "computational_calls": int(checked),
                    "environment_calls": assessment["environment_calls"],
                })
    return {
        "description": "CPU arithmetic diagnostics. copy_public_value is a fixed non-model actor.",
        "rows": rows,
        "summary": {
            method: {
                split: {
                    "correct": sum(row["success"] for row in rows
                                   if row["method"] == method and row["split"] == split),
                    "n": len(tasks),
                    "computational_calls": sum(row["computational_calls"] for row in rows
                                              if row["method"] == method and row["split"] == split),
                } for split, tasks in suite.items()
            } for method in ("copy_public_value", "always_verify", "visible_conversion_rule")
        },
    }


def neutral_evaluate(experiment, tasks):
    rows = []
    for task in tasks:
        world = TaskWorld(task)
        public = world.prepare()
        draft = experiment.actor.generate(public["messages"])
        guided = experiment.actor.generate([*public["messages"], {"role": "user", "content": NEUTRAL}])
        row = experiment.action_outcome(
            task, public, guided, "keep", [], False, "neutral_regeneration", world=world,
        )
        row.update(
            draft_key=draft["key"], initial_draft=draft["prediction"],
            action="neutral_regeneration", extra_model_calls=1,
            utility=float(row["success"]) - 0.02, shape=task["shape"], split=task["split"],
            M=False, P=False, L=False,
        )
        rows.append(row)
    return rows


def fit_two_action_policy(experiment, tasks, source):
    source_by_id = {row["task_id"]: row for row in source}
    table = []
    for task in tasks:
        public = TaskWorld(task).prepare()
        draft = source_by_id[task["task_id"]]["draft"]
        vector = features(public["contract"], draft["prediction"], False, budget=1,
                          adapter_active=False)
        for action in ("keep", "verify"):
            row = experiment.action_outcome(
                task, public, draft, action, [], False, "construction_two_action_policy",
            )
            table.append({**row, "features": vector, "reward": row["utility"]})
    policy = RidgePolicy.fit(table)
    write_json(experiment.out / "policy_training_rows.json", table)
    write_json(experiment.out / "two_action_policy.json", policy.to_dict())
    return policy


def summarize(conditions):
    base = conditions["base"]
    result = {}
    for method, rows in conditions.items():
        result[method] = {
            "all": score(rows),
            "by_shape": {
                shape: score([row for row in rows if row["shape"] == shape])
                for shape in ("single_write", "read_write", "text_qa")
            },
            "vs_base": compare(base, rows, require_fix=False),
        }
    return result


def condition_token_cost(rows, request_by_key):
    prompt_tokens = 0
    completion_tokens = 0
    requests = 0
    truncated = 0
    for row in rows:
        keys = [row["draft_key"]]
        if row["extra_model_calls"]:
            keys.append(row["generation_key"])
        for key in keys:
            request = request_by_key[key]
            prompt_tokens += request["prompt_tokens"]
            completion_tokens += request["completion_tokens"]
            requests += 1
            truncated += request["finish_reason"] == "length"
    return {
        "logical_model_requests": requests, "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens, "truncated_generations": truncated,
        "note": "Per-condition deployment cost includes the initial draft and any second generation.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18002/v1")
    parser.add_argument("--temperature-health", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    suite = build_suite()
    identity = {
        "checkpoint": str(MODEL),
        "metadata_sha256": {name: file_digest(MODEL / name) for name in (
            "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "model.safetensors.index.json",
        )},
        "max_tokens": 48, "temperature": 0, "top_p": 1, "seed": 42,
        "enable_thinking": False, "adapter": None,
    }
    protocol = {
        "source_pr": "https://github.com/loglixiaobu/confagent/pull/2", "commit": COMMIT,
        "purpose": "Qwen3-8B side comparison of original memory, neutral regeneration and bounded verification.",
        "scope": "Original synthetic unit tasks. The Qwen3.5-0.8B LoRA experiment remains a separate result.",
        "suite_sha256": digest(suite), "counts": {split: len(tasks) for split, tasks in suite.items()},
        "actor": identity, "endpoint": args.base_url, "maximum_unique_generations": 96,
        "request_plan": {"construction_base": 18, "development_base": 12,
                         "development_memory": 12, "heldout_base": 18,
                         "heldout_memory": 18, "heldout_neutral": 18},
        "source_sha256": {str(path.relative_to(SOURCE)): file_digest(path) for path in
                          sorted((SOURCE / "code/q3_three_layer").glob("*.py"))},
        "adapter_sha256": file_digest(Path(__file__)),
        "memory": "Original certified trace builder and exact-unit retrieval, six possible rules.",
        "memory_admission": "Original development conversion+identity bundle F>=1 H=0 gate, including whole-bank recheck.",
        "policy": "Two-action keep/verify ridge lambda=1 from 36 actual construction outcomes and original 22 public features.",
        "neutral_prompt": NEUTRAL,
        "controls": ["always_verify", "visible_conversion_rule", "ridge_keep_verify"],
        "budgets": "Memory and neutral each use one 48-token extra generation. Every computational policy uses at most one verifier.",
        "freeze": "Freeze memory, ridge weights and admission before any held-out generation. Do not revise after held-out outcomes.",
        "primary_comparisons": ["memory_candidate vs neutral_regeneration", "ridge_keep_verify vs visible_conversion_rule"],
        "report": "Descriptive paired fixes/harms, shape counts, truncations, request/token and computational costs, no claim of generalization.",
    }
    frozen(args.output / "side_protocol.json", protocol)
    frozen(args.output / "suite.json", suite)
    frozen(args.output / "cpu_baselines.json", cpu_baselines(suite))
    if not args.run:
        print(json.dumps({"status": "prepared", "output": str(args.output),
                          "maximum_unique_generations": 96}), flush=True)
        return
    actor = OpenAIActor(args.base_url, args.output, args.temperature_health, identity, live=True)
    experiment = Experiment(actor, args.output)
    source = experiment.collect(suite["construction"])
    bank = build_memory(source)
    frozen(args.output / "candidate_memory.json", bank)
    policy = fit_two_action_policy(experiment, suite["construction"], source)
    development_base = experiment.evaluate(suite["development"], [], stage="development_base")
    memory_gate = admit_memory(experiment, suite["development"], bank, False, development_base)
    write_json(args.output / "memory_gate.json", memory_gate)
    dev_policy = experiment.evaluate(
        suite["development"], [], policy, p=True, stage="development_policy",
    )
    policy_gate = compare(development_base, dev_policy, require_fix=False,
                          min_pairs=12, utility_gate=True)
    frozen(args.output / "selection_frozen.json", {
        "candidate_memory_sha256": digest(bank), "accepted_memory": memory_gate["accepted"],
        "policy_sha256": digest(policy.to_dict()), "policy_gate": policy_gate,
        "side_protocol_sha256": digest(protocol),
    })
    heldout = suite["source_test"] + suite["chain_test"] + suite["qa_test"]
    conditions = {}
    conditions["base"] = experiment.evaluate(heldout, [], stage="heldout_base")
    conditions["memory_candidate"] = experiment.evaluate(
        heldout, bank, m=True, stage="heldout_memory_candidate",
    )
    conditions["memory_admitted"] = experiment.evaluate(
        heldout, memory_gate["accepted"], m=True, stage="heldout_memory_admitted",
    )
    conditions["neutral_regeneration"] = neutral_evaluate(experiment, heldout)
    conditions["ridge_keep_verify"] = experiment.evaluate(
        heldout, [], policy, p=True, stage="heldout_ridge",
    )
    for control in ("always_verify", "visible_conversion_rule"):
        conditions[control] = experiment.evaluate(heldout, [], control=control, stage="heldout_" + control)
    write_json(args.output / "evaluation.json", conditions)
    requests = [json.loads(line) for line in (args.output / "requests.jsonl").read_text().splitlines()]
    if len(requests) > 96:
        raise AssertionError("Exceeded frozen unique generation plan")
    summary = {
        "conditions": summarize(conditions),
        "memory_vs_neutral": compare(conditions["neutral_regeneration"], conditions["memory_candidate"],
                                    require_fix=False),
        "ridge_vs_visible_rule": compare(conditions["visible_conversion_rule"], conditions["ridge_keep_verify"],
                                        require_fix=False),
        "requests": len(requests), "prompt_tokens": sum(row["prompt_tokens"] for row in requests),
        "completion_tokens": sum(row["completion_tokens"] for row in requests),
        "truncations": sum(row["finish_reason"] == "length" for row in requests),
        "source_origins": dict(Counter(row["origin"] for row in source)),
        "candidate_memory_rules": len(bank), "accepted_memory_rules": len(memory_gate["accepted"]),
        "computational_calls_actual": experiment.computational_calls,
        "environment_calls_actual": experiment.environment_calls,
        "cache_reuse": "Initial drafts and identical guided generations are shared across controller counterfactuals.",
    }
    request_by_key = {row["key"]: row for row in requests}
    for method, rows in conditions.items():
        summary["conditions"][method]["model_cost"] = condition_token_cost(rows, request_by_key)
    write_json(args.output / "summary.json", summary)
    print(json.dumps({"status": "completed", **summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
