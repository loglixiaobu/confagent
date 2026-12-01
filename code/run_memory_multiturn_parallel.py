#!/usr/bin/env python3
"""Resume the frozen multi-turn protocol with two independent serial task workers."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
from threading import Lock

from collect_new_signals import sha, write_json
from memory_agent import QwenPromptCounter
from memory_multiturn_sim import DEFAULT_TASKS, load_tasks
from run_memory_experiment import LoggedRequests, require_frozen
from run_memory_multiturn import Settings, run_episode, write_report


def run(args):
    output = args.output
    protocol = json.loads((output / "protocol.json").read_text())
    settings = Settings(**protocol["settings"])
    if sha(args.tasks) != protocol["tasks_sha256"]:
        raise ValueError("Task corpus differs from the frozen run")
    for name, checksum in protocol["source_sha256"].items():
        if sha(Path(__file__).parent / name) != checksum:
            raise ValueError("Original frozen source changed: " + name)
    model_path = Path(protocol["model_path"])
    for name, checksum in protocol["model_metadata_sha256"].items():
        if sha(model_path / name) != checksum:
            raise ValueError("Checkpoint metadata changed")
    by_id = {task["task_id"]: task for task in load_tasks(args.tasks)}
    tasks = [by_id[task_id] for task_id in protocol["selected_task_ids"]]
    require_frozen(output / "dispatcher.json", {
        "source_sha256": sha(__file__), "workers": 2,
        "assignment": "frozen selected-task indices, worker 0 even and worker 1 odd",
        "within_task": "original index-wise A/B arm order and shared initial response",
        "protocol_sha256": sha(output / "protocol.json"),
    })
    import httpx
    from openai import OpenAI

    counter = QwenPromptCounter(model_path)
    counter_lock, result_lock = Lock(), Lock()
    ordered_results = {}

    def count_prompt_tokens(payload):
        with counter_lock:
            return counter(payload)

    with OpenAI(base_url=args.base_url, api_key=os.getenv("OPENAI_API_KEY") or "EMPTY", max_retries=0,
                http_client=httpx.Client(trust_env=False, timeout=300)) as client:
        model = next((item for item in client.models.list().data if item.id == settings.model), None)
        if model is None or Path(model.root or "").resolve() != model_path.resolve():
            raise ValueError("The serving checkpoint differs from the original frozen run")
        requests = LoggedRequests([client], output)

        def worker(worker_index):
            for index in range(worker_index, len(tasks), 2):
                task = tasks[index]
                arms = ("A", "B") if index % 2 == 0 else ("B", "A")
                for arm_index, arm in enumerate(arms):
                    row = run_episode(task, arm, requests.send, count_prompt_tokens, settings)
                    with result_lock:
                        ordered_results[index, arm_index] = row
                        rows = [ordered_results[key] for key in sorted(ordered_results)]
                        write_json(output / "results.json", rows)
                        write_json(output / "status.json", {"status": "running", "episodes_completed": len(rows),
                                                            "episodes_total": 2 * len(tasks), "task_workers": 2})
                        print(f"{task['task_id']} {arm} {row['stop_reason']} ({len(rows)}/{2 * len(tasks)}, worker {worker_index})", flush=True)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(worker, index) for index in range(2)]
            for future in futures:
                future.result()
        results = [ordered_results[key] for key in sorted(ordered_results)]
        summary = write_report(output, protocol, results, requests)
        write_json(output / "status.json", {"status": "completed", "episodes_completed": len(results), "task_workers": 2})
        print(json.dumps({arm: stats["completed_tasks"] for arm, stats in summary["test"].items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--base-url", default="http://127.0.0.1:18010/v1")
    args = parser.parse_args()
    with (args.output / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
