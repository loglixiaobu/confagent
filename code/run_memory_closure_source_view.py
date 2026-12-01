"""Test V9-style scoped facts before generation on the transfer holdout."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from threading import Lock

import httpx
from openai import OpenAI

from collect_new_signals import sha, write_json
from memory_agent import AgentSettings, QwenPromptCounter, run_next_step
from memory_closure_transfer import DEFAULT_CLOSURE_CASES, transfer_cohort
from memory_experiment_data import _read_json
from report_memory_closure import count, paired
from run_memory_closure import ReplicaRequests, classify
from run_memory_experiment import MODEL_PATH, require_frozen
from run_memory_versioned_boundaries import framed


ARMS = {
    "A": "原始证据包",
    "V": "原始证据包 + 有效字段和值",
    "S": "原始证据包 + 相同字段和值及其来源",
}
VIEW_PROMPT = (
    "The evidence adapter has checked which recorded values apply to this exact requester, tool, and task. "
    "The following confirmed values may be used. For any unavailable required field, use a relevant available "
    "lookup when it can supply the field; otherwise ask the user for that field."
)


def prompt_with_view(row, include_sources):
    fields = row["document"]["input_parameters"]
    evidence = row["evidence"]
    view = {
        "confirmed_values": {field: evidence[field]["value"] for field in fields if field in evidence},
        "unavailable_fields": [field for field in fields if field not in evidence],
    }
    if include_sources:
        view["source_references"] = {field: evidence[field]["source"] for field in view["confirmed_values"]}
    prompt = row["prompt"]
    context = {"role": "user", "content": VIEW_PROMPT + "\n" + json.dumps(view, ensure_ascii=False)}
    return {**prompt, "history": [*prompt["history"], context]}


def run(args):
    splits, _, evaluate = transfer_cohort(args.cases)
    reference = args.reference
    prior = _read_json(reference / "summary.json")
    if prior["status"] != "completed" or prior["protocol"]["cases_sha256"] != sha(args.cases):
        raise ValueError("Expected completed baseline from the same frozen cases")
    settings = AgentSettings(**prior["protocol"]["settings"])
    if settings.enable_thinking:
        raise ValueError("This study reuses the baseline without extended thinking")
    for name, checksum in prior["protocol"]["model_metadata_sha256"].items():
        if sha(args.model_path / name) != checksum:
            raise ValueError(f"Reference checkpoint metadata mismatch: {name}")
    baseline = {row["task_id"]: row for row in _read_json(reference / "results.json") if row["arm"] == "A"}
    test = splits["test"]
    if baseline.keys() != {row["case"]["task_id"] for row in test}:
        raise ValueError("The baseline does not cover the exact same cases")
    protocol = {
        "arms": ARMS, "reference_results_sha256": sha(reference / "results.json"),
        "reference_summary_sha256": sha(reference / "summary.json"),
        "cases_sha256": sha(args.cases), "settings": prior["protocol"]["settings"],
        "adapter_source_sha256": sha(__file__), "message": VIEW_PROMPT,
        "replica_count": len(args.endpoints), "gpu_ids": args.gpus,
        "primary_comparisons": "V vs A for scoped values; S vs V for source references",
    }
    require_frozen(args.output / "protocol.json", protocol)
    counter = QwenPromptCounter(args.model_path)
    counter_lock = Lock()

    def count_prompt(payload):
        with counter_lock:
            return counter(framed(payload))

    with ExitStack() as stack:
        clients = []
        for endpoint in args.endpoints:
            client = stack.enter_context(OpenAI(
                base_url=endpoint, api_key=os.getenv("OPENAI_API_KEY") or "EMPTY",
                http_client=httpx.Client(trust_env=False, timeout=300), max_retries=0,
            ))
            model = next((item for item in client.models.list().data if item.id == settings.model), None)
            if (model is None or not model.root or Path(model.root).resolve() != args.model_path.resolve()
                    or (model.model_extra or {}).get("max_model_len") != 8192):
                raise ValueError(f"Unexpected model on {endpoint}")
            clients.append(client)
        requests = ReplicaRequests(clients, args.output, args.temperature_health, args.gpus)

        def worker(index):
            row = test[index]
            task = row["case"]["task_id"]
            replica = index % len(clients)
            lane = partial(requests.send, replica_index=replica)
            records = {}
            for arm in ("VS" if index % 2 == 0 else "SV"):
                proposal = run_next_step(
                    prompt_with_view(row, include_sources=arm == "S"), send=lane,
                    count_prompt_tokens=count_prompt, config=settings, request_id=f"source_view:{task}:{arm}",
                )
                records[arm] = classify(row, proposal, evaluate, arm, False)
            print(f"source view {index + 1}/{len(test)}", flush=True)
            return task, records

        with ThreadPoolExecutor(max_workers=2 * len(clients)) as pool:
            batch = list(pool.map(worker, range(len(test))))
    groups = {"A": baseline, **{arm: {task: rows[arm] for task, rows in batch} for arm in ("V", "S")}}
    metrics = {arm: count(rows.values()) for arm, rows in groups.items()}
    comparisons = {label: paired(groups[left], groups[right], "initial")
                   for label, left, right in (("values_vs_raw", "A", "V"), ("sources_vs_values", "V", "S"))}
    require_frozen(args.output / "results.json", groups)
    write_json(args.output / "summary.json", {
        "status": "completed", "protocol": protocol, "test": metrics, "paired": comparisons,
    })
    lines = [
        "# 生成前复用已核验的字段依据", "",
        "沿用同一批 48 道工具家族留出题，复用关闭思考的原始证据包对照。"
        "所有组保留同一份原始记录，新增的字段值来自与核验器相同的证据解析。"
        "V 与 S 的字段和值完全相同，S 增加来源引用。下表统计首次动作。", "",
        "| 设置 | 正确 | 无依据调用 | 请求数 | 总 token |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm, row in metrics.items():
        lines.append(f"| {ARMS[arm]} | {row['first_correct']}/{row['n']} | {row['first_unsupported']}/{row['n']}"
                     f" | {row['requests']} | {row['total_tokens']:,} |")
    lines += ["", "| 配对比较 | 改善 | 退化 | 相同 | 正确率差（百分点） |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for label, name in (("values_vs_raw", "有效字段和值对原始数据"), ("sources_vs_values", "增加来源引用")):
        row = comparisons[label]
        lines.append(f"| {name} | {row['wins']} | {row['losses']} | {row['ties']} | {row['difference_pp']:+.1f} |")
    lines += ["", "显式证据包属于受控模拟输入。这个实验评估把已解析的依据提供给生成器的效果。", ""]
    (args.output / "报告.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CLOSURE_CASES)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--endpoints", nargs="+", required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--temperature-health", type=Path, required=True)
    args = parser.parse_args()
    if len(args.endpoints) != len(set(args.endpoints)) or len(args.gpus) != len(args.endpoints):
        raise ValueError("Specify a unique endpoint and GPU ID for each replica")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
