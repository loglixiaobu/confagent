"""Stage 3: paired 24-task multi-turn baseline, then an equal-cap online comparison."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
from functools import partial
import json
from pathlib import Path
import time

from collect_new_signals import digest, sha, write_json
from followup_runtime import MODEL, provenance, run_tasks
from memory_multiturn_sim import DEFAULT_TASKS, load_tasks
from multiturn_budget import CONFIDENCE_CUTOFF, POLICIES, POLICY_SEED, run_policy
from report_memory_closure import paired
from run_memory_experiment import require_frozen
from run_memory_multiturn import ARMS as BASELINE, Settings, aggregate, run_episode

SETTINGS = Settings()


def evaluate(arms, task, send, count):
    lookup_tool = task["public"]["lookup_tool"]
    def episode(arm):
        physical = {}
        def complete(request_id, kind, payload):
            # The same greedy prompt and budget have one physical request even
            # when multiple policies arrive at the same observable state.
            payload = {**payload, "score_tokens": True}
            saved = send(task["task_id"], f"turn-{digest(payload)}", payload)
            physical[request_id] = saved["request_id"]
            return saved["response"]

        runner = run_episode if arm in BASELINE else run_policy
        row = runner(task, arm, complete, count, SETTINGS)
        calls = [step["dispatched"]["api_name"] for step in row["steps"] if step["dispatched"]["kind"] == "call"]
        n_checks = (len([step for step in row["steps"] if step["proposal"]["kind"] == "call"]) if arm == "B"
                    else sum(step.get("check_selected", False) for step in row["steps"]))
        if arm in POLICIES and n_checks > 1 or row["cost"]["total_tokens"] > SETTINGS.total_token_cap:
            raise ValueError("Episode exceeded its frozen budget")
        return {**row, "checks": n_checks, "reads": calls.count(lookup_tool),
                "repeat_calls": len(calls) - len(set(calls)), "physical_requests": list(physical.values())}

    ordered = tuple(arms)
    shift = sum(task["task_id"].encode()) % len(ordered)
    results = {arm: episode(arm) for arm in (*ordered[shift:], *ordered[:shift])}
    return [results[arm] for arm in ordered]


def metrics(results, arms, request_dir):
    files = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in request_dir.glob("*.json")}
    summaries = {}
    for arm, label in arms.items():
        rows = [row for row in results if row["arm"] == arm]
        summaries[arm] = {"label": label, **aggregate(rows),
                          **{key: sum(row[key] for row in rows) for key in ("checks", "reads", "repeat_calls")}}
    index = {arm: {row["task_id"]: {"evaluation": {"correct": row["completed"]}}
                   for row in results if row["arm"] == arm} for arm in arms}
    comparisons = [("A", "B")] if arms == BASELINE else [("D", "F"), ("D", "P"), ("F", "P")]
    unique = {identifier for row in results for identifier in row["physical_requests"]}
    return {"status": "completed", "cases": len(next(iter(index.values()))), "arms": summaries,
            "paired_task_success": {f"{right}_vs_{left}": paired(index[left], index[right], "evaluation")
                                    for left, right in comparisons},
            "actual": {"requests": len(unique), "tokens": sum(files[r]["response"]["usage"]["total_tokens"] for r in unique),
                       "requests_by_gpu": dict(Counter(str(files[r]["gpu"]) for r in sorted(unique)))}}


def report(output, phase, summary):
    title = "24 题多轮基线" if phase == "baseline" else "等预算多轮核验策略"
    lines = [f"# X13 {title}", "",
             "每个任务最多六轮、16,384 token，模拟器接受有据的最终写入才计为完成。",
             "相同任务抵达同一模型输入时复用首次或后续回复，组内成本仍按独立运行计算。", ""]
    if phase != "baseline":
        lines += ["三个策略每题最多做一次调用核验。随机组预选前两次可核验调用之一，固定组优先查键错误、"
                  "证据缺失或格式错误，置信度组优先查生成 token 几何平均概率低于 0.90 的调用。",
                  "固定和置信度策略在第二次机会或末轮回退触发。各策略共用生成 token 的概率，额外评分请求为零。", ""]
    lines += ["| 组别 | 完成任务 | 有无依据派发 | 核验 | 查询 | 重复调用 | token |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, row in summary["arms"].items():
        lines.append(f"| {arm} {row['label']} | {row['completed_tasks']}/{row['n']} | "
                     f"{row['tasks_with_unsupported_dispatch']} | {row['checks']} | {row['reads']} | "
                     f"{row['repeat_calls']} | {row['total_tokens']:,} |")
    lines += ["", "重试会占用后续模型轮次，token 和轮数上限相同。实际用量随执行路径变化。",
              "置信信号采用本轮生成概率，适用性仍需复测。环境使用结构化模拟工具返回和脚本用户。", "",
              "[冻结协议](../protocol.json) · [逐步轨迹](results.json) · [汇总指标](summary.json)", ""]
    (output / "报告.md").write_text("\n".join(lines), encoding="utf-8")


def run(args):
    tasks = load_tasks(args.tasks)
    request_dir = args.output / "requests"
    protocol = {"experiment": "multiturn-verification-followup-v1", "tasks_sha256": sha(args.tasks),
                "case_ids": [task["task_id"] for task in tasks], "baseline_arms": BASELINE, "budget_arms": POLICIES,
                "settings": asdict(SETTINGS), "max_policy_checks": 1,
                "confidence_cutoff": CONFIDENCE_CUTOFF, "random_seed": POLICY_SEED,
                "confidence": "geometric mean greedy completion token probability, excluding EOS; no extra sampling",
                **provenance(args.model_path, args.gpus, ["run_multiturn_followup.py", "multiturn_budget.py",
                             "followup_runtime.py", "run_memory_multiturn.py", "memory_multiturn_sim.py"])}
    require_frozen(args.output / "protocol.json", protocol)
    for phase, arms in (("baseline", BASELINE), ("budget", POLICIES)):
        selected = args.output / phase
        selected.mkdir(exist_ok=True)
        started = time.monotonic()
        if (selected / "summary.json").exists():
            rows = json.loads((selected / "results.json").read_text(encoding="utf-8"))
            summary = json.loads((selected / "summary.json").read_text(encoding="utf-8"))
            if metrics(rows, arms, request_dir) != {k: v for k, v in summary.items() if k != "elapsed_s"}:
                raise ValueError(f"Saved {phase} results differ from recomputed metrics")
            continue
        groups = run_tasks(tasks, args.gpus, args.model_path, request_dir, partial(evaluate, arms))
        rows = [row for group in groups for row in group]
        summary = metrics(rows, arms, request_dir)
        summary["elapsed_s"] = round(time.monotonic() - started, 3)
        write_json(selected / "results.json", rows)
        report(selected, phase, summary)
        write_json(selected / "summary.json", summary)
        print(phase, summary["actual"], flush=True)
    files = [json.loads(path.read_text(encoding="utf-8")) for path in request_dir.glob("*.json")]
    write_json(args.output / "summary.json", {"status": "completed", "cases": len(tasks),
        "actual": {"requests": len(files), "tokens": sum(row["response"]["usage"]["total_tokens"] for row in files),
                   "requests_by_gpu": dict(Counter(str(row["gpu"]) for row in files))}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--model-path", type=Path, default=MODEL)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus):
        parser.error("GPU indices must be distinct and nonnegative")
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
