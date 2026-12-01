#!/usr/bin/env python3
"""Apply the guard retrospectively to the original V9 model proposals."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from collect_new_signals import sha, write_json
from memory_closure_guard import verify_action
from memory_experiment_data import _read_json, evaluate_action
from memory_multislot_data import DEFAULT_MULTISLOT_CASES, load_multislot_cases
from report_memory_closure import count
from run_memory_multislot import presented_case, scoped_rules
from run_memory_versioned import compile_facts


def replay(experiment, output, cases_path):
    splits = load_multislot_cases(cases_path)
    raw = _read_json(cases_path)
    source_rows = {row["task_id"]: row for split in splits for row in raw[split]}
    timelines = compile_facts(splits)
    replayed = []
    hashes = {}
    for split, cases in splits.items():
        path = experiment / f"{split}_results.json"
        hashes[path.name] = sha(path)
        actual = {(row["task_id"], row["arm"]): row for row in _read_json(path)}
        expected = {(case["task_id"], arm) for case in cases for arm in ("A", "B")}
        if actual.keys() != expected:
            raise ValueError(f"Original V9 results are incomplete in {split}")
        for case in cases:
            task = case["task_id"]
            source = source_rows[task]
            target = next(doc for doc in case["api_documents"] if doc["name"] == case["target_tool"])
            for arm in ("A", "B"):
                row = actual[task, arm]
                bindings = scoped_rules(case, timelines) if arm == "B" else []
                visible = [field for field, _ in bindings]
                if visible != row["visible_memory_fields"]:
                    raise ValueError(f"Published memory visibility changed for {task}, arm {arm}")
                evidence = {}
                for field in visible:
                    latest = timelines[case["profile_id"], case["memory_fields"][field]][-1]
                    evidence[field] = {"value": latest["value"], "source": latest["record_id"]}
                for field, value in {**source["known_arguments"], **source.get("current_overrides", {})}.items():
                    evidence[field] = {"value": value, "source": "current_request"}
                evaluated_case = presented_case(case, visible)
                action = row["action"]
                initial = evaluate_action(evaluated_case, action)
                if initial != row["evaluation"]:
                    raise ValueError(f"Original V9 label changed for {task}, arm {arm}")
                decision = verify_action(action, target_document=target, evidence=evidence)
                replayed.append({
                    "task_id": task, "split": split, "arm": arm, "action": action, "initial": initial,
                    **decision, "evaluation": evaluate_action(evaluated_case, decision["final"]),
                })
    output.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for row in replayed:
        groups[row["split"], row["arm"]].append(row)
    metrics = {f"{split}/{arm}": count(rows) for (split, arm), rows in groups.items()}
    write_json(output / "results.json", replayed)
    write_json(output / "summary.json", {
        "status": "completed", "original_files_sha256": hashes, "cases_sha256": sha(cases_path),
        "metrics": metrics,
    })
    lines = [
        "# V9 历史模型候选的参数核验回放", "",
        "逐条重放 V9 保存的真实模型输出，并核对原评分完全一致。"
        "A 为无跨会话记忆，B 为有授权事实记忆。核验器只能使用各组当时可见的结构化依据。"
        "这一轮不重新采样或训练，核验不产生额外模型请求。", "",
        "| 题组 | 纠错前正确 | 纠错后正确 | 无依据调用变化 | 错改对 | 对改错 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, row in metrics.items():
        n = row["n"]
        lines.append(f"| {label} | {row['first_correct']}/{n} | {row['final_correct']}/{n}"
                     f" | {row['first_unsupported']} → {row['final_unsupported']}"
                     f" | {row['wrong_to_correct']} | {row['correct_to_wrong']} |")
    (output / "报告.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=DEFAULT_MULTISLOT_CASES)
    args = parser.parse_args()
    replay(args.experiment, args.output, args.cases)


if __name__ == "__main__":
    main()
