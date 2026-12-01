"""Replay a one-read recovery budget when extracted evidence disappears."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import random
from pathlib import Path

from closure_prose_evidence import available, bindings, degrade, guard_action, prose_packet
from collect_new_signals import sha, write_json
from memory_closure_data import DEFAULT_CLOSURE_CASES
from memory_closure_transfer import transfer_cohort
from memory_experiment_data import _read_json
from report_memory_closure import count
from run_closure_prose_evidence import STRESS, canonical_extraction
from run_memory_experiment import require_frozen


def records_to_read(action, extracted, entries, context):
    if action["kind"] != "call":
        return [], []
    latest = {}
    eligible = []
    for entry in sorted(entries, key=lambda item: item["sequence"]):
        if not available(entry, context):
            continue
        if entry["operation"] != "revoke":
            eligible.append(entry["id"])
        for field in entry["fields"]:
            if entry["operation"] == "revoke":
                latest.pop(field, None)
            else:
                latest[field] = entry["id"]
    observed = bindings(extracted, entries, context, validate=True)
    missing = Counter(source for field, source in latest.items() if field not in observed)
    target = sorted(missing, key=lambda source: (-missing[source], -eligible.index(source)))
    return target, eligible


def evaluate(rows, scorer, run, cases):
    if _read_json(run / "protocol.json")["cases_sha256"] != sha(cases):
        raise ValueError("Input run uses different cases")
    candidates = {row["task_id"]: row for row in _read_json(run / "results.json") if row["arm"] == "A"}
    if candidates.keys() != {row["case"]["task_id"] for row in rows}:
        raise ValueError("Incomplete historical proposals")
    decisions = {}
    for label, rate, alter in STRESS:
        decisions[label] = []
        for row in rows:
            case = row["case"]
            task = case["task_id"]
            action = candidates[task]["action"]
            _, entries, context = prose_packet(row)
            source_values = canonical_extraction(row)
            extracted = degrade(source_values, task, rate, alter)
            target, eligible = records_to_read(action, extracted, entries, context)
            rng = random.Random(f"one-read-20261129:{task}:{label}")
            policies = {"none": [], "random_one": [rng.choice(eligible)] if target else [],
                        "targeted_one": target[:1], "targeted_all": target}
            initial = scorer(case, action)
            item = {"task_id": task, "family": row["family"], "policies": {}}
            for name, selected in policies.items():
                current = deepcopy(extracted)
                for identifier in selected:
                    current[identifier] = source_values[identifier]
                values = bindings(current, entries, context, validate=True)
                verdict = guard_action(row, action, values, context)
                item["policies"][name] = {**verdict, "read_records": selected, "action": action,
                    "initial": initial, "evaluation": scorer(case, verdict["final"])}
            decisions[label].append(item)
    return decisions


def summarize(decisions):
    output = {}
    for label, rows in decisions.items():
        output[label] = {}
        for name in rows[0]["policies"]:
            records = [row["policies"][name] for row in rows]
            output[label][name] = {**count(records),
                                   "records_read": sum(len(row["read_records"]) for row in records)}
        if output[label]["random_one"]["records_read"] != output[label]["targeted_one"]["records_read"]:
            raise ValueError("One-read policies used different budgets")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=DEFAULT_CLOSURE_CASES, type=Path)
    parser.add_argument("--fast", required=True, type=Path)
    parser.add_argument("--think", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = {"fast": args.fast, "think": args.think}
    protocol = {"cases_sha256": sha(args.cases), "code_sha256": sha(__file__),
                "inputs": {mode: sha(path / "results.json") for mode, path in runs.items()},
                "stress": [list(item) for item in STRESS],
                "targeted_policy": "of latest eligible records with unrecovered fields, maximize coverage then recency",
                "random_policy": "same triggers as targeted, one random eligible record using a fixed seed"}
    require_frozen(args.output / "protocol.json", protocol)
    splits, _, scorer = transfer_cohort(args.cases)
    results = {mode: evaluate(splits["test"], scorer, path, args.cases) for mode, path in runs.items()}
    summary = {mode: summarize(rows) for mode, rows in results.items()}
    require_frozen(args.output / "results.json", results)
    lines = [
        "# 抽取失败后的定向回查", "",
        "复用 Qwen3-8B 的历史候选。按冻结的扰动方案删除或替换字段，再通过模拟读取接口重新取得原始记录。"
        "仅在候选要调用且存在仍可从有效记录查回的字段时触发。"
        "定向和随机均最多读一条记录，定向优先选择能补最多字段的最新有效记录。", "",
        "| 模式 | 扰动 | 不回查 | 随机回查一条 | 定向回查一条 | 回查所有缺失来源 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for mode, conditions in summary.items():
        for label, policies in conditions.items():
            values = [f"{row['final_correct']}/{row['n']}（读 {row['records_read']} 条）"
                      for row in policies.values()]
            lines.append(f"| {mode} | {label} | " + " | ".join(values) + " |")
    lines += ["", "回查模拟源记录可用时的结果。计量单位为记录读取次数。本轮没有新增模型生成。", ""]
    (args.output / "报告.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(args.output / "summary.json", {"status": "completed", "conditions": summary})


if __name__ == "__main__":
    main()
