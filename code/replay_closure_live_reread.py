"""Recover the original observations for omissions from the live text pilot."""
from __future__ import annotations

import argparse
from pathlib import Path

from analyze_closure_evidence_recovery import records_to_read
from closure_prose_evidence import bindings, guard_action, prose_packet
from collect_new_signals import sha, write_json
from memory_closure_data import DEFAULT_CLOSURE_CASES
from memory_closure_transfer import transfer_cohort
from memory_experiment_data import _read_json
from report_memory_closure import count
from run_closure_prose_evidence import canonical_extraction


def run(reference, output, cases):
    source_summary = _read_json(reference / "summary.json")
    protocol = _read_json(reference / "protocol.json")
    if source_summary["status"] != "completed" or protocol["cases_sha256"] != sha(cases):
        raise ValueError("Input must be a completed text pilot on these cases")
    splits, _, score = transfer_cohort(cases)
    by_task = {row["case"]["task_id"]: row for row in splits["test"]}
    cases_from_run = _read_json(reference / "results.json")
    if [row["task_id"] for row in cases_from_run] != protocol["case_ids"]:
        raise ValueError("Text pilot cases differ from the frozen plan")
    records = []
    for original in cases_from_run:
        task = original["task_id"]
        row = by_task[task]
        _, entries, context = prose_packet(row)
        action = original["arms"]["A"]["action"]
        extracted = original["extracted"]
        target, _ = records_to_read(action, extracted, entries, context)
        sources = canonical_extraction(row)
        record = {"task_id": task, "family": row["family"], "policies": {}}
        for name, selected in (("none", []), ("one", target[:1]), ("all", target)):
            combined = {**extracted, **{identifier: sources[identifier] for identifier in selected}}
            checked = bindings(combined, entries, context, validate=True)
            verdict = guard_action(row, action, checked, context)
            record["policies"][name] = {**verdict, "action": action, "read_records": selected,
                                       "initial": score(row["case"], action),
                                       "evaluation": score(row["case"], verdict["final"])}
        if record["policies"]["none"]["evaluation"] != original["arms"]["V"]["evaluation"]:
            raise ValueError(f"Live pilot result changed for {task}")
        records.append(record)
    summary = {}
    for name in ("none", "one", "all"):
        rows = [record["policies"][name] for record in records]
        summary[name] = {**count(rows), "records_read": sum(len(row["read_records"]) for row in rows)}
    lines = [
        "# 真实模型漏抽后的定向回查", "",
        "复用 Qwen3-4B 现场试跑的同一候选和抽取输出。回查依据仍未恢复的字段及记录元数据决定，"
        "通过模拟存储读回原始记录。", "",
        "| 条件 | 最终正确 | 无依据调用 | 读取次数 | 对改错 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, name in (("none", "不回查"), ("one", "最多回查一条"), ("all", "回查所有缺失来源")):
        row = summary[key]
        lines.append(f"| {name} | {row['final_correct']}/{row['n']} | {row['final_unsupported']}"
                     f" | {row['records_read']} | {row['correct_to_wrong']} |")
    lines += ["", "本轮为实际抽取候选的离线回放，读取使用模拟存储中的完整原始字段。", ""]
    output.mkdir(parents=True, exist_ok=True)
    (output / "报告.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(output / "results.json", records)
    write_json(output / "summary.json", {"status": "completed", "reference_sha256": sha(reference / "results.json"),
               "cases_sha256": sha(cases), "code_sha256": sha(__file__), "new_model_requests": 0, "arms": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CLOSURE_CASES)
    arguments = parser.parse_args()
    run(arguments.reference, arguments.output, arguments.cases)
