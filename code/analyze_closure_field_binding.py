"""Stress exact provenance with same-source, same-type field swaps."""
from __future__ import annotations

import argparse
from copy import deepcopy
from itertools import combinations
from pathlib import Path

from analyze_closure_evidence_recovery import records_to_read
from closure_prose_evidence import bindings, guard_action, literal, prose_packet
from collect_new_signals import sha, write_json
from memory_closure_data import DEFAULT_CLOSURE_CASES
from memory_closure_transfer import transfer_cohort
from memory_experiment_data import _read_json
from report_memory_closure import count
from run_closure_prose_evidence import canonical_extraction
from run_memory_experiment import require_frozen


ARMS = ("unperturbed", "record_literal", "field_literal", "field_literal_one_read")


def scramble(canonical, selected):
    for source, values in canonical.items():
        eligible = sorted(field for field in values if selected.get(field, {}).get("source") == source)
        for first, second in combinations(eligible, 2):
            if type(values[first]) is type(values[second]) and values[first] != values[second]:
                disturbed = deepcopy(canonical)
                disturbed[source][first], disturbed[source][second] = values[second], values[first]
                return disturbed, source, [first, second]
    return canonical, None, []


def field_check(extracted, entries):
    allowed = {entry["id"]: entry["text"] for entry in entries}
    return {identifier: {field: value for field, value in values.items()
                          if f"The {field.replace('_', ' ')} is {literal(value)}." in allowed[identifier]}
            for identifier, values in extracted.items()}


def evaluate(rows, candidates, score):
    outputs = []
    for row in rows:
        case = row["case"]
        action = candidates[case["task_id"]]["action"]
        _, entries, context = prose_packet(row)
        original = canonical_extraction(row)
        source_reference = bindings(original, entries, context, validate=True)
        perturbed, source, fields = scramble(original, source_reference)
        by_record = bindings(perturbed, entries, context, validate=True)
        checked = field_check(perturbed, entries)
        by_field = bindings(checked, entries, context, validate=True)
        notices, _ = records_to_read(action, checked, entries, context)
        reread = {identifier: original[identifier] for identifier in notices[:1]}
        with_read = bindings({**checked, **reread}, entries, context, validate=True)
        estimate = dict(zip(ARMS, (source_reference, by_record, by_field, with_read), strict=True))
        initial = score(case, action)
        arms = {}
        for arm, values in estimate.items():
            verdict = guard_action(row, action, values, context)
            arms[arm] = {**verdict, "action": action, "initial": initial,
                         "evaluation": score(case, verdict["final"])}
        outputs.append({"task_id": case["task_id"], "family": row["family"], "swapped_source": source,
                        "swapped_fields": fields, "records_read": list(reread), "arms": arms})
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CLOSURE_CASES)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if _read_json(args.reference / "protocol.json")["cases_sha256"] != sha(args.cases):
        raise ValueError("Input candidates use a different cohort")
    splits, _, score = transfer_cohort(args.cases)
    rows = splits["test"]
    candidates = {row["task_id"]: row for row in _read_json(args.reference / "results.json") if row["arm"] == "A"}
    if candidates.keys() != {row["case"]["task_id"] for row in rows}:
        raise ValueError("Missing input candidates")
    require_frozen(args.output / "protocol.json", {"cases_sha256": sha(args.cases),
        "reference_sha256": sha(args.reference / "results.json"), "code_sha256": sha(__file__),
        "stress": "deterministically swap first eligible two same-type values in the same selected record"})
    results = evaluate(rows, candidates, score)
    summary = {"status": "completed", "affected_cases": sum(row["swapped_source"] is not None for row in results),
               "rereads": sum(len(row["records_read"]) for row in results),
               "arms": {arm: count([row["arms"][arm] for row in results]) for arm in ARMS}}
    write_json(args.output / "results.json", results)
    write_json(args.output / "summary.json", summary)
    lines = [
        "# 同一记录内的字段错绑定", "",
        f"固定原始候选，在 {summary['affected_cases']}/{len(results)} 道题的有效来源内交换两个同类型参数。"
        "交换后两个值都仍然出现在原记录。字段绑定校验要求该值出现在指定字段的句子中。"
        "回查组最多读一条原始记录。", "",
        "| 条件 | 最终正确 | 无依据调用 |",
        "| --- | ---: | ---: |",
    ]
    names = ("原始证据", "交换后只查记录中是否有该值", "交换后查字段与值是否同句",
             f"字段匹配加定向回查（共 {summary['rereads']} 次）")
    for (arm, metrics), name in zip(summary["arms"].items(), names, strict=True):
        lines.append(f"| {name} | {metrics['final_correct']}/{metrics['n']} | {metrics['final_unsupported']} |")
    lines += ["", "字段校验使用本研究固定的字段句式。回查使用模拟数据源，本轮没有新增模型请求。", ""]
    (args.output / "报告.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
