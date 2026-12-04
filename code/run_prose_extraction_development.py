"""Stage 1: compare JSON constraints and citation recovery on the X10 development families."""
from __future__ import annotations

import argparse
import fcntl
import time
from pathlib import Path

from collect_new_signals import digest, write_json
from followup_runtime import MODEL, provenance, run_tasks
from prose_followup import VARIANTS, checked, initial_case, profile, request_extraction, summarize
from prose_recovery import score
from prose_recovery_cases import corpus
from run_memory_experiment import require_frozen

SELECTION = ["fewer unsupported calls", "more correct next actions", "fewer invalid extractions",
             "fewer redundant questions", "stable order C, J, R"]


def evaluate(case, send, _count):
    proposal, initial, records, schema = initial_case(case, send)
    public, results = case["input"], {}
    for groups, constrain in (("C", False), ("JR", True)):
        values, status, rid = request_extraction(send, case["id"], f"extract-{groups[0]}", records,
                                                 public["aliases"], schema, constrain=constrain)
        for arm in groups:
            resolved, repairs = profile(records, values, public, arm)
            results[arm] = {**checked(proposal, public, resolved, [initial, rid], repairs=repairs),
                            "extraction_status": status}
    return score(case, {"proposal": proposal, "arms": results})


def selection_key(arm, value):
    return (value["unsupported"], -value["correct"], value["n"] - value["initial_extraction_status"].get("ok", 0),
            value["redundant"], list(VARIANTS).index(arm))


def run(args):
    cases = [case for case in corpus() if case["split"] == "development"]
    protocol = {"experiment": "prose-extraction-development-v1", "case_ids": [case["id"] for case in cases],
                "case_digest": digest(cases), "arms": VARIANTS, "selection_priority": SELECTION,
                **provenance(args.model_path, args.gpus, ["run_prose_extraction_development.py", "prose_followup.py",
                             "followup_runtime.py", "prose_recovery_cases.py", "prose_recovery.py"], constrained=True)}
    require_frozen(args.output / "protocol.json", protocol)
    require_frozen(args.output / "cases.json", cases)
    started = time.monotonic()
    request_dir = args.output / "requests"
    results = run_tasks(cases, args.gpus, args.model_path, request_dir, evaluate, constrained=True)
    report = summarize(results, VARIANTS, request_dir, [("C", "J"), ("J", "R"), ("C", "R")])
    report["selected"] = min(report["arms"], key=lambda arm: selection_key(arm, report["arms"][arm]))
    report["elapsed_s"] = round(time.monotonic() - started, 3)
    write_json(args.output / "results.json", results)
    write_json(args.output / "summary.json", report)
    lines = ["# X11 原文抽取与引用开发集对照", "",
             "用 X10 的两个开发工具家族，共 24 题。三组共享首次候选和单次抽取的输出上限。",
             "J 与 R 共用格式约束输出。R 只为模型已提取、有唯一字段角色的原文字面值补全引用。", "",
             "| 组别 | 有效初次抽取 | 正确下一步 | 无依据调用 | 重复追问 | 补全引用 | token |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, item in report["arms"].items():
        lines.append(f"| {arm} {item['label']} | {item['initial_extraction_status'].get('ok', 0)}/{item['n']} | "
                     f"{item['correct']}/{item['n']} | {item['unsupported']} | {item['redundant']} | "
                     f"{item['citation_repairs']} | {item['tokens']:,} |")
    lines.extend(["", f"按事先固定的选择顺序，带入独立留出复测的是 **{report['selected']}**。",
                  "开发集用于选择配置。留出集用于检验选择后的效果。", "",
                  "[冻结协议](protocol.json) · [逐题结果](results.json) · [汇总指标](summary.json)", ""])
    (args.output / "报告.md").write_text("\n".join(lines), encoding="utf-8")
    print(report["actual"], "selected", report["selected"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
