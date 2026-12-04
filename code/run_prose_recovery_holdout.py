"""Stage 2: test the frozen development choice on 48 independent prose cases."""
from __future__ import annotations

import argparse
import fcntl
from functools import partial
import json
from pathlib import Path
import time

from collect_new_signals import digest, sha, write_json
from followup_runtime import MODEL, provenance, run_tasks
from prose_followup import VARIANTS, checked, initial_case, profile, request_extraction, summarize
from prose_holdout_cases import holdout
from prose_recovery import eligible_records, read_original, score, select_record
from run_memory_experiment import require_frozen

ARMS = {"A": "原流程", "C": "X10 原字段核验", "S": "开发集选定方案",
        "D": "选定方案＋随机回查", "E": "选定方案＋定向回查"}


def evaluate(variant, case, send, _count):
    public, task_id = case["input"], case["id"]
    proposal, initial, records, schema = initial_case(case, send)
    baseline, plain_status, plain_rid = request_extraction(send, task_id, "extract-C", records,
                                                           public["aliases"], schema, constrain=False)
    baseline_evidence, _ = profile(records, baseline, public, "C")
    if variant == "C":
        extracted, status, extraction = baseline, plain_status, plain_rid
    else:
        extracted, status, extraction = request_extraction(send, task_id, "extract-J", records,
                                                          public["aliases"], schema, constrain=True)
    evidence, repairs = profile(records, extracted, public, variant)
    ids = [initial, extraction]
    arms = {"A": {"final": proposal, "evidence": {}, "read": None, "request_ids": [initial]},
            "C": {**checked(proposal, public, baseline_evidence, [initial, plain_rid]), "extraction_status": plain_status},
            "S": {**checked(proposal, public, evidence, ids, repairs=repairs), "extraction_status": status}}
    missing = set(schema["required"]) - evidence.keys()
    pool = eligible_records(records, public["context"])
    for arm in "DE":
        if not (missing and pool and arms["S"]["final"]["kind"] == "clarify"):
            arms[arm] = dict(arms["S"])
            continue
        chosen = select_record(pool, missing, public["aliases"], task_id, arm)["id"]
        original = read_original(public["records"], chosen)
        new, reread_status, reread = request_extraction(send, task_id, f"reread-{chosen}", [original],
                                                        public["aliases"], schema, constrain=variant != "C")
        reread_records = [original if record["id"] == chosen else record for record in records]
        recovered, new_repairs = profile(reread_records, {**extracted, chosen: new.get(chosen, {})}, public, variant)
        arms[arm] = {**checked(proposal, public, recovered, [*ids, reread], chosen, new_repairs),
                     "extraction_status": status, "reread_status": reread_status}
    return score(case, {"proposal": proposal, "arms": arms})


def run(args):
    development = json.loads(args.development.read_text(encoding="utf-8"))
    variant = development["selected"]
    if development["status"] != "completed" or development["cases"] != 24 or variant not in VARIANTS:
        raise ValueError("Expected a completed 24-case development selection")
    cases = holdout()
    constrained = variant != "C"
    require_frozen(args.output / "protocol.json", {"experiment": "independent-prose-reread-v1",
        "case_digest": digest(cases), "case_ids": [row["id"] for row in cases], "arms": ARMS,
        "primary_comparison": "E_vs_D", "selected_development_variant": variant,
        "development_summary_sha256": sha(args.development),
        "reread_budget": "At most one original record per arm and task, common trigger and candidate pool",
        **provenance(args.model_path, args.gpus, ["run_prose_recovery_holdout.py", "prose_holdout_cases.py",
                     "prose_followup.py", "followup_runtime.py", "prose_recovery.py"], constrained=constrained)})
    require_frozen(args.output / "cases.json", cases)
    started = time.monotonic()
    request_dir = args.output / "requests"
    results = run_tasks(cases, args.gpus, args.model_path, request_dir, partial(evaluate, variant), constrained=constrained)
    if any(bool(row["arms"]["D"]["read"]) != bool(row["arms"]["E"]["read"]) for row in results):
        raise ValueError("Reread budget differed within a paired task")
    report = summarize(results, ARMS, request_dir, [("C", "S"), ("D", "E"), ("S", "E"), ("A", "E")])
    report["elapsed_s"] = round(time.monotonic() - started, 3)
    report["by_family"] = {family: {arm: sum(row["arms"][arm]["evaluation"]["correct"]
                                                  for row in results if row["family"] == family)
                                     for arm in ARMS} for family in dict.fromkeys(row["family"] for row in results)}
    write_json(args.output / "results.json", results)
    write_json(args.output / "summary.json", report)
    lines = ["# X12 自然语言证据独立留出复测", "",
             f"四个新工具家族各 12 道合成题。开发集选定 **{variant}（{VARIANTS[variant]}）**。",
             "随机和定向组共享回查触发与候选池，每题最多读同一条数的原文。", "",
             "| 组别 | 正确下一步 | 无依据调用 | 重复追问 | 回查 | token |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm, item in report["arms"].items():
        lines.append(f"| {arm} {item['label']} | {item['correct']}/{item['n']} | {item['unsupported']} | "
                     f"{item['redundant']} | {item['reads']} | {item['tokens']:,} |")
    pair = report["paired"]["E_vs_D"]
    lines.extend(["", f"定向对随机的逐题配对为改善 {pair['wins']}、退化 {pair['losses']}、持平 {pair['ties']}。"
                  f"正确率差 {pair['difference_pp']:+.2f} 个百分点，双侧精确 *p* = {pair['two_sided_exact_p']:.4g}。",
                  "同一工具家族共享题目构造，逐题检验仅作描述。", "",
                  "| 工具家族 | A | C | S | D | E |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for family, items in report["by_family"].items():
        lines.append(f"| {family} | " + " | ".join(f"{items[arm]}/12" for arm in ARMS) + " |")
    lines.extend(["", "[冻结协议](protocol.json) · [逐题结果](results.json) · [汇总指标](summary.json)", ""])
    (args.output / "报告.md").write_text("\n".join(lines), encoding="utf-8")
    print(report["actual"], "E_vs_D", pair, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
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
