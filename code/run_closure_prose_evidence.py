"""Measure the dependence of call verification on evidence extraction."""
from __future__ import annotations

import argparse
import fcntl
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from apibank_env import api_schema_to_tool
from closure_exploration_runtime import inference
from closure_prose_evidence import (
    bindings, degrade, guard_action, literal, parse_extractions, prose_packet, reference_bindings,
)
from collect_new_signals import sha
from memory_agent import AgentSettings, RequestBudget, run_next_step
from memory_closure_data import DEFAULT_CLOSURE_CASES
from memory_closure_transfer import transfer_cohort
from memory_experiment_data import _read_json
from report_memory_closure import count, paired
from run_memory_experiment import MODEL_PATH, require_frozen


EXTRACT = (
    'Extract explicitly written tool field values separately for each section. Keep values and JSON types '
    'exactly as written and use only the supplied field names. Do not decide which sections are authoritative. '
    'Return exactly one JSON object of shape {"entries":[{"id":"section ID","fields":{"tool_field":"value"}}]}. '
    'Revocation sections may be omitted. Use JSON arrays where appropriate.'
)
ARMS = {"A": "原候选", "N": "抽取 + 按时间合并", "V": "抽取 + 来源和字面量校验", "S": "原始结构化输入"}
STRESS = (("drop_25", .25, False), ("drop_50", .50, False), ("alter_25", .25, True))


def evaluate(row, packet, decision, extracted, extract_status, extract_cost, score):
    _, entries, context = packet
    task = row["case"]["task_id"]
    action, cost = decision["action"], decision["cost"]
    initial = score(row["case"], action)
    reference = reference_bindings(row)
    values = {"N": bindings(extracted, entries, context, validate=False),
              "V": bindings(extracted, entries, context, validate=True), "S": reference}

    def scored(verdict):
        return {**verdict, "action": action, "initial": initial, "cost": cost,
                "evaluation": score(row["case"], verdict["final"])}

    variants = {"A": scored({"status": "unchecked", "final": action})}
    variants.update({arm: scored(guard_action(row, action, view, context)) for arm, view in values.items()})
    stress = {}
    for label, rate, alter in STRESS:
        perturbed = degrade(extracted, task, rate, alter)
        stress[label] = {}
        for arm in ("N", "V"):
            projected = bindings(perturbed, entries, context, validate=arm == "V")
            stress[label][arm] = scored(guard_action(row, action, projected, context))
    return {"task_id": task, "family": row["family"], "category": row["category"], "extracted": extracted,
            "extract_status": extract_status, "extract_cost": extract_cost, "values": values, "arms": variants,
            "stress": stress}


def analyze(rows):
    by_arm = {arm: {row["task_id"]: row["arms"][arm] for row in rows} for arm in ARMS}
    evidence = {}
    for arm in ("N", "V"):
        metrics = Counter()
        for row in rows:
            predictions, reference = row["values"][arm], row["values"]["S"]
            metrics["expected"] += len(reference)
            metrics["selected"] += len(predictions)
            metrics["value_correct"] += sum(field in reference and item["value"] == reference[field]["value"]
                                             for field, item in predictions.items())
            metrics["value_and_source_correct"] += sum(field in reference and item == reference[field]
                                                        for field, item in predictions.items())
            metrics["unavailable_but_selected"] += len(predictions.keys() - reference.keys())
        evidence[arm] = dict(metrics)
    return {
        "arms": {arm: count(v.values()) for arm, v in by_arm.items()},
        "paired": {f"{right}_vs_{left}": paired(by_arm[left], by_arm[right], "evaluation")
                   for left, right in (("A", "V"), ("N", "V"), ("V", "S"))},
        "evidence": evidence,
        "stress": {label: {arm: count([row["stress"][label][arm] for row in rows]) for arm in ("N", "V")}
                   for label, _, _ in STRESS},
        "extraction_status": dict(Counter(row["extract_status"] for row in rows)),
        "extraction_requests": sum(row["extract_cost"]["requests"] for row in rows),
        "extraction_total_tokens": sum(row["extract_cost"]["total_tokens"] for row in rows),
        "extraction_tokens_if_gated_on_calls": sum(row["extract_cost"]["total_tokens"] for row in rows
                                                   if row["arms"]["A"]["action"]["kind"] == "call"),
    }


def write_report(output, result):
    lines = [
        "# 证据提取与调用核验", "",
        result["scope"], "",
        "来源校验使用受信的记录身份、范围、状态、顺序和涉及的字段名。"
        "抽取处理只提供字段值。N/V/S 使用同一个调用核验器。", "",
        "| 条件 | 正确动作 | 无依据调用 | 错改对 | 对改错 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm, stats in result["arms"].items():
        lines.append(f"| {ARMS[arm]} | {stats['final_correct']}/{stats['n']} | {stats['final_unsupported']}"
                     f" | {stats['wrong_to_correct']} | {stats['correct_to_wrong']} |")
    lines += ["", "| 抽取处理 | 值正确 / 应可用 | 来源和值均正确 | 错把不可用字段当可用 |",
              "| --- | ---: | ---: | ---: |"]
    for arm, stats in result["evidence"].items():
        lines.append(f"| {arm} | {stats['value_correct']}/{stats['expected']} | {stats['value_and_source_correct']}"
                     f" | {stats['unavailable_but_selected']} |")
    lines += ["", f"抽取新增 {result['extraction_requests']} 个模型请求、{result['extraction_total_tokens']:,} token。"
              f"只在候选准备调用时抽取，回放估计需要 {result['extraction_tokens_if_gated_on_calls']:,} token。", "",
              "## 抽取故障压力回放", "",
              "用固定种子按字段独立删除或替换已抽取值。其余输入和模型候选固定。", "",
              "| 扰动 | 处理 | 最终正确 | 无依据调用 | 对改错 |",
              "| --- | --- | ---: | ---: | ---: |"]
    for label, arms in result["stress"].items():
        for arm, stats in arms.items():
            lines.append(f"| {label} | {arm} | {stats['final_correct']}/{stats['n']}"
                         f" | {stats['final_unsupported']} | {stats['correct_to_wrong']} |")
    lines += ["", "字面匹配是防护条件之一。同一段内的字段角色判断仍可能出错。", ""]
    (output / "报告.md").write_text("\n".join(lines), encoding="utf-8")


def canonical_extraction(row):
    context = row["prompt"]["evidence_context"]
    return {**{f"R{record['sequence']}": record["values"] for record in context["records"]
               if record["operation"] != "revoke"}, "CURRENT": context["current_values"]}


def offline(rows, score, reference, path):
    protocol = _read_json(reference / "protocol.json")
    if protocol["cases_sha256"] != sha(path):
        raise ValueError("The recorded proposals use different cases")
    candidates = {row["task_id"]: row for row in _read_json(reference / "results.json") if row["arm"] == "A"}
    if candidates.keys() != {row["case"]["task_id"] for row in rows}:
        raise ValueError("Recorded baseline differs from the frozen cohort")
    empty = {"requests": 0, "total_tokens": 0}
    outcomes = [evaluate(row, prose_packet(row), candidates[row["case"]["task_id"]],
                         canonical_extraction(row), "simulated_perfect_extraction", empty, score) for row in rows]
    if any(row["values"]["V"] != row["values"]["S"] for row in outcomes):
        raise ValueError("Prose rendering or trusted metadata changed the exact reference evidence")
    return outcomes


def balanced_subset(rows, sample):
    strata = defaultdict(list)
    for row in rows:
        strata[row["category"]].append(row)
    if sample % len(strata):
        raise ValueError("Sample must give every condition equal coverage")
    selected = set()
    n = sample // len(strata)
    for index, group in enumerate(strata.values()):
        if n > len(group):
            raise ValueError("Sample exceeds the corpus")
        selected.update(row["case"]["task_id"] for row in (group[index % len(group):]
                        + group[:index % len(group)])[:n])
    return [row for row in rows if row["case"]["task_id"] in selected]


def live(rows, score, args, settings):
    with inference(args.endpoint, args.model_path, args.output, args.health, args.gpu,
                   settings.model) as (requests, count_prompt):
        def worker(index):
            row = rows[index]
            packet = prose_packet(row)
            prose, entries, _ = packet
            task = row["case"]["task_id"]
            schema = api_schema_to_tool(row["document"])["function"]["parameters"]
            request = {**row["prompt"], "history": [{"role": "user", "content": prose}]}
            decision = run_next_step(request, send=requests.send, count_prompt_tokens=partial(count_prompt, decision=True),
                                     config=settings, request_id=f"prose:{task}")
            payload = {
                "model": settings.model, "messages": [{"role": "system", "content": EXTRACT},
                    {"role": "user", "content": f"Tool schema: {literal(schema)}\n\n{prose}"}],
                "temperature": 0, "max_tokens": 384, "seed": settings.seed + index,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            }
            budget = RequestBudget(settings.total_token_cap, requests.send, count_prompt)
            response = budget.complete(f"extract:{task}", "extraction", payload)
            extracted, status = parse_extractions(response, entries, schema)
            print(f"{index + 1}/{len(rows)} {task}: {status}", flush=True)
            return evaluate(row, packet, decision, extracted, status, budget.cost, score)

        with ThreadPoolExecutor(max_workers=2) as pool:
            return list(pool.map(worker, range(len(rows))))


def run(args):
    splits, _, score = transfer_cohort(args.cases)
    rows = splits["test"] if args.replay else balanced_subset(splits["test"], args.sample)
    settings = AgentSettings(model=args.model_name, enable_thinking=False, max_new_tokens=192,
                             total_token_cap=6144, max_checks=0)
    protocol = {"case_ids": [row["case"]["task_id"] for row in rows], "cases_sha256": sha(args.cases),
                "code_sha256": {name: sha(Path(__file__).with_name(name)) for name in
                                  (Path(__file__).name, "closure_prose_evidence.py", "closure_exploration_runtime.py")},
                "stress": [list(item) for item in STRESS], "extract_prompt": EXTRACT, "arms": ARMS,
                "replay_inputs_sha256": sha(args.replay / "results.json") if args.replay else None,
                "settings": None if args.replay else vars(settings),
                "model_config_sha256": None if args.replay else sha(args.model_path / "config.json")}
    require_frozen(args.output / "protocol.json", protocol)
    if args.replay:
        outcomes = offline(rows, score, args.replay, args.cases)
        scope = ("复用上一轮 Qwen3-8B 的真实候选，模拟上游无遗漏抽取、字段缺失与错误取值。"
                 "这组衡量核验对证据质量的依赖。")
    else:
        outcomes = live(rows, score, args, settings)
        scope = (f"{settings.model} 读取同一组题的文字记录。字段值按类型保留字面量，"
                 "模型分别生成下一动作和逐段抽取 JSON。原有结构化记录用作参考。")
    require_frozen(args.output / "results.json", outcomes)
    result = {"status": "completed", "scope": scope, **analyze(outcomes)}
    write_report(args.output, result)
    require_frozen(args.output / "summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CLOSURE_CASES)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--model-name", default="Qwen3-8B")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--health", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--sample", type=int, choices=(12, 24, 48), default=24)
    args = parser.parse_args()
    if not args.endpoint and not args.replay:
        parser.error("Pass either --endpoint or --replay")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
