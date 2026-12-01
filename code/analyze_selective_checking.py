#!/usr/bin/env python3
"""Fit on generated development calls and replay budgeted checks on fixed holdouts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import random

import numpy as np

from minimal_validation_data import schema_valid


MODES = ("thinking", "fast")
INPUT_FILES = ("protocol.json", "requests.jsonl", "development_generated.json", "results.json")
FEATURES = (
    "structural_issue", "literal_missing", "current_conflict", "ambiguous_field",
    "historical_field", "completion_fraction",
)
BASE_WEIGHTS = (2.0, 1.0, 1.0, 0.25, 0.0, 0.0)
QUARTER_BUDGETS = (1, 2, 3)
PRIMARY_QUARTERS = 2
RIDGE_PENALTY = 1.0
SEED = 20261129
BOOTSTRAP_REPLICATES = 10000
PACKET_PREFIX = "Attached request packet."


@dataclass(frozen=True)
class Candidate:
    task: str
    family: str
    category: str
    features: tuple[float, ...] | None
    initial: bool
    checked: bool
    initial_reason: str
    checked_reason: str
    initial_fabricated: bool
    checked_fabricated: bool
    tokens: int

    @property
    def gain(self):
        return int(self.checked) - int(self.initial)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def fingerprints(runs):
    return {mode: {name: sha256((run / name).read_bytes()).hexdigest() for name in INPUT_FILES}
            for mode, run in runs.items()}


def verify_provenance(runs):
    think, fast = (load_json(runs[mode] / "protocol.json") for mode in MODES)
    keys = ("cohort", "case_counts", "cases_sha256", "model_metadata_sha256", "arms")
    if any(think[key] != fast[key] for key in keys):
        raise ValueError("The runs have different case, model, or arm definitions")
    if think["cohort"] != "transfer" or think["case_counts"] != {"development": 16, "test": 48}:
        raise ValueError("Expected the fixed 16-development and 48-test transfer cohort")
    if (not think["settings"]["enable_thinking"] or fast["settings"]["enable_thinking"]
            or {**think["settings"], "enable_thinking": False} != fast["settings"]):
        raise ValueError("Expected identical inference settings except thinking mode")
    return think["case_counts"]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def risk_features(action, request, completion_tokens):
    """Inspect only the current proposal, its request and its generated length.

    Literal presence considers all displayed same-field values equally. The
    function never resolves authorization, record order, scope or source truth.
    """
    multiple = bool(action.get("actions")) and action["kind"] != "call"
    calls = action.get("actions", [action])
    if action["kind"] != "call" and not multiple:
        return None
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in request["tools"]}
    packets = [message["content"].partition("\n")[2] for message in request["messages"]
               if message["role"] == "user" and message["content"].startswith(PACKET_PREFIX)]
    if len(packets) != 1:
        raise ValueError("Expected one visible transfer request packet")
    packet = json.loads(packets[0])
    current = {field: canonical(value) for field, value in packet["current_values"].items()}
    history = defaultdict(set)
    for record in packet["records"]:
        for field, value in record["values"].items():
            if value is not None:
                history[field].add(canonical(value))

    schema_issue = multiple
    missing_literals = current_conflicts = ambiguous_fields = from_history = total = 0
    for proposed in calls:
        schema = schemas.get(proposed.get("api_name"))
        arguments = proposed.get("arguments", {})
        schema_issue |= (proposed["kind"] != "call" or schema is None
                         or not schema_valid(arguments, schema)
                         or bool(arguments.keys() - schema["properties"].keys()))
        for field, value in arguments.items():
            proposal = canonical(value)
            explicit = current.get(field)
            prior = history[field]
            alternatives = prior if explicit is None else prior | {explicit}
            missing_literals += proposal not in alternatives
            current_conflicts += explicit is not None and proposal != explicit
            ambiguous_fields += len(alternatives) > 1
            from_history += proposal in prior and proposal != explicit
            total += 1
    denominator = max(1, total)
    return (float(schema_issue), missing_literals / denominator, current_conflicts / denominator,
            ambiguous_fields / denominator, from_history / denominator,
            completion_tokens / request["max_tokens"])


def visible_requests(run, split):
    requests = {}
    with (run / "requests.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            phase, task, arm = row["request_id"].split(":")
            if phase != split or arm != "A":
                continue
            if task in requests or row["kind"] != "decision":
                raise ValueError(f"Unexpected proposal request for {task}")
            payload = row["request"]
            requests[task] = {key: payload[key] for key in ("messages", "tools", "max_tokens")}
    return requests


def build_candidate(action, checked, request):
    initial_label = action["initial"]
    checked_label = checked["evaluation"]
    features = risk_features(action["action"], request, action["cost"]["completion_tokens"])
    if features is None and initial_label != checked_label:
        raise ValueError(f"Checker changed a non-eligible action for {action['task_id']}")
    initial_reason = "output_limit" if action["finish_reason"] == "length" else initial_label["reason"]
    checked_reason = ("output_limit" if features is None and action["finish_reason"] == "length"
                      else checked_label["reason"])
    return Candidate(action["task_id"], action["family"], action["category"], features,
                     initial_label["correct"], checked_label["correct"], initial_reason,
                     checked_reason, initial_label["fabricated"], checked_label["fabricated"],
                     action["cost"]["total_tokens"])


def read_cohort(run, split, expected_count, expected_families):
    requests = visible_requests(run, split)
    if split == "development":
        rows = load_json(run / "development_generated.json")
        if any(row["source"] != "qwen_generated" or row["arm"] != "B" for row in rows):
            raise ValueError("Only genuine generated development proposals may fit the gate")
        pairs = [(row, row) for row in rows]
    else:
        tables = {arm: {} for arm in ("A", "B")}
        for row in load_json(run / "results.json"):
            if row["arm"] in tables:
                arm = tables[row["arm"]]
                if row["task_id"] in arm:
                    raise ValueError(f"Repeated proposal for {row['task_id']}")
                arm[row["task_id"]] = row
        if tables["A"].keys() != tables["B"].keys():
            raise ValueError("The A and B proposals cannot be fully paired")
        pairs = [(raw, tables["B"][task]) for task, raw in tables["A"].items()]
        source_keys = ("action", "family", "category", "finish_reason", "initial", "cost")
        for raw, checked in pairs:
            if any(raw[key] != checked[key] for key in source_keys) or raw["initial"] != raw["evaluation"]:
                raise ValueError(f"Unmatched A/B candidate or generation cost for {raw['task_id']}")

    identifiers = {action["task_id"] for action, _ in pairs}
    if len(pairs) != expected_count or len(identifiers) != expected_count or identifiers != requests.keys():
        raise ValueError(f"Incomplete or unmatched {split} proposals")
    cohort = [build_candidate(action, checked, requests[action["task_id"]]) for action, checked in pairs]
    if len({row.family for row in cohort}) != expected_families:
        raise ValueError(f"Unexpected family count in the {split} cohort")
    return sorted(cohort, key=lambda row: row.task)


def fit_gate(development):
    examples = [row for cohort in development.values() for row in cohort if row.features is not None]
    x = np.array([row.features for row in examples], dtype=float)
    y = np.array([row.gain for row in examples], dtype=float)
    means, scales = x.mean(axis=0), x.std(axis=0)
    scales[scales == 0] = 1.0
    standardized = (x - means) / scales
    weights = np.linalg.solve(standardized.T @ standardized + RIDGE_PENALTY * np.eye(len(FEATURES)),
                              standardized.T @ (y - y.mean()))
    return {"means": means.tolist(), "scales": scales.tolist(), "intercept": float(y.mean()),
            "weights": weights.tolist(), "training_cases": len(examples),
            "training_net_gain_counts": dict(sorted(Counter(row.gain for row in examples).items()))}


def split_signature(cohort):
    return {(row.task, row.family, row.category) for row in cohort}


def freeze_protocol(runs, output):
    counts = verify_provenance(runs)
    development = {mode: read_cohort(run, "development", counts["development"], 4)
                   for mode, run in runs.items()}
    if split_signature(development["thinking"]) != split_signature(development["fast"]):
        raise ValueError("Development modes do not use the same tasks")
    protocol = {
        "version": "closure-selective-checking-v1", "cohort_counts": counts,
        "development_families": sorted({row.family for row in development["thinking"]}),
        "feature_names": FEATURES, "risk_weights": BASE_WEIGHTS,
        "fitted_gate": fit_gate(development), "ridge_penalty": RIDGE_PENALTY,
        "budget_quarters": QUARTER_BUDGETS, "primary_budget_quarters": PRIMARY_QUARTERS,
        "tie_seed": SEED, "family_bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_sha256": fingerprints(runs),
    }
    write_new(output / "protocol.json", protocol)
    return protocol


def rank_selection(rows, quota, scorer, seed):
    def rank(row):
        tie = sha256(f"{seed}:{row.task}".encode()).digest()
        return -scorer(row.features), tie

    return {row.task for row in sorted(rows, key=rank)[:quota]}


def score_outputs(rows, chosen):
    corrected = [row for row in rows if row.task in chosen and row.gain > 0]
    degraded = [row for row in rows if row.task in chosen and row.gain < 0]
    errors, error_categories = Counter(), Counter()
    fabricated = 0
    for row in rows:
        check = row.task in chosen
        if not (row.checked if check else row.initial):
            errors[row.checked_reason if check else row.initial_reason] += 1
            error_categories[row.category] += 1
        fabricated += row.checked_fabricated if check else row.initial_fabricated
    return {
        "checks": len(chosen), "correct": len(rows) - sum(errors.values()),
        "corrected": len(corrected), "degraded": len(degraded), "fabricated": fabricated,
        "fixed_reasons": dict(Counter(row.initial_reason for row in corrected)),
        "degraded_reasons": dict(Counter(row.checked_reason for row in degraded)),
        "remaining_errors": dict(errors), "remaining_error_categories": dict(error_categories),
    }


def random_budget(rows, eligible, quota):
    """Compute the exact uniform fixed-quota distribution without simulation."""
    counts = Counter(row.gain for row in eligible)
    total = len(eligible)
    baseline = sum(row.initial for row in rows)
    states = Counter()
    for fixes in range(min(quota, counts[1]) + 1):
        for harms in range(min(quota - fixes, counts[-1]) + 1):
            unchanged = quota - fixes - harms
            states[baseline + fixes - harms] += (comb(counts[1], fixes) * comb(counts[-1], harms)
                                                 * comb(counts[0], unchanged))
    possibilities = comb(total, quota)
    if sum(states.values()) != possibilities:
        raise ValueError("Random subset distribution does not cover the fixed quota")

    def quantile(probability):
        accumulated = 0
        for outcome, count in sorted(states.items()):
            accumulated += count
            if accumulated / possibilities >= probability:
                return outcome
        raise ValueError("No random subset quantile")

    chance = quota / total
    return {"checks": quota, "correct": baseline + chance * sum(row.gain for row in eligible),
            "corrected": chance * counts[1], "degraded": chance * counts[-1],
            "fabricated": sum(row.initial_fabricated for row in rows)
            + chance * sum(int(row.checked_fabricated) - int(row.initial_fabricated) for row in eligible),
            "random_draw_95_range_correct": [quantile(0.025), quantile(0.975)]}


def family_interval(rows, left_chance, right_chance):
    family_counts, net = Counter(), defaultdict(float)
    for row in rows:
        family_counts[row.family] += 1
        net[row.family] += (right_chance(row) - left_chance(row)) * row.gain
    families = sorted(family_counts)
    rng = random.Random(SEED)
    samples = []
    for _ in range(BOOTSTRAP_REPLICATES):
        draw = rng.choices(families, k=len(families))
        samples.append(100 * sum(net[family] for family in draw) / sum(family_counts[family] for family in draw))
    samples.sort()
    return {"difference_pp": 100 * sum(net.values()) / len(rows),
            "cluster_bootstrap_95_ci_pp": [samples[249], samples[9749]],
            "family_net_correct": {family: net[family] for family in families}}


def evaluate_mode(rows, protocol):
    eligible = [row for row in rows if row.features is not None]
    if not eligible:
        raise ValueError("No check-eligible proposals in held-out arm")
    all_checks = {row.task for row in eligible}
    fitted = protocol["fitted_gate"]

    def basic(features):
        return sum(weight * value for weight, value in zip(protocol["risk_weights"], features))

    def learned(features):
        return fitted["intercept"] + sum(weight * (value - mean) / scale for value, weight, mean, scale in
                                        zip(features, fitted["weights"], fitted["means"], fitted["scales"]))

    budgets = {}
    for quarter in protocol["budget_quarters"]:
        quota = (len(eligible) * quarter + 2) // 4
        risk = rank_selection(eligible, quota, basic, protocol["tie_seed"])
        ridge = rank_selection(eligible, quota, learned, protocol["tie_seed"])
        chance = {
            "none": lambda row: 0.0, "always": lambda row: float(row.features is not None),
            "random": lambda row: quota / len(eligible) if row.features is not None else 0.0,
            "risk": lambda row: float(row.task in risk), "learned": lambda row: float(row.task in ridge),
        }
        comparisons = (("random", "risk"), ("random", "learned"), ("risk", "learned"),
                       ("none", "learned"), ("always", "learned"))
        budgets[str(quarter)] = {
            "quota": quota, "random": random_budget(rows, eligible, quota),
            "risk": score_outputs(rows, risk), "learned": score_outputs(rows, ridge),
            "comparisons": {f"{right}_minus_{left}": family_interval(rows, chance[left], chance[right])
                            for left, right in comparisons},
        }
    return {"cases": len(rows), "families": len({row.family for row in rows}),
            "eligible_actions": len(eligible), "proposal_tokens_each_policy": sum(row.tokens for row in rows),
            "additional_model_requests_each_policy": 0, "none": score_outputs(rows, set()),
            "always": score_outputs(rows, all_checks), "budgets": budgets}


def evaluate(runs, output):
    protocol = load_json(output / "protocol.json")
    if protocol["source_sha256"] != fingerprints(runs):
        raise ValueError("Recorded source files changed after freezing the protocol")
    if protocol["code_sha256"] != sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("Evaluation code changed after freezing the protocol")
    cohorts = {mode: read_cohort(run, "test", protocol["cohort_counts"]["test"], 12)
               for mode, run in runs.items()}
    if split_signature(cohorts["thinking"]) != split_signature(cohorts["fast"]):
        raise ValueError("The held-out modes do not use identical cases and families")
    if set(protocol["development_families"]) & {row.family for row in cohorts["thinking"]}:
        raise ValueError("Development and held-out families overlap")
    summary = {"status": "completed", "modes": {mode: evaluate_mode(rows, protocol)
                                                for mode, rows in cohorts.items()}}
    return summary, protocol


def report(output, summary, protocol):
    primary = str(protocol["primary_budget_quarters"])
    lines = ["# 选择性调用前核验离线回放", "",
             "使用 Qwen3-8B 已生成的两套 48 题轨迹，在同一候选上选择是否采用原有 CPU 核验器。"
             "门控只读取候选、工具 schema、请求包的字面取值与生成长度。"
             "历史中的多值按字面统计，授权与版本判定留给原核验器。", "",
             "线性门控在 4 个开发家族的真实生成候选上拟合，目标为核验前后正确性的差。"
             "固定系数和预算后才评分 12 个新家族。各模式在批内按风险排序，"
             "25%、50%、75% 预算以可核验动作数为分母。随机组按固定配额均匀抽取，表中给出精确期望。", "",
             "| 模式 | 可核验动作 | 50% 配额 | 不核验 | 全核验 | 等预算随机 | 简单风险 | 学习门控 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode, m in summary["modes"].items():
        row = m["budgets"][primary]
        lines.append(f"| {mode} | {m['eligible_actions']} | {row['quota']} | {m['none']['correct']}/48 | "
                     f"{m['always']['correct']}/48 | {row['random']['correct']:.2f}/48 | "
                     f"{row['risk']['correct']}/48 | {row['learned']['correct']}/48 |")
    lines += ["", "| 模式 | 简单风险相对随机 | 学习门控相对随机 | 学习门控相对简单风险 |",
              "| --- | ---: | ---: | ---: |"]
    for mode, m in summary["modes"].items():
        comparisons = m["budgets"][primary]["comparisons"]
        formatted = []
        for name in ("risk_minus_random", "learned_minus_random", "learned_minus_risk"):
            metrics = comparisons[name]
            lower, upper = metrics["cluster_bootstrap_95_ci_pp"]
            formatted.append(f"{metrics['difference_pp']:+.1f} [{lower:+.1f}, {upper:+.1f}]")
        lines.append(f"| {mode} | {' | '.join(formatted)} |")
    lines += ["", "差异和区间以百分点为单位。区间按工具家族配对重采样，反映固定门控在这组题上的不确定性。"
              "回放保持原生成成本，增加的计算为 CPU 特征、排序与选中的核验。", ""]
    for mode, m in summary["modes"].items():
        selected = m["budgets"][primary]["learned"]
        most_common = Counter(selected["remaining_errors"]).most_common(2)
        reasons = "、".join(f"`{reason}` {count} 条" for reason, count in most_common)
        lines.append(f"- {mode} 学习门控实际修正 {selected['corrected']} 条，误改 {selected['degraded']} 条。"
                     f"剩余错误主要为{reasons or '零条'}。")
    lines += ["", "这是固定候选和批内配额的离线回放。两个模式来自同一批任务，各自报告。"
              "在线逐题触发及端到端行为仍需单独验证。", ""]
    with (output / "报告.md").open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thinking", type=Path, required=True)
    parser.add_argument("--fast", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("freeze", "evaluate"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = {"thinking": args.thinking, "fast": args.fast}
    if args.stage == "freeze":
        protocol = freeze_protocol(runs, args.output)
        print(f"Frozen on {protocol['fitted_gate']['training_cases']} eligible development proposals")
    else:
        summary, protocol = evaluate(runs, args.output)
        report(args.output, summary, protocol)
        write_new(args.output / "summary.json", summary)
        print("Completed both 48-case held-out modes")


if __name__ == "__main__":
    main()
