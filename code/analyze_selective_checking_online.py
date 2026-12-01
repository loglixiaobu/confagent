#!/usr/bin/env python3
"""Replay a frozen checker gate one arrival at a time under a strict prefix quota."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import random
from statistics import mean, median

import analyze_selective_checking as batch


SEED = 2026112901
ORDER_SEEDS = tuple(SEED + number for number in range(160))
DEVELOPMENT_ORDER_SEEDS = tuple(SEED + 1000 + number for number in range(64))
POLICIES = ("constant", "random_half", "random_dev_matched", "learned")


@dataclass
class PrefixBudget:
    seen: int = 0
    spent: int = 0

    def choose(self, eligible, request_check):
        """Accept one arrival with no information about later candidates or labels."""
        self.seen += int(eligible)
        allowed = eligible and request_check and self.spent < self.seen // 2
        self.spent += int(allowed)
        assert self.spent <= self.seen // 2
        return allowed


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def validate_batch_protocol(path, runs):
    protocol = batch.load_json(path)
    if protocol["version"] != "closure-selective-checking-v1":
        raise ValueError("Unexpected training protocol version")
    if protocol["source_sha256"] != batch.fingerprints(runs):
        raise ValueError("Current recorded proposals differ from the frozen batch study")
    if protocol["code_sha256"] != file_hash(Path(batch.__file__)):
        raise ValueError("The frozen feature program changed")
    return protocol


def learned_score(features, model):
    return model["intercept"] + sum(weight * (value - center) / scale
                                    for value, weight, center, scale in zip(
                                        features, model["weights"], model["means"], model["scales"]))


def arrivals(cohort, seed, order):
    rng = random.Random(seed)
    families = defaultdict(list)
    for row in cohort:
        families[row.family].append(row.task)
    for tasks in families.values():
        rng.shuffle(tasks)
    names = sorted(families)
    rng.shuffle(names)
    if order == "family_blocks":
        return [task for family in names for task in families[family]]
    if order != "interleaved" or len({len(tasks) for tasks in families.values()}) != 1:
        raise ValueError("Interleaving requires equal-sized tool families")
    tasks = []
    for index in range(len(families[names[0]])):
        order_in_round = names.copy()
        rng.shuffle(order_in_round)
        tasks.extend(families[family][index] for family in order_in_round)
    return tasks


def choose_one(budget, policy, score, rng, calibrator):
    if score is None:
        return budget.choose(False, False)
    if policy == "learned":
        wants_check = score >= calibrator["threshold"]
    elif policy == "constant":
        wants_check = True
    elif policy == "random_half":
        wants_check = rng.random() < 0.5
    elif policy == "random_dev_matched":
        wants_check = rng.random() < calibrator["random_probability"]
    else:
        raise ValueError(f"Unknown policy {policy}")
    return budget.choose(True, wants_check)


def select(stream, policy, seed, calibrator):
    budget = PrefixBudget()
    # Common random numbers for the two random policies. The next draw is
    # consumed only at an eligible arrival and is independent of its score.
    rng = random.Random(seed + 1000000)
    choices = [choose_one(budget, policy, score, rng, calibrator) for score in stream]
    return choices, budget.seen // 2


def expected_random_checks(eligible, probability):
    distribution = {0: 1.0}
    for count in range(1, eligible + 1):
        quota_so_far = count // 2
        updated = defaultdict(float)
        for inspections, chance in distribution.items():
            spend = probability if inspections < quota_so_far else 0.0
            updated[inspections + 1] += chance * spend
            updated[inspections] += chance * (1 - spend)
        distribution = updated
    return sum(count * chance for count, chance in distribution.items())


def calibrate(development, weights):
    scores = {row.task: None if row.features is None else learned_score(row.features, weights)
              for row in development}
    eligible_scores = [score for score in scores.values() if score is not None]
    threshold = median(eligible_scores)
    frozen = {"threshold": threshold, "eligible_development": len(eligible_scores)}
    checks = []
    for index, seed in enumerate(DEVELOPMENT_ORDER_SEEDS):
        order = "family_blocks" if index % 2 else "interleaved"
        stream = (scores[task] for task in arrivals(development, seed, order))
        choices, _ = select(stream, "learned", seed, frozen)
        checks.append(sum(choices))
    target = mean(checks)
    lo, hi = 0.0, 1.0
    for _ in range(40):
        midpoint = (lo + hi) / 2
        if expected_random_checks(len(eligible_scores), midpoint) < target:
            lo = midpoint
        else:
            hi = midpoint
    probability = (lo + hi) / 2
    return {**frozen, "mean_learned_development_checks": target,
            "random_probability": probability,
            "mean_matched_random_development_checks": expected_random_checks(len(eligible_scores), probability)}


def freeze(runs, upstream, output):
    counts = batch.verify_provenance(runs)
    training = validate_batch_protocol(upstream, runs)
    development = {mode: batch.read_cohort(run, "development", counts["development"], 4)
                   for mode, run in runs.items()}
    expected = batch.split_signature(development["thinking"])
    if batch.split_signature(development["fast"]) != expected:
        raise ValueError("The development modes do not use the same families and cases")
    model = training["fitted_gate"]
    protocol = {
        "version": "closure-selective-sequential-v1", "upstream_protocol_sha256": file_hash(upstream),
        "code_sha256": file_hash(Path(__file__)), "cohort_counts": counts,
        "order_seeds": {"family_blocks": ORDER_SEEDS[::2], "interleaved": ORDER_SEEDS[1::2]},
        "development_order_seeds": DEVELOPMENT_ORDER_SEEDS,
        "prefix_cap": "floor(eligible candidate arrivals / 2) at every prefix",
        "threshold_method": "median of existing frozen learned scores on each mode's genuine development candidates",
        "random_match": "Bernoulli rate matching the learned gate's mean realized development checks",
        "calibration": {mode: calibrate(rows, model) for mode, rows in development.items()},
    }
    batch.write_new(output / "protocol.json", protocol)
    return protocol


def interval(values):
    ordered = sorted(values)
    return [ordered[int((len(ordered) - 1) * 0.025)], ordered[int((len(ordered) - 1) * 0.975)]]


def order_statistics(trials):
    checks = [trial["checks"] for trial in trials]
    corrected = [trial["corrected"] for trial in trials]
    harmed = [trial["degraded"] for trial in trials]
    correct = [trial["correct"] for trial in trials]
    return {"mean_checks": mean(checks), "check_range": [min(checks), max(checks)],
            "mean_correct": mean(correct), "order_95_range_correct": interval(correct),
            "mean_corrected": mean(corrected), "mean_degraded": mean(harmed),
            "mean_fabricated": mean(trial["fabricated"] for trial in trials),
            "net_gain_each_check": (sum(corrected) - sum(harmed)) / sum(checks) if sum(checks) else None}


def risks(rows, selection_counts, orders):
    cases = {}
    families, reasons, categories = defaultdict(Counter), Counter(), Counter()
    for row in rows:
        chance = selection_counts[row.task] / orders
        remaining = (1 - chance) * int(not row.initial) + chance * int(not row.checked)
        repaired = chance * int(row.gain > 0)
        harmed = chance * int(row.gain < 0)
        values = {"selection_rate": chance, "residual_error_rate": remaining,
                  "rescue_rate": repaired, "harm_rate": harmed}
        cases[row.task] = {"family": row.family, "initial_failure": not row.initial,
                           "eligible": row.features is not None, **values}
        family = families[row.family]
        family["cases"] += 1
        family["initial_errors"] += int(not row.initial)
        family.update(values)
        if not row.initial:
            reasons[row.initial_reason] += 1 - chance
        if not row.checked:
            reasons[row.checked_reason] += chance
        categories[row.category] += remaining
    family_risks = {}
    for family, values in families.items():
        count = values["cases"]
        family_risks[family] = {"cases": count, "initial_errors": values["initial_errors"],
                                **{key: values[key] / count for key in (
                                    "selection_rate", "residual_error_rate", "rescue_rate", "harm_rate")}}
    return {"cases": cases, "families": family_risks,
            "mean_remaining_errors_by_reason": dict(sorted((key, value) for key, value in reasons.items() if value)),
            "mean_remaining_errors_by_category": dict(sorted((key, value) for key, value in categories.items() if value))}


def replay(rows, model, mode, protocol):
    by_id = {row.task: row for row in rows}
    calibrator = protocol["calibration"][mode]
    groups = protocol["order_seeds"]
    total_orders = sum(map(len, groups.values()))
    all_trials = defaultdict(list)
    selection_counts = defaultdict(Counter)
    order_summaries = {}
    frozen_cap = sum(row.features is not None for row in rows) // 2
    for order, seeds in groups.items():
        trials = defaultdict(list)
        for seed in seeds:
            task_ids = arrivals(rows, seed, order)
            learned_checks = None
            for policy in POLICIES:
                stream = (None if by_id[task].features is None else learned_score(by_id[task].features, model)
                          for task in task_ids)
                choices, cap = select(stream, policy, seed, calibrator)
                assert cap == frozen_cap
                chosen = {task for task, checked in zip(task_ids, choices) if checked}
                selection_counts[policy].update(chosen)
                result = batch.score_outputs(rows, chosen)
                trials[policy].append(result)
                if policy == "learned":
                    learned_checks = len(chosen)
            # Diagnostic controls the realized number of checks. It is a
            # retrospective expectation over the same eligible proposals.
            eligible = [row for row in rows if row.features is not None]
            trials["random_matched_count"].append(batch.random_budget(rows, eligible, learned_checks))
        order_summaries[order] = {policy: order_statistics(results) for policy, results in trials.items()}
        for policy, results in trials.items():
            all_trials[policy].extend(results)

    metrics = {policy: order_statistics(results) for policy, results in all_trials.items()}
    comparisons = {}
    for policy in ("constant", "random_half", "random_dev_matched", "random_matched_count"):
        if policy == "random_matched_count":
            chance = metrics["learned"]["mean_checks"] / sum(row.features is not None for row in rows)
            chances = {row.task: chance if row.features is not None else 0 for row in rows}
        else:
            chances = {task: selection_counts[policy][task] / total_orders for task in by_id}
        comparisons[f"learned_minus_{policy}"] = batch.family_interval(
            rows, lambda row: chances[row.task], lambda row: selection_counts["learned"][row.task] / total_orders)

    return {"cases": len(rows), "families": len({row.family for row in rows}), "orders": total_orders,
            "always_checkable": sum(row.features is not None for row in rows), "cap": frozen_cap,
            "no_checker_correct": sum(row.initial for row in rows),
            "always_checker_correct": sum(row.checked for row in rows),
            "model_tokens_each_order_unchanged": sum(row.tokens for row in rows), "extra_model_requests": 0,
            "policies": metrics, "by_order_type": order_summaries, "paired_family_intervals": comparisons,
            "risks": {policy: risks(rows, selection_counts[policy], total_orders) for policy in POLICIES}}


def evaluate(runs, upstream, output):
    protocol = batch.load_json(output / "protocol.json")
    training = validate_batch_protocol(upstream, runs)
    if protocol["code_sha256"] != file_hash(Path(__file__)) or protocol["upstream_protocol_sha256"] != file_hash(upstream):
        raise ValueError("The replay or upstream protocol changed after calibration")
    cohorts = {mode: batch.read_cohort(run, "test", protocol["cohort_counts"]["test"], 12)
               for mode, run in runs.items()}
    if batch.split_signature(cohorts["thinking"]) != batch.split_signature(cohorts["fast"]):
        raise ValueError("Held-out modes use different cases or families")
    if set(training["development_families"]) & {row.family for row in cohorts["thinking"]}:
        raise ValueError("Development and held-out families overlap")
    return {"status": "completed", "modes": {mode: replay(rows, training["fitted_gate"], mode, protocol)
                                               for mode, rows in cohorts.items()}}


def report(output, summary):
    lines = ["# 无前视选择性核验的顺序回放", "",
             "复用 Qwen3-8B 的两套 48 题候选和既有的学习门控权重。各模式的阈值是开发分数中位数。"
             "每步只读取已到达候选，已核验次数始终不超过已到达可核验候选的一半（向下取整）。"
             "冻结 160 个顺序，其中 80 个按工具家族连续到达，80 个交错到达。", "",
             "| 模式 | 策略 | 平均核验次数（范围）／上限 | 平均正确／48 | 平均修正 | 每次核验净增正确 |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    labels = {"constant": "有额度即核验", "random_half": "在线随机 50%",
              "random_dev_matched": "开发预算匹配的在线随机", "learned": "学习门控"}
    for mode, details in summary["modes"].items():
        for policy, label in labels.items():
            stats = details["policies"][policy]
            low, high = stats["check_range"]
            efficiency = stats["net_gain_each_check"]
            lines.append(f"| {mode} | {label} | {stats['mean_checks']:.2f}（{low}–{high}）/{details['cap']} | "
                         f"{stats['mean_correct']:.2f} | {stats['mean_corrected']:.2f} | "
                         + (f"{efficiency:.1%}" if efficiency is not None else "—") + " |")
    lines += ["", "| 模式 | 门控相对开发预算匹配在线随机 | 门控相对等实际次数随机期望 |",
              "| --- | ---: | ---: |"]
    for mode, details in summary["modes"].items():
        comparisons = details["paired_family_intervals"]
        values = []
        for reference in ("random_dev_matched", "random_matched_count"):
            result = comparisons[f"learned_minus_{reference}"]
            lo, hi = result["cluster_bootstrap_95_ci_pp"]
            values.append(f"{result['difference_pp']:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        lines.append(f"| {mode} | {' | '.join(values)} |")
    lines += ["", "差值及区间单位为百分点。先在各题上按到达顺序求平均，再按 12 个工具家族配对重采样。"
              "等实际次数随机期望在回放后按门控实际预算匹配，作为效率参照。"
              "在线随机概率在开发集按使用的核验次数校准。", ""]
    for mode, details in summary["modes"].items():
        gate = details["policies"]["learned"]
        errors = details["risks"]["learned"]["mean_remaining_errors_by_reason"]
        residual = "、".join(f"`{reason}` {count:.2f} 条" for reason, count in errors.items())
        lines.append(f"- {mode} 无核验 {details['no_checker_correct']}/48，全核验 {details['always_checker_correct']}/48。"
                     f"学习门控平均误改 {gate['mean_degraded']:.2f} 条，剩余 {residual or '0 条'}。")
    lines += ["", "顺序用于衡量同一批固定题的运行变化。模型生成保持原记录，回放未增加模型请求。", ""]
    with (output / "报告.md").open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thinking", type=Path, required=True)
    parser.add_argument("--fast", type=Path, required=True)
    parser.add_argument("--upstream-protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("freeze", "evaluate"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = {"thinking": args.thinking, "fast": args.fast}
    if args.stage == "freeze":
        protocol = freeze(runs, args.upstream_protocol, args.output)
        print("Frozen development-only thresholds and", sum(map(len, protocol["order_seeds"].values())), "orders")
    else:
        summary = evaluate(runs, args.upstream_protocol, args.output)
        report(args.output, summary)
        batch.write_new(args.output / "summary.json", summary)
        print("Completed sequential replay of both 48-task cohorts")


if __name__ == "__main__":
    main()
