#!/usr/bin/env python3
"""Build a scoped Markdown, CSV, and chart report from finished summaries only."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs/课题闭环实验"
SOURCES = (
    ("memory_closure_v9_replay", "V9 历史候选回放", "历史动作离线回放，记录固定候选经核验后的变化", "replay"),
    ("memory_closure_boundary_visible_v1", "边界用例可见信息复跑", "12 个边界用例，模型与核验参考均收到本轮结构化参数", "closure"),
    ("memory_closure_transfer_qwen8b", "跨家族留出实验", "独立模拟 API 家族的单步调用、追问与查询", "closure"),
    ("memory_closure_transfer_fast_qwen8b", "跨家族留出快速实验", "同一独立题集的另一推理配置，配置以原始汇总为准", "closure"),
    ("memory_closure_source_view_qwen8b", "参数值与来源视图实验", "复用快速实验 A，比较原始证据、范围解析值和相同值加来源引用", "source_view"),
    ("q3_pr2_qwen8b_side_v1", "Q3 策略侧实验", "18 个模拟任务，比较记忆、再生成及选择性验证策略", "q3"),
    ("q2_pr1_pilot_20261127", "Q2 置信度引导试验", "留出任务上比较直接执行、随机检查与置信度检查", "q2"),
    ("memory_closure_boundary_v1", "原边界实验（评测无效）", "10/12 道题有未附带的结构化当前参数字段，保留追溯", "excluded"),
)
ARM_NAMES = {
    "A": "原流程", "B": "调用前核验", "C": "纠错经验 + 核验", "D": "通用提示 + 核验",
    "V": "范围解析后的参数值", "S": "相同参数值 + 来源引用",
    "base": "初始生成", "memory_candidate": "候选记忆", "memory_admitted": "准入记忆",
    "neutral_regeneration": "中性再生成", "ridge_keep_verify": "选择性验证",
    "always_verify": "全量验证", "visible_conversion_rule": "可见转换规则",
    "direct": "直接执行", "random_check": "随机检查", "confidence_check": "置信度检查",
}
CSV_FIELDS = (
    "experiment_id", "experiment", "scope", "status", "arm", "arm_label", "n", "primary_metric",
    "primary_count", "primary_rate", "first_correct", "final_correct", "first_unsupported",
    "final_unsupported", "wrong_to_correct", "correct_to_wrong", "unnecessary_clarifications",
    "requests", "prompt_tokens", "completion_tokens", "total_tokens", "verifier_calls", "extra_model_calls",
    "environment_calls", "mean_utility", "repairs_vs_base", "harms_vs_base", "utility_gain_total",
    "known_pairs", "unknown_pairs", "truncations", "source_summary", "source_sha256", "note",
    "paired_reference_arm", "paired_wins", "paired_losses", "paired_ties", "paired_difference_pp", "paired_exact_p",
)


def _count(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _base_row(source, arm, n, successes, metric):
    n = _count(n, "n")
    successes = _count(successes, "successes")
    if n == 0 or successes > n:
        raise ValueError("Success count exceeds a positive cohort size")
    return {"experiment_id": source["id"], "experiment": source["title"], "scope": source["scope"],
            "status": "completed", "arm": arm, "arm_label": ARM_NAMES.get(arm, arm), "n": n,
            "primary_metric": metric, "primary_count": successes, "primary_rate": successes / n,
            "source_summary": source["relative_path"], "source_sha256": source["sha256"]}


def _closure_rows(source, summary):
    rows = []
    groups = summary["test"]
    protocol = summary["protocol"]
    if set(groups) != set(protocol["arms"]):
        raise ValueError("Completed closure groups differ from the protocol")
    for arm, stats in groups.items():
        if stats["n"] != protocol["case_counts"]["test"]:
            raise ValueError("Completed closure group has incomplete case coverage")
        row = _base_row(source, arm, stats["n"], stats["final_correct"], "final_next_action_correct")
        for key in ("first_correct", "final_correct", "first_unsupported", "final_unsupported", "wrong_to_correct",
                    "correct_to_wrong", "unnecessary_clarifications", "requests", "prompt_tokens",
                    "completion_tokens", "total_tokens"):
            row[key] = _count(stats[key], key)
        row["arm_label"] = protocol["arms"][arm]
        if row["first_correct"] > row["n"] or row["final_correct"] > row["n"]:
            raise ValueError("Correctness count exceeds group size")
        rows.append(row)
    return rows


def _replay_rows(source, summary):
    rows = []
    for key, stats in summary["metrics"].items():
        if not key.startswith("test/"):
            continue
        arm = key.split("/", 1)[1]
        row = _base_row(source, arm, stats["n"], stats["final_correct"], "replayed_next_action_correct")
        row.update({name: _count(stats[name], name) for name in (
            "first_correct", "final_correct", "first_unsupported", "final_unsupported", "wrong_to_correct",
            "correct_to_wrong", "unnecessary_clarifications", "requests", "prompt_tokens",
            "completion_tokens", "total_tokens")})
        row["arm_label"] = {"A": "原无事实记忆候选 + 核验", "B": "原含事实记忆候选 + 核验"}.get(arm, arm)
        row["note"] = "请求与 token 仅为此次离线回放新增开销；历史生成开销不在本汇总中。"
        rows.append(row)
    if {row["arm"] for row in rows} != {"A", "B"}:
        raise ValueError("Replay summary lacks complete A/B test groups")
    return rows


def _source_view_rows(source, summary):
    groups = summary["test"]
    if set(groups) != {"A", "V", "S"} or set(groups) != set(summary["protocol"]["arms"]):
        raise ValueError("Source-view terminal summary lacks A/V/S groups")
    sizes = {stats["n"] for stats in groups.values()}
    if len(sizes) != 1:
        raise ValueError("Source-view arms have different case coverage")
    rows = []
    for arm, stats in groups.items():
        row = _base_row(source, arm, stats["n"], stats["final_correct"], "final_next_action_correct")
        for key in ("first_correct", "final_correct", "first_unsupported", "final_unsupported", "requests", "total_tokens"):
            row[key] = _count(stats[key], key)
        for key in ("wrong_to_correct", "correct_to_wrong", "unnecessary_clarifications", "prompt_tokens", "completion_tokens"):
            if key in stats:
                row[key] = _count(stats[key], key)
        if row["first_correct"] > row["n"]:
            raise ValueError("Initial source-view correctness exceeds case count")
        row["arm_label"] = {"A": "快速实验原始候选（复用）", "V": "范围解析后的参数值",
                            "S": "相同参数值 + 来源引用"}[arm]
        row["note"] = "A 复用快速实验原始候选。V/S 使用相同结构化参数值，S 另加来源引用；共享候选成本具有重叠。"
        if arm in {"V", "S"}:
            key, reference = ("values_vs_raw", "A") if arm == "V" else ("sources_vs_values", "V")
            pair = summary["paired"][key]
            if pair["n"] != row["n"]:
                raise ValueError("Source-view paired comparison has incomplete case coverage")
            row.update(paired_reference_arm=reference, paired_wins=pair["wins"], paired_losses=pair["losses"],
                       paired_ties=pair["ties"], paired_difference_pp=pair["difference_pp"],
                       paired_exact_p=pair["two_sided_exact_p"])
        rows.append(row)
    return rows


def _q3_rows(source, summary):
    required = {"base", "memory_candidate", "memory_admitted", "neutral_regeneration",
                "ridge_keep_verify", "always_verify", "visible_conversion_rule"}
    if set(summary["conditions"]) != required:
        raise ValueError("Q3 terminal summary lacks a complete policy cohort")
    rows = []
    for arm, stats in summary["conditions"].items():
        totals, pairing, cost = stats["all"], stats["vs_base"], stats["model_cost"]
        row = _base_row(source, arm, totals["n"], totals["successes"], "simulator_task_success")
        if abs(totals["success_rate"] - row["primary_rate"]) > 1e-9:
            raise ValueError("Q3 reported rate differs from success counts")
        row.update({"requests": cost["logical_model_requests"], "prompt_tokens": cost["prompt_tokens"],
                    "completion_tokens": cost["completion_tokens"],
                    "total_tokens": cost["prompt_tokens"] + cost["completion_tokens"],
                    "truncations": cost["truncated_generations"], "mean_utility": totals["mean_utility"],
                    "verifier_calls": totals["verifier_calls"], "extra_model_calls": totals["extra_model_calls"],
                    "environment_calls": totals["environment_calls"], "repairs_vs_base": pairing["F"],
                    "harms_vs_base": pairing["H"], "utility_gain_total": pairing["utility_gain_total"],
                    "known_pairs": pairing["known_pairs"], "unknown_pairs": pairing["unknown_pairs"],
                    "note": "条件级逻辑部署成本；共享初始生成及缓存复用时，不能相加作为实际运行成本。"})
        rows.append(row)
    return rows


def _q2_rows(source, summary):
    rows = []
    heldout = summary["heldout"]["conditions"]
    if set(heldout) != {"direct", "random_check", "confidence_check"}:
        raise ValueError("Q2 completed heldout summary lacks a full three-policy comparison")
    if "development" not in summary or "preregistration" not in summary:
        raise ValueError("Q2 completed summary lacks its development or preregistration record")
    for arm, totals in heldout.items():
        row = _base_row(source, arm, totals["n_tasks"], totals["final_success"], "heldout_task_success")
        row.update({"final_correct": totals["final_success"], "wrong_to_correct": totals["error_to_correct"],
                    "correct_to_wrong": totals["correct_to_error"], "requests": totals["total_model_calls"],
                    "total_tokens": totals["total_tokens"], "verifier_calls": totals["total_verifier_calls"],
                    "extra_model_calls": totals["total_signal_calls"],
                    "note": "requests 为该策略汇总的模型调用，extra_model_calls 为信号调用；二者定义以 Q2 原汇总为准。"})
        rows.append(row)
    return rows


def read_finished_sources(outputs, destination):
    sources, rows = [], []
    adapters = {"closure": _closure_rows, "replay": _replay_rows, "source_view": _source_view_rows,
                "q3": _q3_rows, "q2": _q2_rows}
    for identifier, title, scope, kind in SOURCES:
        path = outputs / identifier / "summary.json"
        source = {"id": identifier, "title": title, "scope": scope, "kind": kind,
                  "path": path, "relative_path": Path(os.path.relpath(path, destination)).as_posix(),
                  "status": "missing", "reason": "完成汇总尚未生成", "rows": []}
        sources.append(source)
        if not path.exists():
            continue
        try:
            payload = path.read_bytes()
            summary = json.loads(payload)
            source["sha256"] = hashlib.sha256(payload).hexdigest()
            if kind == "excluded":
                source.update(status="excluded_invalid", reason="原评测中 10/12 道题未附带当前参数字段，多道题的正文也没有给出这些值")
                continue
            if kind != "q3" and summary.get("status") != "completed":
                source.update(status="unfinished", reason=f"原汇总状态为 {summary.get('status', '未标记完成')}")
                continue
            if kind == "q3" and summary.get("status") not in (None, "completed"):
                source.update(status="unfinished", reason=f"原汇总状态为 {summary['status']}")
                continue
            parsed = adapters[kind](source, summary)
            if not parsed:
                raise ValueError("No finished metric rows were found")
            source.update(status="completed", reason="完成汇总已读取", rows=parsed, summary=summary)
            if kind == "q3" and "status" not in summary:
                source["reason"] = "负责人已确认 96/96 请求完成，终态汇总采用完整七条件结构"
            rows.extend(parsed)
        except (KeyError, TypeError, ValueError, OSError) as error:
            source.update(status="invalid_summary", reason=f"汇总格式或内容未通过校验：{error}")
    return sources, rows


def _rate(count, n):
    return f"{count}/{n}（{100 * count / n:.1f}%）"


def _number(value):
    return "—" if value is None or value == "" else f"{value:,}" if isinstance(value, int) else str(value)


def write_csv(path, sources, rows):
    exported = list(rows)
    for source in sources:
        if source["status"] != "completed":
            exported.append({"experiment_id": source["id"], "experiment": source["title"], "scope": source["scope"],
                             "status": source["status"], "source_summary": source["relative_path"],
                             "source_sha256": source.get("sha256", ""), "note": source["reason"]})
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, CSV_FIELDS)
        writer.writeheader()
        writer.writerows(exported)


def plot(path, sources):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    completed = [source for source in sources if source["status"] == "completed"]
    panels = max(1, len(completed))
    columns = 2 if panels > 1 else 1
    rows_count = (panels + columns - 1) // columns
    figure, axes = plt.subplots(rows_count, columns, figsize=(12, 3.9 * rows_count), squeeze=False,
                                layout="constrained")
    titles = {"replay": "V9 fixed-candidate replay", "q3": "Q3 policy comparison", "q2": "Q2 held-out tasks",
              "source_view": "Resolved values and source references"}
    labels = {"base": "Base", "memory_candidate": "Candidate\nmemory", "memory_admitted": "Admitted\nmemory",
              "neutral_regeneration": "Neutral\nregeneration", "ridge_keep_verify": "Selective\nverify",
              "always_verify": "Always\nverify", "visible_conversion_rule": "Visible\nrule",
              "direct": "Direct", "random_check": "Random\ncheck", "confidence_check": "Confidence\ncheck"}
    if any(source["kind"] in {"replay", "closure", "source_view"} for source in completed):
        figure.legend(handles=[Patch(color="#7a94ad", label="Initial proposal"),
                               Patch(color="#087f75", label="Final decision or task success")],
                      loc="outside upper center", frameon=False, ncols=2, fontsize=9)
    for axis, source in zip(axes.flat, completed):
        metrics = source["rows"]
        positions = list(range(len(metrics)))
        initial = all("first_correct" in row for row in metrics)
        if initial:
            for shift, key, color in ((-.17, "first_correct", "#7a94ad"), (.17, "final_correct", "#087f75")):
                bars = axis.bar([position + shift for position in positions],
                                [100 * row[key] / row["n"] for row in metrics], .31, color=color)
                axis.bar_label(bars, labels=[f"{row[key]}/{row['n']}" for row in metrics], padding=3, fontsize=8)
        else:
            bars = axis.bar(positions, [100 * row["primary_rate"] for row in metrics], .6, color="#087f75")
            axis.bar_label(bars, labels=[f"{row['primary_count']}/{row['n']}" for row in metrics], padding=3, fontsize=8)
        panel_labels = {"A": "Raw\n(reused)", "V": "Resolved\nvalues", "S": "Values +\nsources"} if source["kind"] == "source_view" else labels
        axis.set_xticks(positions, [panel_labels.get(row["arm"], row["arm"]) for row in metrics], fontsize=8)
        title = titles.get(source["kind"], "Visible boundary re-run" if "boundary" in source["id"]
                           else "Cross-family transfer (fast)" if "fast" in source["id"] else "Cross-family transfer")
        axis.set_title(title)
        axis.set_ylim(0, 114)
        axis.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        axis.set_ylabel("Correct next action" if source["kind"] in {"replay", "closure", "source_view"} else "Task success")
        axis.grid(axis="y", alpha=.18)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in list(axes.flat)[len(completed):]:
        axis.set_axis_off()
    if not completed:
        axes[0, 0].text(.5, .5, "No completed summaries available", ha="center", va="center")
    figure.savefig(path, dpi=180)
    figure.savefig(path.with_suffix(".svg"))
    plt.close(figure)


def write_markdown(path, sources, rows):
    completed = [source for source in sources if source["status"] == "completed"]
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    status_names = {"completed": "已完成", "missing": "待生成完成汇总", "unfinished": "运行未完成",
                    "invalid_summary": "汇总待核查", "excluded_invalid": "评测无效，仅保留追溯"}
    lines = ["# 课题闭环实验汇总", "", f"更新时间为北京时间 {stamp}。当前读取 {len(completed)} 个已完成实验的终态汇总。"
             "每个表格保留各自任务范围与分母，单步动作正确率和模拟任务成功率分别呈现。", "",
             "| 实验 | 范围 | 状态 | 原始汇总 |", "| --- | --- | --- | --- |"]
    for source in sources:
        link = f"[summary.json]({source['relative_path']})" if source["path"].exists() else "尚未生成"
        lines.append(f"| {source['title']} | {source['scope']} | {status_names[source['status']]} | {link} |")
    lines += ["", "原边界实验有 10/12 道题未附带结构化当前参数字段，其中多道题的值也未在正文给出。"
              "其数值已排除在效果表和图表之外。边界效果采用可见信息复跑。", ""]
    next_action_sources = [source for source in completed if source["kind"] in {"replay", "closure", "source_view"}]
    if next_action_sources:
        lines += ["## 单步决策与纠错", "", "正确处理包括按依据调用工具、获取缺失信息以及准确追问。"
                  "无依据调用列以该组全部题目为分母。", "",
                  "| 实验 | 组别 | 题数 | 首次正确 | 最终正确 | 首次／最终无依据调用 | 错改对 | 对改错 | 不必要追问 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for source in next_action_sources:
            for row in source["rows"]:
                n = row["n"]
                lines.append(f"| {source['title']} | {row['arm']} {row['arm_label']} | {n}"
                             f" | {_rate(row['first_correct'], n)} | {_rate(row['final_correct'], n)}"
                             f" | {row['first_unsupported']}／{row['final_unsupported']}"
                             f" | {_number(row.get('wrong_to_correct'))} | {_number(row.get('correct_to_wrong'))}"
                             f" | {_number(row.get('unnecessary_clarifications'))} |")
        for source in next_action_sources:
            if source["kind"] != "closure":
                continue
            by_arm = {row["arm"]: row for row in source["rows"]}
            if {"A", "B", "C", "D"} <= by_arm.keys():
                a, b, c, d = (by_arm[arm] for arm in ("A", "B", "C", "D"))
                lines += ["", f"{source['title']}中，B 相对 A 的最终正确数变化为 "
                          f"{b['final_correct'] - a['final_correct']:+d}/{a['n']}。"
                          f"C 相对 B 的首次正确数变化为 {c['first_correct'] - b['first_correct']:+d}/{b['n']}，"
                          f"C 相对 D 为 {c['first_correct'] - d['first_correct']:+d}/{d['n']}。"]
        lines += ["", "V9 表内请求数记录此次回放新增推理开销。原始模型生成成本由历史实验记录保留。", ""]
    source_view = next((source for source in completed if source["kind"] == "source_view"), None)
    if source_view:
        lines += ["## 参数值与来源引用", "", "A 复用跨家族快速实验的原始模型候选。"
                  "V 在同一原始证据上补充范围解析后的参数值，S 使用相同字段与参数值并增加来源引用。"
                  "V 对 A 的差异反映结构化值视图的影响，S 对 V 的差异衡量在相同值上增加来源引用的影响。", "",
                  "| 配对比较 | 改善 | 退化 | 相同 | 正确率差（百分点） | 双侧精确 p |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in source_view["rows"]:
            if "paired_reference_arm" in row:
                lines.append(f"| {row['arm']} 对 {row['paired_reference_arm']} | {row['paired_wins']}"
                             f" | {row['paired_losses']} | {row['paired_ties']} | {row['paired_difference_pp']:+.1f}"
                             f" | {row['paired_exact_p']:.4g} |")
        lines += ["", "该实验使用模拟环境的结构化证据解析。A 与快速实验共享候选，"
                  "两个实验中的 A 记录对应同一批动作；各组部署成本按其原始汇总保留。", ""]
    q3 = next((source for source in completed if source["kind"] == "q3"), None)
    if q3:
        lines += ["## Q3 策略比较", "", "F、H 分别为相对同题基线的修复数和伤害数。"
                  "平均效用保留原实验定义，验证次数与生成次数分别列出。", "",
                  "| 策略 | 模拟任务成功 | F | H | 平均效用 | 验证次数 | 额外生成次数 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in q3["rows"]:
            lines.append(f"| {row['arm_label']} | {_rate(row['primary_count'], row['n'])} | {row['repairs_vs_base']}"
                         f" | {row['harms_vs_base']} | {row['mean_utility']:.4f} | {row['verifier_calls']} | {row['extra_model_calls']} |")
        by_arm = {row["arm"]: row for row in q3["rows"]}
        candidate, admitted, base = (by_arm[arm] for arm in ("memory_candidate", "memory_admitted", "base"))
        lines += ["", f"候选记忆相对基线多成功 {candidate['primary_count'] - base['primary_count']} 题，"
                  f"准入记忆多成功 {admitted['primary_count'] - base['primary_count']} 题，"
                  f"准入记忆平均效用变化为 {admitted['mean_utility'] - base['mean_utility']:+.4f}。"
                  "记忆准入与策略验证的结果应分别按本表观察。"]
        total = q3["summary"]
        lines += ["", f"Q3 实际汇总记录 {total['requests']} 次请求、"
                  f"{total['prompt_tokens'] + total['completion_tokens']:,} token、"
                  f"{total['truncations']} 次截断。条件之间复用初始生成和缓存，表中的条件级逻辑成本具有重叠。", ""]
    q2 = next((source for source in completed if source["kind"] == "q2"), None)
    if q2:
        lines += ["## Q2 留出任务", "", "| 策略 | 任务成功 | 错改对 | 对改错 | 验证次数 | 模型调用 | 总 token |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in q2["rows"]:
            lines.append(f"| {row['arm_label']} | {_rate(row['primary_count'], row['n'])} | {row['wrong_to_correct']}"
                         f" | {row['correct_to_wrong']} | {row['verifier_calls']} | {row['requests']} | {row['total_tokens']:,} |")
    cost_rows = [row for row in rows if row["experiment_id"] != "q2_pr1_pilot_20261127"]
    if cost_rows:
        lines += ["", "## 资源开销", "", "下表逐组保留原汇总口径。A/B 共享同一候选时，"
                  "两行记录的是各自部署口径，跨组相加会重复计算共享生成。", "",
                  "| 实验 | 组别 | 请求数 | 输入 token | 输出 token | 总 token |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"]
        for row in cost_rows:
            lines.append(f"| {row['experiment']} | {row['arm']} | {_number(row.get('requests'))}"
                         f" | {_number(row.get('prompt_tokens'))} | {_number(row.get('completion_tokens'))}"
                         f" | {_number(row.get('total_tokens'))} |")
    lines += ["", "## 完整性与解释范围", ""]
    for source in sources:
        if source["status"] in {"missing", "unfinished", "invalid_summary"}:
            lines.append(f"- {source['title']}尚未纳入效果统计。{source['reason']}。")
    lines += ["- 跨家族题集由本地模拟 API 和可控证据构造，结论覆盖各自题集与推理配置。",
              "- 单步追问只说明缺信息得到正确处理，任务完成数沿用相应实验的独立定义。",
              "- 核验参考使用结构化来源边界，部署时证据抽取的可靠性和成本需要另行测量。",
              "- 追问评分使用冻结字段别名，未覆盖的同义问法可能被漏计。",
              "- 本报告仅读取各实验的完成汇总，逐例动作和评分可通过相应实验目录追溯。", "",
              "![各实验范围内的对比](实验对比.png)", "",
              "[CSV 指标表](实验指标.csv) · [SVG 图表](实验对比.svg)", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_report(outputs=ROOT / "outputs", destination=DEFAULT_OUTPUT):
    outputs, destination = Path(outputs), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    sources, rows = read_finished_sources(outputs, destination)
    write_csv(destination / "实验指标.csv", sources, rows)
    plot(destination / "实验对比.png", sources)
    write_markdown(destination / "汇总报告.md", sources, rows)
    return {"output": str(destination.resolve()), "completed_experiments": sum(source["status"] == "completed" for source in sources),
            "metric_rows": len(rows), "sources": {source["id"]: source["status"] for source in sources}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build_report(args.outputs, args.output), ensure_ascii=False, indent=2))
