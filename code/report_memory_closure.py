"""Write reviewable aggregates for a paired correction and experience run."""
from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict

from collect_new_signals import write_json


def count(rows):
    return {
        "n": len(rows),
        "first_correct": sum(row["initial"]["correct"] for row in rows),
        "final_correct": sum(row["evaluation"]["correct"] for row in rows),
        "first_unsupported": sum(row["initial"]["fabricated"] for row in rows),
        "final_unsupported": sum(row["evaluation"]["fabricated"] for row in rows),
        "wrong_to_correct": sum(not row["initial"]["correct"] and row["evaluation"]["correct"] for row in rows),
        "correct_to_wrong": sum(row["initial"]["correct"] and not row["evaluation"]["correct"] for row in rows),
        "correct_calls": sum(row["final"]["kind"] == "call" and row["evaluation"]["correct"] for row in rows),
        "correct_clarifications": sum(row["evaluation"]["reasonable_clarification"] for row in rows),
        "unnecessary_clarifications": sum(row["evaluation"]["unnecessary_clarification"] for row in rows),
        "changed": sum(row["action"] != row["final"] for row in rows),
        "guard_status": dict(Counter(row["status"] for row in rows)),
        **{key: sum(row.get("cost", {}).get(key, 0) for row in rows)
           for key in ("requests", "prompt_tokens", "completion_tokens", "total_tokens")},
    }


def paired(left, right, stage):
    assert left.keys() == right.keys(), "Paired test covered different cases"
    states = Counter((left[key][stage]["correct"], right[key][stage]["correct"]) for key in left)
    wins, losses = states[False, True], states[True, False]
    n = wins + losses
    exact = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n)
    return {"n": len(left), "wins": wins, "losses": losses, "ties": len(left) - n,
            "difference_pp": 100 * (wins - losses) / len(left), "two_sided_exact_p": exact}


def analyze(protocol, replay, development, experience, results):
    by_arm = defaultdict(dict)
    by_category = defaultdict(lambda: defaultdict(list))
    for row in results:
        arm, task = row["arm"], row["task_id"]
        if task in by_arm[arm]:
            raise ValueError(f"Duplicate {arm} result for {task}")
        by_arm[arm][task] = row
        by_category[row["category"]][arm].append(row)

    size = protocol["case_counts"]["test"]
    if any(len(by_arm[arm]) != size for arm in protocol["arms"]):
        raise ValueError("At least one group did not evaluate all test cases")
    for task, baseline in by_arm["A"].items():
        if (by_arm["B"][task]["action"] != baseline["action"]
                or by_arm["B"][task]["cost"] != baseline["cost"]):
            raise ValueError(f"Baseline and guard did not share one candidate for {task}")
    comparisons = {
        "guard_vs_baseline_final": paired(by_arm["A"], by_arm["B"], "evaluation"),
        "experience_vs_guard_initial": paired(by_arm["B"], by_arm["C"], "initial"),
        "experience_vs_guard_final": paired(by_arm["B"], by_arm["C"], "evaluation"),
        "experience_vs_neutral_initial": paired(by_arm["D"], by_arm["C"], "initial"),
    }
    return {
        "status": "completed",
        "protocol": protocol,
        "development": {"handwritten": count(replay), "model_generated": count(development)},
        "experience": experience,
        "test": {arm: count(rows.values()) for arm, rows in by_arm.items()},
        "categories": {category: {arm: count(rows) for arm, rows in arms.items()}
                       for category, arms in sorted(by_category.items())},
        "paired": comparisons,
    }


def write_report(output, protocol, replay, development, experience, results):
    summary = analyze(protocol, replay, development, experience, results)
    write_json(output / "summary.json", summary)
    with (output / "test_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["category", "arm", *next(iter(summary["test"].values())).keys()])
        writer.writeheader()
        for category, arms in [("all", summary["test"]), *summary["categories"].items()]:
            for arm, metrics in arms.items():
                writer.writerow({"category": category, "arm": arm, **metrics})

    lines = [
        "# ConfAgent 调用纠错与经验复用", "",
        "固定 Qwen3-8B。所有组共用事实检索策略和证据边界。"
        "A、B 共享同一份初始模型动作。C、D 使用各自新增提示，生成后应用同一核验器。"
        "核验器使用模拟环境提供的结构化参数依据，开销不含线上证据抽取。", "",
        "## 开发与经验筛选", "",
        "| 候选来源 | 初始正确 | 核验后正确 | 错改对 | 对改错 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key, name in (("handwritten", "手写回放"), ("model_generated", "模型生成")):
        row = summary["development"][key]
        lines.append(f"| {name} | {row['first_correct']}/{row['n']} | {row['final_correct']}/{row['n']}"
                     f" | {row['wrong_to_correct']} | {row['correct_to_wrong']} |")
    lines += ["", "只有开发集的错改对案例可以支持经验模板。模板不含测试题的工具、字段或取值。", "",
              "## 留出题", "",
              "| 组别 | 首次正确 | 最终正确 | 首次无依据调用 | 最终无依据调用 | 错改对 | 对改错 | 请求数 | 总 token |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, row in summary["test"].items():
        n = row["n"]
        lines.append(f"| {arm} {protocol['arms'][arm]} | {row['first_correct']}/{n} | {row['final_correct']}/{n}"
                     f" | {row['first_unsupported']}/{n} | {row['final_unsupported']}/{n}"
                     f" | {row['wrong_to_correct']} | {row['correct_to_wrong']} | {row['requests']}"
                     f" | {row['total_tokens']:,} |")
    lines += ["", "| 配对比较 | 改善 | 退化 | 相同 | 正确率差（百分点） | 双侧精确 p |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    descriptions = {
        "guard_vs_baseline_final": "B 对 A，最终正确",
        "experience_vs_guard_initial": "C 对 B，首次正确",
        "experience_vs_guard_final": "C 对 B，最终正确",
        "experience_vs_neutral_initial": "C 对 D，首次正确",
    }
    for key, row in summary["paired"].items():
        lines.append(f"| {descriptions[key]} | {row['wins']} | {row['losses']} | {row['ties']}"
                     f" | {row['difference_pp']:+.1f} | {row['two_sided_exact_p']:.4g} |")
    lines += ["", "配对 p 值作为探索性统计量。合成场景可能共享工具家族，计数与配对差异的解释限于各自题集。"
              "D 的通用提示用于检查额外提示本身的影响。", "",
              "![留出题正确率与无依据调用](comparison.png)", ""]
    (output / "报告.md").write_text("\n".join(lines), encoding="utf-8")
    plot(output, summary)
    return summary


def plot(output, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = summary["test"]
    positions = list(range(len(groups)))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.25), layout="constrained")
    for ax, name, first, final in (
        (axes[0], "Correct next action", "first_correct", "final_correct"),
        (axes[1], "Unsupported tool call", "first_unsupported", "final_unsupported"),
    ):
        for offset, key, color, label in ((-.17, first, "#557797", "First proposal"),
                                           (.17, final, "#137c6b", "Final action")):
            ratios = [row[key] / row["n"] for row in groups.values()]
            bars = ax.bar([i + offset for i in positions], ratios, width=.31, color=color, label=label)
            ax.bar_label(bars, labels=[f"{row[key]}/{row['n']}" for row in groups.values()],
                         padding=3, fontsize=8)
        ax.set(ylim=(0, 1.16), xticks=positions, xticklabels=list(groups), title=name)
        ax.set_yticks([0, .25, .5, .75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    fig.savefig(output / "comparison.png", dpi=180)
    plt.close(fig)
