"""Collect the completed exploratory checks for the next ConfAgent plan."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STUDIES = {
    "batch": "memory_closure_selective_v1",
    "online": "memory_closure_selective_online_v1",
    "fast": "closure_prose_qwen8b_fast_replay",
    "think": "closure_prose_qwen8b_think_replay",
    "recovery": "closure_evidence_recovery_v1",
    "field": "closure_field_binding_v2",
    "prose": "closure_prose_qwen4b_cpu_v1",
    "live_recovery": "closure_prose_live_reread_v1",
    "multi": "closure_multiturn_qwen4b_cpu_v1",
}


def read(path):
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream)
    if result.get("status") != "completed":
        raise ValueError(f"Incomplete study: {path}")
    return result


def metric(study, mode, arm, n, correct, *, unsupported=None, checks=None, note=""):
    if not 0 <= correct <= n:
        raise ValueError(f"Invalid denominator for {study}/{arm}")
    return {"study": study, "mode": mode, "condition": arm, "n": n, "correct": correct,
            "unsupported": unsupported, "checks_or_reads": checks, "note": note}


def selection_metrics(data):
    for mode, result in data["modes"].items():
        for policy in ("none", "always"):
            item = result[policy]
            yield metric("batch_selection", mode, policy, result["cases"], item["correct"],
                         unsupported=item["fabricated"], checks=item["checks"])
        for budget, measurements in result["budgets"].items():
            for policy in ("random", "risk", "learned"):
                item = measurements[policy]
                yield metric("batch_selection", mode, f"{budget}:{policy}", result["cases"], item["correct"],
                             unsupported=item["fabricated"], checks=item["checks"],
                             note="exact matched-quota expectation" if policy == "random" else "")


def other_metrics(data):
    for mode, result in data["online"]["modes"].items():
        for policy, facts in result["policies"].items():
            yield metric("arrival_order_selection", mode, policy, result["cases"], facts["mean_correct"],
                         unsupported=facts["mean_fabricated"], checks=facts["mean_checks"],
                         note=f"mean of {result['orders']} permutations of the same cases")
    for mode in ("fast", "think", "prose"):
        study = data[mode]
        for arm, facts in study["arms"].items():
            yield metric("prose_extraction", mode, arm, facts["n"], facts["final_correct"],
                         unsupported=facts["final_unsupported"])
        for variant, arms in study["stress"].items():
            for arm, facts in arms.items():
                yield metric("evidence_perturbation", mode, f"{variant}:{arm}", facts["n"], facts["final_correct"],
                             unsupported=facts["final_unsupported"], note=f"degraded={facts['correct_to_wrong']}")
    for mode, variants in data["recovery"]["conditions"].items():
        for variant, policies in variants.items():
            for policy, facts in policies.items():
                yield metric("reread", mode, f"{variant}:{policy}", facts["n"], facts["final_correct"],
                             unsupported=facts["final_unsupported"], checks=facts["records_read"])
    for arm, facts in data["field"]["arms"].items():
        yield metric("field_binding", "fast", arm, facts["n"], facts["final_correct"],
                     unsupported=facts["final_unsupported"])
    for arm, facts in data["live_recovery"]["arms"].items():
        yield metric("live_extraction_reread", "Qwen3-4B CPU replay", arm, facts["n"], facts["final_correct"],
                     unsupported=facts["final_unsupported"], checks=facts["records_read"])
    for arm, facts in data["multi"]["test"].items():
        yield metric("multiturn", "Qwen3-4B CPU", arm, facts["n"], facts["completed_tasks"],
                     unsupported=facts["tasks_with_unsupported_dispatch"])


def plot(output, data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    budget = data["batch"]["modes"]["fast"]["budgets"]["2"]
    recovery = data["recovery"]["conditions"]["fast"]["drop_25"]
    prose = data["prose"]["arms"]
    prose_reread = data["live_recovery"]["arms"]["one"]
    panels = (
        ("Fast proposals · half-check budget", ["Random", "Risk rule", "Learned"],
         [(budget[key]["correct"], 48) for key in ("random", "risk", "learned")]),
        ("Fast proposals · 25% field omission", ["No reread", "One random", "One targeted"],
         [(recovery[key]["final_correct"], recovery[key]["n"])
          for key in ("none", "random_one", "targeted_one")]),
        ("Text evidence · Qwen3-4B CPU", ["Direct", "Time only", "Validated", "+1 reread", "Structured"],
         [(row["final_correct"], row["n"]) for row in (prose["A"], prose["N"], prose["V"], prose_reread, prose["S"])]),
        ("Accepted multi-turn tasks · Qwen3-4B CPU", ["Raw", "Guarded"],
         [(data["multi"]["test"][arm]["completed_tasks"], data["multi"]["test"][arm]["n"]) for arm in ("A", "B")]),
    )
    for axis, (title, labels, values) in zip(axes.flat, panels, strict=True):
        bars = axis.bar(labels, [numerator / denominator for numerator, denominator in values],
                        color=["#91a1b1", "#5f8197", "#087e75", "#2d9b83", "#32475d"][:len(values)], width=.58)
        axis.bar_label(bars, labels=[f"{numerator:g}/{denominator}" for numerator, denominator in values],
                       padding=4, fontsize=9)
        axis.set_title(title, pad=9)
        axis.set_ylim(0, 1.16)
        axis.set_yticks([0, .25, .5, .75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
        axis.grid(axis="y", alpha=.23)
        axis.set_axisbelow(True)
        axis.spines[["right", "top"]].set_visible(False)
    figure.savefig(output / "拓展对照.png", dpi=170)
    figure.savefig(output / "拓展对照.svg")
    plt.close(figure)


def write_report(output, data):
    lines = [
        "# ConfAgent 拓展实验汇总", "",
        "上一轮的结构化核验依赖上游给出可靠依据。本轮检查了核验预算、证据抽取故障、恢复策略和动态多轮执行。"
        "Qwen3-8B 使用上一轮的固定候选回放。GPU 4–6 的 CUDA 初始化失败，新的推理试验使用 CPU 上的 Qwen3-4B。", "",
        "## 有限预算下优先核验哪些候选", "",
        "| 推理模式 | 不核验 | 同预算随机期望 | 学习门控 | 全量核验 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for mode, result in data["batch"]["modes"].items():
        n = result["cases"]
        half = result["budgets"]["2"]
        lines.append(f"| {mode} | {result['none']['correct']}/{n} | {half['random']['correct']:g}/{n}"
                     f" | {half['learned']['correct']}/{n}（查 {half['learned']['checks']} 次）"
                     f" | {result['always']['correct']}/{n}（查 {result['always']['checks']} 次） |")
    lines += ["", "每种模式在相同 48 道候选上另做了 160 种到达顺序的回放。触发时只读取已经到达的动作，"
              "每个前缀的核验数最多为已到达可查动作的一半。", "",
              "| 推理模式 | 学习门控平均核验数 | 学习平均正确 | 同实际次数随机期望 |",
              "| --- | ---: | ---: | ---: |"]
    for mode, result in data["online"]["modes"].items():
        fitted, random = (result["policies"][key] for key in ("learned", "random_matched_count"))
        lines.append(f"| {mode} | {fitted['mean_checks']:.2f} | {fitted['mean_correct']:.2f}/{result['cases']}"
                     f" | {random['mean_correct']:.2f}/{result['cases']} |")
    lines += ["", "[批内配额对照](../memory_closure_selective_v1/报告.md) · "
              "[逐题顺序回放](../memory_closure_selective_online_v1/报告.md)", "",
              "## 上游证据出错时的修正", "",
              "| 压力条件 | 只合并抽取结果 | 验证来源和字面值 | 验证后定向回查一条 |",
              "| --- | ---: | ---: | ---: |"]
    for label, explanation in (("drop_25", "漏抽约 25%"), ("drop_50", "漏抽约 50%"), ("alter_25", "改坏约 25%")):
        noise = data["fast"]["stress"][label]
        reread = data["recovery"]["conditions"]["fast"][label]["targeted_one"]
        lines.append(f"| {explanation} | {noise['N']['final_correct']}/48"
                     f" | {noise['V']['final_correct']}/48"
                     f" | {reread['final_correct']}/48 |")
    field = data["field"]
    record, per_field = (field["arms"][key] for key in ("record_literal", "field_literal"))
    restored = field["arms"]["field_literal_one_read"]
    lines += ["", f"另在 {field['affected_cases']}/48 道题的同一记录内交换两个同类型值。只检查记录是否出现该值时，"
              f"仍有 {record['final_unsupported']} 次无依据调用。校验字段和值是否同句后为 "
              f"{per_field['final_unsupported']} 次，再按字段回查恢复至 {restored['final_correct']}/48。"
              "回查使用模拟可用的原始记录，字段级检查使用固定句式。", "",
              "[漏抽与错值回放](../closure_prose_qwen8b_fast_replay/报告.md) · "
              "[定向回查](../closure_evidence_recovery_v1/报告.md) · [同记录错绑定](../closure_field_binding_v2/报告.md)", "",
              "## Qwen3-4B CPU 现场试跑", "",
              "| 试验 | 条件 | 正确或完成 | 无依据调用或写入 |",
              "| --- | --- | ---: | ---: |"]
    prose_labels = {"A": "直接生成", "N": "抽取后只按时间合并", "V": "抽取加来源与原文校验", "S": "结构化参考"}
    for arm, result in data["prose"]["arms"].items():
        lines.append(f"| 文字证据 | {prose_labels[arm]} | {result['final_correct']}/{result['n']}"
                     f" | {result['final_unsupported']} |")
    for arm, label in (("one", "在实际漏抽后最多读一条记录"), ("all", "在实际漏抽后读回全部缺失来源")):
        result = data["live_recovery"]["arms"][arm]
        lines.append(f"| 文字证据回放 | {label}（共读 {result['records_read']} 条）"
                     f" | {result['final_correct']}/{result['n']} | {result['final_unsupported']} |")
    for arm, label in (("A", "原流程"), ("B", "派发前核验")):
        result = data["multi"]["test"][arm]
        lines.append(f"| 多轮模拟 | {label} | {result['completed_tasks']}/{result['n']}"
                     f" | {result['tasks_with_unsupported_dispatch']} |")
    extraction = data["prose"]["evidence"]["V"]
    base, guarded = (data["multi"]["test"][arm] for arm in ("A", "B"))
    lines += ["", f"文字抽取加来源校验恢复 {extraction['value_correct']}/{extraction['expected']} 个应可用字段，"
              f"抽取新增 {data['prose']['extraction_requests']} 次模型请求和 "
              f"{data['prose']['extraction_total_tokens']:,} token。真实漏抽的回查仍由模拟存储返回原始字段。", "",
              f"多轮原流程和核验组的部署口径分别为 {base['requests']} 次和 {guarded['requests']} 次模型请求，"
              f"总 token 分别为 {base['total_tokens']:,} 和 {guarded['total_tokens']:,}。"
              f"不必要追问从 {base['unnecessary_clarifications']} 次降到 {guarded['unnecessary_clarifications']} 次。"
              "两个组的开销都计入共享的首次生成。", "",
              "文字题来自上轮题库的平衡子集。多轮试跑使用新模拟工具和脚本化工具返回及用户回复，"
              "必须由模拟工具接受写入才计为完成。核验依赖可信的结果归属和字段确认元数据。", "",
              "[文字抽取逐题结果](../closure_prose_qwen4b_cpu_v1/报告.md) · "
              "[实际漏抽回查](../closure_prose_live_reread_v1/报告.md) · "
              "[多轮试跑逐步结果](../closure_multiturn_qwen4b_cpu_v1/报告.md)", "",
              "## 下一轮计划", "",
              "1. 给每个参数保留字段级原文引用。抽取失败时按待验证字段回查一次，提高可用性。"
              "用自由措辞、别名和重复冲突值测试字段绑定。",
              "2. 将逐题门控接入实时派发。在相同端到端时间和 token 预算下与随机、固定规则比较，"
              "用独立开发数据重校触发阈值。",
              "3. 用 Qwen3-8B 跑完 24 道新多轮题，并增加未见工具和交互方式。"
              "分别统计任务完成、无依据写入、重复追问、错误回查和请求成本。", "",
              "![拓展实验对照](拓展对照.png)", "",
              "[实验设计](实验设计.md) · [完整指标 CSV](拓展指标.csv) · [矢量图](拓展对照.svg)", ""]
    (output / "汇总报告.md").write_text("\n".join(lines), encoding="utf-8")


def build(output, sources):
    data = {key: read(sources / name / "summary.json") for key, name in STUDIES.items()}
    rows = [*selection_metrics(data["batch"]), *other_metrics(data)]
    with (output / "拓展指标.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(output, data)
    write_report(output, data)
    return data, len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/拓展实验_20261129")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    completed, row_count = build(args.output, args.sources)
    print(json.dumps({"studies": list(completed), "rows": row_count}, ensure_ascii=False))
