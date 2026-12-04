"""Build the experiment index, long-form metrics, and publication figures."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

# Each row records the analysis actually performed, including stopped runs.
# Related rows can share tasks, candidates or model generations.
CONFIDENCE = {
    "history_vanilla_prototype": ("五题轨迹原型", "历史原型"),
    "history_eight_task_pilot": ("八题调用试跑", "历史试跑"),
    "history_main_append_log": ("主集追加日志", "含重复任务"),
    "baseline_frozen_50_tasks": ("冻结 50 题基线", "完成，旧标签"),
    "prefix_smoke": ("参考前缀接口试跑", "工程验证"),
    "reference_prefix_collection": ("参考前缀候选采集", "缺负例，停止"),
    "synthetic_parameter_corruption": ("人工参数扰动", "仅开发集"),
    "legacy_numeric_audit": ("数值表示与评测诊断", "审计完成"),
    "legacy_tri_label_review": ("旧调用三元重标", "由二元规则替代"),
    "legacy_binary_call_review": ("旧调用二元重标", "完成"),
    "legacy_no_tool_end_events": ("旧轨迹无工具结束事件", "完成标签，缺原分数"),
    "legacy_task_outcome_audit": ("旧轨迹任务结果复核", "审计完成"),
    "thinking_consistency_pilot": ("思考模式一致性试跑", "推理成本过高，停止"),
    "fast_new_signal_screen": ("快速模式补采置信信号", "完成，探索性分析"),
    "consistency_internal_calibration": ("按任务分组校准", "完成，折外验证"),
    "verification_budget_simulation": ("核验选择与预算模拟", "完成，离线模拟"),
    "frozen_confidence_runtime": ("冻结校准器接入", "实现接口"),
    "fresh_task_frozen_validation": ("冻结校准器验证新任务", "完成，负例过少"),
    "fresh_task_and_stop_outcomes": ("新任务完成与停止事件复核", "审计完成"),
    "publication_legacy_binary": ("二元重标结果发布", "产物记录"),
    "publication_new_signals": ("新信号结果发布", "产物记录"),
}

MEMORY = [
    ("V1", "经验规则准入", "门槛未过", "开发10；核验4×2；无留出推理", "missing_parameter_memory_v1"),
    ("V2", "经验规则 A/B", "完成；编造率持平", "原测试20及压力20；每套缺字段10", "missing_parameter_memory_v2"),
    ("V3", "来源确认规则", "门槛未过", "3组错误与齐全配对；留出未跑", "missing_parameter_memory_v3"),
    ("V4", "对照实例记忆", "完成；未达判据", "24对，48例；缺字段与齐全各24", "missing_parameter_memory_v4"),
    ("V5a", "跨会话事实记忆原门槛", "对照未过；无留出推理", "12个控制题，每组12次请求", "profile_fact_memory_v5"),
    ("V5b", "跨会话事实记忆复核", "完成；达到预设判据", "留出24＋控制12；复用原控制回复", "profile_fact_memory_v5_reviewed"),
    ("V6", "事实更新、撤回、历史重放", "终点改善；无效动作护栏未过", "复现12＋更新20＋控制8", "profile_fact_memory_v6"),
    ("V7", "同证据边界下的版本记忆", "完成；主要终点未达门槛", "复现16＋更新20＋控制8", "profile_fact_memory_v7"),
    ("V8", "带来源依据的版本更新", "达到两项预设 A/B 判据；来源消融为探索性", "复现16＋更新20＋控制8", "profile_fact_memory_v8"),
    ("V9", "双字段独立授权事实", "完成；达到预设判据", "留出24＋控制8", "profile_fact_memory_v9"),
]

CLOSURE = [
    ("C0", "边界首轮", "评测无效，追溯", "8开发＋12留出；正文缺部分当前参数", "memory_closure_boundary_v1"),
    ("C1", "V9 历史候选核验", "完成；离线回放", "复用V9的32题×2组", "memory_closure_v9_replay"),
    ("C2", "可见当前字段的边界复跑", "完成；四组持平", "8开发＋12留出；修正C0输入", "memory_closure_boundary_visible_v1"),
    ("C3", "跨家族核验与经验复用，开启思考", "完成；核验改善", "16开发＋48留出；12个留出工具家族", "memory_closure_transfer_qwen8b"),
    ("C4", "跨家族核验与经验复用，关闭思考", "完成；核验改善", "同C3题库；另一推理配置", "memory_closure_transfer_fast_qwen8b"),
    ("C5", "生成前字段与来源视图", "完成；有效字段有增益", "复用C4的48题和A组候选", "memory_closure_source_view_qwen8b"),
    ("C6", "Q2 多步置信度触发核验", "完成；任务成功率持平", "4开发＋18留出；三策略54个留出回合", "q2_pr1_pilot_20261127"),
    ("C7", "Q3 单位换算记忆与核验策略", "完成；选择性核验节省调用", "18构建＋12开发＋18留出；7种策略", "q3_pr2_qwen8b_side_v1"),
]

EXTENSIONS = [
    ("X1", "批内选择性核验", "完成；固定候选的离线排序", "48题×2模式；配额25%、50%、75%", "memory_closure_selective_v1"),
    ("X2", "逐题到达的核验选择", "完成；顺序回放", "同48题×2模式×160种到达顺序", "memory_closure_selective_online_v1"),
    ("X3", "文字证据故障，关闭思考候选", "完成；扰动回放", "复用C4的48题，模拟漏抽及错值", "closure_prose_qwen8b_fast_replay"),
    ("X4", "文字证据故障，开启思考候选", "完成；扰动回放", "复用C3的48题，模拟漏抽及错值", "closure_prose_qwen8b_think_replay"),
    ("X5", "受损字段的定向回查", "完成；模拟回查", "同一48题×2模式，固定候选和扰动", "closure_evidence_recovery_v1"),
    ("X6", "同记录内同类型字段错绑", "完成；模拟压力测试", "48题中27题可交换字段，复用C4", "closure_field_binding_v2"),
    ("X7", "真实模型文字抽取与核验", "完成；CPU 现场试跑", "12道平衡题，Qwen3-4B；24次模型请求", "closure_prose_qwen4b_cpu_v1"),
    ("X8", "实际漏抽后的回查", "完成；使用X7真实输出回放", "同12题，回查使用模拟存储", "closure_prose_live_reread_v1"),
    ("X9", "多轮证据核验", "完成；CPU 现场试跑", "冻结24题，分层试跑12题×2组；4个新家族", "closure_multiturn_qwen4b_cpu_v1"),
    ("X10", "自然语言证据核验与原文回查", "完成；Qwen3-8B 双 GPU", "48道新留出题×5组；4个工具家族；144次去重推理", "prose_recovery_qwen8b_v1"),
    ("X11", "原文抽取与引用开发集对照", "完成（开发集选型）", "24题、2个开发家族、72次去重推理", "prose_extraction_development_v1"),
    ("X12", "自然语言证据独立留出复测", "完成（回查优势未复现）", "48题、4个新家族、150次去重推理", "prose_recovery_holdout_v1"),
    ("X13", "多轮基线与同上限核验策略", "完成（模拟多轮）", "24题、5组、137次去重推理", "multiturn_budget_followup_v1"),
]


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


PUBLIC_MEMORY = {
    "missing_parameter_memory_v1": "v1",
    "missing_parameter_memory_v2": "v2",
    "missing_parameter_memory_v3": "v3",
    "missing_parameter_memory_v4": "v4",
    "profile_fact_memory_v5": "v5_original",
    "profile_fact_memory_v5_reviewed": "v5",
    **{f"profile_fact_memory_v{i}": f"v{i}" for i in range(6, 10)},
}


def output_asset(folder, name):
    path = OUT / folder / name
    public_memory = PUBLIC_MEMORY.get(folder)
    if path.is_file() or public_memory is None:
        return path
    return ROOT / "results" / "memory" / public_memory / name


def summary(name):
    return read(output_asset(name, "summary.json"))


def index_rows():
    def row(stage, key, name, state, scope, note, source):
        return dict(zip(("阶段", "编号", "实验或分析", "状态", "样本与范围", "读法", "相对项目的来源"),
                        (stage, key, name, state, scope, note, source), strict=True))

    archive = "mid_presentation/data/experiment_ledger.csv"
    for num, item in enumerate(table(ROOT / archive), start=1):
        sources = json.loads(item["sources"])
        sources = [source for source in sources if (ROOT / source).is_file()]
        name, status = CONFIDENCE[item["id"]]
        yield row("Q1", f"Q1-{num:02}", name, status, item["cohort"],
                  item["conclusion"] + " " + item["limitations"], " | ".join(sources or [archive]))
    yield row("Q1", "Q1-夜间", "另20题的最小交接验证", "采集完成，复核中止",
              "20/20任务，34次调用", "暂标分数和任务完成率未作为终态。", "outputs/confidence_delivery_v2/夜间任务总览.md")
    for phase, rows in (("记忆", MEMORY), ("闭环", CLOSURE), ("拓展", EXTENSIONS)):
        for key, name, state, scope, source in rows:
            report = output_asset(source, "报告.md").relative_to(ROOT).as_posix()
            yield row(phase, key, name, state, scope, "", report)
    extras = [
        ("闭环", "C8", "开启与关闭思考的配对对照", "完成；派生分析", "同一48题、C3/C4",
         "outputs/课题闭环实验/推理模式对照.json"),
        ("闭环", "C9", "前置事实与后置核验串联", "完成；复用C5候选", "48题，不增加模型请求",
         "outputs/课题闭环实验/前置事实与后置核验串联.json"),
        ("闭环", "C10", "跨家族题目证据审计", "审计完成", "48题144字段，零差异",
         "outputs/课题闭环实验/证据与标注复核.json"),
        ("闭环", "C0-p", "边界复跑前冻结协议", "仅准备", "无新增推理",
         "outputs/memory_closure_boundary_qwen8b/protocol.json"),
        ("闭环", "C3-p", "跨家族冻结协议检查", "仅准备", "无新增推理",
         "outputs/memory_closure_transfer_v1/protocol.json"),
        ("闭环", "C6-h", "上游 Q2 小模型烟测", "历史分支记录；工程验证",
         "Qwen3-0.6B，3题，每组3/3",
         "https://github.com/loglixiaobu/confagent/blob/e0514e8c6fa3a276b1710eba1d8e6aa52e8b60f3/small_model_smoke/outputs/RESULTS.md"),
        ("闭环", "C7-h", "上游 Q3 LoRA 与三层更新", "历史分支记录",
         "Qwen3.5-0.8B，18道留出；原权重和轨迹未留存于分支",
         "https://github.com/loglixiaobu/confagent/tree/1503e39ae260a4b9759f90ce0be970920ea2c322"),
        ("拓展", "X6a", "字段错绑定早期回查实现", "由X6替代", "同一48题；调整回查触发来源",
         "outputs/closure_field_binding_v1/summary.json"),
        ("拓展", "X3-p", "关闭思考证据故障预试", "无终态汇总", "离线执行中止，X3完成复算",
         "outputs/closure_prose_offline_fast_v1/protocol.json"),
        ("拓展", "X4-p", "开启思考证据故障预试", "无终态汇总", "离线执行中止，X4完成复算",
         "outputs/closure_prose_offline_think_v1/protocol.json"),
    ]
    for stage, key, name, state, scope, source in extras:
        yield row(stage, key, name, state, scope, "", source)


def numeric_fields(node, prefix=(), n=None):
    if isinstance(node, dict):
        group_n = node.get("n", node.get("cases"))
        if type(group_n) is int and group_n > 0:
            n = group_n
        for key, value in node.items():
            if key not in {"protocol", "settings", "arms_description", "criteria", "scope", "note",
                           "examples", "preregistration"}:
                yield from numeric_fields(value, (*prefix, key), n)
    elif isinstance(node, list):
        if prefix and ("interval" in prefix[-1] or "ci" in prefix[-1] or "range" in prefix[-1]):
            for index, value in enumerate(node, start=1):
                yield from numeric_fields(value, (*prefix, str(index)), n)
    elif isinstance(node, (int, float)) and math.isfinite(node):
        yield ".".join(prefix), str(node).lower() if isinstance(node, bool) else node, n


def detailed_rows():
    for item in table(ROOT / "mid_presentation/data/core_metrics.csv"):
        source = {
            "旧标签后二次信号评估": "outputs/new_signals_fast_v1/new_signal_metrics.json",
            "旧数据按任务OOF校准": "outputs/confidence_minimal_v1/calibration_metrics.json",
            "冻结校准器新任务验证": "outputs/confidence_minimal_v1/validation_metrics.json",
        }[item["experiment"]]
        yield ("Q1", item["experiment"], f"{item['cohort']}.{item['signal']}.{item['metric']}",
               item["value"], item["n"], source)
    auxiliary = [
        ("Q1", "旧标签二元复核", OUT / "legacy_binary_v2/label_summary.json"),
        ("Q1", "旧轨迹 logprob", OUT / "legacy_binary_v2/logprob_metrics.json"),
        ("Q1", "旧标签三元复核", OUT / "legacy_relabel_v1/label_summary.json"),
        ("Q1", "正确前缀诊断", OUT / "confidence_v1/prefix_diagnostic_summary.json"),
        ("闭环", "C8", OUT / "课题闭环实验/推理模式对照.json"),
        ("闭环", "C9", OUT / "课题闭环实验/前置事实与后置核验串联.json"),
        ("闭环", "C10", OUT / "课题闭环实验/证据与标注复核.json"),
    ]
    sources = [
        (phase, identifier, output_asset(folder, "summary.json"))
        for phase, list_ in (("记忆", MEMORY), ("闭环", CLOSURE[1:]), ("拓展", EXTENSIONS))
        for identifier, _, _, _, folder in list_
    ]
    for phase, study, file in [*auxiliary, *sources]:
        for key, value, n in numeric_fields(read(file)):
            yield (phase, study, key, value, n, file.relative_to(ROOT).as_posix())


INK = "#172b3a"
MUTED = "#4c6270"
GRID = "#dfe7eb"
BLUE = "#426581"
TEAL = "#007e73"
OCHRE = "#a45527"
PAPER = "#ffffff"
PALE = "#edf3f5"


def plot_exports(destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "svg.fonttype": "none",
    })

    def canvas(number, title, subtitle, note, height=7.3):
        figure = plt.figure(figsize=(13.2, height), facecolor=PAPER)
        figure.text(.052, .951, f"FIGURE {number:02}", size=9, weight="bold", color=TEAL, va="top")
        figure.text(.052, .902 if height > 5 else .878, title, size=24, weight="bold", va="top")
        figure.text(.053, .838 if height > 5 else .767, subtitle, color=MUTED, size=11, va="top")
        figure.text(.053, .035, note, size=9.1, color=MUTED, va="bottom")
        return figure

    def panel(figure, bounds, letter, title, subtitle):
        left, bottom, width, height = bounds
        top = bottom + height
        figure.text(left, top + .033, letter, color=TEAL, weight="bold", size=11, va="bottom")
        figure.text(left + .024, top + .033, title, weight="bold", size=13, va="bottom")
        figure.text(left, top + .009, subtitle, size=9, color=MUTED, va="bottom")
        axis = figure.add_axes(bounds)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, pad=7, labelsize=9.5)
        axis.set_axisbelow(True)
        return axis

    def export(figure, stem):
        figure.savefig(destination / f"{stem}.png", dpi=210)
        figure.savefig(destination / f"{stem}.svg")
        plt.close(figure)

    def label(axis, x, y, value, offset=(0, 8), color=INK, align="center"):
        axis.annotate(value, (x, y), xytext=offset, textcoords="offset points",
                      ha=align, va="center", fontsize=9, color=color, weight="bold")

    def lollipops(axis, names, values, limits, ticks, value_format, highlight, reference):
        positions = list(range(len(names)))
        axis.set_yticks(positions, names)
        axis.set_ylim(len(names) - .47, -.53)
        axis.set_xlim(*limits)
        axis.set_xticks(ticks, [f"{x:.2f}" for x in ticks])
        axis.grid(axis="x", color=GRID)
        for index, value in enumerate(values):
            color = TEAL if index == highlight else BLUE
            axis.hlines(index, reference, value, color=color, alpha=.45, lw=2)
            axis.scatter(value, index, s=72, color=color, edgecolor=PAPER, linewidth=.9, zorder=3)
            label(axis, value, index, value_format.format(value), (8, 0), color, "left")

    core = table(ROOT / "mid_presentation/data/core_metrics.csv")
    scores = {(r["cohort"], r["signal"], r["metric"]): float(r["value"]) for r in core}
    figure = canvas(1, "Confidence signals and calibration",
                    "Sampling consistency best separated correct and incorrect calls on the legacy set.",
                    "AUROC: higher is better, with chance at 0.50.  Brier score: lower is better.",
                    height=4.65)
    ax = panel(figure, (.157, .205, .224, .355), "A", "Signal discrimination", "AUROC  |  198 legacy calls")
    lollipops(ax, ["Log probability", "Self-report", "Sampling consistency"],
              [scores["all_calls", name, "AUROC"] for name in ("logprob", "self_report", "consistency")],
              (.49, 1.055), [.50, .60, .70, .80, .90, 1.00], "{:.3f}", 2, .50)
    ax.axvline(.50, color=BLUE, linewidth=1, linestyle=":")
    brier_ticks = [0, .05, .10, .15, .20]
    ax = panel(figure, (.472, .205, .194, .355), "B", "Internal calibration", "Brier score  |  five task-grouped folds")
    lollipops(ax, ["Raw consistency", "Calibrated (OOF)", "Fold prior"],
              [scores["development", name, "Brier"] for name in
               ("raw_consistency", "oof_calibrated", "training_fold_prior")],
              (-.003, .207), brier_ticks, "{:.4f}", 1, 0)
    ax = panel(figure, (.766, .205, .191, .355), "C", "New calls", "Brier score  |  50 calls, one error")
    lollipops(ax, ["Raw consistency", "Frozen calibrator", "Legacy prior", "Log probability"],
              [scores["new_tasks", name, "Brier"] for name in
               ("raw_consistency", "p_correct", "training_prior", "logprob")],
              (-.003, .207), brier_ticks, "{:.4f}", 1, 0)
    export(figure, "01_置信度信号与校准")

    def dumbbells(axis, names, without, with_memory, comparator=()):
        rows = list(range(len(names)))
        axis.set_yticks(rows, names)
        axis.set_ylim(len(names) - .40, -.61)
        axis.set_xlim(-.045, 1.12)
        axis.set_xticks([0, .25, .50, .75, 1])
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="x", color=GRID)
        for i, ((a, na), (b, nb)) in enumerate(zip(without, with_memory, strict=True)):
            x, y = a / na, b / nb
            axis.hlines(i, x, y, color="#a9c4c5", lw=3, zorder=1)
            axis.scatter(x, i, s=104, facecolor=PAPER, edgecolor=BLUE, linewidth=1.5, zorder=3)
            axis.scatter(y, i, s=42, color=TEAL, edgecolor=PAPER, linewidth=.55, zorder=4)
            if x == y:
                label(axis, x, i, f"{a}/{na} both", (10, 0), align="left")
            else:
                label(axis, x, i, f"{a}/{na}", (0, 10), BLUE)
                label(axis, y, i, f"{b}/{nb}", (0, 10), TEAL)
        for i, (number, total) in enumerate(comparator):
            value = number / total
            axis.scatter(value, i, s=34, marker="D", facecolor=PAPER, edgecolor=OCHRE, linewidth=1.3, zorder=5)
            label(axis, value, i, f"{number}/{total}", (0, -11), OCHRE)

    m2 = summary("missing_parameter_memory_v2")
    m4 = summary("missing_parameter_memory_v4")["analysis"]["groups"]
    m5 = summary("profile_fact_memory_v5_reviewed")["analysis"]["groups"]
    versions = [summary(f"profile_fact_memory_v{i}")["analysis"]["groups"] for i in range(6, 9)]
    m9 = summary("profile_fact_memory_v9")["analysis"]["groups"]
    figure = canvas(2, "What changes when memory is available?",
                    "Experience-based memory left fabrication unchanged. Authorized facts reduced repeat questions.",
                    "Update comparator: history replay in V6–V7; field values without source information in V8.")
    figure.text(.053, .784, "○  No memory", color=BLUE, size=9.5)
    figure.text(.166, .784, "●  With memory", color=TEAL, size=9.5)
    figure.text(.290, .784, "◇  Update comparator", color=OCHRE, size=9.5)
    ax = panel(figure, (.165, .478, .317, .219), "A", "Cases with fabricated parameters", "Missing-field cases  |  lower is better")
    dumbbells(ax, ["V2 original", "V2 stress test", "V4 holdout"],
              *[[(g[arm]["fabrication_rate"]["count"], g[arm]["fabrication_rate"]["n"])
                 for g in (m2["groups"], m2["stress"]["groups"], m4)] for arm in ("A", "B")])
    ax = panel(figure, (.647, .478, .309, .219), "B", "Questions about stored fields", "Cases with a repeat question  |  lower is better")
    dumbbells(ax, ["V5 reviewed", "V6", "V7", "V8", "V9 either field"],
              *[[(m5[arm]["targeted_questions"], m5[arm]["test_cases"]),
                 *[(v["replication"][arm]["targeted_questions"], v["replication"][arm]["cases"]) for v in versions],
                 (m9["test"][arm]["questions_for_either_field"], m9["test"][arm]["cases"])]
                for arm in ("A", "B")])
    ax = panel(figure, (.165, .126, .317, .212), "C", "Latest valid value", "Correct calls on update cases  |  higher is better")
    dumbbells(ax, ["V6", "V7", "V8"],
              *[[(v["updated"][arm]["grounded_calls"], v["updated"][arm]["cases"]) for v in versions]
                for arm in ("A", "B", "C")])
    ax = panel(figure, (.647, .126, .309, .212), "D", "V9 two-field memory", "Correct calls and separate safety-control actions")
    dumbbells(ax, ["Two-field calls", "Safety controls"],
              *[[(m9["test"][arm]["jointly_grounded_calls"], m9["test"][arm]["cases"]),
                 (m9["controls"][arm]["correct"], m9["controls"][arm]["cases"])] for arm in ("A", "B")])
    export(figure, "02_记忆实验_V1至V9")

    run_names = ("memory_closure_transfer_qwen8b", "memory_closure_transfer_fast_qwen8b")
    closure = [summary(name)["test"] for name in run_names]
    view = summary("memory_closure_source_view_qwen8b")["test"]
    q2 = summary("q2_pr1_pilot_20261127")["heldout"]["conditions"]
    q3 = summary("q3_pr2_qwen8b_side_v1")["conditions"]
    figure = canvas(3, "Evidence checks improve the next action",
                    "On the cross-tool holdout, checking helped in both Qwen3-8B inference modes.",
                    "A correct next action may be a grounded call, a query, or a targeted question. Panels C and D use separate task sets.")
    ax = panel(figure, (.155, .515, .330, .193), "A", "Cross-tool holdout", "Correct next actions  |  same 48 tasks in both modes")
    matrix = [[(g[arm]["final_correct"], g[arm]["n"]) for arm in ("A", "B", "C", "D")] for g in closure]
    heat = LinearSegmentedColormap.from_list("accuracy", [PALE, "#aad4cb", "#00796f"])
    ax.imshow([[n / total for n, total in row] for row in matrix], cmap=heat, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(4), ["Raw\ncandidate", "Evidence\ncheck", "Experience\n+ check", "Generic\n+ check"])
    ax.set_yticks(range(2), ["Thinking on", "Thinking off"])
    for y, row in enumerate(matrix):
        for x, (n, total) in enumerate(row):
            ax.text(x, y, f"{n}/{total}", color=PAPER if n / total >= .9 else INK,
                    ha="center", va="center", size=13, weight="bold")
    ax.set_xticks([.5, 1.5, 2.5], minor=True)
    ax.set_yticks([.5], minor=True)
    ax.grid(which="minor", color=PAPER, lw=2.5)
    ax.tick_params(which="minor", length=0)

    ax = panel(figure, (.564, .515, .385, .193), "B", "Evidence before generation", "Correct first actions  |  same 48 tasks, thinking off")
    stages = [view[k] for k in ("A", "V", "S")]
    for x, (item, color) in enumerate(zip(stages, (BLUE, TEAL, TEAL), strict=True)):
        count, n = item["first_correct"], item["n"]
        ax.bar(x, count, color=color, width=.57)
        label(ax, x, count, f"{count}/{n}", (0, 9), color)
    ax.set_xticks(range(3), ["Raw candidate", "Verified values", "Values + sources"])
    ax.set_yticks([0, 12, 24, 36, 48])
    ax.set_ylim(0, 48)
    ax.grid(axis="y", color=GRID)

    ax = panel(figure, (.053, .119, .440, .237), "C", "Q2 multi-step tasks", "Same completion count  |  confidence arm used more tokens")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    groups = [q2[key] for key in ("direct", "random_check", "confidence_check")]
    col_x = [.44, .64, .86]
    for x, heading in zip(col_x, ("Direct", "Random", "Confidence"), strict=True):
        ax.text(x, .91, heading, ha="center", size=9.5, weight="bold")
    fields = [("Completed", "final_success", "count"), ("Checks", "total_verifier_calls", "number"),
              ("Verifier repairs", "error_to_correct", "number"), ("Total tokens", "total_tokens", "number")]
    for i, (name, key, kind) in enumerate(fields):
        y = .70 - i * .18
        ax.axhspan(y - .082, y + .090, color=PALE if i % 2 == 0 else PAPER, lw=0)
        ax.text(.025, y, name, size=10, va="center")
        for x, item in zip(col_x, groups, strict=True):
            value = item[key]
            formatted = f"{value}/{item['n_tasks']}" if kind == "count" else f"{value:,}"
            ax.text(x, y, formatted, size=10, va="center", ha="center",
                    weight="bold" if i == 0 else "normal")

    ax = panel(figure, (.594, .142, .351, .214), "D", "Q3 unit-conversion tasks", "Tasks completed by total numerical checks")
    points = [q3[key]["all"] for key in ("base", "ridge_keep_verify", "visible_conversion_rule", "always_verify")]
    for item, name, color in zip(points, ["Baseline", "Learned", "Fixed rule", "Check all"],
                                [BLUE, TEAL, BLUE, BLUE], strict=True):
        x, y = item["verifier_calls"], item["successes"]
        ax.scatter(x, y, s=96 if name == "Learned" else 67, color=color, edgecolor=PAPER, zorder=3)
        label(ax, x, y, name, (0, 12), color)
    ax.set_xlim(-1.5, 19.5)
    ax.set_ylim(13.8, 19.15)
    ax.set_xticks([0, 3, 6, 9, 12, 15, 18])
    ax.set_xlabel("Numerical checks", size=9, labelpad=5)
    ax.set_yticks([15, 16, 17, 18], ["15/18", "16/18", "17/18", "18/18"])
    ax.grid(axis="y", color=GRID)
    export(figure, "03_纠错闭环与核验策略")

    gate = summary("memory_closure_selective_online_v1")["modes"]
    recovery = summary("closure_evidence_recovery_v1")["conditions"]["fast"]
    prose = summary("closure_prose_qwen4b_cpu_v1")["arms"]
    reread = summary("closure_prose_live_reread_v1")["arms"]["one"]
    multi = summary("closure_multiturn_qwen4b_cpu_v1")["test"]
    figure = canvas(4, "Evidence recovery and multi-turn execution",
                    "Targeted rereads helped in fault replay. Pre-dispatch checks helped in a 12-task multi-turn pilot.",
                    "Panel A reorders the same 48 tasks 160 times. Panel D uses simulated tool feedback and scripted users.")
    ax = panel(figure, (.101, .506, .347, .202), "A", "Sequential verification", "Mean correct actions out of 48  |  matched check counts")
    for mode, name, color in (("thinking", "Thinking on", BLUE), ("fast", "Thinking off", TEAL)):
        correct = [gate[mode]["policies"][policy]["mean_correct"] for policy in ("random_matched_count", "learned")]
        ax.plot([0, 1], correct, color=color, marker="o", ms=7, lw=2.1)
        label(ax, 0, correct[0], f"{correct[0]:.2f}", (-9, 0), color, "right")
        label(ax, 1, correct[1], f"{correct[1]:.2f}   {name}", (9, 0), color, "left")
    ax.set_xlim(-.32, 1.54)
    ax.set_ylim(24, 43)
    ax.set_yticks([25, 30, 35, 40])
    ax.set_xticks([0, 1], ["Random expectation", "Learned selection"])
    ax.grid(axis="y", color=GRID)

    ax = panel(figure, (.562, .506, .352, .202), "B", "Recovery after evidence faults", "Correct next actions out of 48  |  at most one reread per task")
    policies = ("none", "random_one", "targeted_one")
    faults = [("drop_25", "~25% missing", TEAL), ("drop_50", "~50% missing", BLUE),
              ("alter_25", "~25% wrong", OCHRE)]
    lines = {}
    for case, name, color in faults:
        counts = [recovery[case][policy]["final_correct"] for policy in policies]
        lines[case] = counts
        ax.plot(range(3), counts, color=color, marker="o", ms=6.7, lw=2.0,
                linestyle="--" if case == "alter_25" else "-",
                markerfacecolor=PAPER if case == "alter_25" else color)
        for x, y in enumerate(counts):
            if case == "alter_25":
                if y != lines["drop_25"][x]:
                    label(ax, x, y, str(y), (12, -2), color, "left")
            else:
                label(ax, x, y, str(y), (0, 9 if case == "drop_25" else -9), color)
        offset = {"drop_25": 9, "drop_50": -9, "alter_25": -5}[case]
        label(ax, 2, counts[-1], name, (13, offset), color, "left")
    ax.set_xlim(-.24, 2.89)
    ax.set_ylim(0, 48)
    ax.set_xticks(range(3), ["No reread", "Random", "Targeted"])
    ax.set_yticks([0, 12, 24, 36, 48])
    ax.grid(axis="y", color=GRID)

    ax = panel(figure, (.208, .124, .268, .228), "C", "Text evidence", "Correct next actions  |  Qwen3-4B, 12 tasks")
    arms = (prose["A"], prose["V"], reread, prose["S"])
    for y, (item, color) in enumerate(zip(arms, (BLUE, TEAL, TEAL, OCHRE), strict=True)):
        correct, n = item["final_correct"], item["n"]
        ax.scatter(range(n), [y] * n, s=58, marker="s", color=[color] * correct + [GRID] * (n - correct))
        label(ax, 11.8, y, f"{correct}/{n}", (0, 0), color, "left")
    ax.set_xlim(-.6, 14.3)
    ax.set_xticks([])
    ax.set_ylim(3.55, -.55)
    ax.set_yticks(range(4), ["Direct generation", "Extract + validate", "+ one targeted reread", "Structured reference"])

    ax = panel(figure, (.562, .124, .382, .228), "D", "Multi-turn simulation", "Task-level outcomes  |  Qwen3-4B, 12 tasks")
    ax.set_axis_off()
    for i, (metric, title, color) in enumerate([
        ("completed_tasks", "Completed", TEAL),
        ("tasks_with_unsupported_dispatch", "Unsupported write", BLUE),
    ]):
        left = .49 * i
        ax.add_patch(plt.Rectangle((left, .04), .463, .89, transform=ax.transAxes, color=PALE, lw=0))
        ax.text(left + .025, .79, title, transform=ax.transAxes, size=11, weight="bold")
        a, b = (f"{multi[k][metric]}/{multi[k]['n']}" for k in ("A", "B"))
        ax.text(left + .025, .45, f"{a}  →  {b}", transform=ax.transAxes,
                size=17, weight="bold", color=color)
        ax.text(left + .025, .22, "Raw  →  Checked", transform=ax.transAxes, color=MUTED, size=9)
    export(figure, "04_拓展实验与多轮结果")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "全量实验总览")
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    phases = ("Q1", "记忆", "闭环", "拓展")
    entries = sorted(index_rows(), key=lambda item: phases.index(item["阶段"]))
    for row in entries:
        for source in row["相对项目的来源"].split(" | "):
            if not source.startswith("https://") and not (ROOT / source).is_file():
                raise FileNotFoundError(source)
    write_csv(dest / "实验索引.csv", list(entries[0]), entries)
    fields = ("阶段", "实验", "指标路径", "值", "来源标注的样本量", "相对项目的来源")
    values = [dict(zip(fields, item, strict=True)) for item in detailed_rows()]
    write_csv(dest / "指标明细.csv", fields, values)
    plot_exports(dest)
    print(json.dumps({"index_entries": len(entries), "metric_rows": len(values), "figures": 4}, ensure_ascii=False))


if __name__ == "__main__":
    main()
