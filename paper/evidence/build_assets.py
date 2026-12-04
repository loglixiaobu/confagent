"""Render the manuscript's numerical tables and figure from the released runs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1] / "outputs"
GENERATED = HERE / "generated"
STAGES = {
    "X10": "prose_recovery_qwen8b_v1",
    "X11": "prose_extraction_development_v1",
    "X12": "prose_recovery_holdout_v1",
    "X13": "multiturn_budget_followup_v1",
}


def write_table(name, columns, headings, rows):
    end_row = r" \\"
    lines = [r"\begin{tabular}{@{}" + columns + r"@{}}", r"\toprule",
             " & ".join(headings) + end_row, r"\midrule"]
    for row in rows:
        if isinstance(row, str):
            lines.append(row)
        else:
            lines.append(" & ".join(map(str, row)) + end_row)
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GENERATED / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def development_table(stage):
    labels = {"C": "Prompt", "J": "Schema", "R": "Schema + repair"}
    rows = []
    for arm, label in labels.items():
        d = stage["arms"][arm]
        rows.append([label, d["initial_extraction_status"]["ok"], d["correct"],
                     d["redundant"], d["citation_repairs"]])
    write_table("development", "lrrrr", ["Extractor", "Parsed", "Correct", "Re-ask", "Repairs"], rows)


def paired_table(stages):
    groups = [
        ("X10", stages["X10"]["paired"], {"C_vs_B": "Field vs. source", "E_vs_D": "Target vs. random"}),
        ("X12", stages["X12"]["paired"], {"E_vs_D": "Target vs. random", "E_vs_A": "Target vs. direct"}),
        ("X13", stages["X13"]["baseline"]["paired_task_success"], {"B_vs_A": "All vs. direct"}),
        ("X13", stages["X13"]["budget"]["paired_task_success"], {"F_vs_D": "Rules vs. random", "P_vs_F": "Score vs. rules"}),
    ]
    rows = []
    for stage, paired, labels in groups:
        for key, label in labels.items():
            p = paired[key]
            rows.append([stage, label, p["wins"], p["losses"], p["ties"], f'{p["two_sided_exact_p"]:.3g}'])
    write_table("paired", "llrrrr", ["Set", "Comparison", "W", "L", "T", "$p$"], rows)


def multiturn_table(stage):
    rows = []
    for phase, labels in [
        ("baseline", {"A": "Direct", "B": "Check every call"}),
        ("budget", {"D": "Random", "F": "Fixed rules", "P": "Token confidence"}),
    ]:
        if rows:
            rows.append(r"\midrule")
        for arm, label in labels.items():
            d = stage[phase]["arms"][arm]
            rows.append([label, f'{d["completed_tasks"]}/{d["n"]}',
                         f'{d["tasks_with_unsupported_dispatch"]}/{d["n"]}',
                         d["checks"], d["reads"], d["repeat_calls"], d["requests"],
                         f'{d["total_tokens"]:,}'])
    write_table("episodes", "lrrrrrrr", ["Policy", "Complete", "Unsupported", "Checks",
                                       "Lookups", "Repeat calls", "Requests", "Tokens"], rows)


def cost_table(stages):
    rows = []
    for stage, d in stages.items():
        usage = d["actual"]
        rows.append([stage, usage["requests"], f'{usage["tokens"]:,}'])
    rows.extend([r"\midrule", ["Total", sum(d["actual"]["requests"] for d in stages.values()),
                              f'{sum(d["actual"]["tokens"] for d in stages.values()):,}']])
    write_table("inference", "lrr", ["Stage", "Requests", "Tokens"], rows)


def prose_figure(stages):
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 10, "pdf.fonttype": 42})
    arms = [("A", "Direct"), ("B", "Source check"), ("C", "Field check"),
            ("D", "+ random read"), ("E", "+ targeted read")]
    series = [("X10", "#175779", "o", -0.15), ("X12", "#963E1B", "D", 0.15)]
    fig, axes = plt.subplots(1, 2, figsize=(6.25, 2.48), sharey=True)
    fig.subplots_adjust(left=.17, right=.97, top=.79, bottom=.13, wspace=.25)
    for ax, (metric, title) in zip(axes, [("correct", "(a) Correct next action"),
                                         ("unsupported", "(b) Unsupported dispatch")]):
        for stage, color, marker, offset in series:
            for y, (arm, _) in enumerate(arms):
                if arm not in stages[stage]["arms"]:
                    continue
                x = stages[stage]["arms"][arm][metric]
                ax.plot(x, y + offset, marker=marker, markersize=4.5, linestyle="none",
                        markeredgecolor=color, markerfacecolor=color if stage == "X10" else "white")
                ax.annotate(str(x), (x, y + offset), (5, 0), textcoords="offset points",
                            va="center", color=color, fontsize=9.5)
        ax.set(xlim=(-2, 49), xticks=[0, 12, 24, 36, 48], ylim=(4.48, -.48))
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="x", color=".85", linewidth=.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, pad=3)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(".7")
    axes[0].set_yticks(range(len(arms)), [label for _, label in arms])
    handles = [Line2D([], [], linestyle="none", marker=m, markersize=5, markeredgecolor=c,
                      markerfacecolor=c if s == "X10" else "white")
               for s, c, m, _ in series]
    fig.legend(handles, ["X10 original test", "X12 new-family test"], ncol=2,
               loc="upper center", bbox_to_anchor=(.55, 1.025), frameon=False,
               handletextpad=.12, columnspacing=2)
    fig.savefig(GENERATED / "prose-transfer.pdf",
                metadata={"Title": "Single-step decisions on the original and new tool families",
                          "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    GENERATED.mkdir(exist_ok=True)
    stages = {stage: json.loads((OUTPUTS / folder / "summary.json").read_text(encoding="utf-8"))
              for stage, folder in STAGES.items()}
    development_table(stages["X11"])
    paired_table(stages)
    multiturn_table(stages["X13"])
    cost_table(stages)
    prose_figure(stages)
