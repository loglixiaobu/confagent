"""Prepare a shareable summary by projecting the completed held-out results."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

pilot, target, q2_source = (Path(value) for value in sys.argv[1:])
sys.path.insert(0, str(q2_source / "code"))
from analyze_verification import _auroc, _ece

policies = ("direct", "random_check", "confidence_check")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score_summary(steps):
    tried = [step for step in steps if step.get("confidence_result")]
    scored = [(step["candidate_matched_gold"], step["confidence_result"]["p_correct"])
              for step in tried if step["confidence_result"]["p_correct"] is not None
              and step.get("candidate_matched_gold") is not None]
    labels = [int(correct) for correct, _ in scored]
    scores = [score for _, score in scored]
    n = len(scored)
    enough = n >= 10
    old_prior = 158 / 198
    return {
        "eligible_steps": sum(bool(step["selection_eligible"]) for step in steps),
        "attempted_steps": len(tried),
        "nonmissing_steps": sum(step["confidence_result"]["p_correct"] is not None for step in tried),
        "scored_and_replay_labeled": n,
        "positive_labels": sum(labels),
        "negative_labels": n - sum(labels),
        "brier": (sum((label - score) ** 2 for label, score in zip(labels, scores)) / n) if enough else None,
        "brier_constant_development_prior": (sum((label - old_prior) ** 2 for label in labels) / n) if enough else None,
        "ece_10": _ece(labels, scores) if enough else None,
        "auroc": _auroc(labels, scores) if enough and min(sum(labels), n - sum(labels)) >= 2 else None,
    }


def summarize(cohort):
    run = pilot / "results" / cohort
    manifest = read(pilot / cohort / "manifest.json")
    expected = {row["task_id"] for row in manifest["tasks"]}
    analyzed = read(run / "analysis.json")
    result = {}
    eligible_first = {}
    for policy in policies:
        cond_key = next(k for k in analyzed["conditions"] if k.startswith(f"{policy}|"))
        metrics = {k:v for k, v in analyzed["conditions"][cond_key].items()
                   if "confidence" not in k}
        path = run / f"{policy}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        stop_reasons = Counter(row["config"]["stop_reason"] for row in rows)
        assert len(rows) == len(expected) and {row["task_id"] for row in rows} == expected
        assert all(not reason.startswith("model_error:") for reason in stop_reasons)
        assert all(row["config"]["task_manifest"] == manifest["manifest_id"] for row in rows)
        assert all(row["seed"] == 0 for row in rows)
        summary = read(path.with_suffix(".jsonl.summary.json"))
        assert summary["complete"] and summary["completed_tasks"] == len(expected)
        steps = [step for row in rows for step in row["steps"]]
        by_task = {row["task_id"]: [(step["candidate_action"], step.get("candidate_matched_gold"))
                                   for step in row["steps"] if step["selection_eligible"]]
                   for row in rows}
        assert all(len(candidates) <= 1 for candidates in by_task.values())
        eligible_first[policy] = by_task
        result[policy] = {
            **metrics,
            "final_success": sum(row["final_success"] for row in rows),
            "replay_success": sum(row["replay_success"] for row in rows),
            "stop_reasons": dict(sorted(stop_reasons.items())),
            "frozen_scores": score_summary(steps),
            "total_model_calls": summary["total_model_calls"],
            "total_signal_calls": summary["total_signal_calls"],
            "total_verifier_calls": summary["total_verifier_calls"],
            "total_tokens": sum(row["total_tokens"] for row in rows),
            "elapsed_seconds": summary["elapsed_seconds"],
            "elapsed_seconds_includes_interrupted_attempts": summary.get("elapsed_seconds_includes_interrupted_attempts", True),
            "checkpoint_dispatches": summary.get("checkpoint_dispatches", 1),
            "discarded_model_error_rows": summary.get("discarded_model_error_rows", 0),
        }
    comparison = read(run / "paired_confidence_vs_random.json")
    assert comparison["complete_pairing"] and comparison["n_paired"] == len(expected)
    comparable = [task_id for task_id in expected if eligible_first["random_check"][task_id]
                  and eligible_first["confidence_check"][task_id]]
    identical = sum(eligible_first["random_check"][task_id] == eligible_first["confidence_check"][task_id]
                    for task_id in comparable)
    return {
        "manifest_id": manifest["manifest_id"],
        "conditions": result,
        "paired_against_direct": {key.split("|", 1)[0]: v for key, v in analyzed["paired_against_first"].items()},
        "paired_confidence_vs_random": comparison,
        "score_pair_candidate_and_label_overlap": {"comparable": len(comparable), "identical": identical},
        "verified_correction_candidate_count": len((run / "verified_correction_candidates.jsonl").read_text(encoding="utf-8").splitlines()),
    }


def percent(value):
    return "0.0 个百分点" if value == 0 else f"{100 * value:+.1f} 个百分点"


prereg = read(pilot / "preregistration.json")
development, heldout = (summarize(cohort) for cohort in ("development", "heldout"))
target.mkdir(parents=True, exist_ok=False)
payload = {"status": "completed", "preregistration": prereg, "development": development, "heldout": heldout}

rows = "\n".join(
    f"| `{policy}` | {row['final_success']}/{row['n_tasks']} | {row['verified_steps']} | "
    f"{row['available_verifications']} | {row['error_to_correct']} | {row['correct_to_error']} | "
    f"{row['total_signal_calls']} | {row['total_verifier_calls']} | {row['total_tokens']:,} | "
    f"{row['elapsed_seconds'] / 60:.1f} |"
    for policy, row in heldout["conditions"].items()
)
score_rows = "\n".join(
    f"| `{policy}` | {score['nonmissing_steps']}/{score['attempted_steps']} | "
    f"{score['positive_labels']}/{score['negative_labels']} | "
    + " | ".join(f"{score[key]:.3f}" if score[key] is not None else "—"
                 for key in ("brier", "brier_constant_development_prior", "ece_10", "auroc")) + " |"
    for policy, row in heldout["conditions"].items() if policy != "direct"
    for score in (row["frozen_scores"],)
)
comparison = heldout["paired_confidence_vs_random"]
ci = ", ".join(percent(v) for v in comparison["bootstrap_95ci"])
identity = heldout["score_pair_candidate_and_label_overlap"]
timing = "运行时间包含共享推理服务与温控等待。"
if not all(row["elapsed_seconds_includes_interrupted_attempts"] for row in heldout["conditions"].values()):
    timing += "扩容时保留了已完成的轨迹，表中的时间仅累计正常退出的批次。"
report = f"""# Q2 自主验证与纠错服务器试跑

使用 PR #1 的固定提交 `{prereg['source_commit'][:7]}` 和 Qwen3-8B。先在 4 道历史任务上检查流程，再在 18 道 API-Bank 多步留出题上比较三组。留出题取自已记录的 API-Bank 训练集响应，排除 Q1 旧任务、外部验证任务及近重复题。所有题目和评分规则在推理前固定。每题使用同一模型、工具及随机种子。核验组共用检查器，每题均有三次一致性评分和至多一次检查请求的预算。

| 留出条件 | 完成任务 | 触发核验 | 可用核验 | 错改对 | 对改错 | 评分请求 | 核验请求 | 总 token | 运行分钟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{rows}

置信度组相对随机组的配对完成率差为 {percent(comparison['success_delta'])}，bootstrap 95% 区间 [{ci}]，胜／负／平为 {comparison['wins']}/{comparison['losses']}/{comparison['ties']}。任务完成要求模拟调用链回放成功且给出非空最终回答。`direct` 与两核验组的执行后重试策略有差异，三组对照中优先解读置信度组和随机组的比较。{timing} [指标图](comparison.png)

| 留出条件 | 有分数／尝试 | 正确／错误标签 | Brier | 常数先验 Brier | ECE | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{score_rows}

每组分别以冻结置信度和独立回放标签复算。两个核验组有 {identity['identical']}/{identity['comparable']} 个共同评分机会生成了相同初始动作及标签，以上数值用于描述各组样本。样本少于 10 个时保留计数，AUROC 还要求两类标签各至少 2 个。

本轮为单随机种子、封闭工具集合下的小规模试跑。工具返回为 API-Bank 记录的模拟回放。开发集导出 {development['verified_correction_candidate_count']} 条经回放确认的纠错样本，留出集的 {heldout['verified_correction_candidate_count']} 条仅供评估审计。
"""
(target / "报告.md").write_text(report, encoding="utf-8")
shutil.copyfile(pilot / "results/heldout/comparison.png", target / "comparison.png")
for filename in ("REPRODUCE.md", "prepare_cohorts.py", "run_gated_q2.py", "run_cohort.sh", "run_interleaved.sh", "summarize_pilot.py"):
    shutil.copyfile(pilot / filename, target / filename)
for cohort in ("development", "heldout"):
    shutil.copyfile(pilot / cohort / "manifest.json", target / f"manifest_{cohort}.json")
with (target / ".summary.json.tmp").open("x", encoding="utf-8") as output:
    json.dump(payload, output, ensure_ascii=False, indent=2, allow_nan=False)
    output.write("\n")
(target / ".summary.json.tmp").replace(target / "summary.json")
print("Summary SHA-256", sha256((target / "summary.json").read_bytes()).hexdigest())
