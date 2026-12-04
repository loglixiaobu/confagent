"""Freeze and run the paired natural-language evidence experiment on local GPUs."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import json
from pathlib import Path
import platform
import time

from collect_new_signals import digest, sha, write_json
from memory_agent import parse_action
from prose_qwen_backend import CONTEXT, QwenReplica
from prose_recovery import ARMS, DECIDE, EXTRACT, SEED, run_case, score
from prose_recovery_cases import CONDITIONS, corpus
from report_memory_closure import paired
from run_memory_experiment import require_frozen

ROOT = Path(__file__).resolve().parents[1]


class Requests:
    """Checkpoint each unique inference request and reuse matching completed responses."""

    def __init__(self, directory, gpu, replica):
        self.directory, self.gpu, self.replica = directory, gpu, replica

    def __call__(self, task_id, stage, payload):
        request_id = f"{task_id}.{stage}"
        path = self.directory / f"{request_id}.json"
        signature = digest(payload)
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            if result["payload_sha256"] != signature or result["gpu"] != self.gpu:
                raise ValueError(f"Frozen request changed: {request_id}")
            return result
        response = self.replica.generate(payload)
        result = {"request_id": request_id, "gpu": self.gpu, "stage": stage,
                  "payload_sha256": signature, "payload": payload, "response": response}
        write_json(path, result)
        return result


def summarize(rows, output, elapsed):
    raw = {path.stem: json.loads(path.read_text(encoding="utf-8"))
           for path in (output / "requests").glob("*.json")}
    expected_requests = {request for row in rows for result in row["arms"].values()
                         for request in result["request_ids"]}
    if set(raw) != expected_requests:
        raise ValueError("The request ledger does not match the scored cases")
    per_case = []
    summaries = {}
    for arm, label in ARMS.items():
        items = []
        for row in rows:
            result = row["arms"][arm]
            evaluation = result["evaluation"]
            requests = [raw[key]["response"] for key in result["request_ids"]]
            items.append({"task": row["id"], "family": row["family"], "condition": row["condition"],
                          "arm": arm, "correct": evaluation["correct"], "unsupported": evaluation["fabricated"],
                          "action": result["final"]["kind"], "reason": evaluation["reason"],
                          "redundant": bool(evaluation["redundant_questions"]), "read": result["read"] or "",
                          "requests": len(requests), "tokens": sum(r["usage"]["total_tokens"] for r in requests),
                          "inference_s": round(sum(r["latency_s"] for r in requests), 4),
                          "local_read_s": round(result["read_s"], 7)})
        per_case.extend(items)
        summaries[arm] = {
            "label": label, "n": len(items), "correct": sum(item["correct"] for item in items),
            "unsupported": sum(item["unsupported"] for item in items),
            "redundant": sum(item["redundant"] for item in items),
            "reads": sum(bool(item["read"]) for item in items), "requests": sum(item["requests"] for item in items),
            "tokens": sum(item["tokens"] for item in items),
            "inference_s": round(sum(item["inference_s"] for item in items), 3),
            "regressions_vs_A": sum(row["arms"]["A"]["evaluation"]["correct"]
                                    and not row["arms"][arm]["evaluation"]["correct"] for row in rows),
            "by_condition": {condition: {
                "n": sum(item["condition"] == condition for item in items),
                "correct": sum(item["condition"] == condition and item["correct"] for item in items),
                "unsupported": sum(item["condition"] == condition and item["unsupported"] for item in items),
            } for condition in CONDITIONS},
        }
    if any(bool(row["arms"]["D"]["read"]) != bool(row["arms"]["E"]["read"]) for row in rows):
        raise ValueError("Reread budgets were not matched per case")
    comparisons = {f"{right}_vs_{left}": paired(
        {row["id"]: row["arms"][left] for row in rows},
        {row["id"]: row["arms"][right] for row in rows}, "evaluation")
        for left, right in (("B", "C"), ("C", "E"), ("D", "E"), ("A", "E"))}
    unique = {"requests": len(raw), "tokens": sum(r["response"]["usage"]["total_tokens"] for r in raw.values()),
              "by_gpu": dict(Counter(str(r["gpu"]) for r in raw.values())), "runner_s": round(elapsed, 3)}
    summary = {"status": "completed", "tasks": len(rows), "arms": summaries, "paired": comparisons,
               "actual": unique, "initial_extraction_status": dict(Counter(row["extraction_status"] for row in rows)),
               "different_records_read": sum(row["arms"]["D"]["read"] != row["arms"]["E"]["read"] for row in rows)}
    with (output / "case_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_case[0]))
        writer.writeheader()
        writer.writerows(per_case)
    write_json(output / "summary.json", summary)
    write_report(output, summary)
    return summary


def write_report(output, summary):
    actual = summary["actual"]
    lines = ["# 自然语言证据核验与定向回查", "",
             f"同一批 {summary['tasks']} 道题共用首次候选和首次抽取。两种回查逐题共享触发条件和有效记录池。",
             "回查返回原文并发起实际模型抽取。评分使用按完整可访问记录预先标注的下一步。", "",
             "| 组别 | 正确下一步 | 无依据调用 | 重复询问 | 误改正确动作 | 回查 | 模型请求 | token | 推理耗时（秒） |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, item in summary["arms"].items():
        lines.append(f"| {arm} {item['label']} | {item['correct']}/{item['n']} | {item['unsupported']} | "
                     f"{item['redundant']} | {item['regressions_vs_A']} | {item['reads']} | "
                     f"{item['requests']} | {item['tokens']:,} | {item['inference_s']:.1f} |")
    lines += ["", "请求数、token 和推理耗时按每组单独运行计入共享请求。推理耗时为单请求耗时之和。",
              f"实际去重执行 **{actual['requests']} 次推理、{actual['tokens']:,} token**。各 GPU 请求数为 {actual['by_gpu']}。",
              f"随机组与定向组在 {summary['different_records_read']} 道题上读了不同记录。", "",
              "| 配对比较 | 改善 | 退化 | 持平 | 正确率差（百分点） | 双侧精确 p |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for comparison, item in summary["paired"].items():
        lines.append(f"| {comparison.replace('_vs_', ' 对 ')} | {item['wins']} | {item['losses']} | "
                     f"{item['ties']} | {item['difference_pp']:+.2f} | {item['two_sided_exact_p']:.4g} |")
    lines.extend(["", "| 场景 | " + " | ".join(ARMS) + " |", "| --- | " + " | ".join(["---:"] * len(ARMS)) + " |"])
    for condition in CONDITIONS:
        counts = [item["by_condition"][condition] for item in summary["arms"].values()]
        lines.append(f"| {condition} | " + " | ".join(f"{item['correct']}/{item['n']}" for item in counts) + " |")
    lines += ["", "题目为合成文本，记录索引由模拟环境提供，现场回查原文来自本地存储。",
              "本实验评估单步派发。配对精确检验按题计算，工具家族内共享构造，因此 p 值仅作描述。", "",
              "[冻结协议](protocol.json) · [逐题指标](case_metrics.csv) · [逐题动作与证据](results.json) · [机器可读指标](summary.json)", ""]
    (output / "报告.md").write_text("\n".join(lines), encoding="utf-8")


def run(args):
    all_cases = corpus()
    cases = [case for case in all_cases if case["split"] == args.split]
    if args.limit:
        if args.limit != len(CONDITIONS) or args.split != "development":
            raise ValueError("Only a six-case balanced development smoke test may be limited")
        cases = [next(case for case in cases if case["condition"] == condition) for condition in CONDITIONS]
    model = args.model_path.resolve()
    paths = tuple(Path(__file__).with_name(name) for name in (
        "prose_recovery_cases.py", "prose_recovery.py", "prose_qwen_backend.py", "run_prose_recovery.py",
        "memory_closure_guard.py", "memory_experiment_data.py", "memory_agent.py"))
    metadata = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                "model.safetensors.index.json")
    protocol = {"version": "original-prose-reread-v1", "split": args.split, "case_ids": [case["id"] for case in cases],
                "case_digest": digest(cases), "all_cases_digest": digest(all_cases), "arms": ARMS,
                "primary_pairs": ["C_vs_B", "E_vs_D"], "seed_for_random_reread": SEED,
                "settings": {"model": model.name, "revision": args.revision, "model_path": str(model),
                             "precision": "bfloat16", "decoding": "greedy with thinking disabled", "context": CONTEXT,
                             "gpus": args.gpus, "reread_max_records": 1},
                "source_sha256": {path.name: sha(path) for path in paths},
                "model_metadata_sha256": {name: sha(model / name) for name in metadata if (model / name).is_file()},
                "prompt_sha256": {"decision": digest(DECIDE), "extraction": digest(EXTRACT)},
                "python": platform.python_version()}
    require_frozen(args.output / "protocol.json", protocol)
    require_frozen(args.output / "cases.json", cases)
    if args.prepare_only:
        print(json.dumps({"prepared": len(cases), "output": str(args.output)}))
        return
    if not (model / "config.json").is_file():
        raise ValueError(f"Local model configuration missing in {model}")
    request_path = args.output / "requests"
    request_path.mkdir(exist_ok=True)
    started = time.monotonic()

    # Hugging Face lazily imports model classes. Initialize replicas before
    # starting concurrent generation so those imports cannot race.
    replicas = []
    for gpu in args.gpus:
        replicas.append(QwenReplica(model, gpu))
        print(f"Loaded model on GPU {gpu}", flush=True)

    def lane(index, gpu, replica):
        send = Requests(request_path, gpu, replica)
        completed = []
        for case in cases[index::len(args.gpus)]:
            row = run_case(case["id"], case["input"], send, parse_action)
            completed.append(score(case, row))
            print(f"GPU {gpu} completed {case['id']}", flush=True)
        return completed

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        futures = [pool.submit(lane, index, gpu, replica)
                   for index, (gpu, replica) in enumerate(zip(args.gpus, replicas, strict=True))]
        results = {row["id"]: row for future in futures for row in future.result()}
    rows = [results[case["id"]] for case in cases]
    write_json(args.output / "results.json", rows)
    summary = summarize(rows, args.output, time.monotonic() - started)
    print(json.dumps({"tasks": len(rows), "actual": summary["actual"], "output": str(args.output)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "test"), required=True)
    parser.add_argument("--limit", type=int, help="Six-case development smoke test")
    parser.add_argument("--model-path", type=Path, default=ROOT / "models/Qwen3-8B")
    parser.add_argument("--revision", default="b968826d9c46dd6066d109eabc6255188de91218")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        parser.error("--gpus must list distinct, nonnegative CUDA device indices")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
