"""Replay X11–X13 from the published CPU-readable responses."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from collect_new_signals import digest, read_jsonl, sha, write_json
from memory_multiturn_sim import DEFAULT_TASKS, load_tasks
from prose_followup import VARIANTS, summarize
from run_multiturn_followup import BASELINE, POLICIES, evaluate as evaluate_turn, metrics
from run_prose_extraction_development import evaluate as evaluate_extraction, selection_key
from run_prose_recovery_holdout import ARMS, evaluate as evaluate_holdout

CODE = Path(__file__).resolve().parent
PUBLICATIONS = {"x11": "prose_extraction_development_v1", "x12": "prose_recovery_holdout_v1",
                "x13": "multiturn_budget_followup_v1"}


def read(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def prompt_digest(payload):
    return digest({"messages": payload["messages"], "tools": payload.get("tools")})


class Replay:
    def __init__(self, directory):
        self.ledger = {}
        self.counts = {}
        self.used = set()
        rows = read_jsonl(directory / "responses.jsonl")
        for row in rows:
            key = row["request_id"]
            if key in self.ledger:
                raise ValueError(f"Repeated request ID: {key}")
            self.ledger[key] = row
            prompt = row["prompt_sha256"]
            count = row["response"]["usage"]["prompt_tokens"]
            if self.counts.setdefault(prompt, count) != count:
                raise ValueError("Saved prompts with equal digests have different token counts")

    def count(self, payload):
        return self.counts[prompt_digest(payload)]

    def send(self, task_id, stage, payload):
        key = f"{task_id}.{stage}"
        row = self.ledger[key]
        if row["payload_sha256"] != digest(payload) or row["prompt_sha256"] != prompt_digest(payload):
            raise ValueError(f"Reconstructed request differs: {key}")
        self.used.add(key)
        return row

    def materialize(self, directory):
        for key, row in self.ledger.items():
            write_json(directory / f"{key}.json", row)


def replay_prose(stage, directory, protocol, replay, scratch):
    cases = read(directory, "cases.json")
    if digest(cases) != protocol["case_digest"] or [row["id"] for row in cases] != protocol["case_ids"]:
        raise ValueError("Frozen case list differs")
    saved = read(directory, "summary.json")
    if stage == "x11":
        results = [evaluate_extraction(case, replay.send, replay.count) for case in cases]
        summary = summarize(results, VARIANTS, scratch, [("C", "J"), ("J", "R"), ("C", "R")])
        summary["selected"] = min(summary["arms"], key=lambda arm: selection_key(arm, summary["arms"][arm]))
    else:
        variant = protocol["selected_development_variant"]
        results = [evaluate_holdout(variant, case, replay.send, replay.count) for case in cases]
        summary = summarize(results, ARMS, scratch, [("C", "S"), ("D", "E"), ("S", "E"), ("A", "E")])
        if any(bool(row["arms"]["D"]["read"]) != bool(row["arms"]["E"]["read"]) for row in results):
            raise ValueError("Reread budgets differ")
        summary["by_family"] = {family: {arm: sum(row["arms"][arm]["evaluation"]["correct"]
                                                       for row in results if row["family"] == family)
                                         for arm in ARMS} for family in dict.fromkeys(row["family"] for row in results)}
    if results != read(directory, "results.json") or summary != {k: v for k, v in saved.items() if k != "elapsed_s"}:
        raise ValueError(f"Saved {stage} results differ from replay")
    return len(cases)


def replay_multiturn(directory, protocol, replay, scratch):
    tasks = load_tasks()
    if sha(DEFAULT_TASKS) != protocol["tasks_sha256"] or [row["task_id"] for row in tasks] != protocol["case_ids"]:
        raise ValueError("Multi-turn case list differs")
    for name, arms in (("baseline", BASELINE), ("budget", POLICIES)):
        results = [row for task in tasks for row in evaluate_turn(arms, task, replay.send, replay.count)]
        if results != read(directory / name, "results.json"):
            raise ValueError(f"Replayed {name} episodes differ")
        saved = read(directory / name, "summary.json")
        if metrics(results, arms, scratch) != {key: value for key, value in saved.items() if key != "elapsed_s"}:
            raise ValueError(f"Replayed {name} metrics differ")
    expected = read(directory, "summary.json")["actual"]
    actual = {"requests": len(replay.ledger),
              "tokens": sum(entry["response"]["usage"]["total_tokens"] for entry in replay.ledger.values()),
              "requests_by_gpu": dict(Counter(str(row["gpu"]) for row in replay.ledger.values()))}
    if expected != actual:
        raise ValueError("Replayed combined physical token and request costs differ")
    return len(tasks)


def audit(root, stage):
    directory = root / PUBLICATIONS[stage]
    publication = read(directory, "publication.json")
    for name, expected in publication["files"].items():
        if sha(directory / name) != expected:
            raise ValueError(f"Publication hash differs: {name}")
    protocol = read(directory, "protocol.json")
    for name, expected in protocol["source_sha256"].items():
        if sha(CODE / name) != expected:
            raise ValueError(f"Frozen source differs: {name}")
    if stage == "x12" and sha(root / PUBLICATIONS["x11"] / "summary.json") != protocol["development_summary_sha256"]:
        raise ValueError("Development selection differs from the frozen handoff")
    replay = Replay(directory)
    with TemporaryDirectory(prefix="confagent-followup-replay-") as folder:
        scratch = Path(folder)
        replay.materialize(scratch)
        count = (replay_multiturn(directory, protocol, replay, scratch) if stage == "x13"
                 else replay_prose(stage, directory, protocol, replay, scratch))
    if replay.used != replay.ledger.keys():
        raise ValueError("Recorded replies were not all consumed")
    return {"stage": stage, "status": "passed", "cases": count, "requests": len(replay.used)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CODE.parent / "outputs")
    parser.add_argument("--stage", choices=tuple(PUBLICATIONS))
    args = parser.parse_args()
    for stage in [args.stage] if args.stage else PUBLICATIONS:
        print(json.dumps(audit(args.root, stage), ensure_ascii=False))


if __name__ == "__main__":
    main()
