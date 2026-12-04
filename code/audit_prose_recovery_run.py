"""Recompute the published prose recovery results without a model or GPU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from collect_new_signals import digest, read_jsonl, sha, write_json
from memory_agent import parse_action
from prose_recovery import run_case, score
from run_prose_recovery import summarize

CODE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = CODE.parent / "outputs/prose_recovery_qwen8b_v1"
PUBLISHED_FILES = {"protocol.json", "cases.json", "results.json", "summary.json", "case_metrics.csv",
                   "responses.jsonl", "model-sha256.txt"}


def audit(directory):
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    published = read("publication.json")["files"]
    if published.keys() != PUBLISHED_FILES:
        raise ValueError("Unexpected files in the publication manifest")
    for name, metadata in published.items():
        path = directory / name
        if path.stat().st_size != metadata["bytes"] or sha(path) != metadata["sha256"]:
            raise ValueError(f"Published artifact differs from the manifest: {name}")

    protocol, cases, recorded, summary = (read(name) for name in (
        "protocol.json", "cases.json", "results.json", "summary.json"))
    if ([case["id"] for case in cases] != protocol["case_ids"]
            or [row["id"] for row in recorded] != protocol["case_ids"] or digest(cases) != protocol["case_digest"]):
        raise ValueError("Case identities differ from the frozen protocol")
    for name, expected in protocol["source_sha256"].items():
        if sha(CODE / name) != expected:
            raise ValueError(f"Frozen source differs: {name}")

    responses = read_jsonl(directory / "responses.jsonl")
    requests = {row["request_id"]: row for row in responses}
    if len(requests) != len(responses):
        raise ValueError("Repeated request identifier")
    replayed = set()

    def send(task_id, stage, payload):
        key = f"{task_id}.{stage}"
        saved = requests[key]
        if saved["stage"] != stage or saved["payload_sha256"] != digest(payload):
            raise ValueError(f"Reconstructed model request differs: {key}")
        replayed.add(key)
        return saved

    for case, original in zip(cases, recorded, strict=True):
        reproduced = score(case, run_case(case["id"], case["input"], send, parse_action))
        for arm, result in reproduced["arms"].items():
            # Preserve the original I/O timing when replaying the decision and metrics.
            result["read_s"] = original["arms"][arm]["read_s"]
        if reproduced != original:
            raise ValueError(f"Replayed case differs: {case['id']}")
    if replayed != requests.keys():
        raise ValueError("Published response ledger contains unused replies")

    with TemporaryDirectory(prefix="confagent-prose-audit-") as scratch_path:
        scratch = Path(scratch_path)
        (scratch / "requests").mkdir()
        for key, saved in requests.items():
            write_json(scratch / "requests" / f"{key}.json", saved)
        if summarize(recorded, scratch, summary["actual"]["runner_s"]) != summary:
            raise ValueError("Recomputed summary differs")
        if (scratch / "case_metrics.csv").read_bytes() != (directory / "case_metrics.csv").read_bytes():
            raise ValueError("Recomputed per-case metrics differ")
    return {"status": "passed", "cases": len(cases), "arms": len(protocol["arms"]),
            "request_payloads": len(replayed), "tokens": summary["actual"]["tokens"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory)))


if __name__ == "__main__":
    main()
