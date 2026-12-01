"""Run the Q2 batch entry point with per-request shared thermal gating."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import time

source = Path(os.environ["Q2_SOURCE"])
health = Path(os.environ["Q2_THERMAL_HEALTH"])
slot_directory = os.environ.get("Q2_REQUEST_SLOTS")
sys.path.insert(0, str(source / "code"))

import run_batch


def wait_before_request():
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        try:
            status = json.loads(health.read_text(encoding="utf-8"))
            fresh = 0 <= time.time() - float(status["updated_at"]) <= 5
            if fresh and status.get("can_submit") is True:
                return
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            pass
        time.sleep(0.5)
    raise TimeoutError("Thermal monitor did not permit a request within 600 seconds")


@contextmanager
def request_slot(endpoint):
    if not slot_directory:
        yield
        return
    directory = Path(slot_directory)
    prefix = sha256(endpoint.encode()).hexdigest()[:12]
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        for index in range(2):
            with (directory / f"{prefix}-{index}").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield
                return
        time.sleep(0.2)
    raise TimeoutError("No inference request slot became available within 600 seconds")


class GatedOpenAI(run_batch.OpenAI):
    def __init__(self, **kwargs):
        super().__init__(timeout=600, **kwargs)
        create = self.chat.completions.create
        endpoint = str(self.base_url)

        def create_after_gate(*args, **options):
            with request_slot(endpoint):
                wait_before_request()
                return create(*args, **options)

        self.chat.completions.create = create_after_gate


def collect_checkpoint(parts, manifest, args):
    accepted = {}
    rejected = 0
    valid_ids = {row["task_id"] for row in manifest["tasks"]}
    for part in sorted(parts.glob("*.jsonl")):
        contents = part.read_bytes()
        lines = contents.splitlines()
        if contents and not contents.endswith(b"\n"):
            # An interrupted writer may leave an incomplete trailing row.
            lines = lines[:-1]
        for line in lines:
            row = json.loads(line)
            task_id = row["task_id"]
            config = row["config"]
            if (task_id not in valid_ids or config["task_manifest"] != manifest["manifest_id"]
                    or row["method"] != args.verify_policy or row["seed"] != args.seed):
                raise ValueError("Checkpoint contains a trajectory from a different experiment")
            if config["stop_reason"].startswith("model_error:"):
                rejected += 1
                continue
            if task_id in accepted:
                raise ValueError("Checkpoint contains duplicate completed trajectories")
            accepted[task_id] = row
    return accepted, rejected


def write_atomic(path, text):
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


def run_with_checkpoint():
    args = run_batch._parse_args()
    if not args.task_manifest or args.allow_append or args.tag:
        raise ValueError("Checkpoint mode requires a frozen manifest and an untagged output")

    output = Path(args.out)
    manifest = json.loads(Path(args.task_manifest).read_text(encoding="utf-8"))
    parts = output.with_suffix(".parts")
    parts.mkdir(parents=True, exist_ok=True)
    previous, _ = collect_checkpoint(parts, manifest, args)
    expected_rows = manifest["tasks"]
    missing_indices = {row["dataset_index"] for row in expected_rows if row["task_id"] not in previous}
    if missing_indices:
        part = parts / f"{time.time_ns()}.jsonl"
        load_manifest = run_batch.load_task_manifest
        manifest_positions = {row["dataset_index"]: position for position, row in enumerate(expected_rows)}

        def load_remaining(path, tasks, split):
            complete_manifest, sorted_indices = load_manifest(path, tasks, split)
            return complete_manifest, [index for index in sorted_indices if index in missing_indices]

        class ManifestDispatch(ThreadPoolExecutor):
            def submit(self, fn, _position, dataset_index):
                return super().submit(fn, manifest_positions[dataset_index], dataset_index)

        run_batch.load_task_manifest = load_remaining
        run_batch.ThreadPoolExecutor = ManifestDispatch
        sys.argv[sys.argv.index("--out") + 1] = str(part)
        print(f"Checkpoint has {len(previous)}/{len(expected_rows)} valid trajectories; "
              f"submitting {len(missing_indices)} tasks", flush=True)
        try:
            run_batch.main()
        except SystemExit as exc:
            if exc.code != 1:
                raise
            # Q2's native summary verifies the full manifest, including the
            # previously completed rows held by the checkpoint consolidator.

    rows_by_id, rejected = collect_checkpoint(parts, manifest, args)
    if len(rows_by_id) != len(expected_rows):
        raise SystemExit(f"Checkpoint retained {len(rows_by_id)}/{len(expected_rows)} valid trajectories; "
                         f"excluded {rejected} actor API errors. Re-run the same command to resume.")

    rows = [rows_by_id[row["task_id"]] for row in expected_rows]
    protocol_files = sorted(parts.glob("*.protocol.json"))
    protocol = json.loads(protocol_files[0].read_text(encoding="utf-8"))
    partial_summaries = [json.loads(p.read_text(encoding="utf-8")) for p in parts.glob("*.summary.json")]
    summary = {
        "version": "q2-checkpoint-consolidated-v1",
        "protocol_id": protocol["protocol_id"],
        "manifest_id": manifest["manifest_id"],
        "expected_tasks": len(expected_rows),
        "completed_tasks": len(rows),
        "successful_tasks": sum(bool(row["final_success"]) for row in rows),
        "complete": True,
        "elapsed_seconds": sum(part["elapsed_seconds"] for part in partial_summaries),
        "elapsed_seconds_includes_interrupted_attempts": len(partial_summaries) == len(protocol_files),
        "total_model_calls": sum(row["total_model_calls"] for row in rows),
        "total_signal_calls": sum(row["total_signal_calls"] for row in rows),
        "total_verifier_calls": sum(row["total_verifier_calls"] for row in rows),
        "checkpoint_dispatches": len(protocol_files),
        "discarded_model_error_rows": rejected,
    }
    write_atomic(output, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))
    shutil.copyfile(protocol_files[0], str(output) + ".protocol.json")
    write_atomic(Path(str(output) + ".summary.json"), json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"Checkpoint complete {len(rows)}/{len(expected_rows)}, {summary['successful_tasks']} successful tasks", flush=True)


run_batch.OpenAI = GatedOpenAI
run_with_checkpoint()
