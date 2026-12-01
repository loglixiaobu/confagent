"""Run the frozen closure protocol with up to two in-flight tasks per replica."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import run_memory_closure as closure
from collect_new_signals import sha
from run_memory_experiment import require_frozen


def run_parallel(rows, requests, counter, settings, replica_count, prefix, score, experience=None):
    # Preserve both the original replica index and the six case-wise arm
    # orders. Cached responses therefore keep their original payload identity.
    quantum = math.lcm(replica_count, 6)
    stride = math.ceil(len(rows) / (2 * quantum)) * quantum
    heads = list(range(0, len(rows), stride))
    require_frozen(requests.path.parent / f"{prefix}_dispatch.json", {
        "scheduler_sha256": sha(__file__),
        "max_tasks_per_replica": len(heads),
        "shard_start_indices": heads,
        "replica_count": replica_count,
    })
    tokenizer_lock = Lock()

    def count(payload):
        with tokenizer_lock:
            return counter(payload)

    def run_shard(offset):
        return original_run_models(rows[offset:offset + stride], requests, count, settings,
                                   replica_count, prefix, score, experience)

    with ThreadPoolExecutor(max_workers=len(heads)) as pool:
        return [row for batch in pool.map(run_shard, heads) for row in batch]


original_run_models = closure.run_models


if __name__ == "__main__":
    closure.run_models = run_parallel
    closure.main()
