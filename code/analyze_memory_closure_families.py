"""Summarize paired effects accounting for multiple tasks per tool family."""
from __future__ import annotations

import argparse
import itertools
import random
from collections import Counter
from pathlib import Path

from collect_new_signals import write_json
from memory_experiment_data import _read_json


COMPARISONS = (
    ("verification_final", "A", "B", "evaluation", "最终正确率"),
    ("experience_first", "B", "C", "initial", "首次正确率"),
    ("experience_final", "B", "C", "evaluation", "最终正确率"),
    ("experience_vs_note_first", "D", "C", "initial", "首次正确率"),
)


def family_effects(results):
    indexed = {}
    for result in results:
        key = result["task_id"], result["arm"]
        if key in indexed:
            raise ValueError(f"Duplicate result {key}")
        indexed[key] = result
    identifiers = sorted({task for task, _ in indexed})
    output = {}
    for name, left, right, stage, description in COMPARISONS:
        delta = Counter()
        sizes = Counter()
        for task in identifiers:
            a, b = indexed[task, left], indexed[task, right]
            family = a["family"]
            if family != b["family"]:
                raise ValueError(f"Different families in paired rows for {task}")
            sizes[family] += 1
            delta[family] += int(b[stage]["correct"]) - int(a[stage]["correct"])
        families = sorted(sizes)
        n = sum(sizes.values())
        change = sum(delta.values())
        nonzero = [value for value in delta.values() if value]
        if len(nonzero) > 16:
            # The original submitted boundary set has one task per family and
            # the transfer set has 12 families. Larger runs need a different method.
            raise ValueError("Exact family permutation limited to 16 nonzero families")
        total = 2 ** len(nonzero)
        extreme = sum(abs(sum(sign * value for sign, value in zip(signs, nonzero))) >= abs(change)
                      for signs in itertools.product((-1, 1), repeat=len(nonzero)))
        rng = random.Random(20261127)
        bootstrap = []
        for _ in range(10000):
            sample = rng.choices(families, k=len(families))
            bootstrap.append(100 * sum(delta[key] for key in sample) / sum(sizes[key] for key in sample))
        bootstrap.sort()
        output[name] = {
            "left": left, "right": right, "metric": description, "cases": n, "families": len(families),
            "family_case_counts": dict(sizes), "family_net_correct": dict(delta),
            "improved_families": sum(value > 0 for value in delta.values()),
            "regressed_families": sum(value < 0 for value in delta.values()),
            "difference_pp": 100 * change / n, "exact_family_p": extreme / total,
            "family_bootstrap_95_ci_pp": [bootstrap[249], bootstrap[9749]],
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = {run.name: family_effects(_read_json(run / "results.json")) for run in args.runs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, output)
    for run, metrics in output.items():
        print(run)
        for comparison, row in metrics.items():
            print(comparison, f"{row['difference_pp']:+.1f} pp", row["family_bootstrap_95_ci_pp"],
                  f"p={row['exact_family_p']:.4g}")


if __name__ == "__main__":
    main()
