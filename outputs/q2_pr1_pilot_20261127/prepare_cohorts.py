"""Freeze a Q2 pilot independently of any model outcomes."""
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
import json
import re
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as target:
        json.dump(value, target, indent=2, ensure_ascii=False)
        target.write("\n")


def normalized(prompt):
    return " ".join(re.findall(r"\w+", prompt.casefold()))


def overlaps(prompt, comparison):
    return any(SequenceMatcher(None, prompt, other, autojunk=False).ratio() >= 0.84
               for other in comparison)


seed = 20261127
out, q2, source = map(Path, sys.argv[1:])
sys.path[:0] = [str(q2 / "code"), str(source / "code")]
from minimal_validation_data import parse_response_record
from run_batch import create_task_manifest, load_task_manifest

old_file = source / "data/api-bank/test-data/level-3.json"
fresh_file = source / "data/api-bank/training-data/lv3-response-train.json"
q1_file = q2 / "outputs/confidence_minimal_v1/validation_protocol.json"
old, raw, q1 = read(old_file), read(fresh_file), read(q1_file)
assert digest(fresh_file) == q1["source_sha256"], "Q1 corpus hash mismatch"
excluded_ids = set(q1["selected_task_ids"])
seen = {normalized(row["requirement"]) for row in old}
for task_id in sorted(excluded_ids):
    index = int(task_id.rsplit("-", 1)[1])
    seen.add(normalized(parse_response_record(raw[index], index)["requirement"]))

eligible = []
for index, record in enumerate(raw):
    try:
        task = parse_response_record(record, index)
    except (ValueError, SyntaxError, KeyError, TypeError):
        continue
    if task["task_id"] not in excluded_ids and not overlaps(normalized(task["requirement"]), seen):
        eligible.append(task)

eligible.sort(key=lambda task: sha256(f"{seed}:{task['task_id']}".encode()).hexdigest())
distinct = []
seen_holdout = []
for task in eligible:
    prompt = normalized(task["requirement"])
    if not overlaps(prompt, seen_holdout):
        distinct.append(task)
        seen_holdout.append(prompt)

assert len(distinct) >= 18, f"Only {len(distinct)} eligible distinct records"
heldout = distinct[:18]
indices = sorted(range(len(old)), key=lambda index: sha256(f"{seed}:legacy:{index}".encode()).hexdigest())[:4]
cohorts = {
    "development": (old, indices, "development"),
    "heldout": (heldout, list(range(len(heldout))), "formal-test"),
}
for name, (tasks, selection, role) in cohorts.items():
    data_file = out / name / "test-data/level-3.json"
    manifest_file = out / name / "manifest.json"
    write(data_file, tasks)
    write(manifest_file, create_task_manifest(tasks, selection, "test", role))
    load_task_manifest(str(manifest_file), tasks, "test")

write(out / "preregistration.json", {
    "source_commit": "4951409459275b15a7fa387636d715fe6d0d8108",
    "source_sha256": {"level-3.json": digest(old_file), "lv3-response-train.json": digest(fresh_file)},
    "source_code_sha256": {name: digest(q2 / "code" / name) for name in (
        "run_batch.py", "react_agent.py", "apibank_env.py", "verification.py", "analyze_verification.py")},
    "cohort_seed": seed,
    "development_legacy_indices": indices,
    "excluded_q1_fresh_ids": sorted(excluded_ids),
    "heldout_source_indices": [task["source_record_index"] for task in heldout],
    "eligible_distinct_records": len(distinct),
    "selection": ("Parse recorded multi-step API-Bank response rows with the existing Q1 parser. "
                  "Exclude legacy Level-3 and Q1 external-validation text at normalized "
                  "SequenceMatcher ratio >=0.84; remove near duplicates in hashed order. "
                  "The first 18 remaining are an untouched transportable pilot slice, not the official test split. "
                  "Native Q2 formal manifest semantics enforce integrity on the derived cohort."),
    "model": "Qwen3-8B",
    "actor_seed": 0,
    "actor_temperature": 0.0,
    "actor_thinking": True,
    "max_steps": 8,
    "feedback_mode": "realistic",
    "distractors": 0,
    "policies_and_budget": {"direct": 0, "random_check": 4, "confidence_check": 4},
    "verifier": "critic",
    "max_checks_per_task": 1,
    "random_check_rate": 0.5,
    "primary_endpoint": "paired final_success, confidence_check minus random_check",
    "secondary": ["both checked conditions vs direct", "error_to_correct", "correct_to_error",
                  "actual signal, critic and total model requests and tokens"],
    "boundary": ("Single-seed pilot with frozen scoring and hidden mock replay. "
                 "The rollout field final_success requires replay success and a nonempty answer; "
                 "it does not judge answer semantics."),
})
print(f"Frozen development={len(indices)}, heldout={len(heldout)}, eligible distinct={len(distinct)}")
