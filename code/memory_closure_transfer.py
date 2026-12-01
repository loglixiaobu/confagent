"""Adapt the held-out simulator families to the shared closure experiment."""
from __future__ import annotations

from apibank_env import api_schema_to_tool
from memory_closure_data import (
    DEFAULT_CLOSURE_CASES,
    evaluate_closure_action,
    load_closure_cases,
    resolve_evidence,
    visible_case,
)
from memory_experiment_data import _read_json


def transfer_cohort(path=DEFAULT_CLOSURE_CASES):
    cases = load_closure_cases(path)
    cohorts = {}
    for split, cases_in_split in cases.items():
        rows = []
        for case in cases_in_split:
            visible = visible_case(case)
            target = visible["target_tool"]
            documents = visible["api_documents"]
            document = next(doc for doc in documents if doc["name"] == target)
            fields = api_schema_to_tool(document)["function"]["parameters"]["required"]
            resolved = resolve_evidence(visible["evidence_context"], target, fields, documents)
            rows.append({
                "case": case, "prompt": visible, "document": document,
                "rules": [], "category": case["condition"], "family": case["family_id"],
                "lookup_action": resolved["lookup_action"],
                "evidence": {field: {"value": value, "source": resolved["selected_source_ids"][field]}
                             for field, value in resolved["visible_values"].items()},
            })
        cohorts[split] = rows

    candidates = _read_json(path.with_name("memory_closure_dev_candidates.json"))["candidates"]
    if {row["task_id"] for row in candidates} - {case["task_id"] for case in cases["development"]}:
        raise ValueError("Only development candidates can support the experience memory")
    return cohorts, candidates, evaluate_closure_action
