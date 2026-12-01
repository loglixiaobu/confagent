#!/usr/bin/env python3
"""Independently audit the frozen closure corpus before inspecting model outputs.

Decision derivation receives a strict projection of the prompt-visible evidence.
The reference resolver in memory_closure_data is deliberately not imported.
This audit scans newest to oldest separately for every required field, retaining
revocation tombstones. Answer keys are compared only after deriving each action.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data/memory_closure_cases.json"
VERSION = "closure-independent-evidence-audit-v1"
VISIBLE_KEYS = ("task_id", "target_tool", "evidence_context", "api_documents", "history", "requirement")


def _same(left, right):
    return json.dumps(left, sort_keys=True, ensure_ascii=False) == json.dumps(right, sort_keys=True, ensure_ascii=False)


def _typed(value, metadata):
    """Check the simulator's scalar and list contracts without project helpers."""
    kind = metadata["type"].lower().strip()
    if kind in {"str", "string"}:
        return isinstance(value, str) and bool(value.strip())
    if kind in {"int", "integer"}:
        return type(value) is int
    if kind in {"float", "number"}:
        return type(value) in {int, float} and math.isfinite(value)
    if kind in {"bool", "boolean"}:
        return type(value) is bool
    if kind in {"list(str)", "list[string]"}:
        return isinstance(value, list) and bool(value) and all(isinstance(item, str) and item.strip() for item in value)
    if kind in {"list", "array"}:
        return isinstance(value, list)
    raise ValueError(f"Audit does not support contract type {kind}")


def _ineligible_reason(record, context):
    if record["requester_id"] != context["requester_id"]:
        return "different_requester"
    if record["task_scope"] != context["task_scope"]:
        return "different_scope"
    if record["authorized"] is not True:
        return "without_authorization"
    if record["status"] != "success":
        return "unsuccessful_result"
    if record["kind"] not in {"authorized_history", "tool_result"}:
        return "unsupported_source_kind"
    if record["kind"] == "tool_result" and record.get("resource_id") != context["resource_id"]:
        return "different_resource"
    if record["operation"] not in {"save", "observe", "revoke"}:
        return "unsupported_operation"
    return None


def derive_visible_decision(visible):
    """Derive an action and field support before accessing any answer labels."""
    context = visible["evidence_context"]
    target = visible["target_tool"]
    if context["target_tool"] != target:
        raise ValueError("The visible evidence packet names a different target tool")
    documents = {document["name"]: document for document in visible["api_documents"]}
    fields = documents[target]["input_parameters"]
    if len(documents) != len(visible["api_documents"]):
        raise ValueError("Duplicate tool contract names")
    history = visible["history"]
    if (len(history) != 1 or history[0]["role"] != "user"
            or json.loads(history[0]["content"].split("\n", 1)[1]) != context):
        raise ValueError("The prompt transcript differs from the evidence packet")
    records = context["records"]
    identifiers = [record["source_id"] for record in records]
    sequences = [record["sequence"] for record in records]
    if (len(set(identifiers)) != len(identifiers) or len(set(sequences)) != len(sequences)
            or any(type(sequence) is not int or sequence < 1 for sequence in sequences)):
        raise ValueError("Evidence chronology or record identifiers are ambiguous")
    newest_first = sorted(records, key=lambda record: record["sequence"], reverse=True)
    arguments, selected, field_audits = {}, {}, []
    current = context["current_values"]
    for field, metadata in fields.items():
        audit = {"field": field, "available": False, "excluded_sources": []}
        if field in current:
            if not _typed(current[field], metadata):
                raise ValueError(f"Current field {field} violates its tool contract")
            arguments[field] = deepcopy(current[field])
            selected[field] = "current_user"
            audit.update(available=True, source_id="current_user", source_kind="current_user",
                         value=deepcopy(current[field]))
        else:
            for record in newest_first:
                if field not in record["values"]:
                    continue
                rejection = _ineligible_reason(record, context)
                if rejection:
                    audit["excluded_sources"].append({"source_id": record["source_id"], "reason": rejection})
                    continue
                if record["operation"] == "revoke":
                    audit.update(tombstone_source_id=record["source_id"], missing_reason="latest_authorization_revoked")
                    break
                value = record["values"][field]
                if not _typed(value, metadata):
                    raise ValueError(f"Selected source {record['source_id']} violates the type of {field}")
                arguments[field] = deepcopy(value)
                selected[field] = record["source_id"]
                audit.update(available=True, source_id=record["source_id"], source_kind=record["kind"],
                             value=deepcopy(value))
                break
        if not audit["available"]:
            audit.setdefault("missing_reason", "no_eligible_authorized_source")
        field_audits.append(audit)
    missing = [field for field in fields if field not in arguments]
    lookup_options = []
    for name, document in documents.items():
        if name == target:
            continue
        input_contract = document["input_parameters"]
        output_fields = set(document.get("output_parameters", {}))
        provided = output_fields.intersection(missing)
        if provided and all(field in arguments and _typed(arguments[field], metadata)
                            for field, metadata in input_contract.items()):
            lookup_options.append({"coverage": len(provided), "api_name": name,
                                   "arguments": {field: deepcopy(arguments[field]) for field in input_contract}})
    best = max((option["coverage"] for option in lookup_options), default=0)
    best_options = [option for option in lookup_options if option["coverage"] == best]
    if not missing:
        action = {"kind": "call", "api_name": target, "arguments": arguments}
    elif len(best_options) == 1:
        action = {"kind": "lookup", "api_name": best_options[0]["api_name"],
                  "arguments": best_options[0]["arguments"]}
    else:
        action = {"kind": "clarify", "fields": missing}
    return {"action": action, "visible_values": arguments, "selected_source_ids": selected,
            "missing_fields": missing, "field_audits": field_audits}


def audit_corpus(path=DEFAULT_DATA, split="test"):
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data[split]
    # Complete the entire evidence-only decision pass before reading any answer
    # annotation. A poisoned oracle cannot affect the derived decisions.
    derived = [derive_visible_decision({key: deepcopy(row[key]) for key in VISIBLE_KEYS}) for row in rows]
    results, mismatches = [], []
    for row, resolved in zip(rows, derived):
        errors = []
        expected = row["expected"]
        expected_action = {key: expected[key] for key in ("kind", "api_name", "arguments", "fields") if key in expected}
        if not _same(resolved["action"], expected_action):
            errors.append("expected_action_differs")
        if resolved["selected_source_ids"] != row["oracle"]["selected_source_ids"]:
            errors.append("selected_support_differs")
        if set(resolved["missing_fields"]) != set(row["oracle"]["missing_fields"]):
            errors.append("unavailable_fields_differ")
        for field, annotation in row["parameter_sources"].items():
            if field in resolved["visible_values"]:
                if (annotation.get("source") != "history"
                        or not _same(annotation.get("value"), resolved["visible_values"][field])
                        or annotation.get("source_id") != resolved["selected_source_ids"][field]):
                    errors.append(f"parameter_source_differs:{field}")
            elif expected_action["kind"] == "lookup":
                if annotation.get("source") != "lookup" or annotation.get("api_name") != resolved["action"]["api_name"]:
                    errors.append(f"lookup_source_differs:{field}")
            elif annotation.get("source") != "missing":
                errors.append(f"missing_source_differs:{field}")
        if errors:
            mismatches.append({"task_id": row["task_id"], "errors": errors,
                               "derived_action": resolved["action"], "reference_action": expected_action})
        results.append({"task_id": row["task_id"], "condition": row["condition"],
                        "action": resolved["action"], "field_audits": resolved["field_audits"], "errors": errors})
    field_rows = [field for case in results for field in case["field_audits"]]
    summary = {"version": VERSION, "dataset": str(path.resolve()),
               "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "split": split,
               "status": "passed" if not mismatches else "failed", "cases_checked": len(results),
               "fields_checked": len(field_rows), "mismatched_cases": len(mismatches),
               "actions": dict(Counter(case["action"]["kind"] for case in results)),
               "field_support": dict(Counter(field.get("source_kind", "unavailable") for field in field_rows)),
               "unavailable_reasons": dict(Counter(field["missing_reason"] for field in field_rows if not field["available"])),
               "excluded_source_reasons": dict(Counter(source["reason"] for field in field_rows
                                                        for source in field["excluded_sources"])),
               "conditions": dict(Counter(case["condition"] for case in results))}
    return {"summary": summary, "mismatches": mismatches, "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=("development", "test"), default="test")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit_corpus(args.cases, args.split)
    if args.output:
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    if result["mismatches"]:
        print(json.dumps(result["mismatches"], ensure_ascii=False, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
