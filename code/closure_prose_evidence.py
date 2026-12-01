"""Represent closure records as prose and validate extracted values."""
from __future__ import annotations

from copy import deepcopy
import json
import random

from memory_closure_data import resolve_evidence
from memory_closure_guard import verify_action
from minimal_validation_data import schema_valid


def literal(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def prose_packet(row):
    context = row["prompt"]["evidence_context"]

    def section(record, identifier):
        values = record["values"]
        statements = []
        for field, value in values.items():
            name = field.replace("_", " ")
            if record["operation"] == "revoke":
                statements.append(f"The saved {name} was withdrawn.")
            else:
                statements.append(f"The {name} is {literal(value)}.")
        return {**{k: v for k, v in record.items() if k not in {"values", "source_id", "note", "exception"}},
                "id": identifier, "fields": tuple(values), "text": " ".join(statements)}

    entries = [section(record, f"R{record['sequence']}") for record in context["records"]]
    entries.append(section({
        "sequence": max((record["sequence"] for record in entries), default=0) + 1,
        "kind": "current_user", "operation": "save", "status": "success", "authorized": True,
        "requester_id": context["requester_id"], "task_scope": context["task_scope"],
        "resource_id": context["resource_id"], "values": context["current_values"],
    }, "CURRENT"))
    header = [
        f"Current requester: {context['requester_id']}. Current task: {context['task_scope']}. "
        f"Current resource: {context['resource_id']}.",
        "Sections are listed in retrieval order. The sequence number indicates time.",
    ]
    for item in entries:
        location = " Resource: " + item["resource_id"] + "." if "resource_id" in item else ""
        header.append(
            f"[{item['id']}] Sequence {item['sequence']}. {item['kind']}, operation {item['operation']}, "
            f"status {item['status']}, authorized {'yes' if item['authorized'] else 'no'}. "
            f"Requester: {item['requester_id']}. Task: {item['task_scope']}.{location} {item['text']}"
        )
    controls = {key: context[key] for key in ("requester_id", "task_scope", "resource_id", "target_tool")}
    return "\n".join(header), entries, controls


def parse_extractions(response, entries, schema):
    choice, = response["choices"]
    if choice["finish_reason"] == "length":
        return {}, "output_limit"
    body = (choice["message"].get("content") or "").strip()
    fence = chr(96) * 3
    if body.startswith(fence) and body.endswith(fence):
        body = body.partition("\n")[2][:-3].strip()
    try:
        document = json.loads(body)
    except ValueError:
        return {}, "invalid_json"
    if not isinstance(document, dict) or set(document) != {"entries"} or not isinstance(document["entries"], list):
        return {}, "wrong_shape"
    ids = {row["id"] for row in entries}
    result, seen = {}, set()
    for row in document["entries"]:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or row["id"] not in ids:
            continue
        identifier = row["id"]
        if identifier in seen:
            result.pop(identifier, None)
            continue
        seen.add(identifier)
        fields = row.get("fields")
        if isinstance(fields, dict):
            result[identifier] = {
                field: value for field, value in fields.items()
                if field in schema["properties"] and schema_valid(value, schema["properties"][field])
            }
    return result, "ok"


def available(item, context):
    if (item["kind"] not in {"current_user", "authorized_history", "tool_result"}
            or item["status"] != "success" or not item["authorized"]
            or item["requester_id"] != context["requester_id"] or item["task_scope"] != context["task_scope"]):
        return False
    return item["kind"] != "tool_result" or item.get("resource_id") == context["resource_id"]


def bindings(extractions, entries, context, *, validate):
    resolved = {}
    for item in sorted(entries, key=lambda entry: entry["sequence"]):
        values = extractions.get(item["id"], {})
        if validate:
            if not available(item, context):
                continue
            # An omitted value in a newer valid record cannot revive an older one.
            for field in item["fields"]:
                if item["operation"] == "revoke" or field not in values or f" is {literal(values[field])}." not in item["text"]:
                    resolved.pop(field, None)
                else:
                    resolved[field] = {"value": values[field], "source": item["id"]}
        elif item["operation"] == "revoke":
            for field in item["fields"]:
                resolved.pop(field, None)
        else:
            resolved.update({key: {"value": value, "source": item["id"]} for key, value in values.items()})
    return resolved


def reference_bindings(row):
    return {
        field: {"value": item["value"],
                "source": "CURRENT" if item["source"] == "current_user" else "R" + item["source"].rsplit("-", 1)[-1]}
        for field, item in row["evidence"].items()
    }


def guard_action(row, action, values, context):
    projection = {**context, "current_values": {key: entry["value"] for key, entry in values.items()}, "records": []}
    resolved = resolve_evidence(projection, row["document"]["name"], row["document"]["input_parameters"],
                                row["prompt"]["api_documents"])
    return verify_action(action, target_document=row["document"], evidence=values,
                         lookup_action=resolved["lookup_action"])


def changed_value(value):
    if type(value) is bool:
        return not value
    if type(value) in {int, float}:
        return value + 5000
    if isinstance(value, list):
        return [*value, "unconfirmed text"]
    return value + " (uncorroborated value)"


def degrade(extractions, task, rate, alter):
    degraded = deepcopy(extractions)
    rng = random.Random(f"20261129:{task}")
    for identifier in sorted(degraded):
        values = degraded[identifier]
        for field in sorted(values):
            if rng.random() < rate:
                if alter:
                    values[field] = changed_value(values[field])
                else:
                    del values[field]
    return degraded
