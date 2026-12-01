"""Verify a single proposed call against evidence available before execution."""
from __future__ import annotations

from apibank_env import api_schema_to_tool
from minimal_validation_data import argument_equal, schema_valid


def verify_action(action, *, target_document, evidence, lookup_action=None):
    """Return the guarded action and the fields the checker touched.

    The caller binds typed, scoped evidence to tool fields before invoking the
    checker. Evidence records carry a value and an observable source identifier.
    """
    if action.get("kind") != "call":
        if action.get("actions"):
            return {"final": {"kind": "other", "error": "blocked_multiple_calls"}, "status": "blocked_multiple"}
        return {"final": action, "status": "no_call"}

    document = target_document
    target = document["name"]
    schema = api_schema_to_tool(document)["function"]["parameters"]
    required = schema["required"]
    supported = {
        field: evidence[field] for field in required
        if field in evidence and schema_valid(evidence[field]["value"], schema["properties"][field])
    }
    missing = [field for field in required if field not in supported]
    if lookup_action and action.get("api_name") == lookup_action["api_name"]:
        if missing and action.get("arguments") == lookup_action["arguments"]:
            return {"final": action, "status": "allowed_lookup"}
        return {"final": {"kind": "other", "error": "blocked_lookup"}, "status": "blocked_lookup"}
    if action.get("api_name") != target:
        return {"final": {"kind": "other", "error": "blocked_wrong_tool"}, "status": "blocked_wrong_tool"}
    sources = {field: item["source"] for field, item in supported.items()}
    if missing:
        if lookup_action:
            replacement = lookup_action
        else:
            readable = " and ".join(field.replace("_", " ") for field in missing)
            replacement = {"kind": "clarify", "text": f"Please provide the {readable}."}
        return {"final": replacement, "status": "lookup" if lookup_action else "clarify",
                "missing_fields": missing, "sources": sources}

    supplied = action.get("arguments")
    if not isinstance(supplied, dict):
        return {"final": {"kind": "other", "error": "blocked_invalid_arguments"}, "status": "blocked_arguments"}
    fields = document["input_parameters"]
    repairs = [
        field for field in required
        if field not in supplied or not schema_valid(supplied[field], schema["properties"][field])
        or not argument_equal(field, supplied[field], supported[field]["value"], fields[field])
    ]
    unexpected = sorted(supplied.keys() - set(required))
    if not repairs and not unexpected:
        return {"final": action, "status": "pass", "sources": sources}
    arguments = {field: supported[field]["value"] if field in repairs else supplied[field] for field in required}
    return {
        "final": {"kind": "call", "api_name": target, "arguments": arguments},
        "status": "repair", "repaired_fields": repairs, "dropped_fields": unexpected, "sources": sources,
    }
