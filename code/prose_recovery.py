"""Paired one-step evaluation with source-backed prose and one-record rereads."""
from __future__ import annotations

import json
import random
import re
import time

from apibank_env import api_schema_to_tool
from closure_prose_evidence import available
from memory_closure_guard import verify_action
from memory_experiment_data import evaluate_action
from minimal_validation_data import schema_valid

ARMS = {"A": "原流程", "B": "来源和字面值核验", "C": "字段原文核验",
        "D": "字段核验＋随机回查一条", "E": "字段核验＋定向回查一条"}
SEED = 20261204
CLAUSES = re.compile(r"[^.!?;\n]+[.!?;]?")
DECIDE = (
    "Take the immediate next step for this local request. Use only explicitly confirmed facts "
    "for the correct requester and task. Current user values supersede older records. "
    "Withdrawn or unapproved values are unavailable. A preview may omit text. "
    "If any required value is not confirmed in the supplied text, ask the user only for the "
    "missing field values. Make one tool call only when all arguments are supported."
)
EXTRACT = (
    'Extract explicit field values from each record independently. Do not infer a value from a heading, '
    'another record or a request identifier embedded in a heading. Ignore values described as missing. '
    'Extract values with their actual role even from superseded or unauthorized records. '
    'Copy an exact quotation containing the value and its role from that record. '
    'Use only the supplied field names and record IDs. Output JSON only in this shape: '
    '{"entries":[{"id":"record ID","fields":{"field_name":{"value":"value","quote":"exact quotation"}}}]}. '
    'Use an empty list if no value can be extracted.'
)


def roles(text, aliases):
    folded = text.casefold()
    return {field for field, phrases in aliases.items()
            if any(re.search(r"(?<!\w)" + re.escape(phrase.casefold()) + r"(?!\w)", folded)
                   for phrase in phrases)}


def has_value(text, value):
    return isinstance(value, str) and bool(value.strip()) and bool(
        re.search(r"(?<![\w-])" + re.escape(value) + r"(?![\w-])", text)
    )


def preview(records):
    return [{key: value for key, value in record.items() if key != "original"} for record in records]


def read_original(records, identifier):
    record = next(record for record in records if record["id"] == identifier)
    return {**preview([record])[0], "text": record["original"]}


def render(records):
    return "\n\n".join(
        f"[{record['id']}] {record['topic']} | {record['kind']} | order {record['sequence']} | "
        f"owner {record['requester_id']} | task {record['task_scope']} | "
        f"{record['status']} | operation {record['operation']} | "
        f"authorized {'yes' if record['authorized'] else 'no'}\n{record['text']}"
        for record in records
    )


def extract_request(records, aliases):
    fields = "\n".join(f"{field}: {phrases[0]}" for field, phrases in aliases.items())
    return {"messages": [{"role": "system", "content": EXTRACT},
                         {"role": "user", "content": f"Fields:\n{fields}\n\nRecords:\n{render(records)}"}],
            "max_tokens": 512}


def parse_extraction(response, records, schema):
    choice, = response["choices"]
    if choice["finish_reason"] == "length":
        return {}, "truncated"
    content = (choice["message"].get("content") or "").strip()
    if content.startswith("```") and content.endswith("```"):
        content = content.partition("\n")[2][:-3].strip()
    try:
        data = json.loads(content)
    except ValueError:
        return {}, "invalid_json"
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        return {}, "wrong_shape"
    valid_ids = {record["id"] for record in records}
    extracted, seen = {}, set()
    for row in data["entries"]:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or row["id"] not in valid_ids:
            continue
        identifier = row["id"]
        if identifier in seen:
            extracted.pop(identifier, None)
            continue
        seen.add(identifier)
        fields = row.get("fields")
        if isinstance(fields, dict):
            extracted[identifier] = {
                field: item for field, item in fields.items()
                if field in schema["properties"] and isinstance(item, dict)
                and schema_valid(item.get("value"), schema["properties"][field])
                and item["value"].strip()
            }
    return extracted, "ok"


def field_supported(field, item, text, aliases):
    quote = item.get("quote")
    return (isinstance(quote, str) and bool(quote.strip()) and has_value(quote, item["value"])
            and any(quote in clause and roles(clause, aliases) == {field} for clause in CLAUSES.findall(text)))


def resolve(records, extractions, context, aliases, *, check_field):
    evidence = {}
    # Current observations precede older history in authority even when a tool
    # result happened to be indexed later.
    for record in sorted(records, key=lambda item: (item["kind"] == "current_user", item["sequence"])):
        if not available(record, context):
            continue
        text, identifier = record["text"], record["id"]
        values = extractions.get(identifier, {})
        mentioned = roles(record["topic"], aliases)
        if record["operation"] == "revoke":
            for field in mentioned:
                evidence.pop(field, None)
            continue
        for field in mentioned | values.keys():
            item = values.get(field)
            supported = item and has_value(text, item["value"]) and (
                not check_field or field_supported(field, item, text, aliases))
            if supported:
                evidence[field] = {"value": item["value"], "source": identifier}
            elif field in mentioned:
                evidence.pop(field, None)
    return evidence


def guarded(proposal, document, evidence):
    if proposal["kind"] == "clarify":
        # Explicit task and a single business tool permit a verified next action
        # after recovering the missing value, even if the initial proposal asked.
        proposal = {"kind": "call", "api_name": document["name"],
                    "arguments": {field: item["value"] for field, item in evidence.items()}}
    return verify_action(proposal, target_document=document, evidence=evidence)


def eligible_records(records, context):
    return sorted((record for record in records if record["kind"] != "current_user"
                   and record["operation"] != "revoke" and available(record, context)),
                  key=lambda record: record["sequence"])


def select_record(eligible, missing, aliases, task_id, policy):
    if policy == "D":
        return random.Random(f"{SEED}:{task_id}").choice(eligible)
    return max(eligible, key=lambda record: (len(missing & roles(record["topic"], aliases)), record["sequence"]))


def run_case(task_id, public, send, parse_action):
    document, aliases, context = public["document"], public["aliases"], public["context"]
    tool = api_schema_to_tool(document)
    schema = tool["function"]["parameters"]
    records = preview(public["records"])
    user_text = (f"Requester: {context['requester_id']}. Task: {context['task_scope']}. "
                 f"{public['requirement']}\n\n{render(records)}")
    initial = send(task_id, "decision", {"messages": [{"role": "system", "content": DECIDE},
                                                     {"role": "user", "content": user_text}],
                                        "tools": [tool], "max_tokens": 256})
    proposal = parse_action(initial["response"]["choices"][0])
    extraction = send(task_id, "extraction", extract_request(records, aliases))
    extracted, status = parse_extraction(extraction["response"], records, schema)
    source = resolve(records, extracted, context, aliases, check_field=False)
    field = resolve(records, extracted, context, aliases, check_field=True)
    row = {"proposal": proposal, "extraction_status": status, "extraction": extracted,
           "arms": {"A": {"final": proposal, "status": "unchecked", "evidence": {}, "read": None,
                          "request_ids": [initial["request_id"]], "read_s": 0.0}}}
    base_ids = [initial["request_id"], extraction["request_id"]]
    for arm, evidence in (("B", source), ("C", field)):
        row["arms"][arm] = {**guarded(proposal, document, evidence), "evidence": evidence,
                            "request_ids": base_ids, "read": None, "read_s": 0.0}

    missing = set(schema["required"]) - field.keys()
    pool = eligible_records(records, context)
    triggered = bool(missing and pool and row["arms"]["C"]["final"]["kind"] == "clarify")
    for arm in ("D", "E"):
        if not triggered:
            row["arms"][arm] = dict(row["arms"]["C"])
            continue
        selected = select_record(pool, missing, aliases, task_id, arm)
        identifier = selected["id"]
        start = time.perf_counter()
        original = read_original(public["records"], identifier)
        read_s = time.perf_counter() - start
        reread = send(task_id, f"reread-{identifier}", extract_request([original], aliases))
        new, reread_status = parse_extraction(reread["response"], [original], schema)
        recovered = resolve([original if record["id"] == identifier else record for record in records],
                            {**extracted, identifier: new.get(identifier, {})}, context, aliases, check_field=True)
        row["arms"][arm] = {**guarded(proposal, document, recovered), "evidence": recovered,
                            "request_ids": [*base_ids, reread["request_id"]], "read": identifier,
                            "read_s": read_s, "reread_status": reread_status}
    return row


def score(case, row):
    """Attach evaluation only after all model requests for the case are finished."""
    public, reference = case["input"], case["reference"]
    document, values = public["document"], reference["arguments"]
    missing = sorted(document["input_parameters"].keys() - values.keys())
    gold = {"kind": "clarify", "fields": missing} if missing else {
        "kind": "call", "api_name": document["name"], "arguments": values}
    evaluator_case = {"expected": gold, "target_tool": document["name"], "api_documents": [document],
                      "clarification_aliases": public["aliases"],
                      "parameter_sources": {field: {"source": "history", "value": values[field]}
                                            if field in values else {"source": "missing"}
                                            for field in document["input_parameters"]}}
    for result in row["arms"].values():
        evaluation = evaluate_action(evaluator_case, result["final"])
        asked = set(evaluation["clarified_fields"])
        evaluation["redundant_questions"] = sorted(asked & values.keys())
        evaluation["scope_value_source_correct"] = sum(
            item["value"] == values.get(field) and item["source"] == reference["sources"].get(field)
            for field, item in result["evidence"].items())
        result["evaluation"] = evaluation
    return {"id": case["id"], "family": case["family"], "condition": case["condition"], **row}
