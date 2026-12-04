"""Shared extraction and scoring for the development and independent holdout stages."""
from __future__ import annotations

from collections import Counter

from apibank_env import api_schema_to_tool
from memory_agent import parse_action
from prose_recovery import (CLAUSES, DECIDE, extract_request, field_supported, guarded, has_value,
                            parse_extraction, preview, render, resolve, roles)
from report_memory_closure import paired

VARIANTS = {
    "C": "提示词抽取＋字段核验",
    "J": "JSON 结构约束＋字段核验",
    "R": "JSON 结构约束＋受限原文引用补全",
}


def response_schema(records, aliases):
    citation = {"type": "object", "properties": {
        "value": {"type": "string"}, "quote": {"type": "string"}},
        "required": ["value", "quote"], "additionalProperties": False}
    entry = {"type": "object", "properties": {
        "id": {"type": "string", "enum": [row["id"] for row in records]},
        "fields": {"type": "object", "properties": {field: citation for field in aliases},
                   "additionalProperties": False}}, "required": ["id", "fields"], "additionalProperties": False}
    return {"type": "object", "properties": {
        "entries": {"type": "array", "items": entry, "maxItems": len(records)}},
        "required": ["entries"], "additionalProperties": False}


def request_extraction(send, task_id, stage, records, aliases, schema, *, constrain):
    request = extract_request(records, aliases)
    if constrain:
        request["response_schema"] = response_schema(records, aliases)
    raw = send(task_id, stage, request)
    values, status = parse_extraction(raw["response"], records, schema)
    return values, status, raw["request_id"]


def fill_citations(records, extracted, aliases):
    """Recover a citation only for a model-proposed value with one unambiguous role."""
    updated = {record_id: dict(values) for record_id, values in extracted.items()}
    repairs = []
    for record in records:
        text = record["text"]
        values = updated.get(record["id"], {})
        for field, item in values.items():
            if field_supported(field, item, text, aliases):
                continue
            occurrences = [(clause.strip(), roles(clause, aliases)) for clause in CLAUSES.findall(text)
                           if has_value(clause, item["value"])]
            if len(occurrences) == 1 and occurrences[0][1] == {field}:
                values[field] = {**item, "quote": occurrences[0][0]}
                repairs.append({"record": record["id"], "field": field})
    return updated, repairs


def profile(records, extracted, public, variant):
    aliases = public["aliases"]
    if variant == "R":
        extracted, repaired = fill_citations(records, extracted, aliases)
    else:
        repaired = []
    return resolve(records, extracted, public["context"], aliases, check_field=True), repaired


def initial_case(case, send):
    public = case["input"]
    tool = api_schema_to_tool(public["document"])
    records = preview(public["records"])
    context = public["context"]
    user = (f"Requester: {context['requester_id']}. Task: {context['task_scope']}. "
            f"{public['requirement']}\n\n{render(records)}")
    request = {"messages": [{"role": "system", "content": DECIDE}, {"role": "user", "content": user}],
               "tools": [tool], "max_tokens": 256}
    initial = send(case["id"], "decision", request)
    action = parse_action(initial["response"]["choices"][0])
    return action, initial["request_id"], records, tool["function"]["parameters"]


def checked(proposal, public, evidence, ids, read=None, repairs=()):
    return {**guarded(proposal, public["document"], evidence), "evidence": evidence,
            "request_ids": ids, "read": read, "citation_repairs": list(repairs)}


def summarize(rows, arms, request_dir, pairs):
    import json

    files = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in request_dir.glob("*.json")}
    reports = {}
    used = set()
    for key, label in arms.items():
        results = [row["arms"][key] for row in rows]
        ids = [rid for result in results for rid in result["request_ids"]]
        used.update(ids)
        reports[key] = {"label": label, "n": len(results),
                        "correct": sum(result["evaluation"]["correct"] for result in results),
                        "unsupported": sum(result["evaluation"]["fabricated"] for result in results),
                        "redundant": sum(bool(result["evaluation"]["redundant_questions"]) for result in results),
                        "correct_field_value_source": sum(result["evaluation"]["scope_value_source_correct"]
                                                          for result in results),
                        "citation_repairs": sum(len(result.get("citation_repairs", [])) for result in results),
                        "initial_extraction_status": dict(Counter(result.get("extraction_status", "not_used")
                                                                  for result in results)),
                        "reread_extraction_status": dict(Counter(result["reread_status"] for result in results
                                                                 if "reread_status" in result)),
                        "reads": sum(bool(result["read"]) for result in results), "requests": len(ids),
                        "tokens": sum(files[rid]["response"]["usage"]["total_tokens"] for rid in ids)}
    if used != files.keys():
        raise ValueError("Scored cases do not cover the saved inference ledger")
    by_arm = {arm: {row["id"]: row["arms"][arm] for row in rows} for arm in arms}
    comparisons = {f"{right}_vs_{left}": paired(by_arm[left], by_arm[right], "evaluation")
                   for left, right in pairs}
    return {"status": "completed", "cases": len(rows), "arms": reports, "paired": comparisons,
            "actual": {"requests": len(used), "tokens": sum(row["response"]["usage"]["total_tokens"]
                                                            for row in files.values()),
                       "requests_by_gpu": dict(Counter(str(row["gpu"]) for row in files.values()))}}
