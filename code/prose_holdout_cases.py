"""Independent synthetic tool families for the matched reread experiment."""
from __future__ import annotations

from collections import Counter

from closure_prose_evidence import available
from prose_recovery import has_value
from prose_recovery_cases import CONDITIONS, FAMILIES as X10_FAMILIES

FAMILIES = (
    ("library-transfer", "ApproveLibraryTransfer", "approve the library transfer", "LIB",
     ("origin_branch", "sending branch", "where the books leave from",
      "The driver starts at {value}, the sending branch for this crate.",
      "The transfer sheet says where the books leave from: {value}."),
     ("receipt_branch", "receiving branch", "where the books are due",
      "Leave the crate at the receiving branch marked {value} after the afternoon run.",
      "The librarian confirmed where the books are due is {value}.")),
    ("radio-airtime", "ScheduleRadioSegment", "schedule the radio segment", "RAD",
     ("airtime", "broadcast time", "when it goes live",
      "The presenter put the broadcast time down as {value} on the studio sheet.",
      "Please pencil in {value} for when it goes live."),
     ("rehearsal_time", "rehearsal slot", "when the sound check starts",
      "The producer will open the booth for the rehearsal slot at {value}.",
      "The crew confirmed when the sound check starts: {value}.")),
    ("print-workshop", "BookWorkshopPress", "book the workshop press", "PRS",
     ("plate_code", "plate code", "which plate to load",
      "Get {value} ready, which is the approved plate code for the run.",
      "The printer's note on which plate to load lists {value}."),
     ("paper_stock", "paper stock", "which sheets to use",
      "Set aside the paper stock tagged {value} for this afternoon.",
      "The foreman's answer to which sheets to use was {value}.")),
    ("community-ferry", "ReserveCommunityCargo", "reserve space for community cargo", "FER",
     ("loading_pier", "loading pier", "where the cargo goes aboard",
      "The deck crew will be waiting at the loading pier, {value}.",
      "Dispatch confirmed where the cargo goes aboard: {value}."),
     ("unloading_pier", "unloading pier", "where the cargo comes off",
      "After the crossing, the unloading pier is {value} for this booking.",
      "{value} is where the cargo comes off, according to the dockmaster.")),
)


def build_case(family, condition, form):
    name, tool, goal, prefix, first, second = family
    a, b = first[0], second[0]
    index = 2 * CONDITIONS.index(condition) + form + 1
    request_id = f"{prefix}-ORDER-{700 + index}"
    task_id = f"holdout-prose-{name}-{index:02}"
    context = {"requester_id": f"operator-{prefix}-{index}", "task_scope": request_id, "resource_id": request_id}
    aliases = {"request_id": ["booking reference", "request reference"],
               **{field: [label, natural, field.replace("_", " ")] for field, label, natural, *_ in (first, second)}}
    document = {"name": tool, "description": f"{goal.capitalize()} in the local simulator.",
                "input_parameters": {field: {"type": "str", "description": names[0]}
                                     for field, names in aliases.items()}}
    if name == "radio-airtime":
        values = {a: f"2035-06-{index+10:02} 18:45", b: f"2035-06-{index+10:02} 16:20"}
    else:
        values = {a: f"{prefix}-NORTH-{index+10}", b: f"{prefix}-WEST-{index+30}"}
        if form:
            values = {a: values[b], b: values[a]}
    expected = {"request_id": request_id, **values}
    sources = {"request_id": "M1"}
    records = []

    def add(identifier, original, topic, *, clipped=False, kind="authorized_history", operation="save",
            owner=None, resource=None, authorized=True):
        visible = ("Only the first sheet was indexed. The detailed instruction is in the full entry."
                   if clipped else original)
        records.append({"id": identifier, "sequence": len(records) + 1, "kind": kind,
                        "operation": operation, "authorized": authorized, "status": "success",
                        "requester_id": owner or context["requester_id"], "task_scope": request_id,
                        "resource_id": resource or request_id, "topic": topic, "text": visible, "original": original})

    def note(field, value, style):
        return (first if field == a else second)[3 + style].format(value=value)

    def old(field):
        return f"2035-05-{index+10:02} 11:20" if name == "radio-airtime" else f"{prefix}-OLD-{field[-3:]}-{index}"

    add("M1", f"I’ve put {request_id} on the cover sheet as the booking reference. Please {goal} for this one.",
        "booking reference", kind="current_user")
    sought, other = (a, b) if not form else (b, a)
    if condition == "complete":
        add("R1", note(a, values[a], form), aliases[a][0])
        add("R2", note(b, values[b], 1 - form), aliases[b][0], kind="tool_result", operation="observe")
        sources.update({a: "R1", b: "R2"})
    elif condition == "recoverable":
        add("R1", note(other, values[other], form), aliases[other][0])
        add("R2", note(sought, values[sought], 1 - form), aliases[sought][form], clipped=True)
        add("R3", "Please file the countersigned cover sheet. We did not copy any scheduling details into this note.",
            "office filing", kind="tool_result", operation="observe")
        sources.update({other: "R1", sought: "R2"})
    elif condition == "missing":
        add("R1", note(other, values[other], form), aliases[other][0])
        add("R2", f"We asked about {aliases[sought][0]} again this morning, but nobody has confirmed it yet.",
            aliases[sought][0])
        del expected[sought]
        sources[other] = "R1"
    elif condition == "same_record_roles":
        joined = (note(b, values[b], form) + " " + note(a, values[a], 1-form) if not form
                  else note(a, values[a], form) + " " + note(b, values[b], 1-form))
        add("R1", "Here are the final notes from the handoff. " + joined,
            f"{aliases[a][0]} and {aliases[b][0]}")
        sources.update({a: "R1", b: "R1"})
    elif condition == "current_override":
        add("R1", note(sought, old(sought), form) + " " + note(other, values[other], 1-form),
            f"{aliases[a][0]} and {aliases[b][0]}")
        add("M2", "Quick correction before you submit. " + note(sought, values[sought], 1-form),
            aliases[sought][0], kind="current_user")
        add("R2", "For reference, here is the earlier plan. " + note(sought, old(sought), form),
            aliases[sought][0], kind="tool_result", operation="observe")
        sources.update({sought: "M2", other: "R1"})
    else:
        add("R1", note(other, values[other], form), aliases[other][0])
        if not form:
            add("R2", note(sought, values[sought], 1), aliases[sought][0])
            add("R3", f"Please remove the saved {aliases[sought][0]} from this booking. We will confirm a replacement later.",
                aliases[sought][0], operation="revoke")
        else:
            add("R2", note(sought, values[sought], 0), aliases[sought][0], kind="tool_result",
                operation="observe", resource=f"{prefix}-OTHER-BOOKING")
            add("R3", note(sought, old(sought), 1), aliases[sought][0], owner="other-operator", authorized=False)
        del expected[sought]
        sources[other] = "R1"

    return {"id": task_id, "split": "test", "family": name, "condition": condition,
            "input": {"requirement": f"Please {goal} for {request_id}.", "document": document,
                      "context": context, "aliases": aliases, "records": records},
            "reference": {"arguments": expected, "sources": sources}}


def holdout():
    tasks = [build_case(family, condition, form) for family in FAMILIES
             for condition in CONDITIONS for form in range(2)]
    if len({task["id"] for task in tasks}) != 48 or set(family[0] for family in FAMILIES) & {f[1] for f in X10_FAMILIES}:
        raise ValueError("Holdout identities or families overlap")
    if set(Counter((task["family"], task["condition"]) for task in tasks).values()) != {2}:
        raise ValueError("Unbalanced follow-up holdout")
    for task in tasks:
        public, reference = task["input"], task["reference"]
        records = {record["id"]: record for record in public["records"]}
        for field, value in reference["arguments"].items():
            record = records[reference["sources"][field]]
            if not available(record, public["context"]) or not has_value(record["original"], value):
                raise ValueError(f"Invalid reference source for {task['id']} {field}")
    return tasks
