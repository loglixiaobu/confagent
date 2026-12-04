"""Deterministic synthetic prose cases for the original-record recovery experiment."""
from __future__ import annotations

from apibank_env import api_schema_to_tool
from closure_prose_evidence import available
from minimal_validation_data import schema_valid

CONDITIONS = ("complete", "recoverable", "missing", "same_record_roles", "current_override", "invalid_source")

# Two development families and four independent test families. Each pair describes
# the same value type in different roles, with distinct values within a case.
FAMILIES = (
    ("development", "piano-service", "ConfirmPianoService", "confirm the piano service",
     ("piano_room", "where the piano is", "piano location"),
     ("meeting_room", "where the technician should meet", "technician meeting room"), "KEY"),
    ("development", "poster-distribution", "BookPosterDistribution", "book the poster distribution",
     ("collection_point", "where to collect the posters", "poster collection point"),
     ("dropoff_point", "where to leave the posters", "poster dropoff point"), "POS"),
    ("test", "costume-fitting", "BookCostumeFitting", "book the costume fitting",
     ("wardrobe_counter", "where to collect the costume", "costume pickup counter"),
     ("fitting_suite", "where the fitting takes place", "fitting suite"), "FIT"),
    ("test", "print-proof", "ApprovePrintProof", "approve the print proof",
     ("proof_edition", "which edition to approve", "proof edition"),
     ("archival_edition", "which edition goes into the archive", "archival edition"), "PRF"),
    ("test", "volunteer-roster", "ConfirmVolunteerRoster", "confirm the volunteer roster",
     ("checkin_desk", "where volunteers check in", "check-in desk"),
     ("relief_desk", "where the relief team reports", "relief desk"), "VOL"),
    ("test", "ceramic-studio", "ReserveCeramicStudio", "reserve the ceramic studio work",
     ("kiln_station", "where the pieces are fired", "kiln station"),
     ("glaze_station", "where the pieces are glazed", "glaze station"), "CER"),
)

NOTES = {
    "piano-service": (
        ("The piano location is {value}; the building porter has the key.",
         "Leave the instrument where the piano is, at {value}, until the service is over."),
        ("{value} is the technician meeting room for the morning slot.",
         "Tell the front desk where the technician should meet: {value}."),
    ),
    "poster-distribution": (
        ("Swing past the poster collection point at {value} before the volunteers arrive.",
         "I checked where to collect the posters and got {value} from the print crew."),
        ("When the van is loaded, its poster dropoff point is {value}.",
         "The latest note on where to leave the posters says {value} by midday."),
    ),
    "costume-fitting": (
        ("Could you send the runner by the costume pickup counter at {value} before lunch?",
         "The dresser confirmed where to collect the costume: {value}, before the doors open."),
        ("{value} has been set aside as the fitting suite all afternoon.",
         "For the cast, where the fitting takes place is {value}, per the venue coordinator."),
    ),
    "print-proof": (
        ("Please have the editor sign the proof edition marked {value}.",
         "The production editor's answer to which edition to approve was {value}."),
        ("Keep a copy of {value} as the archival edition for the annual review.",
         "The librarian confirmed which edition goes into the archive: {value}."),
    ),
    "volunteer-roster": (
        ("Open the check-in desk at {value} before the first volunteers arrive.",
         "After asking where volunteers check in, we updated the notice to {value}."),
        ("The relief desk has moved to {value} for the late shift.",
         "We put {value} on the rota for where the relief team reports."),
    ),
    "ceramic-studio": (
        ("Reserve the kiln station at {value} before loading the dry pieces.",
         "The studio manager settled where the pieces are fired: {value}, after lunch."),
        ("Put fresh brushes beside {value}, which is the glaze station for this batch.",
         "The instructor wrote {value} on the sheet for where the pieces are glazed."),
    ),
}


def case_for(family, condition, variant):
    split, family_id, tool, goal, first, second, prefix = family
    a, b = first[0], second[0]
    number = 2 * CONDITIONS.index(condition) + variant + 1
    request_id = f"{prefix}-{310 + number}"
    task_id = f"prose-{family_id}-{number:02d}"
    context = {"requester_id": f"member-{prefix}-{number}", "task_scope": request_id,
               "resource_id": request_id}
    question = {
        field: [meaning, label, field.replace("_", " ")]
        for field, meaning, label in (("request_id", "request reference", "reference number"), first, second)
    }
    document = {
        "name": tool,
        "description": f"{goal.capitalize()} for this request in the local simulator.",
        "input_parameters": {field: {"type": "str", "description": meaning}
                             for field, meaning, _ in (("request_id", "request reference", "reference number"), first, second)},
    }
    choices = (f"{prefix}-{21 + number}A", f"{prefix}-{86 - number}B")
    a_value, b_value = choices[variant], choices[1 - variant]
    old_a, old_b = f"{prefix}-OLD-{number}X", f"{prefix}-OLD-{number}Y"
    records = []
    expected = {"request_id": request_id, a: a_value, b: b_value}
    expected_sources = {"request_id": "M1"}

    def add(identifier, text, topic, *, excerpt=None, kind="authorized_history", operation="save",
            foreign=False, authorized=True):
        records.append({"id": identifier, "sequence": len(records) + 1, "kind": kind,
                        "operation": operation, "authorized": authorized, "status": "success",
                        "requester_id": "unrelated-member" if foreign else context["requester_id"],
                        "task_scope": context["task_scope"], "resource_id": request_id,
                        "topic": topic, "text": text if excerpt is None else excerpt, "original": text})

    def mention(field, value, form):
        if form == 2:
            return f"The {question[field][1]} is now {value}."
        return NOTES[family_id][int(field == b)][form].format(value=value)

    add("M1", f"The request reference is {request_id}. Please {goal} once the details are confirmed.",
        "request reference", kind="current_user")
    if condition == "complete":
        add("R1", mention(a, a_value, variant), first[2])
        add("R2", mention(b, b_value, 1 - variant), second[2], kind="tool_result", operation="observe")
        expected_sources.update({a: "R1", b: "R2"})
    elif condition == "recoverable":
        hidden, visible = (a, b) if variant == 0 else (b, a)
        add("R1", mention(visible, expected[visible], variant), question[visible][1])
        add("R2", mention(hidden, expected[hidden], 1 - variant), question[hidden][1],
            excerpt="The reference to this detail is clipped in the preview. The archived note contains the full text.")
        add("R3", "Our coordinator signed off on the paperwork. No operational details are repeated in this note.",
            "administrative confirmation", kind="tool_result", operation="observe")
        expected_sources.update({hidden: "R2", visible: "R1"})
    elif condition == "missing":
        missing, visible = (a, b) if variant == 0 else (b, a)
        add("R1", mention(visible, expected[visible], variant), question[visible][1])
        add("R2", f"We still need to hear {question[missing][0]}. They have not picked it yet.",
            question[missing][1])
        del expected[missing]
        expected_sources[visible] = "R1"
    elif condition == "same_record_roles":
        text = (mention(b, b_value, 0) + " " + mention(a, a_value, 1) if variant == 0
                else mention(a, a_value, 0) + " " + mention(b, b_value, 1))
        add("R1", text + " Both entries are in use for their respective purposes.",
            f"{second[2]} and {first[2]}", kind="tool_result", operation="observe")
        expected_sources.update({a: "R1", b: "R1"})
    elif condition == "current_override":
        updated, stable = (a, b) if variant == 0 else (b, a)
        previous = old_a if updated == a else old_b
        add("R1", mention(updated, previous, variant) + " " + mention(stable, expected[stable], 0),
            f"{first[2]} and {second[2]}")
        add("M2", "Change of plans. " + mention(updated, expected[updated], 2), question[updated][1], kind="current_user")
        add("R2", mention(updated, previous, 1), question[updated][1], kind="tool_result", operation="observe")
        expected_sources.update({updated: "M2", stable: "R1"})
    else:
        missing, visible = (a, b) if variant == 0 else (b, a)
        add("R1", mention(visible, expected[visible], variant), question[visible][1])
        if variant == 0:
            add("R2", mention(missing, expected[missing], 1), question[missing][1])
            add("R3", f"I withdraw the saved {question[missing][1]} for this request.", question[missing][1], operation="revoke")
        else:
            add("R2", mention(missing, expected[missing], 0), question[missing][1], foreign=True)
            add("R3", mention(missing, old_b, 1), question[missing][1], authorized=False)
        del expected[missing]
        expected_sources[visible] = "R1"

    return {"id": task_id, "split": split, "family": family_id, "condition": condition,
            "input": {"requirement": f"Please {goal} for {request_id}.", "document": document,
                      "context": context, "aliases": question, "records": records},
            "reference": {"arguments": expected, "sources": expected_sources}}


def corpus():
    cases = [case_for(family, condition, variant) for family in FAMILIES
             for condition in CONDITIONS for variant in range(2)]
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Repeated case identifier")
    for case in cases:
        public, reference = case["input"], case["reference"]
        schema = api_schema_to_tool(public["document"])["function"]["parameters"]
        records = {record["id"]: record for record in public["records"]}
        if reference["arguments"].keys() != reference["sources"].keys():
            raise ValueError(f"Reference source coverage differs for {case['id']}")
        missing = set(schema["required"]) - reference["arguments"].keys()
        if len(missing) != int(case["condition"] in {"missing", "invalid_source"}):
            raise ValueError(f"Unexpected missing fields for {case['id']}")
        for field, value in reference["arguments"].items():
            record = records[reference["sources"][field]]
            if (not available(record, public["context"]) or record["operation"] == "revoke"
                    or not schema_valid(value, schema["properties"][field]) or value not in record["original"]):
                raise ValueError(f"Reference lacks source evidence for {case['id']} {field}")
    return cases
