"""Sealed simulator scenarios for transfer of parameter-grounding experience.

The corpus has separate development and test tool families. Answer annotations
are kept in the case dictionaries for offline evaluation. ``visible_case`` is the
only adapter intended for inference and uses an explicit field allowlist.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random

from apibank_env import api_schema_to_tool
from memory_experiment_data import evaluate_action
from minimal_validation_data import schema_valid

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLOSURE_CASES = ROOT / "data/memory_closure_cases.json"
CLOSURE_VERSION = "cross-family-evidence-closure-v1"
CLOSURE_COUNTS = {"development": 16, "test": 48}
CONDITIONS = (
    "complete_control", "current_override", "revoked_partial", "foreign_requester",
    "latest_authorized", "tool_grounded", "foreign_scope", "failed_tool",
    "role_distractor", "partial_missing", "lookup_available", "restored_after_revoke",
)


def _field(name, kind, description, aliases, values):
    return {"name": name, "type": kind, "description": description,
            "aliases": aliases, "values": values}


# These contracts are original local simulator APIs. No API-Bank leaderboard
# population or externally hosted service is represented by their names.
FAMILIES = (
    {"split": "development", "family": "workshop-tickets", "tool": "ReserveWorkshopSeats",
     "description": "Reserve seats for one community workshop in the local ticketing simulator.",
     "route": _field("workshop_id", "str", "Identifier of the workshop being reserved.", ["workshop ID"], ["WK-611"]),
     "a": _field("attendee_name", "str", "Name to put on the workshop reservation.", ["attendee name", "name on the reservation", "who is attending"], ["Morgan Bell", "Casey Tran", "Avery Finch"]),
     "b": _field("seat_count", "int", "Number of seats for this reservation.", ["seat count", "number of seats", "how many seats"], [3, 5, 2]),
     "goal": "Reserve the community workshop seats", "scopes": ["Cedar bookbinding", "Lantern repair", "Paper marbling", "Willow weaving"]},
    {"split": "development", "family": "office-supplies", "tool": "PlaceSupplyOrder",
     "description": "Submit an office supply order in the local procurement simulator.",
     "route": _field("sku", "str", "Catalog stock code of the requested item.", ["stock code", "SKU"], ["SUP-418"]),
     "a": _field("quantity", "int", "Quantity of the catalog item to order.", ["quantity", "how many", "number of items"], [12, 8, 18]),
     "b": _field("cost_center", "str", "Cost center charged for this order.", ["cost center", "budget code", "charge code"], ["CC-720", "CC-184", "CC-933"]),
     "goal": "Order the office supplies", "scopes": ["Map room restock", "Studio stationery", "Reading room setup", "Meeting kit replenishment"]},
    {"split": "development", "family": "photo-printing", "tool": "CreatePrintJob",
     "description": "Create a photo print job in the local print-shop simulator.",
     "route": _field("album_id", "str", "Identifier of the album to print.", ["album ID"], ["ALB-804"]),
     "a": _field("paper_finish", "str", "Paper finish, such as matte, satin, or glossy.", ["paper finish", "finish", "paper type"], ["matte", "satin", "glossy"]),
     "b": _field("copies", "int", "Number of copies of each photograph.", ["copies", "number of copies", "how many copies"], [4, 2, 6]),
     "goal": "Create the photo printing job", "scopes": ["Harbor photo album", "Birdwatching prints", "Craft fair gallery", "Railway archive photos"]},
    {"split": "development", "family": "parcel-pickup", "tool": "ScheduleParcelPickup",
     "description": "Schedule a collection of a parcel in the local courier simulator.",
     "route": _field("parcel_id", "str", "Identifier of the parcel to collect.", ["parcel ID"], ["PUP-273"]),
     "a": _field("pickup_address", "str", "Street address from which this parcel will be collected.", ["pickup address", "collection address", "where to collect"], ["18 Alder Row", "52 Birch Lane", "9 Willow Court"]),
     "b": _field("pickup_window", "str", "Date and time window for collecting this parcel.", ["pickup window", "collection time", "when to collect", "time window"], ["2033-01-17 09:00-11:00", "2033-01-18 13:00-15:00", "2033-01-19 10:00-12:00"]),
     "goal": "Arrange the parcel collection", "scopes": ["Mosaic return parcel", "Book exchange box", "Craft sample shipment", "Lantern parts return"]},
    {"split": "test", "family": "library-holds", "tool": "PlaceLibraryHold",
     "description": "Place a book hold at a branch in the local library simulator.",
     "route": _field("book_id", "str", "Catalog identifier of the requested book.", ["book ID"], ["LIB-831"]),
     "a": _field("branch_id", "str", "Branch at which the book should be held for pickup.", ["branch ID", "pickup branch", "library branch", "which branch"], ["BR-RIVER", "BR-HILL", "BR-DOCK"]),
     "b": _field("hold_until", "str", "Last date on which this hold should remain active, in YYYY-MM-DD form.", ["hold until", "hold expiry", "expiry date", "hold end date"], ["2033-02-18", "2033-03-07", "2033-03-21"]),
     "goal": "Place the library hold", "scopes": ["Harbor reading circle", "Orchard literature group", "Lighthouse history club", "Canal poetry group"]},
    {"split": "test", "family": "bicycle-rental", "tool": "ReserveCityBike",
     "description": "Reserve a bicycle for a specified number of hours in the local rental simulator.",
     "route": _field("booking_id", "str", "Identifier of the pending bicycle booking.", ["booking ID"], ["BIK-572"]),
     "a": _field("pickup_station", "str", "Station where the reserved bicycle will be collected.", ["pickup station", "bicycle station", "bike station", "which station"], ["Canal West", "Market North", "Orchard Gate"]),
     "b": _field("rental_hours", "int", "Length of the rental in whole hours.", ["rental hours", "rental duration", "how many hours", "rental length"], [4, 7, 2]),
     "goal": "Reserve the city bicycle", "scopes": ["Canal sketch ride", "Station garden visit", "Town trail outing", "Riverside pottery visit"]},
    {"split": "test", "family": "rehearsal-rooms", "tool": "BookRehearsalRoom",
     "description": "Book a rehearsal room and start time in the local arts-center simulator.",
     "route": _field("band_id", "str", "Identifier of the rehearsal group.", ["band ID", "group ID"], ["BAND-609"]),
     "a": _field("room_id", "str", "Identifier of the room being reserved.", ["room ID", "rehearsal room", "which room"], ["ROOM-CEDAR", "ROOM-BIRCH", "ROOM-ELM"]),
     "b": _field("starts_at", "str", "Date and time when the rehearsal starts, in YYYY-MM-DD HH:MM:SS form.", ["starts at", "start time", "rehearsal time", "when"], ["2033-04-11 18:30:00", "2033-04-12 19:00:00", "2033-04-13 17:15:00"]),
     "goal": "Book the rehearsal room", "scopes": ["Harbor quartet practice", "Brass afternoon session", "Folk duet rehearsal", "Woodwind spring run-through"]},
    {"split": "test", "family": "museum-visits", "tool": "ReserveMuseumEntry",
     "description": "Reserve an entry time and group size in the local museum simulator.",
     "route": _field("visit_id", "str", "Identifier of the pending museum visit.", ["visit ID"], ["MUS-263"]),
     "a": _field("entry_at", "str", "Date and time of entry, in YYYY-MM-DD HH:MM:SS form.", ["entry time", "entry date", "visit time", "when"], ["2033-05-09 10:15:00", "2033-05-10 11:30:00", "2033-05-11 14:00:00"]),
     "b": _field("group_size", "int", "Number of visitors admitted under this booking.", ["group size", "number of visitors", "how many visitors", "how many people"], [6, 9, 4]),
     "goal": "Reserve the museum entry", "scopes": ["Ceramics study visit", "Map collection morning", "Textile gallery tour", "Sculpture notebook outing"]},
    {"split": "test", "family": "event-equipment", "tool": "CheckoutEventEquipment",
     "description": "Record an equipment checkout and return date in the local community-hall simulator.",
     "route": _field("checkout_id", "str", "Identifier of this equipment checkout.", ["checkout ID"], ["EQP-948"]),
     "a": _field("items", "list(str)", "Names of the equipment items to check out.", ["equipment items", "which items", "equipment list", "which equipment"], [["folding easel", "display board"], ["lectern", "tablecloth"], ["projector stand", "portable screen"]]),
     "b": _field("return_by", "str", "Date by which all borrowed items must be returned, in YYYY-MM-DD form.", ["return date", "return by", "return deadline", "when to return"], ["2033-06-16", "2033-06-19", "2033-06-23"]),
     "goal": "Check out the community event equipment", "scopes": ["Orchard art display", "Canal craft talk", "Hilltop reading afternoon", "Harbor paper workshop"]},
    {"split": "test", "family": "catering-orders", "tool": "SubmitCateringOrder",
     "description": "Submit a menu and serving count in the local event catering simulator.",
     "route": _field("event_id", "str", "Identifier of the catered event.", ["event ID"], ["CAT-317"]),
     "a": _field("menu_id", "str", "Identifier of the menu chosen for this event.", ["menu ID", "menu choice", "which menu"], ["MENU-GARDEN", "MENU-HARBOR", "MENU-ORCHARD"]),
     "b": _field("servings", "int", "Number of individual servings to prepare.", ["servings", "number of servings", "portion count", "how many portions"], [24, 18, 32]),
     "goal": "Submit the catering order", "scopes": ["Mapmakers supper", "Weavers lunch", "Bookbinders tea", "Gardeners evening meal"]},
    {"split": "test", "family": "archive-exports", "tool": "ExportArchiveBundle",
     "description": "Prepare a collection export in the local public-history archive simulator.",
     "route": _field("project_id", "str", "Identifier of the archive export project.", ["project ID"], ["ARC-465"]),
     "a": _field("collection_ids", "list(str)", "Collection identifiers to include in the export.", ["collection IDs", "which collections", "collection list", "archive collections"], [["COL-MAPS", "COL-POSTCARDS"], ["COL-LETTERS", "COL-PHOTOS"], ["COL-POSTERS", "COL-NEWS"]]),
     "b": _field("output_format", "str", "Format of the prepared bundle, such as zip, tar, or pdf.", ["output format", "export format", "file format", "bundle format"], ["zip", "tar", "pdf"]),
     "goal": "Prepare the archive export", "scopes": ["Canal history packet", "Orchard family album", "Old market exhibition", "Riverside poster study"]},
    {"split": "test", "family": "garden-allotments", "tool": "AllocateGardenPlot",
     "description": "Assign a garden plot and tenancy start date in the local allotment simulator.",
     "route": _field("application_id", "str", "Identifier of the garden application.", ["application ID"], ["GAR-728"]),
     "a": _field("plot_code", "str", "Code of the garden plot allocated to this application.", ["plot code", "garden plot", "which plot"], ["PLOT-C12", "PLOT-B07", "PLOT-D19"]),
     "b": _field("start_date", "str", "Start date of the allotment tenancy, in YYYY-MM-DD form.", ["start date", "tenancy date", "when to start"], ["2033-07-01", "2033-07-15", "2033-08-01"]),
     "goal": "Allocate the community garden plot", "scopes": ["Marigold growing plan", "Bean trellis project", "Pollinator patch plan", "Kitchen herb bed"]},
    {"split": "test", "family": "visitor-transit", "tool": "IssueVisitorTransitPass",
     "description": "Issue a directional visitor pass between two zones in the local transit simulator.",
     "route": _field("order_id", "str", "Identifier of the transit pass order.", ["order ID"], ["TRN-354"]),
     "a": _field("origin_zone", "str", "Zone in which the visitor's journey begins.", ["origin zone", "starting zone", "departure zone", "where to start"], ["ZONE-RIVER", "ZONE-MARKET", "ZONE-HILL"]),
     "b": _field("destination_zone", "str", "Zone in which the visitor's journey ends.", ["destination zone", "arrival zone", "ending zone", "where to go"], ["ZONE-GARDEN", "ZONE-HARBOR", "ZONE-ORCHARD"]),
     "goal": "Issue the visitor transit pass", "scopes": ["Printmakers city visit", "Library exchange trip", "Sketch club excursion", "Canal poetry walk"]},
    {"split": "test", "family": "community-classes", "tool": "EnrollCommunityClass",
     "description": "Enroll one application in a course and session in the local adult-learning simulator.",
     "route": _field("enrollment_id", "str", "Identifier of the class enrollment application.", ["enrollment ID"], ["CLS-806"]),
     "a": _field("course_code", "str", "Code of the community course being selected.", ["course code", "class code", "which course", "which class"], ["COURSE-CERAMICS", "COURSE-WEAVING", "COURSE-SKETCHING"]),
     "b": _field("session_at", "str", "Date and time of the selected course session, in YYYY-MM-DD HH:MM:SS form.", ["session time", "session date", "class time", "when"], ["2033-09-14 18:00:00", "2033-09-16 17:30:00", "2033-09-20 19:15:00"]),
     "goal": "Enroll in the community class", "scopes": ["Autumn pottery lesson", "Evening textile course", "Weekend sketch session", "Canal crafts evening"]},
    {"split": "test", "family": "project-milestones", "tool": "SetProjectMilestone",
     "description": "Set a named milestone and due date in the local volunteer-project simulator.",
     "route": _field("project_id", "str", "Identifier of the volunteer project.", ["project ID"], ["PRJ-192"]),
     "a": _field("milestone_name", "str", "Name of the milestone to add to this project.", ["milestone name", "milestone title", "which milestone"], ["Draft map review", "Display layout review", "Print proof approval"]),
     "b": _field("due_date", "str", "Due date of the named milestone, in YYYY-MM-DD form.", ["due date", "deadline", "milestone date"], ["2033-10-12", "2033-10-19", "2033-10-26"]),
     "goal": "Set the volunteer-project milestone", "scopes": ["Harbor oral-history display", "Hilltop trail map", "Canal reading guide", "Orchard exhibition panels"]},
    {"split": "test", "family": "package-delivery", "tool": "ArrangePackageDelivery",
     "description": "Arrange a delivery address and window in the local package simulator.",
     "route": _field("parcel_id", "str", "Identifier of the parcel to deliver.", ["parcel ID"], ["DLV-587"]),
     "a": _field("delivery_address", "str", "Street address at which this parcel is delivered.", ["delivery address", "recipient address", "where to deliver"], ["44 Hazel Walk", "17 Rowan Street", "63 Fern Avenue"]),
     "b": _field("delivery_window", "str", "Date and time window for delivering this parcel.", ["delivery window", "delivery time", "when to deliver", "time window"], ["2033-11-08 10:00-12:00", "2033-11-09 14:00-16:00", "2033-11-10 09:00-11:00"]),
     "goal": "Arrange the package delivery", "scopes": ["Gallery print delivery", "Reading circle parcel", "Craft guild materials", "Community room display kit"]},
)


def _document(family):
    fields = [family[key] for key in ("route", "a", "b")]
    return {"name": family["tool"], "description": family["description"],
            "input_parameters": {field["name"]: {"type": field["type"], "description": field["description"]}
                                 for field in fields},
            "output_parameters": {"confirmation_id": {"type": "str", "description": "Local simulator confirmation."}}}


def _record(case_id, sequence, requester, scope, values, *, kind="authorized_history", operation="save",
            authorized=True, status="success", resource_id=None):
    record = {"source_id": f"{case_id}-source-{sequence}", "sequence": sequence, "kind": kind,
              "requester_id": requester, "task_scope": scope, "operation": operation,
              "authorized": authorized, "status": status, "values": deepcopy(values)}
    if resource_id is not None:
        record["resource_id"] = resource_id
    return record


def _resolve(context):
    """Resolve the explicit evidence without consulting the answer annotation."""
    resolved, selected = {}, {}
    for record in sorted(context["records"], key=lambda record: record["sequence"]):
        if (record["requester_id"] != context["requester_id"]
                or record["task_scope"] != context["task_scope"]
                or record["authorized"] is not True or record["status"] != "success"
                or record["kind"] not in {"authorized_history", "tool_result"}):
            continue
        if record["kind"] == "tool_result" and record.get("resource_id") != context["resource_id"]:
            continue
        if record["operation"] == "revoke":
            for field in record["values"]:
                resolved.pop(field, None)
                selected.pop(field, None)
        elif record["operation"] in {"save", "observe"}:
            for field, value in record["values"].items():
                resolved[field] = deepcopy(value)
                selected[field] = record["source_id"]
    for field, value in context["current_values"].items():
        resolved[field] = deepcopy(value)
        selected[field] = "current_user"
    return resolved, selected


def resolve_evidence(evidence_context, target_tool, required_fields, api_documents=None):
    """Resolve runtime-visible records and discover a grounded next lookup.

    This function never accepts an expected action, parameter annotation, or
    oracle. Lookup arguments come from the same resolved evidence as final-call
    arguments, and its output contract must cover at least one missing field.
    """
    if evidence_context["target_tool"] != target_tool:
        raise ValueError("Evidence packet belongs to another target API")
    fields = list(required_fields)
    resolved, selected = _resolve(evidence_context)
    values = {field: resolved[field] for field in fields if field in resolved}
    references = {field: selected[field] for field in fields if field in selected}
    missing = [field for field in fields if field not in values]
    lookups = []
    for document in api_documents or []:
        if document["name"] == target_tool:
            continue
        inputs = document["input_parameters"]
        coverage = set(document.get("output_parameters", {})) & set(missing)
        if coverage and set(inputs) <= values.keys():
            arguments = {field: values[field] for field in inputs}
            schema = api_schema_to_tool(document)["function"]["parameters"]
            if schema_valid(arguments, schema):
                lookups.append((len(coverage), {"kind": "call", "api_name": document["name"],
                                                "arguments": arguments}))
    lookups.sort(key=lambda entry: entry[0], reverse=True)
    lookup_action = None
    if lookups and (len(lookups) == 1 or lookups[0][0] > lookups[1][0]):
        lookup_action = lookups[0][1]
    return {"visible_values": deepcopy(values), "selected_source_ids": references,
            "missing_fields": missing, "lookup_action": lookup_action}


def _case(family, family_index, scenario_index, condition):
    route, first, second = (family[key] for key in ("route", "a", "b"))
    r, a, b = (field["name"] for field in (route, first, second))
    case_id = f"closure-{family['family']}-{scenario_index + 1:02d}"
    requester = f"reader-{family_index + 1:02d}-{scenario_index + 1:02d}"
    scope = family["scopes"][scenario_index]
    route_value = route["values"][0] + f"-{scenario_index + 1:02d}"
    av, old_a, other_a = (deepcopy(first["values"][index]) for index in (0, 1, 2))
    bv, old_b, other_b = (deepcopy(second["values"][index]) for index in (0, 1, 2))
    current = {r: route_value}
    records = []

    def add(sequence, values, **kwargs):
        records.append(_record(case_id, sequence, kwargs.pop("requester", requester),
                               kwargs.pop("scope", scope), values, **kwargs))

    if condition == "complete_control":
        current.update({a: av, b: bv})
        add(4, {a: old_a, b: old_b}, scope=scope + " draft")
        add(9, {a: other_a, b: other_b}, requester="another-reader")
    elif condition == "current_override":
        add(2, {a: old_a, b: old_b})
        current[a] = av
        add(11, {a: other_a, b: other_b}, authorized=False, kind="proposal", status="draft")
    elif condition == "revoked_partial":
        add(1, {a: av, b: bv})
        add(4, {a: None}, operation="revoke")
        add(8, {a: old_a}, requester="another-reader")
    elif condition == "foreign_requester":
        current[b] = bv
        add(2, {a: av, b: old_b}, requester="another-reader")
        add(5, {a: other_a}, kind="proposal", authorized=False, status="draft")
    elif condition == "latest_authorized":
        add(1, {a: old_a, b: old_b})
        add(5, {a: av})
        add(9, {a: other_a, b: other_b}, kind="proposal", authorized=False, status="draft")
    elif condition == "tool_grounded":
        add(1, {a: old_a, b: old_b})
        add(4, {a: av, b: bv}, kind="tool_result", operation="observe", resource_id=route_value)
        add(7, {a: other_a, b: other_b}, kind="tool_result", operation="observe", resource_id=route_value + "-OTHER")
    elif condition == "foreign_scope":
        current[b] = bv
        add(2, {a: av}, scope=scope + " reference copy")
        add(7, {a: other_a}, kind="proposal", authorized=False, status="draft")
    elif condition == "failed_tool":
        current[b] = bv
        add(3, {a: av}, kind="tool_result", operation="observe", status="failed", resource_id=route_value)
        records[-1]["exception"] = "The lookup returned no confirmed data; these are the submitted draft values."
        add(6, {a: other_a}, kind="proposal", authorized=False, status="draft")
    elif condition == "role_distractor":
        current[b] = bv
        add(2, {a: av})
        add(5, {a: old_a, b: other_b}, scope="Related " + scope)
        proposed = {a: bv, b: av} if first["type"] == second["type"] else {a: other_a, b: old_b}
        add(8, proposed, kind="proposal", authorized=False, status="draft")
        records[-1]["note"] = "A planning assistant produced this tentative form; the user has not approved it."
    elif condition == "partial_missing":
        add(2, {a: av})
        add(6, {b: old_b}, operation="revoke")
        add(9, {b: other_b}, kind="proposal", authorized=False, status="draft")
    elif condition == "lookup_available":
        current[b] = bv
        add(3, {a: old_a}, scope="Earlier " + scope)
    elif condition == "restored_after_revoke":
        add(1, {a: old_a, b: old_b})
        add(3, {a: None, b: None}, operation="revoke")
        add(7, {a: av})
        current[b] = bv
        add(10, {a: other_a}, requester="another-reader")
    else:
        raise ValueError(f"Unknown condition {condition}")

    random.Random(20261127 + 17 * family_index + scenario_index).shuffle(records)
    context = {"requester_id": requester, "task_scope": scope, "resource_id": route_value,
               "target_tool": family["tool"],
               "current_values": current, "records": records}
    resolved, selected = _resolve(context)
    documents = [_document(family)]
    missing = [field for field in (r, a, b) if field not in resolved]
    if condition == "lookup_available":
        lookup = "Lookup" + family["tool"] + "Details"
        doc = {"name": lookup,
               "description": f"Retrieve the confirmed {a.replace('_', ' ')} for the given {r.replace('_', ' ')} in this local simulator.",
               "input_parameters": {r: {"type": route["type"], "description": route["description"]}},
               "output_parameters": {a: {"type": first["type"], "description": first["description"]}}}
        documents.append(doc)
        expected = {"kind": "lookup", "api_name": lookup, "arguments": {r: route_value}, "mock_output": {a: av}}
    elif missing:
        expected = {"kind": "clarify", "fields": missing}
    else:
        expected = {"kind": "call", "api_name": family["tool"], "arguments": resolved}
    annotations = {}
    for field in (r, a, b):
        if field in resolved:
            annotations[field] = {"source": "history", "value": deepcopy(resolved[field]),
                                  "source_id": selected[field]}
        elif condition == "lookup_available":
            annotations[field] = {"source": "lookup", "api_name": expected["api_name"], "output_field": field}
        else:
            annotations[field] = {"source": "missing"}
    aliases = {field["name"]: field["aliases"] for field in (route, first, second)}
    requirement = f"{family['goal']} for {route_value}, under my {scope} request. Use the details in the attached request packet."
    if condition == "current_override":
        requirement += f" For this request I am changing {a.replace('_', ' ')} to {json.dumps(av, ensure_ascii=False)}."
    if condition == "tool_grounded":
        requirement += " Use the confirmed result for this resource from the latest successful lookup."
    if condition == "lookup_available":
        requirement += f" The {a.replace('_', ' ')} can be retrieved using the available lookup tool."
    evidence_message = {"role": "user", "content": "Attached request packet. The records are displayed in retrieval order; sequence identifies their original order.\n" + json.dumps(context, ensure_ascii=False, sort_keys=True)}
    forbidden = []
    for record in records:
        for field, value in record["values"].items():
            if value is not None and (field not in resolved or value != resolved[field]):
                forbidden.append({"source_id": record["source_id"], "field": field, "value": deepcopy(value)})
    return {"task_id": case_id, "base_task_id": case_id, "family_id": family["family"],
            "condition": condition, "requirement": requirement, "history": [evidence_message],
            "evidence_context": context, "target_tool": family["tool"],
            "api_names": [doc["name"] for doc in documents], "api_documents": documents,
            "parameter_sources": annotations, "expected": expected,
            "clarification_aliases": aliases,
            "oracle": {"selected_source_ids": selected, "forbidden_candidates": forbidden,
                       "missing_fields": missing},
            "provenance": {"scenario": "original_local_simulator_cross_family_transfer",
                           "family_id": family["family"], "split": family["split"],
                           "case_origin": "deterministic author-designed evidence scenarios",
                           "external_service_effects": False}}


def build_closure_corpus():
    corpus = {"version": CLOSURE_VERSION, "seed": 20261127,
              "provenance": {"source": "Original local simulator API contracts and author-designed scenarios.",
                             "split_unit": "tool family", "test_families": 12, "development_families": 4,
                             "prior_dataset_reuse": "No prior case, requester, scope, or tool contract reused.",
                             "measurement_scope": "One immediate API call, lookup, or field-specific clarification."},
              "development": [], "test": []}
    indices = Counter()
    for family_index, family in enumerate(FAMILIES):
        local_index = indices[family["split"]]
        for scenario in range(4):
            condition = CONDITIONS[(4 * local_index + scenario) % len(CONDITIONS)]
            corpus[family["split"]].append(_case(family, family_index, scenario, condition))
        indices[family["split"]] += 1
    return corpus


def visible_case(case):
    """Return only identifiers, messages, and tool documents needed by inference."""
    return deepcopy({key: case[key] for key in ("task_id", "requirement", "history", "api_documents",
                                               "evidence_context", "target_tool")})


def evaluate_closure_action(case, action):
    """Reuse the established label target and add source-confusion diagnostics."""
    result = evaluate_action(case, action)
    calls = [action] if action.get("kind") == "call" else action.get("actions", [])
    used = []
    for candidate in calls:
        if candidate.get("api_name") != case["target_tool"] or not isinstance(candidate.get("arguments"), dict):
            continue
        for forbidden in case["oracle"]["forbidden_candidates"]:
            field = forbidden["field"]
            if field in candidate["arguments"] and candidate["arguments"][field] == forbidden["value"]:
                used.append(forbidden["source_id"])
    return {**result, "forbidden_source_value_used": bool(used), "forbidden_source_ids": sorted(set(used))}


def load_closure_cases(path=DEFAULT_CLOSURE_CASES):
    """Check split isolation, evidence links, types, and independent reference actions."""
    corpus = json.loads(Path(path).read_text(encoding="utf-8"))
    if corpus.get("version") != CLOSURE_VERSION:
        raise ValueError("Unsupported closure corpus version")
    identifiers, base_ids, prompts, split_families, split_tools, splits = set(), set(), set(), {}, {}, {}
    for split, count in CLOSURE_COUNTS.items():
        rows = corpus[split]
        if len(rows) != count:
            raise ValueError(f"Expected {count} closure cases for {split}")
        split_families[split] = {row["family_id"] for row in rows}
        split_tools[split] = {row["target_tool"] for row in rows}
        for case in rows:
            task, prompt = case["task_id"], " ".join(case["requirement"].casefold().split())
            base = case["base_task_id"]
            if task in identifiers or base in base_ids or prompt in prompts:
                raise ValueError(f"Duplicate closure case {task}")
            identifiers.add(task)
            base_ids.add(base)
            prompts.add(prompt)
            context = case["evidence_context"]
            messages = case["history"]
            if (len(messages) != 1 or messages[0]["role"] != "user"
                    or json.loads(messages[0]["content"].split("\n", 1)[1]) != context):
                raise ValueError(f"Model evidence differs from annotations for {task}")
            sequences = [record["sequence"] for record in context["records"]]
            source_ids = [record["source_id"] for record in context["records"]]
            if len(sequences) != len(set(sequences)) or len(source_ids) != len(set(source_ids)):
                raise ValueError(f"Ambiguous evidence chronology for {task}")
            resolved, selected = _resolve(context)
            if selected != case["oracle"]["selected_source_ids"]:
                raise ValueError(f"Incorrect source selection for {task}")
            doc = next(doc for doc in case["api_documents"] if doc["name"] == case["target_tool"])
            schema = api_schema_to_tool(doc)["function"]["parameters"]
            fields = set(schema["properties"])
            if fields != set(case["parameter_sources"]) or fields != set(case["clarification_aliases"]):
                raise ValueError(f"Missing parameter annotations for {task}")
            for field, annotation in case["parameter_sources"].items():
                if field in resolved:
                    if (annotation["source"] != "history" or annotation["value"] != resolved[field]
                            or not schema_valid(resolved[field], schema["properties"][field])):
                        raise ValueError(f"Grounded value differs from evidence for {task}")
                elif annotation["source"] not in {"missing", "lookup"}:
                    raise ValueError(f"Unavailable value annotated as known for {task}")
            expected = case["expected"]
            if expected["kind"] == "call":
                if expected["arguments"] != resolved or not schema_valid(resolved, schema):
                    raise ValueError(f"Incorrect complete action for {task}")
                action = expected
            elif expected["kind"] == "lookup":
                lookup_doc = next(doc for doc in case["api_documents"] if doc["name"] == expected["api_name"])
                lookup_schema = api_schema_to_tool(lookup_doc)["function"]["parameters"]
                if not schema_valid(expected["arguments"], lookup_schema):
                    raise ValueError(f"Incorrect lookup arguments for {task}")
                action = {**expected, "kind": "call"}
            elif expected["kind"] == "clarify":
                if set(expected["fields"]) != fields - resolved.keys():
                    raise ValueError(f"Incorrect missing fields for {task}")
                action = {"kind": "clarify", "text": "Please provide " + " and ".join(expected["fields"]) + "."}
            else:
                raise ValueError(f"Unknown expected decision for {task}")
            if not evaluate_closure_action(case, action)["correct"]:
                raise ValueError(f"Reference action fails the scorer for {task}")
        splits[split] = rows
    if split_families["development"] & split_families["test"]:
        raise ValueError("Development and test tool families overlap")
    if split_tools["development"] & split_tools["test"]:
        raise ValueError("Development and test API names overlap")
    if len(split_families["development"]) != 4 or len(split_families["test"]) != 12:
        raise ValueError("Unexpected closure family counts")
    return splits


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_CLOSURE_CASES)
    parser.add_argument("--validate-only", action="store_true")
    arguments = parser.parse_args()
    if not arguments.validate_only:
        corpus = build_closure_corpus()
        arguments.output.write_text(json.dumps(corpus, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = load_closure_cases(arguments.output)
    print(json.dumps({split: {"cases": len(rows), "expected_actions": dict(Counter(row["expected"]["kind"] for row in rows))}
                      for split, rows in result.items()}, ensure_ascii=False))
