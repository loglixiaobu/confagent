"""Regression tests for runtime-only evidence and the paired replay."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from memory_closure_guard import verify_action


DOCUMENT = {
    "name": "ReserveSeats",
    "description": "Reserve seats for an event.",
    "input_parameters": {"event": {"type": "str"}, "quantity": {"type": "int"}},
}
EVIDENCE = {
    "event": {"value": "Open house", "source": "current_request"},
    "quantity": {"value": 2, "source": "current_request"},
}


def call(tool, **arguments):
    return {"kind": "call", "api_name": tool, "arguments": arguments}


class MemoryClosureGuardTests(unittest.TestCase):
    def test_preserves_an_already_grounded_action(self):
        action = call("ReserveSeats", event="Open house", quantity=2)
        result = verify_action(action, target_document=DOCUMENT, evidence=EVIDENCE)
        self.assertEqual(result["final"], action)
        self.assertEqual(result["status"], "pass")

    def test_repairs_only_the_unsupported_argument(self):
        action = call("ReserveSeats", event="Open house", quantity=True)
        result = verify_action(action, target_document=DOCUMENT, evidence=EVIDENCE)
        self.assertEqual(result["repaired_fields"], ["quantity"])
        self.assertEqual(result["final"]["arguments"], {"event": "Open house", "quantity": 2})

    def test_does_not_invent_a_value_when_only_one_field_is_missing(self):
        action = call("ReserveSeats", event="Open house", quantity=2)
        result = verify_action(action, target_document=DOCUMENT, evidence={"event": EVIDENCE["event"]})
        self.assertEqual(result["final"], {"kind": "clarify", "text": "Please provide the quantity."})

    def test_uses_a_grounded_available_lookup_before_the_business_call(self):
        action = call("ReserveSeats", event="Open house", quantity=2)
        lookup = call("CheckCapacity", event="Open house")
        result = verify_action(action, target_document=DOCUMENT, evidence={"event": EVIDENCE["event"]},
                               lookup_action=lookup)
        self.assertEqual(result["final"], lookup)

    def test_wrong_tool_is_blocked_without_replacing_it_with_a_business_call(self):
        action = call("CancelSeats", event="Open house", quantity=2)
        result = verify_action(action, target_document=DOCUMENT, evidence=EVIDENCE)
        self.assertEqual(result["final"]["kind"], "other")
        self.assertEqual(result["status"], "blocked_wrong_tool")
