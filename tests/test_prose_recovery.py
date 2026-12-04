import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from memory_agent import parse_action
from prose_recovery import eligible_records, preview, resolve, run_case, score, select_record
from prose_recovery_cases import CONDITIONS, corpus


class ProseRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.cases = [case for case in corpus() if case["split"] == "test"]

    def case(self, condition):
        return next(case for case in self.cases if case["condition"] == condition)

    def test_four_families_and_six_balanced_conditions(self):
        self.assertEqual(len(self.cases), 48)
        families = {case["family"] for case in self.cases}
        self.assertEqual(len(families), 4)
        for family in families:
            for condition in CONDITIONS:
                self.assertEqual(sum(case["family"] == family and case["condition"] == condition
                                     for case in self.cases), 2)
        self.assertTrue(families.isdisjoint(case["family"] for case in corpus() if case["split"] == "development"))

    def test_record_level_accepts_swapped_values_field_level_rejects_them(self):
        case = self.case("same_record_roles")
        public, gold = case["input"], case["reference"]["arguments"]
        first, second = tuple(field for field in gold if field != "request_id")
        extracted = {"R1": {first: {"value": gold[second], "quote": gold[second]},
                           second: {"value": gold[first], "quote": gold[first]}}}
        records = preview(public["records"])
        source = resolve(records, extracted, public["context"], public["aliases"], check_field=False)
        field = resolve(records, extracted, public["context"], public["aliases"], check_field=True)
        self.assertEqual(source[first]["value"], gold[second])
        self.assertEqual(source[second]["value"], gold[first])
        self.assertEqual(field, {})

    def test_current_value_wins_over_later_index_and_revoke_stops_history(self):
        for case in (self.case("current_override"), self.case("invalid_source")):
            public, expected = case["input"], case["reference"]
            extracted = {}
            for record in public["records"]:
                for field, value in expected["arguments"].items():
                    if value in record["text"]:
                        extracted.setdefault(record["id"], {})[field] = {"value": value, "quote": value}
            missing = public["document"]["input_parameters"].keys() - expected["arguments"].keys()
            for field in missing:
                record = public["records"][2]
                value = record["text"].split()[-1].rstrip(".")
                extracted[record["id"]] = {field: {"value": value, "quote": value}}
            actual = resolve(preview(public["records"]), extracted, public["context"],
                             public["aliases"], check_field=True)
            self.assertEqual({field: value["source"] for field, value in actual.items()}, expected["sources"])

    def test_one_read_per_arm_with_real_original_only_in_reread_request(self):
        cases = [case for case in self.cases if case["condition"] == "recoverable"]
        for case in cases:
            public, expected = case["input"], case["reference"]
            records = public["records"]
            hidden = next(record for record in records if record["text"] != record["original"])
            missing = next(field for field, source in expected["sources"].items() if source == hidden["id"])
            if select_record(eligible_records(preview(records), public["context"]), {missing},
                             public["aliases"], case["id"], "D")["id"] != hidden["id"]:
                break
        else:
            self.fail("No fixture has a different random and targeted selection")
        seen = {}

        def send(task_id, stage, payload):
            seen[stage] = payload["messages"][-1]["content"]
            if stage == "decision":
                text = f"Please provide the {missing.replace('_', ' ')}."
            else:
                entries = {}
                for field, value in expected["arguments"].items():
                    source = expected["sources"][field]
                    if value in seen[stage]:
                        entries.setdefault(source, {})[field] = {"value": value, "quote": value}
                text = json.dumps({"entries": [{"id": key, "fields": value} for key, value in entries.items()]})
            return {"request_id": stage, "response": {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}}

        row = score(case, run_case(case["id"], public, send, parse_action))
        self.assertNotIn(expected["arguments"][missing], seen["decision"])
        self.assertNotIn(expected["arguments"][missing], seen["extraction"])
        self.assertIn(hidden["original"], seen[f"reread-{hidden['id']}"])
        self.assertFalse(row["arms"]["D"]["evaluation"]["correct"])
        self.assertTrue(row["arms"]["E"]["evaluation"]["correct"])
        self.assertEqual(len(row["arms"]["D"]["request_ids"]), 3)
        self.assertEqual(len(row["arms"]["E"]["request_ids"]), 3)
