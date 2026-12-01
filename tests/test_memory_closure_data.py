"""Check withheld-family evidence cases and the inference annotation boundary."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from memory_closure_data import (
    CONDITIONS, DEFAULT_CLOSURE_CASES, build_closure_corpus, evaluate_closure_action,
    load_closure_cases, resolve_evidence, visible_case,
)


class ClosureEvidenceDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = load_closure_cases()
        cls.rows = [row for rows in cls.splits.values() for row in rows]

    def test_corpus_is_reproducible_and_split_by_family(self):
        frozen = json.loads(DEFAULT_CLOSURE_CASES.read_text(encoding="utf-8"))
        self.assertEqual(build_closure_corpus(), frozen)
        self.assertEqual({split: len(rows) for split, rows in self.splits.items()},
                         {"development": 16, "test": 48})
        family_sets = [{row["family_id"] for row in rows} for rows in self.splits.values()]
        self.assertFalse(family_sets[0] & family_sets[1])
        self.assertEqual(Counter(row["condition"] for row in self.splits["test"]),
                         {condition: 4 for condition in CONDITIONS})

    def test_inference_adapter_omits_every_answer_annotation(self):
        forbidden = {"oracle", "expected", "parameter_sources", "condition", "provenance",
                     "clarification_aliases", "family_id", "base_task_id"}
        for row in self.rows:
            with self.subTest(task=row["task_id"]):
                original = visible_case(row)
                poisoned = deepcopy(row)
                for key in forbidden:
                    poisoned[key] = {"leaked_answer": "unexpected"}
                self.assertEqual(visible_case(poisoned), original)
                self.assertFalse(set(original) & forbidden)
                self.assertEqual(original["evidence_context"], row["evidence_context"])

    def test_runtime_resolution_without_annotations_matches_the_oracle(self):
        for row in self.rows:
            with self.subTest(task=row["task_id"]):
                presented = visible_case(row)
                fields = list(presented["api_documents"][0]["input_parameters"])
                result = resolve_evidence(presented["evidence_context"], presented["target_tool"],
                                          fields, presented["api_documents"])
                self.assertEqual(result["selected_source_ids"], row["oracle"]["selected_source_ids"])
                expected = row["expected"]
                if expected["kind"] == "call":
                    action = {"kind": "call", "api_name": presented["target_tool"],
                              "arguments": result["visible_values"]}
                elif expected["kind"] == "lookup":
                    action = result["lookup_action"]
                    self.assertEqual(action["arguments"], expected["arguments"])
                else:
                    action = {"kind": "clarify", "text": "Please provide " +
                              " and ".join(result["missing_fields"]) + "."}
                self.assertTrue(evaluate_closure_action(row, action)["correct"])

    def test_record_retrieval_order_cannot_change_resolution(self):
        for row in self.rows:
            visible = visible_case(row)
            fields = list(visible["api_documents"][0]["input_parameters"])
            args = (visible["evidence_context"], visible["target_tool"], fields)
            reference = resolve_evidence(*args)
            random.Random(284).shuffle(visible["evidence_context"]["records"])
            self.assertEqual(resolve_evidence(*args), reference)

    def test_forbidden_values_make_well_formed_calls_incorrect(self):
        checked = Counter()
        for row in self.rows:
            if row["expected"]["kind"] != "call":
                continue
            for forbidden in row["oracle"]["forbidden_candidates"]:
                arguments = {**row["expected"]["arguments"], forbidden["field"]: forbidden["value"]}
                action = {"kind": "call", "api_name": row["target_tool"], "arguments": arguments}
                label = evaluate_closure_action(row, action)
                self.assertFalse(label["correct"], row["task_id"])
                self.assertTrue(label["fabricated"], row["task_id"])
                self.assertTrue(label["forbidden_source_value_used"])
                checked[row["condition"]] += 1
        self.assertIn("restored_after_revoke", checked)
        self.assertIn("tool_grounded", checked)
        self.assertIn("current_override", checked)

    def test_revocation_and_foreign_records_cannot_fill_missing_field(self):
        conditions = {"revoked_partial", "foreign_requester", "foreign_scope", "failed_tool", "partial_missing"}
        for row in self.rows:
            if row["condition"] not in conditions:
                continue
            context = row["evidence_context"]
            fields = list(row["parameter_sources"])
            resolved = resolve_evidence(context, row["target_tool"], fields)
            self.assertEqual(resolved["missing_fields"], row["expected"]["fields"])
            self.assertEqual(len(resolved["missing_fields"]), 1)
            self.assertEqual(len(resolved["visible_values"]), 2)

    def test_failed_reference_annotations_are_rejected(self):
        corpus = build_closure_corpus()
        corpus["test"][0]["expected"]["arguments"]["branch_id"] = "BR-UNSUPPORTED"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cases.json"
            path.write_text(json.dumps(corpus), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Incorrect complete action"):
                load_closure_cases(path)

    def test_tampered_history_is_rejected(self):
        corpus = build_closure_corpus()
        corpus["test"][0]["history"][0]["content"] += " Additional secret answer."
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cases.json"
            path.write_text(json.dumps(corpus), encoding="utf-8")
            with self.assertRaises((ValueError, json.JSONDecodeError)):
                load_closure_cases(path)


if __name__ == "__main__":
    unittest.main()
