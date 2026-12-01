"""Checks for provenance-preserving treatment of extracted facts."""
import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from closure_prose_evidence import bindings, degrade, parse_extractions, prose_packet, reference_bindings
from memory_closure_transfer import transfer_cohort
from run_closure_prose_evidence import balanced_subset, canonical_extraction


class TestProseEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits, _, _ = transfer_cohort()

    def test_rendered_entries_preserve_reference_values_and_sources(self):
        for rows in self.splits.values():
            for row in rows:
                _, entries, context = prose_packet(row)
                exact = canonical_extraction(row)
                self.assertEqual(bindings(exact, entries, context, validate=True), reference_bindings(row))

    def test_missing_latest_entry_does_not_revive_the_old_value(self):
        row = next(row for row in self.splits["test"] if row["category"] == "latest_authorized")
        _, entries, context = prose_packet(row)
        exact = deepcopy(canonical_extraction(row))
        field, newest = next((key, value["source"]) for key, value in reference_bindings(row).items()
                             if value["source"] == "R5")
        del exact[newest][field]
        self.assertNotIn(field, bindings(exact, entries, context, validate=True))

    def test_duplicate_citations_do_not_keep_the_first_convenient_value(self):
        response = {"choices": [{"finish_reason": "stop", "message": {"content":
                    '{"entries":[{"id":"R1","fields":{"name":"A"}},{"id":"R1","fields":{"name":"B"}}]}'}}]}
        result, status = parse_extractions(response, [{"id": "R1"}], {"properties": {"name": {"type": "string"}}})
        self.assertEqual((result, status), ({}, "ok"))

    def test_pressure_sampling_is_reproducible_and_nested(self):
        exemplar = {"R1": {"a": "alpha", "b": 3}, "CURRENT": {"c": ["d"]}}
        low = degrade(exemplar, "a", .25, False)
        high = degrade(exemplar, "a", .50, False)
        self.assertEqual(low, degrade(exemplar, "a", .25, False))
        for source in high:
            self.assertLessEqual(high[source].keys(), low[source].keys())

    def test_pilot_covers_all_twelve_conditions(self):
        rows = self.splits["test"]
        chosen = balanced_subset(rows, 12)
        self.assertEqual(len(chosen), 12)
        self.assertEqual({row["category"] for row in chosen}, {row["category"] for row in rows})
