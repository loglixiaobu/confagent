import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from memory_multiturn_sim import load_tasks
from multiturn_budget import POLICIES, run_policy
from prose_followup import fill_citations, response_schema
from prose_holdout_cases import holdout
from prose_recovery_cases import corpus
from run_memory_multiturn import Settings


class FollowupTests(unittest.TestCase):
    def test_reread_corpus_is_disjoint_and_balanced(self):
        new, old = holdout(), corpus()
        self.assertEqual(len(new), 48)
        for key in ("id", "family"):
            self.assertTrue({case[key] for case in new}.isdisjoint(case[key] for case in old))
        self.assertEqual(len({case["condition"] for case in new}), 6)

    def test_schema_allows_only_visible_record_ids_and_tool_fields(self):
        schema = response_schema([{"id": "R1"}], {"room": ["room"]})
        entry = schema["properties"]["entries"]["items"]
        self.assertEqual(entry["properties"]["id"]["enum"], ["R1"])
        self.assertEqual(set(entry["properties"]["fields"]["properties"]), {"room"})
        self.assertFalse(entry["properties"]["fields"]["additionalProperties"])

    def test_citation_recovery_rejects_ambiguous_occurrences(self):
        aliases = {"pickup": ["pickup desk"], "return": ["return desk"]}
        extracted = {"R1": {"pickup": {"value": "B12", "quote": "desk notes"}}}
        unique = [{"id": "R1", "text": "The pickup desk is B12. The return desk is B34."}]
        repaired, log = fill_citations(unique, extracted, aliases)
        self.assertEqual(repaired["R1"]["pickup"]["quote"], "The pickup desk is B12.")
        self.assertEqual(log, [{"record": "R1", "field": "pickup"}])
        ambiguous = [{"id": "R1", "text": "The pickup desk is B12. The return desk is also B12."}]
        self.assertEqual(fill_citations(ambiguous, extracted, aliases), (extracted, []))
        self.assertEqual(extracted["R1"]["pickup"]["quote"], "desk notes")

    def test_online_policy_never_exceeds_one_check(self):
        task = load_tasks()[0]
        public = task["public"]

        def respond(*_):
            return {"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [{"function": {
                "name": public["lookup_tool"], "arguments": json.dumps({public["route_field"]: "bad-key"})}}]}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
                "mean_token_logprob": -.5}

        for policy in POLICIES:
            row = run_policy(task, policy, respond, lambda _: 100, Settings(max_steps=3))
            self.assertEqual(sum(step["check_selected"] for step in row["steps"]), 1)
            self.assertEqual(row["cost"]["total_tokens"], 330)
            self.assertTrue(row["lookup_attempted"])
