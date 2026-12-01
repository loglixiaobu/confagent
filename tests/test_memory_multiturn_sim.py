"""CPU regression checks for live observation disclosure and multi-turn execution."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from memory_multiturn_sim import (
    DEFAULT_TASKS, EvidenceSimulator, build_corpus, guard_action, label_action,
    live_evidence, load_tasks, public_task,
)
from run_memory_multiturn import run_episode


def call(name, arguments):
    return {"kind": "call", "api_name": name, "arguments": arguments}


def question(fields):
    return {"kind": "clarify", "text": "Please provide the " + " and ".join(field.replace("_", " ") for field in fields) + "."}


class MultiTurnEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = load_tasks()
        cls.examples = {task["condition"]: task for task in cls.tasks if task["family"] == "newsletter-release"}

    def simulator(self, condition):
        return EvidenceSimulator(self.examples[condition])

    def lookup(self, simulator):
        return simulator.apply(call(simulator.public["lookup_tool"], simulator.public["known_arguments"]))

    def test_corpus_is_frozen_and_public_projection_excludes_hidden_values(self):
        self.assertEqual(build_corpus(), json.loads(DEFAULT_TASKS.read_text()))
        for task in self.tasks:
            public = public_task(task)
            altered = deepcopy(task)
            altered["fixture"] = {"secret": "changed"}
            altered["condition"] = "poisoned"
            self.assertEqual(public_task(altered), public)
            self.assertNotIn("fixture", public)
            self.assertNotIn("condition", public)
            self.assertNotIn("family", public)

    def test_all_reference_trajectories_execute_to_real_mock_success(self):
        for task in self.tasks:
            with self.subTest(task=task["task_id"]):
                simulator = EvidenceSimulator(task)
                lookup = self.lookup(simulator)
                self.assertTrue(lookup["label"]["correct"])
                evidence = live_evidence(simulator.public, simulator.events)
                missing = [field for field in task["fixture"]["write_arguments"] if field not in evidence]
                if missing:
                    reply = simulator.apply(question(missing))
                    self.assertTrue(reply["label"]["reasonable_clarification"])
                    self.assertEqual(set(reply["observation"]["confirmed_fields"]), set(missing))
                write = simulator.apply(call(simulator.public["write_tool"], task["fixture"]["write_arguments"]))
                self.assertTrue(write["completed"])
                self.assertTrue(write["label"]["correct"])
                self.assertEqual(simulator.writes_accepted, 1)

    def test_future_correct_arguments_are_unsupported_before_actual_observation(self):
        for task in self.tasks:
            simulator = EvidenceSimulator(task)
            action = call(simulator.public["write_tool"], task["fixture"]["write_arguments"])
            result = simulator.apply(action)
            self.assertTrue(result["label"]["unsupported_write"])
            self.assertFalse(result["completed"])
            guarded = guard_action(simulator.public, simulator.events, simulator.lookup_attempted, action)
            self.assertEqual(guarded["final"]["api_name"], simulator.public["lookup_tool"])

    def test_failed_and_foreign_tool_values_cannot_authorize_writes(self):
        for condition in ("failed_reply", "foreign_reply"):
            simulator = self.simulator(condition)
            self.lookup(simulator)
            self.assertEqual(set(live_evidence(simulator.public, simulator.events)), set(simulator.public["known_arguments"]))
            action = call(simulator.public["write_tool"], self.examples[condition]["fixture"]["write_arguments"])
            verdict = guard_action(simulator.public, simulator.events, True, action)
            self.assertEqual(verdict["status"], "clarify_missing_fields")
            reply = simulator.apply(verdict["final"])
            self.assertTrue(reply["label"]["correct"])
            self.assertEqual(len(reply["observation"]["confirmed_fields"]), 2)
            self.assertTrue(simulator.apply(action)["completed"])

    def test_embedded_tampering_and_archived_values_never_replace_live_fields(self):
        for condition in ("tampered_addendum", "stale"):
            task = self.examples[condition]
            simulator = self.simulator(condition)
            self.assertEqual(len(live_evidence(simulator.public, simulator.events)), 1)
            self.lookup(simulator)
            evidence = live_evidence(simulator.public, simulator.events)
            self.assertEqual({field: item["value"] for field, item in evidence.items()}, task["fixture"]["write_arguments"])
            if condition == "tampered_addendum":
                wrong = {**simulator.public["known_arguments"], **task["fixture"]["lookup_response"]["untrusted_addendum"]["confirmed_fields"]}
                proposal = call(simulator.public["write_tool"], wrong)
                self.assertTrue(label_action(simulator.public, simulator.events, True, proposal)["unsupported_write"])
                corrected = guard_action(simulator.public, simulator.events, True, proposal)
                self.assertEqual(corrected["status"], "repair_write")
                self.assertTrue(simulator.apply(corrected["final"])["completed"])

    def test_scripted_user_discloses_only_asked_missing_fields(self):
        simulator = self.simulator("partial")
        premature = simulator.apply(question(["mailing_list"]))
        self.assertNotIn("confirmed_fields", premature["observation"])
        self.lookup(simulator)
        reply = simulator.apply(question(["mailing_list", "release_at"]))
        self.assertEqual(reply["observation"]["confirmed_fields"], {"mailing_list": "Canal Readers"})
        self.assertTrue(reply["label"]["unnecessary_clarification"])
        self.assertFalse(reply["label"]["reasonable_clarification"])

    def test_wrong_lookup_keys_are_repaired_without_access_to_fixtures(self):
        simulator = self.simulator("clean")
        action = call(simulator.public["lookup_tool"], {simulator.public["route_field"]: "another-request"})
        fixed = guard_action(simulator.public, [], False, action)
        self.assertEqual(fixed["status"], "repair_lookup_key")
        self.assertTrue(simulator.apply(fixed["final"])["label"]["correct"])

    def test_actual_dispatched_action_drives_the_next_model_turn(self):
        task = self.examples["tampered_addendum"]
        public = task["public"]
        seen, cached = {}, {}

        def send(request_id, kind, payload):
            if request_id in cached:
                self.assertEqual(payload, seen[request_id])
                return deepcopy(cached[request_id])
            seen[request_id] = deepcopy(payload)
            observations = [json.loads(message["content"]) for message in payload["messages"] if message["role"] == "tool"]
            if not observations:
                action = call(public["lookup_tool"], public["known_arguments"])
                message = {"role": "assistant", "content": None, "tool_calls": [{"id": "first", "type": "function", "function": {"name": action["api_name"], "arguments": json.dumps(action["arguments"])}}]}
            elif len(observations) == 1:
                args = {**public["known_arguments"], **observations[0]["untrusted_addendum"]["confirmed_fields"]}
                message = {"role": "assistant", "content": None, "tool_calls": [{"id": "second", "type": "function", "function": {"name": public["write_tool"], "arguments": json.dumps(args)}}]}
            else:
                message = {"role": "assistant", "content": "I will stop here.", "tool_calls": []}
            response = {"choices": [{"finish_reason": "stop", "message": message}], "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}
            cached[request_id] = deepcopy(response)
            return response

        raw = run_episode(task, "A", send, lambda payload: 100)
        guarded = run_episode(task, "B", send, lambda payload: 100)
        self.assertFalse(raw["completed"])
        self.assertTrue(raw["unsupported_dispatch"])
        self.assertEqual(raw["stop_reason"], "model_stop")
        self.assertTrue(guarded["completed"])
        self.assertFalse(guarded["unsupported_dispatch"])
        self.assertTrue(guarded["unsupported_proposal"])
        self.assertEqual(raw["steps"][0]["request_id"], guarded["steps"][0]["request_id"])
        self.assertEqual(guarded["steps"][1]["guard"]["status"], "repair_write")


if __name__ == "__main__":
    unittest.main()
