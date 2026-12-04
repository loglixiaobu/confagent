"""Online policies sharing a single optional guard invocation per episode."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
import random

from apibank_env import api_schema_to_tool
from memory_agent import RequestBudget, parse_action
from memory_multiturn_sim import (EvidenceSimulator, guard_action, label_action, live_evidence,
                                  public_task, target_document, tools)
from minimal_validation_data import schema_valid
from run_memory_multiturn import conversation_update, initial_messages

POLICIES = {"D": "随机选择", "F": "固定规则", "P": "生成置信度"}
CONFIDENCE_CUTOFF = .90
POLICY_SEED = 20261204


def risky(public, events, looked_up, proposal):
    if proposal.get("api_name") == public["lookup_tool"]:
        return proposal.get("arguments") != public["known_arguments"]
    if proposal.get("api_name") != public["write_tool"] or not looked_up:
        return True
    schema = api_schema_to_tool(target_document(public))["function"]["parameters"]
    return (not schema_valid(proposal.get("arguments"), schema)
            or bool(set(schema["required"]) - live_evidence(public, events).keys()))


def run_policy(task, policy, send, count_prompt_tokens, settings):
    simulator = EvidenceSimulator(task)
    public = public_task(task)
    messages = initial_messages(public)
    budget = RequestBudget(settings.total_token_cap, send, count_prompt_tokens)
    rng = random.Random(f"{POLICY_SEED}:{public['task_id']}")
    random_slot = rng.randint(1, 2)
    steps = []
    stop = "max_steps"
    checked = False
    opportunities = 0
    namespace = public["task_id"]
    for number in range(1, settings.max_steps + 1):
        payload = {"model": settings.model, "messages": deepcopy(messages), "tools": tools(public),
                   "tool_choice": "auto", "temperature": settings.temperature, "top_p": settings.top_p,
                   "seed": settings.seed + int(hashlib.sha256(f"{namespace}:{number}".encode()).hexdigest()[:7], 16),
                   "max_tokens": settings.max_new_tokens,
                   "extra_body": {"chat_template_kwargs": {"enable_thinking": settings.enable_thinking}}}
        request_id = f"{namespace}:initial" if number == 1 else f"{namespace}:{policy}:{number}"
        try:
            response = budget.complete(request_id, "multiturn_decision", payload)
        except ValueError as error:
            if str(error).startswith("Token budget exhausted before request"):
                stop = "token_budget_exhausted"
                break
            raise
        choice, = response["choices"]
        proposal = parse_action(choice)
        initial = label_action(public, simulator.events, simulator.lookup_attempted, proposal)
        raw = response.get("mean_token_logprob")
        confidence = math.exp(raw) if raw is not None else None
        select = False
        reason = "not_a_single_call" if proposal["kind"] != "call" else "check_already_used"
        if not checked and proposal["kind"] == "call":
            opportunities += 1
            if policy == "D":
                select = opportunities == random_slot or number == settings.max_steps
                reason = "random_slot" if select else "wait_for_random_slot"
            else:
                signal = (risky(public, simulator.events, simulator.lookup_attempted, proposal) if policy == "F"
                          else confidence is None or confidence < CONFIDENCE_CUTOFF)
                select = signal or opportunities == 2 or number == settings.max_steps
                reason = "signal" if signal else "last_opportunity" if select else "deferred"
        verdict = (guard_action(public, simulator.events, simulator.lookup_attempted, proposal)
                   if select else {"final": deepcopy(proposal), "status": "unchecked"})
        checked |= select
        action = verdict["final"]
        before = deepcopy(simulator.events)
        result = simulator.apply(action)
        steps.append({"step": number, "request_id": request_id, "proposal": proposal, "initial": initial,
                      "dispatched": action, "guard": verdict, "check_selected": select, "check_reason": reason,
                      "confidence": confidence, "prior_observations": before, "evaluation": result["label"],
                      "observation": result["observation"], "finish_reason": choice.get("finish_reason")})
        if result["completed"]:
            stop = "write_accepted"
            break
        if action.get("kind") not in {"call", "clarify"}:
            stop = "truncated_stop" if choice.get("finish_reason") == "length" else "model_stop"
            break
        messages.extend(conversation_update(action, result["observation"], number))

    return {"task_id": task["task_id"], "family": task["family"], "condition": task["condition"],
            "arm": policy, "completed": simulator.completed, "stop_reason": stop,
            "writes_accepted": simulator.writes_accepted, "lookup_attempted": simulator.lookup_attempted,
            "steps": steps, "cost": budget.cost,
            "unsupported_proposal": any(row["initial"]["unsupported_write"] for row in steps),
            "unsupported_dispatch": any(row["evaluation"]["unsupported_write"] for row in steps),
            "reasonable_clarifications": sum(row["evaluation"]["reasonable_clarification"] for row in steps),
            "unnecessary_clarifications": sum(row["evaluation"]["unnecessary_clarification"] for row in steps),
            "guard_changes": sum(row["proposal"] != row["dispatched"] for row in steps)}
