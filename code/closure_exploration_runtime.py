"""Cached, temperature-gated Qwen inference for the exploratory runs."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from threading import Lock
import json
import time

import httpx
from openai import OpenAI

from memory_agent import QwenPromptCounter
from run_memory_experiment import LoggedRequests
from run_memory_versioned_boundaries import framed


class ExperimentRequests(LoggedRequests):
    def __init__(self, client, output, health, gpu):
        super().__init__([client], output)
        self.health = health
        self.gpu = gpu

    def send(self, request_id, kind, payload, *, replica_index=0):
        if self.gpu is not None and request_id not in self.completed:
            deadline = time.monotonic() + 300
            while True:
                state = json.loads(self.health.read_text(encoding="utf-8"))
                if (abs(time.time() - state["updated_at"]) > 10 or state.get("error")
                        or self.gpu not in state["authorized_gpus"] or state["status"] in {"error", "stopped"}):
                    raise RuntimeError("Inference temperature monitor is unavailable")
                workers = state["workers"].get(str(self.gpu), [])
                temperature = state["temperatures"].get(str(self.gpu))
                if (temperature is not None and temperature < state["pause_at"] and workers
                        and not set(workers) & set(state["paused_workers"])):
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("Waited five minutes for safe inference temperature")
                time.sleep(0.8)
        if kind == "decision":
            payload = framed(payload)
        return super().send(request_id, kind, payload, replica_index=replica_index)


@contextmanager
def inference(endpoint, model_path, output, health, gpu, model_name):
    if (gpu is None) != (health is None):
        raise ValueError("GPU inference requires a temperature monitor")
    tokenizer = QwenPromptCounter(model_path)
    tokenizer_lock = Lock()

    def count_prompt(payload, *, decision=False):
        with tokenizer_lock:
            return tokenizer(framed(payload) if decision else payload)

    with OpenAI(base_url=endpoint, api_key="EMPTY", http_client=httpx.Client(trust_env=False, timeout=300),
                max_retries=0) as client:
        model = next((row for row in client.models.list().data if row.id == model_name), None)
        if (model is None or not model.root or Path(model.root).resolve() != model_path.resolve()
                or (model.model_extra or {}).get("max_model_len") != 8192):
            raise ValueError(f"Unexpected checkpoint on {endpoint}")
        metadata = model.model_extra or {}
        if gpu is None and metadata.get("backend") != "transformers_cpu" and metadata.get("compute_device") != "cpu":
            raise ValueError("CPU inference requires a CPU endpoint")
        yield ExperimentRequests(client, output, health, gpu), count_prompt
