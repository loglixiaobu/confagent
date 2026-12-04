"""Checkpointed local Qwen inference with small batches and optional JSON constraints."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import time

from collect_new_signals import sha
from prose_qwen_backend import CONTEXT, QwenReplica, assistant_message
from run_prose_recovery import Requests

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
BATCH = 4


def provenance(model, gpus, sources, *, constrained=False):
    files = ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
             "model.safetensors.index.json")
    return {"model": "Qwen/Qwen3-8B", "revision": REVISION,
            "model_metadata_sha256": {name: sha(model / name) for name in files},
            "source_sha256": {name: sha(ROOT / "code" / name) for name in sources},
            "execution": {"gpus": gpus, "batch_max": BATCH, "context": CONTEXT,
                          "precision": "bfloat16", "decoding": "greedy", "thinking": False,
                          **{pkg: version(pkg) for pkg in ["torch", "transformers"]
                             + (["lm-format-enforcer"] if constrained else [])}}}


class BatchedQwen(QwenReplica):
    def __init__(self, model, gpu, *, constrained):
        super().__init__(model, gpu)
        self.tokenizer_data = None
        if constrained:
            from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data

            self.tokenizer_data = build_token_enforcer_tokenizer_data(self.tokenizer)
        self.queue = Queue()
        self.worker = Thread(target=self.serve, daemon=True)
        self.worker.start()

    def close(self):
        self.queue.put(None)
        self.worker.join()

    def generate(self, payload):
        response = Future()
        self.queue.put((payload, response))
        return response.result()

    def render(self, payload):
        messages = deepcopy(payload["messages"])
        for message in messages:
            for call in message.get("tool_calls") or []:
                function = call["function"]
                if isinstance(function["arguments"], str):
                    function["arguments"] = json.loads(function["arguments"])
        return self.tokenizer.apply_chat_template(messages, tools=payload.get("tools"), enable_thinking=False,
                                                  add_generation_prompt=True, tokenize=True, return_dict=False)

    @staticmethod
    def signature(payload):
        return payload["max_tokens"], "response_schema" in payload, payload.get("score_tokens", False)

    def serve(self):
        pending = []
        while True:
            first = pending.pop(0) if pending else self.queue.get()
            if first is None:
                return
            signature = self.signature(first[0])
            group, remaining = [first], []
            for job in pending:
                if job is not None and len(group) < BATCH and self.signature(job[0]) == signature:
                    group.append(job)
                else:
                    remaining.append(job)
            pending = remaining
            deadline = time.monotonic() + .075
            while len(group) < BATCH and None not in pending:
                try:
                    job = self.queue.get(timeout=max(0., deadline - time.monotonic()))
                except Empty:
                    break
                if job is not None and self.signature(job[0]) == signature:
                    group.append(job)
                else:
                    pending.append(job)
            try:
                for (_, future), response in zip(group, self.generate_batch([p for p, _ in group]), strict=True):
                    future.set_result(response)
            except Exception as error:
                for _, future in group:
                    if not future.done():
                        future.set_exception(error)

    def generate_batch(self, payloads):
        torch = self.torch
        cap, constrained, scored = self.signature(payloads[0])
        prompts = [self.render(payload) for payload in payloads]
        width = max(map(len, prompts))
        if width + cap > CONTEXT:
            raise ValueError(f"Batch exceeds the {CONTEXT}-token context")
        input_ids = torch.tensor([[self.tokenizer.pad_token_id] * (width - len(p)) + p for p in prompts],
                                 device=self.device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=self.device)
        kwargs = {}
        if constrained:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn

            callbacks = [build_transformers_prefix_allowed_tokens_fn(
                self.tokenizer_data, JsonSchemaParser(payload["response_schema"])) for payload in payloads]
            kwargs["prefix_allowed_tokens_fn"] = lambda index, tokens: callbacks[index](0, tokens)
        token_scores = []
        if scored:
            from transformers import LogitsProcessorList

            def collect(_, scores):
                scores_f32 = scores.float()
                token_scores.append(scores_f32.amax(dim=-1) - scores_f32.logsumexp(dim=-1))
                return scores

            kwargs["logits_processor"] = LogitsProcessorList([collect])
        started = time.perf_counter()
        with torch.inference_mode(), torch.cuda.device(self.device):
            generated = self.model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=cap,
                                            do_sample=False, temperature=None, top_p=None, top_k=None,
                                            pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.eos,
                                            use_cache=True, **kwargs)[:, width:].tolist()
            logprobs = torch.stack(token_scores).T.tolist() if token_scores else None
        elapsed = time.perf_counter() - started
        results = []
        for index, (output, payload, prompt) in enumerate(zip(generated, payloads, prompts, strict=True)):
            stop = next((offset for offset, token in enumerate(output) if token in self.eos), None)
            output = output if stop is None else output[:stop + 1]
            text = self.tokenizer.decode(output, skip_special_tokens=True)
            message = assistant_message(text) if payload.get("tools") else {"role": "assistant", "content": text}
            finish = ("tool_calls" if message.get("tool_calls") else "stop") if stop is not None else "length"
            result = {"choices": [{"message": message, "finish_reason": finish}], "raw_text": text,
                      "latency_s": elapsed, "batch_size": len(payloads),
                      "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(output),
                                "total_tokens": len(prompt) + len(output)}}
            if logprobs is not None:
                values = logprobs[index][:stop if stop is not None else len(output)]
                result["mean_token_logprob"] = sum(values) / len(values) if values else None
            results.append(result)
        return results


def run_tasks(tasks, gpus, model, directory, evaluate, *, constrained=False):
    """Evaluate each task on its assigned replica and retain deterministic ledger IDs."""
    directory.mkdir(exist_ok=True, parents=True)
    replicas = []
    try:
        for gpu in gpus:
            replicas.append(BatchedQwen(model, gpu, constrained=constrained))
            print(f"Loaded Qwen on GPU {gpu}", flush=True)
        senders = [Requests(directory, gpu, replica) for gpu, replica in zip(gpus, replicas, strict=True)]

        def run(index_task):
            index, task = index_task
            lane = index % len(replicas)
            result = evaluate(task, senders[lane], lambda payload: len(replicas[lane].render(payload)))
            print(f"GPU {gpus[lane]} finished {task.get('id', task.get('task_id'))}", flush=True)
            return result

        with ThreadPoolExecutor(max_workers=BATCH * len(replicas)) as pool:
            return list(pool.map(run, enumerate(tasks)))
    finally:
        for replica in replicas:
            replica.close()
