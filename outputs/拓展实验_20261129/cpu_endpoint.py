"""Local CPU Transformers endpoint with token accounting and Hermes tool parsing."""
from __future__ import annotations

import asyncio
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue
import re
import threading
import time
import uuid

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from transformers import AutoModelForCausalLM, AutoTokenizer
import uvicorn

MODEL_PATH = Path(os.environ["CONFAGENT_CPU_MODEL"]).resolve()
MODEL_ID = MODEL_PATH.name
STATE = Path(os.environ["CONFAGENT_CPU_STATE"])
STATE.mkdir(parents=True, exist_ok=True)
THREADS = int(os.environ.get("CONFAGENT_CPU_THREADS", "12"))
PORT = int(os.environ.get("CONFAGENT_CPU_PORT", "18009"))
CONTEXT = 8192
MAX_BATCH = 2
app = FastAPI()
jobs = queue.Queue()
log_lock = threading.Lock()
tool_pattern = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def record(name, value):
    with log_lock, (STATE / name).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def tool_message(raw):
    calls = []
    ranges = []
    for match in tool_pattern.finditer(raw):
        try:
            value = json.loads(match.group(1))
            if not isinstance(value, dict) or not isinstance(value.get("name"), str):
                continue
            arguments = value.get("arguments")
            if isinstance(arguments, str):
                parsed_arguments = json.loads(arguments)
            else:
                parsed_arguments = arguments
            if not isinstance(parsed_arguments, dict):
                continue
            calls.append({
                "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {
                    "name": value["name"],
                    "arguments": json.dumps(parsed_arguments, ensure_ascii=False, separators=(",", ":")),
                },
            })
            ranges.append(match.span())
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    remainder = raw
    for start, end in reversed(ranges):
        remainder = remainder[:start] + remainder[end:]
    message = {"role": "assistant", "content": remainder.strip() or None}
    if calls:
        message["tool_calls"] = calls
    return message


def render(body):
    messages = deepcopy(body.get("messages"))
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    for message in messages:
        for call in message.get("tool_calls") or []:
            arguments = call.get("function", {}).get("arguments")
            if isinstance(arguments, str):
                call["function"]["arguments"] = json.loads(arguments)
    tools = body.get("tools")
    if body.get("tool_choice") == "none":
        tools = None
    return tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=True, return_dict=False,
        add_generation_prompt=True, enable_thinking=False,
    )


@dataclass
class Job:
    body: dict
    tokens: list
    max_tokens: int
    future: Future
    submitted: float

    @property
    def signature(self):
        return self.max_tokens, bool(self.body.get("logprobs")), int(self.body.get("top_logprobs") or 0)


def logprobs_for(scores, index, generated, top_n):
    content = []
    for position, identifier in enumerate(generated):
        probabilities = torch.log_softmax(scores[position][index].float(), dim=-1)
        token_text = tokenizer.decode([identifier], skip_special_tokens=False)
        top = []
        if top_n:
            values, identifiers = torch.topk(probabilities, top_n)
            for probability, token_id in zip(values.tolist(), identifiers.tolist()):
                text = tokenizer.decode([token_id], skip_special_tokens=False)
                top.append({"token": text, "logprob": probability, "bytes": list(text.encode("utf-8"))})
        content.append({
            "token": token_text, "logprob": probabilities[identifier].item(),
            "bytes": list(token_text.encode("utf-8")), "top_logprobs": top,
        })
    return {"content": content, "refusal": None}


def run_batch(batch):
    width = max(len(job.tokens) for job in batch)
    input_ids = torch.full((len(batch), width), tokenizer.pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for index, job in enumerate(batch):
        input_ids[index, -len(job.tokens):] = torch.tensor(job.tokens)
        attention_mask[index, -len(job.tokens):] = 1
    want_scores = bool(batch[0].body.get("logprobs"))
    started = time.monotonic()
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids, attention_mask=attention_mask,
            max_new_tokens=batch[0].max_tokens, do_sample=False, use_cache=True,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=eos_ids,
            return_dict_in_generate=True, output_scores=want_scores,
        )
    elapsed = time.monotonic() - started
    for index, job in enumerate(batch):
        identifiers = generated.sequences[index, width:].tolist()
        stopped = False
        for offset, identifier in enumerate(identifiers):
            if identifier in eos_ids:
                identifiers = identifiers[:offset + 1]
                stopped = True
                break
        raw = tokenizer.decode(identifiers, skip_special_tokens=True)
        stop_strings = job.body.get("stop") or []
        if isinstance(stop_strings, str):
            stop_strings = [stop_strings]
        for stop in stop_strings:
            if stop in raw:
                raw = raw.split(stop, 1)[0]
                stopped = True
        message = tool_message(raw)
        finish_reason = "stop" if stopped or len(identifiers) < job.max_tokens else "length"
        if message.get("tool_calls") and finish_reason == "stop":
            finish_reason = "tool_calls"
        response = {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion", "created": int(time.time()), "model": MODEL_ID,
            "choices": [{
                "index": 0, "message": message, "finish_reason": finish_reason,
                "logprobs": logprobs_for(generated.scores, index, identifiers, job.signature[2])
                if want_scores else None,
            }],
            "usage": {
                "prompt_tokens": len(job.tokens), "completion_tokens": len(identifiers),
                "total_tokens": len(job.tokens) + len(identifiers),
            },
        }
        record("requests.jsonl", {
            "time": time.time(), "request": job.body, "response": response, "raw": raw,
            "generation_s": elapsed, "queue_s": started - job.submitted,
            "batch_size": len(batch), "backend": "transformers_cpu_float32",
        })
        if not job.future.cancelled():
            job.future.set_result(response)
    record("batches.jsonl", {
        "time": time.time(), "batch_size": len(batch), "generation_s": elapsed,
        "generated_slots": int(generated.sequences.shape[1] - width) * len(batch),
    })


def worker():
    pending = []
    while True:
        first = pending.pop(0) if pending else jobs.get()
        batch = [first]
        deadline = time.monotonic() + 0.05
        while len(batch) < MAX_BATCH and time.monotonic() < deadline:
            try:
                candidate = jobs.get(timeout=max(0.001, deadline - time.monotonic()))
            except queue.Empty:
                break
            if candidate.signature == first.signature:
                batch.append(candidate)
            else:
                pending.append(candidate)
        try:
            run_batch(batch)
        except Exception as error:
            record("errors.jsonl", {"time": time.time(), "error": repr(error)})
            for job in batch:
                if not job.future.cancelled():
                    job.future.set_exception(error)


@app.get("/health")
async def health():
    return {"status": "healthy", "backend": "cpu", "model": MODEL_ID, "queued": jobs.qsize()}


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{
        "id": MODEL_ID, "object": "model", "created": int(time.time()),
        "owned_by": "local", "root": str(MODEL_PATH.resolve()), "parent": None,
        "max_model_len": CONTEXT, "dtype": "float32", "backend": "transformers_cpu",
        "cpu_threads": THREADS, "enable_thinking": False, "max_batch_size": MAX_BATCH,
    }]}


@app.post("/tokenize")
async def tokenize(body: dict):
    try:
        if "messages" in body:
            tokens = render(body)
        else:
            tokens = tokenizer.encode(body["prompt"], add_special_tokens=body.get("add_special_tokens", True))
        return {"count": len(tokens), "tokens": tokens, "max_model_len": CONTEXT}
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(400, str(error)) from error


@app.post("/v1/chat/completions")
async def completions(body: dict):
    try:
        if body.get("model") != MODEL_ID:
            raise ValueError(f"Model must be {MODEL_ID}")
        if body.get("stream"):
            raise ValueError("This CPU endpoint supports non-streaming requests")
        if body.get("n", 1) != 1 or body.get("temperature", 0) != 0:
            raise ValueError("This CPU endpoint uses one greedy completion")
        if body.get("chat_template_kwargs", {}).get("enable_thinking"):
            raise ValueError("This CPU endpoint requires enable_thinking=false")
        if body.get("tool_choice", "auto") not in ("auto", "none"):
            raise ValueError("tool_choice supports auto or none")
        max_tokens = body.get("max_tokens", body.get("max_completion_tokens", 256))
        if type(max_tokens) is not int or not 1 <= max_tokens < CONTEXT:
            raise ValueError("max_tokens must be a positive integer below8192")
        tokens = render(body)
        if len(tokens) + max_tokens > CONTEXT:
            raise ValueError("Prompt plus completion exceeds8192tokens")
        if not 0 <= int(body.get("top_logprobs") or 0) <= 20:
            raise ValueError("top_logprobs must be between0and20")
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(400, str(error)) from error
    future = Future()
    jobs.put(Job(body, tokens, max_tokens, future, time.monotonic()))
    return await asyncio.wrap_future(future)


if __name__ == "__main__":
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    began = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH), dtype=torch.float32, local_files_only=True, attn_implementation="sdpa",
    )
    model.eval()
    if any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise RuntimeError("CPU endpoint has a non-CPU parameter")
    eos_ids = model.generation_config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else list(eos_ids)
    atomic_json(STATE / "manifest.json", {
        "pid": os.getpid(), "model_id": MODEL_ID, "model_path": str(MODEL_PATH),
        "device": "cpu", "dtype": "float32", "threads": THREADS, "context": CONTEXT,
        "max_batch_size": MAX_BATCH, "enable_thinking": False, "load_s": time.monotonic() - began,
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "endpoint": f"http://127.0.0.1:{PORT}/v1",
    })
    threading.Thread(target=worker, daemon=True, name="CPUGenerationWorker").start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, access_log=True)
