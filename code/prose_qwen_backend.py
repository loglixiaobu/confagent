"""One local Qwen replica per CUDA device for the prose recovery experiment."""
from __future__ import annotations

import json
import re
import time

TOOL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
CONTEXT = 8192


def assistant_message(text):
    calls = []
    for match in TOOL_BLOCK.finditer(text):
        try:
            body = json.loads(match.group(1))
            if not isinstance(body, dict) or not isinstance(body.get("name"), str):
                continue
            arguments = body.get("arguments")
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if isinstance(arguments, dict):
                calls.append({"type": "function", "function": {
                    "name": body["name"], "arguments": json.dumps(arguments, ensure_ascii=False)}})
        except ValueError:
            continue
    message = {"role": "assistant", "content": TOOL_BLOCK.sub("", text).strip() or None}
    if calls:
        message["tool_calls"] = calls
    return message


class QwenReplica:
    def __init__(self, model_path, gpu):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = torch.device("cuda", gpu)
        with torch.cuda.device(self.device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError(f"GPU {gpu} does not support BF16")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(self.device).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = [eos] if isinstance(eos, int) else eos

    def generate(self, payload):
        started = time.perf_counter()
        encoded = self.tokenizer.apply_chat_template(
            payload["messages"], tools=payload.get("tools"), enable_thinking=False,
            add_generation_prompt=True, return_tensors="pt", return_dict=True,
        ).to(self.device)
        prompt_length = encoded["input_ids"].shape[-1]
        if prompt_length + payload["max_tokens"] > CONTEXT:
            raise ValueError(f"Request exceeds the {CONTEXT}-token window")
        with self.torch.inference_mode(), self.torch.cuda.device(self.device):
            output = self.model.generate(
                input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"],
                do_sample=False, temperature=None, top_p=None, top_k=None,
                max_new_tokens=payload["max_tokens"], pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.eos, use_cache=True,
            )[0, prompt_length:].tolist()
        text = self.tokenizer.decode(output, skip_special_tokens=True)
        message = assistant_message(text) if payload.get("tools") else {"role": "assistant", "content": text}
        stopped = len(output) < payload["max_tokens"] or bool(output and output[-1] in self.eos)
        finish = ("tool_calls" if message.get("tool_calls") else "stop") if stopped else "length"
        return {"choices": [{"message": message, "finish_reason": finish}], "raw_text": text,
                "latency_s": time.perf_counter() - started,
                "usage": {"prompt_tokens": prompt_length, "completion_tokens": len(output),
                          "total_tokens": prompt_length + len(output)}}
