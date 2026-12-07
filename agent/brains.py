"""The two brains the agent can run on, behind one interface.

The loop does not care which model answers; it only needs something that takes
the conversation so far and returns the next assistant turn plus how many tokens
it generated. That is the whole contract.

- `JaisBrain` renders the Jais 3 chat format itself and runs a GGUF through
  llama.cpp. This is the CPU path.
- `KarnakBrain` uses the model's own chat template through transformers. This is
  the GPU path (4-bit by default), kept as the alternative brain.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field


@dataclass
class Reply:
    text: str
    tokens: int
    seconds: float
    thinking: str = ""
    extra: dict = field(default_factory=dict)


class JaisBrain:
    """Jais 3 through llama.cpp. The default brain on a CPU box."""

    name = "jais"
    label = "Jais-3-7B (Q4_K_M, llama.cpp)"

    def __init__(self, model_path: str, n_ctx: int = 4096, threads: int = 0, effort: str = "low", think: bool = True):
        from llama_cpp import Llama

        from agent.prompt import THINK_OPEN

        if effort not in THINK_OPEN:
            raise ValueError(f"unknown reasoning_effort: {effort}")
        self.effort = effort
        self.think = think
        self.threads = threads or os.cpu_count() or 2
        started = time.time()
        self.llm = Llama(model_path=model_path, n_ctx=n_ctx, n_threads=self.threads, verbose=False)
        self.load_seconds = round(time.time() - started, 1)

    def reply(self, messages: list[dict], max_tokens: int = 320) -> Reply:
        from agent.prompt import IM_END, render, split_thinking

        prompt = render(messages, effort=self.effort, think=self.think)
        started = time.time()
        out = self.llm(prompt, max_tokens=max_tokens, stop=[IM_END], temperature=0.0, echo=False)
        seconds = round(time.time() - started, 2)
        thinking, answer = split_thinking(out["choices"][0]["text"], self.effort, self.think)
        return Reply(text=answer, tokens=int(out["usage"]["completion_tokens"]), seconds=seconds, thinking=thinking)


class KarnakBrain:
    """Karnak-6B through transformers, using the model's own chat template."""

    name = "karnak"
    label = "Karnak-6B (transformers)"

    def __init__(self, repo: str = "Applied-Innovation-Center/Karnak-6B-v1.0", load_in_4bit: bool = True, max_new_tokens: int = 320):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.max_new_tokens = max_new_tokens
        started = time.time()
        self.tokenizer = AutoTokenizer.from_pretrained(repo)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        on_gpu = torch.cuda.is_available()
        kwargs: dict = {"low_cpu_mem_usage": True, "device_map": {"": 0} if on_gpu else "cpu"}
        if load_in_4bit and on_gpu:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["dtype"] = torch.float16 if on_gpu else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(repo, **kwargs)
        self.model.eval()
        self.load_seconds = round(time.time() - started, 1)
        self.device = "cuda" if on_gpu else "cpu"

    def _prompt(self, messages: list[dict]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:  # template without the thinking switch
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def reply(self, messages: list[dict], max_tokens: int | None = None) -> Reply:
        import torch

        prompt = self._prompt(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        started = time.time()
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens or self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        seconds = round(time.time() - started, 2)
        new_tokens = int(out.shape[-1] - inputs["input_ids"].shape[-1])
        text = self.tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        return Reply(text=text, tokens=new_tokens, seconds=seconds)


def build_brain(kind: str, **kwargs):
    """Make a brain by name: 'jais' or 'karnak'."""
    if kind == "jais":
        return JaisBrain(kwargs.pop("model"), **kwargs)
    if kind == "karnak":
        return KarnakBrain(**kwargs)
    raise ValueError(f"unknown brain: {kind}")
