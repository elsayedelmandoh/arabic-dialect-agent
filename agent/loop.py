"""The agent loop: question in, tool calls in the middle, dialect answer out.

The loop works with any brain that answers `reply(messages, max_tokens)`.
"""
from __future__ import annotations

import json
import re
import time

from agent.prompt import SYSTEM
from agent.tools import call_tool

TOOL_TAGS = re.compile(r"<tool>\s*(.*?)\s*</tool>", re.DOTALL)
_NO_TOOLS = "ماتستخدمش أدوات تاني. رد على السؤال بالعامية من اللي عندك في سطرين."


def parse_tool_call(text: str) -> dict | None:
    """Find a tool call in an assistant turn, with or without the <tool> tags."""
    match = TOOL_TAGS.search(text)
    raw = match.group(1) if match else text
    start = raw.find("{")
    if start < 0:
        return None
    try:
        payload, _ = json.JSONDecoder().raw_decode(raw[start:])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or "name" not in payload:
        return None
    return {"name": str(payload["name"]), "arguments": payload.get("arguments") or {}}


def run_turn(brain, question: str, max_steps: int = 3, max_tokens: int = 320) -> dict:
    """Answer one Egyptian-dialect question, calling tools when the model asks."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    tool_steps: list[dict] = []
    tokens = 0
    thinking = ""
    started = time.time()

    def generate() -> str:
        nonlocal tokens, thinking
        reply = brain.reply(messages, max_tokens=max_tokens)
        tokens += reply.tokens
        thinking = reply.thinking or thinking
        return reply.text

    for step in range(max_steps + 1):
        answer = generate()
        call = parse_tool_call(answer)
        if call and step < max_steps:
            result = call_tool(call["name"], call["arguments"])
            tool_steps.append({"name": call["name"], "arguments": call["arguments"], "result": result})
            messages.append({"role": "assistant", "content": answer.strip()})
            messages.append(
                {"role": "user", "content": f"نتيجة الأداة {call['name']}: {result}\nرد على السؤال الأصلي بالعامية في سطرين."}
            )
            continue
        if call:
            # The step budget is spent and the model still wants a tool: make it answer.
            messages.append({"role": "assistant", "content": answer.strip()})
            messages.append({"role": "user", "content": _NO_TOOLS})
            answer = generate()
        elapsed = time.time() - started
        return {
            "answer": answer,
            "thinking": thinking,
            "tool_steps": tool_steps,
            "seconds": round(elapsed, 1),
            "tokens": tokens,
            "tokens_per_second": round(tokens / elapsed, 2) if elapsed else 0.0,
            "transcript": messages[1:],
        }

    raise RuntimeError("unreachable")
