"""Prompt rendering for Jais 3.

Jais 3 ships a chat template with its own markers, so the agent renders the
prompt itself instead of leaving it to the runtime. Two reasons: the tool
contract is plain text, and `reasoning_effort` stays under our control. The
default is `low`, which opens `<ifm|think_faster>`; on a CPU box that is the
difference between a usable turn and a long wait.
"""
from __future__ import annotations

IM_START = "<|ifm|im_start|>"
IM_END = "<|ifm|im_end|>"

# reasoning_effort -> the thinking marker Jais 3 opens the assistant turn with.
THINK_OPEN = {
    "high": "<ifm|think>",
    "medium": "<ifm|think_fast>",
    "low": "<ifm|think_faster>",
}

THINK_CLOSE = {name: marker.replace("<", "</", 1) for name, marker in THINK_OPEN.items()}

SYSTEM = """انت مساعد مصري بيتكلم عامية مصرية. بترد على قد السؤال، بالعامية، من غير فصحى ولا كلام زيادة.

عندك تلات أدوات، وممنوع تختلق نتيجة من دماغك:
- calc: أي عملية حسابية. الشكل: {"name": "calc", "arguments": {"expression": "35-12"}}
- now: تاريخ ووقت النهاردة في القاهرة. الشكل: {"name": "now", "arguments": {}}
- lookup_place: تدوير على منطقة أو مكان في الدليل اللي معاك. الشكل: {"name": "lookup_place", "arguments": {"name": "المعادي"}}

لو السؤال محتاج أداة، اكتب سطر واحد بس بالشكل ده وماتكتبش أي كلام تاني:
<tool>{"name": "calc", "arguments": {"expression": "35-12"}}</tool>

بعد ما توصلك نتيجة الأداة، رد على السؤال بالعامية في سطرين بالكتير.
لو الأداة قالت إنها مش لاقية حاجة، قول بصراحة إنك مش عارف وماتخترعش.
لو حد سألك عن حاجة مش متأكد منها، قول إنك مش متأكد."""


def render(messages: list[dict], effort: str = "low", add_generation_prompt: bool = True, think: bool = True) -> str:
    """Render a message list into the Jais 3 chat format.

    With `think=False` the assistant turn opens with the thinking marker and
    closes it in the same breath, so the model has nothing to think in and
    answers straight away. A voice turn cannot wait for a page of analysis.
    """
    if effort not in THINK_OPEN:
        raise ValueError(f"unknown reasoning_effort: {effort}")
    head = THINK_OPEN[effort] + "\n" if think else THINK_OPEN[effort] + THINK_CLOSE[effort] + "\n"
    parts = []
    for index, message in enumerate(messages):
        role = message["role"]
        content = message.get("content") or ""
        if role == "system":
            if index == 0:
                parts.append(f"{IM_START}system\n{content}{IM_END}")
            continue
        if role == "user":
            parts.append(f"{IM_START}user\n{content}{IM_END}")
        elif role == "assistant":
            if think:
                think_text = message.get("think", "")
                body = f"{THINK_OPEN[effort]}\n{think_text}{THINK_CLOSE[effort]}{content}"
            else:
                body = content
            parts.append(f"{IM_START}assistant\n{body}{IM_END}")
        else:
            raise ValueError(f"unsupported role: {role}")
    prompt = "".join(parts)
    if add_generation_prompt:
        prompt += f"{IM_START}assistant\n{head}"
    return prompt


def split_thinking(text: str, effort: str = "low", think: bool = True) -> tuple[str, str]:
    """Split a generated assistant turn into (thinking, answer)."""
    if not think:
        cleaned = text.strip()
        close = THINK_CLOSE[effort]
        if cleaned.startswith(close):
            cleaned = cleaned[len(close):].strip()
        return "", cleaned
    marker = THINK_OPEN[effort]
    close = THINK_CLOSE[effort]
    if close in text:
        think_text, _, answer = text.partition(close)
        return think_text.strip(), answer.strip()
    return "", text.strip()
