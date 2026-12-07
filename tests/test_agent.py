"""Tests for the agent loop, its tools, and the Jais 3 prompt rendering."""
from __future__ import annotations

import pytest

from agent.loop import parse_tool_call, run_turn
from agent.prompt import IM_START, render, split_thinking
from agent.tools import call_tool, calc, lookup_place


def test_calc_reads_arabic_digits():
    assert calc("٣٥-١٢") == "23"
    assert calc("35 - 12") == "23"


def test_calc_rejects_code():
    with pytest.raises(ValueError):
        calc("__import__('os').system('echo hi')")


def test_lookup_place_found_and_missing():
    assert "مترو" in lookup_place("المعادي")
    assert "مفيش عندي" in lookup_place("مطعم الحسيني في المنصورة")


def test_call_tool_unknown_name():
    assert "error" in call_tool("delete_everything", {})


def test_parse_tool_call_with_tags():
    call = parse_tool_call('<tool>{"name": "calc", "arguments": {"expression": "2+2"}}</tool>')
    assert call == {"name": "calc", "arguments": {"expression": "2+2"}}


def test_parse_tool_call_bare_json():
    assert parse_tool_call('{"name": "now", "arguments": {}}')["name"] == "now"


def test_parse_tool_call_plain_answer_is_none():
    assert parse_tool_call("فاضل معاك ٢٣ جنيه.") is None


def test_render_uses_jais_markers():
    prompt = render([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], effort="low")
    assert prompt.startswith(IM_START + "system")
    assert prompt.endswith(IM_START + "assistant\n<ifm|think_faster>\n")


def test_split_thinking():
    think, answer = split_thinking("بحسب\n</ifm|think_faster>\nفاضل 23", effort="low")
    assert think == "بحسب"
    assert answer == "فاضل 23"


class FakeLlama:
    """Stands in for llama.cpp: first call asks for a tool, second answers."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.prompts = []

    def __call__(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return {"choices": [{"text": self.turns.pop(0)}], "usage": {"completion_tokens": 7}}


def test_run_turn_calls_a_tool_then_answers():
    llm = FakeLlama(
        [
            '<tool>{"name": "calc", "arguments": {"expression": "35-12"}}</tool>',
            "</ifm|think_faster>\nفاضل معاك 23 جنيه.",
        ]
    )
    turn = run_turn(llm, "معايا ٣٥ جنيه وصرفت ١٢ جنيه. فاضل معايا كام؟")
    assert turn["tool_steps"][0]["result"] == "23"
    assert "23" in turn["answer"]
    assert turn["tokens"] == 14
    assert "<|ifm|im_start|>user" in llm.prompts[1]


def test_run_turn_stops_calling_tools_at_the_limit():
    llm = FakeLlama(['<tool>{"name": "now", "arguments": {}}</tool>'] * 3 + ["</ifm|think_faster>\nمعلش مش عارف."])
    turn = run_turn(llm, "الساعة كام؟", max_steps=2)
    assert len(turn["tool_steps"]) == 2
    assert turn["answer"] == "معلش مش عارف."
