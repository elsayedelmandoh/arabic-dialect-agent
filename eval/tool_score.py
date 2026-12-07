"""Deterministic scoring for the tool-use check.

Three checks per case, so a score can be reproduced from the saved turn:
did it call the tool the question needs, with an argument that names the right
thing, and did the answer actually use the result. No judge model.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from eval.score import normalize

TOOL_CASES = Path(__file__).resolve().parents[1] / "data" / "tool_cases.jsonl"


def load_tool_cases() -> list[dict]:
    """Read the tool-use cases, one JSON object per line."""
    return [json.loads(line) for line in TOOL_CASES.read_text(encoding="utf-8").splitlines() if line.strip()]


def score_tool_turn(case: dict, turn: dict) -> dict:
    """Score one agent turn against one tool case."""
    calls = turn.get("tool_steps") or []
    called = [step["name"] for step in calls]
    tool_ok = case["expect_tool"] in called

    wanted_args = [normalize(value) for value in case.get("arg_any", [])]
    got_args = normalize(json.dumps([step.get("arguments", {}) for step in calls], ensure_ascii=False))
    arg_ok = True if not wanted_args else any(value and value in got_args for value in wanted_args)

    answer = normalize(turn.get("answer", ""))
    if case.get("answer_any"):
        answer_ok = any(normalize(needle) in answer for needle in case["answer_any"])
    elif case.get("answer_regex"):
        answer_ok = re.search(case["answer_regex"], answer) is not None
    else:
        answer_ok = True

    checks = {"tool_called": tool_ok, "argument_ok": arg_ok, "answer_ok": answer_ok}
    return {
        "id": case["id"],
        "checks": checks,
        "passed": sum(1 for value in checks.values() if value),
        "total": len(checks),
        "called": called,
        "answer": turn.get("answer", ""),
    }


def summarize_tool(rows: list[dict]) -> dict:
    """Overall and per-check pass counts for the tool-use check."""
    total = sum(row["total"] for row in rows)
    passed = sum(row["passed"] for row in rows)
    per_check = {
        name: sum(1 for row in rows if row["checks"][name])
        for name in ("tool_called", "argument_ok", "answer_ok")
    }
    return {
        "cases": len(rows),
        "checks": total,
        "passed": passed,
        "percent": round(passed / total * 100, 1) if total else 0.0,
        "per_check": per_check,
    }
