"""Run the agent over the Egyptian eval set and score it with the same rubric.

    python -m agent.run --brain jais --model models/Jais-3-7B-Q4_K_M.gguf --summary-json
    python -m agent.run --brain karnak --out karnak_agent.json --summary-json

The score is the share of rubric checks the final answer passes, so two brains
are comparable on the same 20 cases with the same deterministic rubric.
"""
from __future__ import annotations

import argparse
import json
import platform
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from agent.brains import build_brain
from agent.loop import run_turn
from agent.tools import TOOLS
from eval.cases import CATEGORIES, load_cases
from eval.score import score_case

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def summarize(rows: list[dict]) -> dict:
    by_category: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        share = row["passed"] / row["total"] if row["total"] else 0.0
        by_category[row["category"]].append(share)
    overall = sum(share for shares in by_category.values() for share in shares) / len(rows) if rows else 0.0
    seconds = sum(row["seconds"] for row in rows)
    tokens = sum(row["tokens"] for row in rows)
    return {
        "overall": round(overall * 100, 1),
        "categories": {
            name: round(sum(by_category[name]) / len(by_category[name]) * 100, 1)
            for name in CATEGORIES
            if by_category[name]
        },
        "cases": len(rows),
        "seconds": round(seconds, 1),
        "seconds_per_case": round(seconds / len(rows), 1) if rows else 0.0,
        "new_tokens": tokens,
        "tokens_per_second": round(tokens / seconds, 2) if seconds else 0.0,
        "tool_calls": sum(len(row["tool_steps"]) for row in rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Arabic dialect agent, scored on the Egyptian eval set.")
    parser.add_argument("--brain", default="jais", choices=("jais", "karnak"))
    parser.add_argument("--model", default="", help="GGUF path for --brain jais")
    parser.add_argument("--repo", default="Applied-Innovation-Center/Karnak-6B-v1.0", help="HF repo for --brain karnak")
    parser.add_argument("--limit", type=int, default=0, help="run only the first N cases")
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--effort", default="low", choices=("low", "medium", "high"), help="Jais reasoning effort")
    parser.add_argument("--no-think", action="store_true", help="skip the Jais thinking block and answer straight away")
    parser.add_argument("--out", default="", help="write the full run JSON here")
    parser.add_argument("--summary-json", action="store_true", help="print the summary as one JSON line")
    args = parser.parse_args(argv)

    if args.brain == "jais" and not args.model:
        parser.error("--model is required for --brain jais")

    cases = load_cases()
    if args.limit:
        cases = cases[: args.limit]

    if args.brain == "jais":
        brain = build_brain("jais", model=args.model, effort=args.effort, think=not args.no_think)
    else:
        brain = build_brain("karnak", repo=args.repo)
    print(f"brain: {brain.label} (load {brain.load_seconds}s)", flush=True)

    rows = []
    for case in cases:
        turn = run_turn(brain, case.prompt, max_tokens=args.max_tokens)
        passed, total, detail = score_case(turn["answer"], case.checks)
        calls = " -> ".join(f"{step['name']}({step['arguments']}) = {step['result']}" for step in turn["tool_steps"])
        print(f"\n=== {case.id} [{case.category}] {passed}/{total} in {turn['seconds']}s ({turn['tokens']} tok)", flush=True)
        print(f"Q: {case.prompt}", flush=True)
        if calls:
            print(f"tool: {calls}", flush=True)
        print(f"A: {turn['answer']}", flush=True)
        rows.append(
            {
                "id": case.id,
                "category": case.category,
                "passed": passed,
                "total": total,
                "checks": detail,
                "answer": turn["answer"],
                "thinking": turn["thinking"],
                "tool_steps": turn["tool_steps"],
                "seconds": turn["seconds"],
                "tokens": turn["tokens"],
                "tokens_per_second": turn["tokens_per_second"],
            }
        )

    summary = summarize(rows)
    print("\n## Agent on this machine\n")
    print(f"- brain: {brain.label}")
    print(f"- load: {brain.load_seconds}s")
    print(f"- {summary['seconds_per_case']}s per case, {summary['tokens_per_second']} tokens/s, {summary['tool_calls']} tool calls")
    print(f"- score: {summary['overall']}% overall {summary['categories']}")

    result = {
        "run": {
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "brain": brain.name,
            "label": brain.label,
            "cases": len(cases),
            "checks": sum(len(case.checks) for case in cases),
            "decoding": "greedy",
            "max_new_tokens": args.max_tokens,
            "reasoning_effort": args.effort if args.brain == "jais" else "",
            "thinking": (not args.no_think) if args.brain == "jais" else False,
            "load_seconds": brain.load_seconds,
            "python": platform.python_version(),
            "tools": sorted(TOOLS),
        },
        "summary": summary,
        "cases": rows,
    }
    if args.summary_json:
        print("\nSUMMARY_JSON " + json.dumps(result, ensure_ascii=False))
    if args.out:
        path = Path(args.out)
        if not path.is_absolute():
            path = RESULTS_DIR / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
