"""The tool-use check: four questions that need a tool, scored deterministically.

    python -m agent.toolcheck --brain jais --model models/Jais-3-7B-Q4_K_M.gguf --json
    python -m agent.toolcheck --brain karnak --repo Applied-Innovation-Center/Karnak-6B-v1.0 --json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from agent.brains import build_brain
from agent.loop import run_turn
from eval.tool_score import load_tool_cases, score_tool_turn, summarize_tool

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tool-use check for one brain.")
    parser.add_argument("--brain", default="jais", choices=("jais", "karnak"))
    parser.add_argument("--model", default="", help="GGUF path for --brain jais")
    parser.add_argument("--repo", default="Applied-Innovation-Center/Karnak-6B-v1.0", help="HF repo for --brain karnak")
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--effort", default="low", choices=("low", "medium", "high"))
    parser.add_argument("--no-think", action="store_true", help="skip the Jais thinking block and answer straight away")
    parser.add_argument("--out", default="", help="write the full result JSON here")
    parser.add_argument("--json", action="store_true", help="print the result as one JSON line")
    args = parser.parse_args(argv)

    if args.brain == "jais":
        if not args.model:
            parser.error("--model is required for --brain jais")
        brain = build_brain("jais", model=args.model, effort=args.effort, think=not args.no_think)
    else:
        brain = build_brain("karnak", repo=args.repo)

    print(f"brain: {brain.label} (load {brain.load_seconds}s)", flush=True)
    rows = []
    for case in load_tool_cases():
        turn = run_turn(brain, case["prompt"], max_tokens=args.max_tokens)
        row = score_tool_turn(case, turn)
        rows.append(row)
        calls = " -> ".join(f"{step['name']}({step['arguments']}) = {step['result']}" for step in turn["tool_steps"]) or "no tool call"
        print(f"\n=== {case['id']} {row['passed']}/{row['total']} in {turn['seconds']}s", flush=True)
        print(f"Q: {case['prompt']}", flush=True)
        print(f"tool: {calls}", flush=True)
        print(f"A: {turn['answer']}", flush=True)

    summary = summarize_tool(rows)
    print("\n## Tool use\n")
    print(f"- {summary['passed']}/{summary['checks']} checks, {summary['percent']}%")
    print(f"- {summary['per_check']}")

    result = {
        "run": {
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "brain": brain.name,
            "label": brain.label,
            "load_seconds": brain.load_seconds,
            "cases": summary["cases"],
        },
        "summary": summary,
        "cases": rows,
    }
    if args.json:
        print("\nTOOL_JSON " + json.dumps(result, ensure_ascii=False))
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
