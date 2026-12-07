"""Run the agent over the Egyptian eval set and score it with the same rubric.

    python -m agent.run --model /content/models/Jais-3-7B-Q4_K_M.gguf --out agent_cpu.json

The score is the share of rubric checks the final answer passes, exactly the
number the Karnak-6B baseline line reports, so the two are comparable.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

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
    parser = argparse.ArgumentParser(description="Arabic dialect agent on Jais 3, scored on the Egyptian eval set.")
    parser.add_argument("--model", required=True, help="path to the GGUF file")
    parser.add_argument("--limit", type=int, default=0, help="run only the first N cases")
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--effort", default="low", choices=("low", "medium", "high"))
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--out", default="", help="write the full run JSON here")
    parser.add_argument("--summary-json", action="store_true", help="print the summary as one JSON line")
    args = parser.parse_args(argv)

    import os

    from llama_cpp import Llama

    cases = load_cases()
    if args.limit:
        cases = cases[: args.limit]

    threads = args.threads or os.cpu_count() or 2
    started = time.time()
    llm = Llama(model_path=args.model, n_ctx=args.n_ctx, n_threads=threads, verbose=False)
    load_seconds = round(time.time() - started, 1)
    print(f"loaded {args.model} in {load_seconds}s on {threads} threads", flush=True)

    rows = []
    for case in cases:
        turn = run_turn(llm, case.prompt, max_tokens=args.max_tokens, effort=args.effort)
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
    print(f"- model: {args.model}")
    print(f"- threads: {threads}, n_ctx: {args.n_ctx}, reasoning_effort: {args.effort}")
    print(f"- load: {load_seconds}s")
    print(f"- {summary['seconds_per_case']}s per case, {summary['tokens_per_second']} tokens/s, {summary['tool_calls']} tool calls")
    print(f"- score: {summary['overall']}% overall {summary['categories']}")

    result = {
        "run": {
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": args.model,
            "cases": len(cases),
            "checks": sum(len(case.checks) for case in cases),
            "decoding": "greedy",
            "max_new_tokens": args.max_tokens,
            "reasoning_effort": args.effort,
            "threads": threads,
            "n_ctx": args.n_ctx,
            "load_seconds": load_seconds,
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
