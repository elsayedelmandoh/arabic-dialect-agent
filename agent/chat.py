"""One message from the command line.

    python -m agent.chat --model models/Jais-3-7B-Q4_K_M.gguf "معايا ٣٥ جنيه وصرفت ١٢ جنيه"
"""
from __future__ import annotations

import argparse
import json
import os

from agent.loop import run_turn


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the Egyptian dialect agent one question.")
    parser.add_argument("question", nargs="+", help="the message, in Arabic script or Arabizi")
    parser.add_argument("--model", required=True, help="path to the GGUF file")
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--effort", default="low", choices=("low", "medium", "high"))
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--json", action="store_true", help="print the whole turn as JSON")
    args = parser.parse_args(argv)

    from llama_cpp import Llama

    question = " ".join(args.question)
    llm = Llama(model_path=args.model, n_ctx=args.n_ctx, n_threads=args.threads or os.cpu_count() or 2, verbose=False)
    turn = run_turn(llm, question, max_tokens=args.max_tokens, effort=args.effort)

    if args.json:
        print(json.dumps(turn, ensure_ascii=False, indent=2))
        return 0
    print(f"Q: {question}")
    for step in turn["tool_steps"]:
        print(f"tool: {step['name']}({step['arguments']}) -> {step['result']}")
    print(f"A: {turn['answer']}")
    print(f"({turn['seconds']}s, {turn['tokens']} tokens, {turn['tokens_per_second']} tokens/s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
