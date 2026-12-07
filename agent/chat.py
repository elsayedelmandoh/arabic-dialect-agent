"""One message from the command line.

    python -m agent.chat --model models/Jais-3-7B-Q4_K_M.gguf "معايا ٣٥ جنيه وصرفت ١٢ جنيه"
    python -m agent.chat --brain karnak "معايا ٣٥ جنيه وصرفت ١٢ جنيه"
"""
from __future__ import annotations

import argparse
import json

from agent.brains import build_brain
from agent.loop import run_turn


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the Egyptian dialect agent one question.")
    parser.add_argument("question", nargs="+", help="the message, in Arabic script or Arabizi")
    parser.add_argument("--brain", default="jais", choices=("jais", "karnak"))
    parser.add_argument("--model", default="", help="GGUF path for --brain jais")
    parser.add_argument("--repo", default="Applied-Innovation-Center/Karnak-6B-v1.0", help="HF repo for --brain karnak")
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--effort", default="low", choices=("low", "medium", "high"))
    parser.add_argument("--no-think", action="store_true", help="skip the Jais thinking block and answer straight away")
    parser.add_argument("--json", action="store_true", help="print the whole turn as JSON")
    args = parser.parse_args(argv)

    question = " ".join(args.question)
    if args.brain == "jais":
        if not args.model:
            parser.error("--model is required for --brain jais")
        brain = build_brain("jais", model=args.model, effort=args.effort, think=not args.no_think)
    else:
        brain = build_brain("karnak", repo=args.repo)
    turn = run_turn(brain, question, max_tokens=args.max_tokens)

    if args.json:
        print(json.dumps(turn, ensure_ascii=False, indent=2))
        return 0
    print(f"brain: {brain.label}")
    print(f"Q: {question}")
    for step in turn["tool_steps"]:
        print(f"tool: {step['name']}({step['arguments']}) -> {step['result']}")
    print(f"A: {turn['answer']}")
    print(f"({turn['seconds']}s, {turn['tokens']} tokens, {turn['tokens_per_second']} tokens/s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
