"""Run the Egyptian dialect benchmark against every model and score it."""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from eval.cases import CATEGORIES, Case, load_cases
from eval.models import DEFAULT_ORDER, MODELS, answer, load_model
from eval.score import score_case

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def score_model(cases: list[Case], answers: list[str]) -> dict:
    """Score every case for one model and aggregate overall and per category."""
    per_case = []
    by_category: dict[str, list[float]] = defaultdict(list)
    for case, text in zip(cases, answers):
        passed, total, detail = score_case(text, case.checks)
        share = passed / total if total else 0.0
        by_category[case.category].append(share)
        per_case.append(
            {
                "id": case.id,
                "category": case.category,
                "passed": passed,
                "total": total,
                "checks": detail,
                "answer": text,
            }
        )
    overall = sum(c["passed"] / c["total"] for c in per_case) / len(per_case) if per_case else 0.0
    return {
        "overall": round(overall * 100, 1),
        "categories": {
            name: round(sum(by_category[name]) / len(by_category[name]) * 100, 1)
            for name in CATEGORIES
            if by_category[name]
        },
        "cases": per_case,
    }


def markdown_table(summary: dict, order: list[str]) -> str:
    """The results table that goes into the README."""
    categories = [name for name in CATEGORIES if any(name in summary["models"][m]["categories"] for m in order)]
    head = "| Model | Overall | " + " | ".join(categories) + " |"
    rule = "| --- | --- | " + " | ".join("---" for _ in categories) + " |"
    lines = [head, rule]
    for key in order:
        model = summary["models"][key]
        cells = [f"{model['categories'].get(name, float('nan')):.1f}" for name in categories]
        lines.append(f"| {model['label']} | **{model['overall']:.1f}** | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def timing_table(summary: dict, order: list[str]) -> str:
    lines = ["| Model | Cases | Generation (s) | New tokens | Tokens/s |", "| --- | --- | --- | --- | --- |"]
    for key in order:
        model = summary["models"][key]
        seconds = model["seconds"]
        rate = model["new_tokens"] / seconds if seconds else 0.0
        lines.append(
            f"| {model['label']} | {len(model['cases'])} | {seconds:.1f} | {model['new_tokens']} | {rate:.1f} |"
        )
    return "\n".join(lines)


def stub_answers(cases: list[Case]) -> list[str]:
    """Plumbing check without a model: answers a fixed string per case."""
    return [f"STUB {case.id}" for case in cases]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Egyptian dialect benchmark for Karnak, Nile-Chat and Fattah.")
    parser.add_argument("--models", default=",".join(DEFAULT_ORDER), help="comma separated: karnak,nile,fattah")
    parser.add_argument("--limit", type=int, default=0, help="run only the first N cases")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--no-4bit", action="store_true", help="load in float16 instead of 4-bit")
    parser.add_argument("--stub", action="store_true", help="skip the models and check the plumbing")
    parser.add_argument("--out", default="", help="write the full results JSON here")
    parser.add_argument("--summary-json", action="store_true", help="print the score summary as one JSON line")
    parser.add_argument("--samples", type=int, default=0, help="print the full answer for N cases per model")
    args = parser.parse_args(argv)

    order = [key.strip() for key in args.models.split(",") if key.strip()]
    unknown = [key for key in order if key not in MODELS]
    if unknown:
        parser.error(f"unknown model key(s): {', '.join(unknown)}")

    cases = load_cases()
    if args.limit:
        cases = cases[: args.limit]

    summary = {
        "run": {
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cases": len(cases),
            "checks": sum(len(case.checks) for case in cases),
            "decoding": "greedy",
            "max_new_tokens": args.max_new_tokens,
            "load_in_4bit": not args.no_4bit,
            "device": "stub" if args.stub else "",
            "gpu": "none",
            "torch": "",
            "transformers": "",
            "python": platform.python_version(),
        },
        "models": {},
    }
    if not args.stub:
        import torch
        import transformers

        summary["run"].update(
            device="cuda" if torch.cuda.is_available() else "cpu",
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            torch=torch.__version__,
            transformers=transformers.__version__,
        )

    for key in order:
        spec = MODELS[key]
        if args.stub:
            texts, seconds, tokens = stub_answers(cases), 0.0, 0
        else:
            print(f"\n== loading {spec['label']} ({spec['repo']})", flush=True)
            started = time.time()
            tokenizer, model = load_model(spec["repo"], load_in_4bit=not args.no_4bit)
            print(f"   loaded in {time.time() - started:.1f}s", flush=True)
            texts, tokens, started = [], 0, time.time()
            for case in cases:
                text, count = answer(tokenizer, model, case.prompt, args.max_new_tokens)
                texts.append(text)
                tokens += count
                passed, total, _ = score_case(text, case.checks)
                print(f"   {case.id}: {passed}/{total}", flush=True)
            seconds = time.time() - started
            del model, tokenizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        scored = score_model(cases, texts)
        summary["models"][key] = {
            "label": spec["label"],
            "repo": spec["repo"],
            "params_b": spec["params_b"],
            "license": spec["license"],
            "seconds": round(seconds, 1),
            "new_tokens": tokens,
            **scored,
        }

    print("\n## Scores (percent)\n")
    print(markdown_table(summary, order))
    print("\n## Generation on this machine\n")
    print(timing_table(summary, order))

    if args.summary_json:
        compact = {
            "run": summary["run"],
            "models": {
                key: {
                    "label": m["label"],
                    "overall": m["overall"],
                    "categories": m["categories"],
                    "seconds": m["seconds"],
                    "new_tokens": m["new_tokens"],
                    "cases": [
                        {"id": c["id"], "passed": c["passed"], "total": c["total"]} for c in m["cases"]
                    ],
                }
                for key, m in summary["models"].items()
            },
        }
        print("\nSUMMARY_JSON " + json.dumps(compact, ensure_ascii=False))

    if args.samples:
        print("\n## Sample answers\n")
        for case in cases[: args.samples]:
            print(f"\n### {case.id}\n\n> {case.prompt}\n")
            for key in order:
                entry = next(c for c in summary["models"][key]["cases"] if c["id"] == case.id)
                print(f"**{summary['models'][key]['label']}** ({entry['passed']}/{entry['total']})\n\n{entry['answer']}\n")

    if args.out:
        path = Path(args.out)
        if not path.is_absolute():
            path = RESULTS_DIR / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
