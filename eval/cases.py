"""Loading and validation for the Egyptian dialect case file."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

CASES_PATH = Path(__file__).resolve().parents[1] / "data" / "cases.jsonl"
CATEGORIES = ("dialect", "arabizi", "instruction", "culture", "register", "honesty")


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    script: str
    prompt: str
    checks: list[dict]
    note: str = ""


def load_cases(path: Path | str = CASES_PATH) -> list[Case]:
    cases: list[Case] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        cases.append(
            Case(
                id=row["id"],
                category=row["category"],
                script=row["script"],
                prompt=row["prompt"],
                checks=row["checks"],
                note=row.get("note", ""),
            )
        )
    validate(cases)
    return cases


def validate(cases: list[Case]) -> None:
    """Fail loudly on a malformed case file rather than scoring it."""
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case id in cases.jsonl")
    for case in cases:
        if case.category not in CATEGORIES:
            raise ValueError(f"{case.id}: unknown category {case.category!r}")
        if case.script not in ("arabic", "arabizi", "mixed"):
            raise ValueError(f"{case.id}: unknown script {case.script!r}")
        if not case.prompt.strip():
            raise ValueError(f"{case.id}: empty prompt")
        if not case.checks:
            raise ValueError(f"{case.id}: no checks")
        for spec in case.checks:
            if spec["type"] in ("contains_any", "contains_all", "not_contains"):
                if not spec.get("values"):
                    raise ValueError(f"{case.id}: {spec['type']} without values")
            elif spec["type"] in ("max_words", "min_words", "min_lines"):
                if not isinstance(spec.get("n"), int):
                    raise ValueError(f"{case.id}: {spec['type']} without an integer n")
            elif spec["type"] == "regex":
                if not spec.get("pattern"):
                    raise ValueError(f"{case.id}: regex without pattern")
            elif spec["type"] not in ("arabic_script",):
                raise ValueError(f"{case.id}: unknown check type {spec['type']!r}")
