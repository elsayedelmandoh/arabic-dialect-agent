"""Deterministic rubric scoring for Egyptian Arabic answers.

Every check is a string test, so a score can be reproduced from the saved
answers alone. There is no LLM judge and no randomness.
"""
from __future__ import annotations

import re
import unicodedata

_ARABIC = re.compile(r"[\u0600-\u06FF]")
# Harakat, tanwin, shadda, sukun, superscript alef and tatweel.
_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
# Arabic-Indic and Persian digits, so the Arabic-digit and ASCII forms score the same.
_DIGITS = str.maketrans("\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669"
                       "\u06F0\u06F1\u06F2\u06F3\u06F4\u06F5\u06F6\u06F7\u06F8\u06F9",
                       "01234567890123456789")


def normalize(text: str) -> str:
    """Fold a string so a rubric needle matches the spelling variants models use."""
    text = unicodedata.normalize("NFKC", text)
    text = _DIACRITICS.sub("", text)
    text = text.translate(_DIGITS)
    text = re.sub(r"[\u0625\u0623\u0622\u0671]", "\u0627", text)  # alef forms -> alef
    text = text.replace("\u0649", "\u064a")  # alef maqsura -> ya
    text = text.replace("\u0626", "\u064a")  # hamza on ya -> ya
    text = text.replace("\u0629", "\u0647")  # ta marbuta -> ha
    text = text.replace("\u0624", "\u0648")  # hamza on waw -> waw
    text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def arabic_ratio(text: str) -> float:
    """Share of letters that are Arabic script, used to check the answer's script."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if _ARABIC.match(c)) / len(letters)


def word_count(text: str) -> int:
    return len(normalize(text).split())


def line_count(text: str) -> int:
    return len([line for line in text.splitlines() if line.strip()])


def check(answer: str, spec: dict) -> bool:
    """Run one rubric check against an answer."""
    kind = spec["type"]
    norm = normalize(answer)
    if kind == "contains_any":
        return any(normalize(n) in norm for n in spec["values"])
    if kind == "contains_all":
        return all(normalize(n) in norm for n in spec["values"])
    if kind == "not_contains":
        return not any(normalize(n) in norm for n in spec["values"])
    if kind == "regex":
        return re.search(spec["pattern"], norm) is not None
    if kind == "max_words":
        count = word_count(answer)
        return 0 < count <= spec["n"]
    if kind == "min_words":
        return word_count(answer) >= spec["n"]
    if kind == "min_lines":
        return line_count(answer) >= spec["n"]
    if kind == "arabic_script":
        return arabic_ratio(answer) >= spec.get("n", 0.7)
    raise ValueError(f"unknown check type: {kind}")


def score_case(answer: str, checks: list[dict]) -> tuple[int, int, list[bool]]:
    """Return passed checks, total checks and the per-check detail for one case."""
    results = [check(answer, spec) for spec in checks]
    return sum(results), len(results), results
