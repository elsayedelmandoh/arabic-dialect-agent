"""Tests for the case file and the scoring pipeline. No model and no GPU needed."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.cases import CATEGORIES, Case, load_cases, validate  # noqa: E402
from eval.run import markdown_table, score_model, timing_table  # noqa: E402
from eval.score import check  # noqa: E402


def test_case_file_loads():
    cases = load_cases()
    assert len(cases) >= 20
    assert len({case.id for case in cases}) == len(cases)
    assert {case.category for case in cases} <= set(CATEGORIES)


def test_every_category_and_script_is_covered():
    cases = load_cases()
    categories = {case.category for case in cases}
    assert categories == set(CATEGORIES)
    assert {"arabic", "arabizi"} <= {case.script for case in cases}


def test_every_case_has_a_prompt_and_checks():
    for case in load_cases():
        assert case.prompt.strip()
        assert case.checks
        assert any(spec["type"] in ("contains_any", "contains_all", "regex") for spec in case.checks), (
            f"{case.id} has no content check"
        )


def test_rubric_needles_are_reachable():
    """A needle that no plausible answer can contain would score every model zero."""
    for case in load_cases():
        for spec in case.checks:
            if spec["type"] == "contains_any":
                assert all(value.strip() for value in spec["values"]), case.id
                assert any(check(value, {"type": "contains_any", "values": [value]}) for value in spec["values"])


def test_validate_rejects_duplicates():
    case = Case(id="x", category="dialect", script="arabic", prompt="سؤال", checks=[{"type": "contains_any", "values": ["أ"]}])
    try:
        validate([case, case])
    except ValueError as error:
        assert "duplicate" in str(error)
    else:
        raise AssertionError("duplicate ids must be rejected")


def test_score_model_aggregates_by_category():
    cases = load_cases()[:4]
    answers = ["كشري", "مضايق أوي من غير سبب واضح خالص", "", "على راسي يعني تحت أمرك يا باشا"]
    scored = score_model(cases, answers)
    assert 0.0 <= scored["overall"] <= 100.0
    assert set(scored["categories"]) <= set(CATEGORIES)
    assert len(scored["cases"]) == 4
    assert all(0 <= entry["passed"] <= entry["total"] for entry in scored["cases"])


def test_tables_render():
    cases = load_cases()[:2]
    summary = {"models": {"karnak": {"label": "Karnak-6B", "seconds": 10.0, "new_tokens": 200, **score_model(cases, ["كشري", "مش عارف"])}}}
    table = markdown_table(summary, ["karnak"])
    assert table.splitlines()[0].startswith("| Model | Overall |")
    assert "Karnak-6B" in table
    timing = timing_table(summary, ["karnak"])
    assert "| Model | Cases | Generation (s) | New tokens | Tokens/s |" == timing.splitlines()[0]


def test_summary_json_round_trips():
    cases = load_cases()[:2]
    summary = {"models": {"nile": {"label": "Nile-Chat-4B", **score_model(cases, ["كشري", ""])}}}
    encoded = json.dumps(summary, ensure_ascii=False)
    assert json.loads(encoded)["models"]["nile"]["label"] == "Nile-Chat-4B"
