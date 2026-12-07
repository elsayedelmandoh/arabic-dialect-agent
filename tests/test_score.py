"""Tests for the rubric scorer. No model and no GPU needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.score import arabic_ratio, check, line_count, normalize, score_case, word_count  # noqa: E402


def test_normalize_folds_arabic_variants():
    assert normalize("أَهْلاً") == normalize("اهلا")
    assert normalize("على") == normalize("علي")
    assert normalize("مدرسة") == normalize("مدرسه")
    assert normalize("  كلام    فاضي ") == "كلام فاضي"


def test_normalize_folds_arabic_indic_digits():
    assert normalize("٢٣") == "23"


def test_arabic_ratio():
    assert arabic_ratio("هروح السوق بكرة") == 1.0
    assert arabic_ratio("hello world") == 0.0
    assert arabic_ratio("") == 0.0
    assert 0.0 < arabic_ratio("المترو metro") < 1.0


def test_word_and_line_count():
    assert word_count("هروح السوق بكرة") == 3
    assert line_count("أول\nتاني\n\nتالت\n") == 3


def test_contains_checks():
    answer = "ده معناه إنك تعيش على قدر إمكانياتك."
    assert check(answer, {"type": "contains_any", "values": ["امكانيات", "طاقتك"]})
    assert not check(answer, {"type": "contains_any", "values": ["كشري"]})
    assert check(answer, {"type": "contains_all", "values": ["على قدر", "امكانيات"]})
    assert check(answer, {"type": "not_contains", "values": ["سوف"]})
    assert not check(answer, {"type": "not_contains", "values": ["امكانيات"]})


def test_regex_and_length_checks():
    assert check("فاضل معايا 23 جنيه", {"type": "regex", "pattern": r"(?<!\d)23(?!\d)"})
    assert not check("فاضل معايا 123 جنيه", {"type": "regex", "pattern": r"(?<!\d)23(?!\d)"})
    assert check("أهلاً", {"type": "max_words", "n": 2})
    assert not check("أهلاً بيك يا صاحبي", {"type": "max_words", "n": 2})
    assert not check("", {"type": "max_words", "n": 5}), "an empty answer never passes a length check"
    assert check("كلام كتير أوي هنا", {"type": "min_words", "n": 3})
    assert check("سطر\nسطر\nسطر", {"type": "min_lines", "n": 3})


def test_arabic_script_check():
    assert check("أنا جاي من الشغل", {"type": "arabic_script"})
    assert not check("ana gay men el-shoghl", {"type": "arabic_script"})


def test_score_case_counts_checks():
    checks = [{"type": "contains_any", "values": ["كشري"]}, {"type": "max_words", "n": 10}]
    passed, total, detail = score_case("الكشري هو الأكلة اللي بتتعمل من الرز والعدس", checks)
    assert (passed, total) == (2, 2)
    assert detail == [True, True]
    passed, total, _ = score_case("مش عارف", checks)
    assert (passed, total) == (1, 2), "short answer clears the length check but misses the keyword"


def test_unknown_check_type_is_loud():
    try:
        check("أي حاجة", {"type": "vibes"})
    except ValueError as error:
        assert "unknown check type" in str(error)
    else:
        raise AssertionError("an unknown check type must raise")
