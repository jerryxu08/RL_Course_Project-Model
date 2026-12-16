"""CPU tests for the protocol parser (no model, no GPU)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.parser import (  # noqa: E402
    extract_answer,
    extract_boxed,
    extract_tag,
    normalize_answer,
    parse_confirmation,
    parse_response,
    parse_stage,
)


def test_parse_all_tags():
    text = (
        "<thinking>initial</thinking>"
        "<message>short</message>"
        "<plan>method: x</plan>"
        "<confirm>accept</confirm>"
        "<answer>\\boxed{42}</answer>"
    )
    parsed = parse_response(text)
    assert parsed.ok
    assert parsed.thinking == "initial"
    assert parsed.message == "short"
    assert parsed.plan == "method: x"
    assert parsed.confirm == "accept"
    assert parsed.answer == "\\boxed{42}"


def test_parse_stage_missing():
    parsed = parse_stage("<message>hi</message>", "plan")
    assert parsed.message == "hi"
    assert parsed.plan is None
    assert parsed.missing == ["plan"]


def test_last_occurrence_wins():
    text = "<plan>first</plan> ... <plan>second</plan>"
    assert extract_tag(text, "plan") == "second"


def test_tag_is_case_insensitive():
    text = "<PLAN>upper</PLAN>"
    assert extract_tag(text, "plan") == "upper"


def test_confirmation_accept():
    conf = parse_confirmation("I accept the plan.")
    assert conf.decision == "accept"


def test_confirmation_objection():
    conf = parse_confirmation("objection: missing overlap condition")
    assert conf.decision == "objection"
    assert conf.reason == "missing overlap condition"


def test_confirmation_invalid():
    conf = parse_confirmation("not sure")
    assert conf.decision == "invalid"


def test_extract_boxed_nested():
    text = r"so the answer is \boxed{\frac{1}{2}}"
    assert extract_boxed(text) == r"\frac{1}{2}"


def test_extract_answer_prefers_boxed():
    text = "<answer>final: \\boxed{7}</answer>"
    assert extract_answer(text) == "7"


def test_extract_answer_no_boxed():
    text = "<answer>42</answer>"
    assert extract_answer(text) == "42"


def test_normalize_answer():
    assert normalize_answer(" $42$ ") == "42"


TESTS = [
    test_parse_all_tags,
    test_parse_stage_missing,
    test_last_occurrence_wins,
    test_tag_is_case_insensitive,
    test_confirmation_accept,
    test_confirmation_objection,
    test_confirmation_invalid,
    test_extract_boxed_nested,
    test_extract_answer_prefers_boxed,
    test_extract_answer_no_boxed,
    test_normalize_answer,
]


def main() -> None:
    for test in TESTS:
        test()
        print(f"ok  {test.__name__}")


if __name__ == "__main__":
    main()
