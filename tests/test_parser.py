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
    parse_plain_stage,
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


def test_parse_plain_stage_thinking():
    parsed = parse_plain_stage("I will count the categories and subtract the overlap.", "thinking")
    assert parsed.ok
    assert parsed.thinking == "I will count the categories and subtract the overlap."


def test_parse_plain_stage_confirm():
    assert parse_plain_stage("ACCEPT", "confirm").ok
    assert parse_plain_stage("OBJECTION: missing condition", "confirm").ok
    assert not parse_plain_stage("I am not sure", "confirm").ok


def test_parse_plain_stage_answer():
    parsed = parse_plain_stage("The answer is \\boxed{42}.", "answer")
    assert parsed.ok
    assert parsed.answer == "The answer is \\boxed{42}."
    assert not parse_plain_stage("", "answer").ok


def test_parse_plain_stage_tolerates_open_tag():
    parsed = parse_plain_stage("<thinking>a short thought", "thinking")
    assert parsed.ok
    assert parsed.thinking == "a short thought"


def test_parse_plain_stage_confirm_reason():
    parsed = parse_plain_stage("The plan misses the boundary check.", "confirm_reason")
    assert parsed.ok
    assert parsed.confirm_reason == "The plan misses the boundary check."
    assert not parse_plain_stage("", "confirm_reason").ok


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
    test_parse_plain_stage_thinking,
    test_parse_plain_stage_confirm,
    test_parse_plain_stage_answer,
    test_parse_plain_stage_tolerates_open_tag,
    test_parse_plain_stage_confirm_reason,
]


def main() -> None:
    for test in TESTS:
        test()
        print(f"ok  {test.__name__}")


if __name__ == "__main__":
    main()
