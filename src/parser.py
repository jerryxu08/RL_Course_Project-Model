"""Parsers for the tagged protocol outputs.

The model is asked to return exactly one block per stage:
    <thinking>...</thinking>
    <message>...</message>
    <plan>...</plan>
    <confirm>accept</confirm>  or  <confirm>objection: ...</confirm>
    <answer>...</answer>

The parser is deliberately forgiving: it searches for tags anywhere in the
text, takes the last occurrence if a tag is repeated, and reports which
required tag is missing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

TAGS = ("thinking", "message", "plan", "confirm", "confirm_reason", "answer")


@dataclass
class ParsedResponse:
    thinking: str | None = None
    message: str | None = None
    plan: str | None = None
    confirm: str | None = None
    confirm_reason: str | None = None
    answer: str | None = None
    raw: str = ""
    missing: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing

    def get(self, tag: str) -> str | None:
        if tag not in TAGS:
            raise ValueError(f"Unknown tag: {tag}")
        return getattr(self, tag)


@dataclass
class Confirmation:
    decision: str  # accept | objection | invalid
    reason: str = ""
    raw: str = ""


def extract_tag(text: str | None, tag: str, *, take_last: bool = True) -> str | None:
    """Return the content of the last (or first) ``<tag>...</tag>`` block."""
    if not text:
        return None
    pattern = re.compile(rf"<{tag}>(.*?)</{tag}>", re.IGNORECASE | re.DOTALL)
    matches = pattern.findall(text)
    if not matches:
        return None
    value = matches[-1] if take_last else matches[0]
    return value.strip()


def parse_response(text: str | None) -> ParsedResponse:
    """Extract every known tag; no required-tag validation."""
    raw = text or ""
    parsed = ParsedResponse(raw=raw)
    for tag in TAGS:
        setattr(parsed, tag, extract_tag(raw, tag))
    return parsed


def parse_stage(text: str | None, expected_tag: str) -> ParsedResponse:
    """Extract tags and validate that one expected tag is present."""
    parsed = parse_response(text)
    if parsed.get(expected_tag) is None:
        parsed.missing.append(expected_tag)
    return parsed


def parse_plain_stage(text: str | None, expected_tag: str) -> ParsedResponse:
    """Parse a plain-text stage output, tolerating leftover old-style tags.

    The stage boundary is enforced by the environment (one model call per
    stage), so no XML tag is required. If the model still emits an old-style
    tag, its content is used; otherwise the whole reply is the content.
    ``confirm`` requires ACCEPT or OBJECTION (via parse_confirmation); the
    other stages only require non-empty content.
    """
    raw = (text or "").strip()
    parsed = ParsedResponse(raw=raw)

    tagged = parse_response(raw)
    content = tagged.get(expected_tag) if expected_tag in TAGS else None
    if content is None:
        opening = f"<{expected_tag}>"
        closing = f"</{expected_tag}>"
        content = raw
        if content.lower().startswith(opening.lower()):
            content = content[len(opening):]
        if content.lower().endswith(closing.lower()):
            content = content[: -len(closing)]
        content = content.strip()

    if expected_tag == "confirm":
        parsed.confirm = content
        if parse_confirmation(content).decision == "invalid":
            parsed.missing.append("confirm")
    elif expected_tag == "answer":
        parsed.answer = content
        if not content:
            parsed.missing.append("answer")
    elif expected_tag in ("thinking", "message", "plan", "confirm_reason"):
        setattr(parsed, expected_tag, content)
        if not content:
            parsed.missing.append(expected_tag)
    else:
        parsed.missing.append(expected_tag)

    return parsed


def parse_confirmation(text: str | None) -> Confirmation:
    """Normalize a <confirm> payload into accept / objection / invalid."""
    raw = (text or "").strip()
    if not raw:
        return Confirmation("invalid", "", raw)

    head = raw[:120].lower()
    if "objection" in head or "object" in head:
        reason = raw.split(":", 1)[1].strip() if ":" in raw else raw
        return Confirmation("objection", reason, raw)
    if "accept" in head:
        return Confirmation("accept", "", raw)
    return Confirmation("invalid", raw, raw)


def extract_boxed(text: str | None) -> str | None:
    """Extract the content of the last ``\\boxed{...}``, honoring nested braces."""
    if not text:
        return None
    marker = r"\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None

    start = idx + len(marker)
    depth = 1
    i = start
    while i < len(text):
        char = text[i]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return None


def extract_answer(text: str | None) -> str | None:
    """Prefer \\boxed{...} inside <answer>; fall back to the raw text."""
    parsed = parse_response(text)
    if parsed.answer:
        return extract_boxed(parsed.answer) or parsed.answer.strip()
    return extract_boxed(text)


def normalize_answer(text: str | None) -> str:
    """Cheap normalization for the skeleton verifier (not Math-Verify)."""
    value = (text or "").strip()
    value = value.replace("$", "")
    value = value.replace(r"\left", "").replace(r"\right", "")
    value = value.replace(r"\,", "").replace(r"\!", "")
    value = value.replace(" ", "")
    value = value.strip(".")
    return value
