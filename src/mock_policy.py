"""A deterministic mock policy for CPU tests (no model weights needed).

``ProtocolRunner`` supplies stage/role/round out-of-band through
``set_call_context``. For backwards compatibility with legacy tag prompts the
policy can also read the old [STAGE: ...] / [ROLE: ...] / [ROUND: ...] markers
when no context was set. ``plain=True`` emits plain-text stage outputs; the
default (``plain=False``) keeps the legacy XML-tag outputs so both parser
paths stay tested.
"""
from __future__ import annotations

import re

_MARKER_RE = re.compile(r"\[(STAGE|ROLE|ROUND):\s*([^\]]+)\]")


class MockPolicy:
    """Emit stage-appropriate mock content (plain or legacy tagged)."""

    def __init__(
        self,
        answer: str = "42",
        accept_every_round: bool = True,
        plain: bool = False,
    ) -> None:
        self.answer = answer
        self.accept_every_round = accept_every_round
        self.plain = plain
        self._call_context: dict[str, str] | None = None

    def set_call_context(self, *, stage: str, role: str, round_no: int | str = 0) -> None:
        """Record out-of-band metadata supplied by ProtocolRunner."""
        self._call_context = {
            "stage": str(stage).upper(),
            "role": str(role).upper(),
            "round_no": str(round_no),
        }

    @staticmethod
    def _markers(prompt: str) -> dict[str, str]:
        return {
            match.group(1).upper(): match.group(2).strip()
            for match in _MARKER_RE.finditer(prompt or "")
        }

    def _content(self, stage: str, role: str, round_no: str) -> str:
        if stage == "INITIAL_THINKING":
            if role == "A":
                return (
                    "My initial method is to count the two categories and then subtract the overlap. "
                    "I still need the exact overlap condition."
                )
            return (
                "My initial method is to check for double counting. The two categories overlap at "
                "multiples of the common factor; we must subtract the intersection."
            )

        if stage == "MESSAGE":
            if role == "A":
                return (
                    "I learned from B that the categories overlap. I doubt the step where we simply "
                    "add the counts; we should subtract the intersection and check the boundary."
                )
            return (
                "I learned A's counting method. I doubt whether the counts are complete; let us "
                "verify the overlap and the boundary before executing."
            )

        if stage == "PLAN":
            return (
                "Method: use inclusion-exclusion after identifying the two categories.\n"
                "Key conditions: the categories overlap at the common multiples; check the boundary 1..N.\n"
                "Steps: count each category, count the intersection, then add the two counts and subtract "
                "the intersection."
            )

        if stage == "CONFIRM":
            if self.accept_every_round:
                return "ACCEPT"
            return f"OBJECTION: round {round_no} needs an explicit check of the overlap"

        if stage == "CONFIRM_REASON":
            return "The plan does not explicitly check the overlap condition."

        if stage == "EXECUTE":
            return f"The final answer is {self.answer}. \\boxed{{{self.answer}}}"

        return "Mock response: unknown stage."

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        seed: int | None = None,
        prefix: str | None = None,
    ) -> str:
        if self._call_context is not None:
            stage = self._call_context["stage"]
            role = self._call_context["role"]
            round_no = self._call_context["round_no"]
        else:
            markers = self._markers(prompt)
            stage = markers.get("STAGE", "").upper()
            role = markers.get("ROLE", "A").upper()
            round_no = markers.get("ROUND", "1")

        content = self._content(stage, role, round_no)
        if self.plain:
            return content

        if stage == "INITIAL_THINKING":
            return f"<thinking>{content}</thinking>"
        if stage == "MESSAGE":
            return f"<message>{content}</message>"
        if stage == "PLAN":
            return f"<plan>{content}</plan>"
        if stage == "CONFIRM":
            return f"<confirm>{content}</confirm>"
        if stage == "EXECUTE":
            return f"<answer>{content}</answer>"
        return "<thinking>Mock response: unknown stage.</thinking>"
