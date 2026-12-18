"""A deterministic mock policy for CPU tests (no model weights needed).

It reads the [STAGE: ...] / [ROLE: ...] / [ROUND: ...] markers from prompts
and emits a valid tagged block. This lets us test the protocol, parser, token
accounting and reward logic before the cloud GPU / real model is available.
"""
from __future__ import annotations

import re

_MARKER_RE = re.compile(r"\[(STAGE|ROLE|ROUND):\s*([^\]]+)\]")


class MockPolicy:
    """Emit a valid, stage-appropriate tagged block for the protocol."""

    def __init__(self, answer: str = "42", accept_every_round: bool = True) -> None:
        self.answer = answer
        self.accept_every_round = accept_every_round

    @staticmethod
    def _markers(prompt: str) -> dict[str, str]:
        return {
            match.group(1).upper(): match.group(2).strip()
            for match in _MARKER_RE.finditer(prompt or "")
        }

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        seed: int | None = None,
        prefix: str | None = None,
    ) -> str:
        markers = self._markers(prompt)
        stage = markers.get("STAGE", "").upper()
        role = markers.get("ROLE", "A").upper()
        round_no = markers.get("ROUND", "1")

        if stage == "INITIAL_THINKING":
            if role == "A":
                text = (
                    "My initial method is to count the two categories and then subtract the overlap. "
                    "I still need the exact overlap condition."
                )
            else:
                text = (
                    "My initial method is to check for double counting. The two categories overlap at "
                    "multiples of the common factor; we must subtract the intersection."
                )
            return f"<thinking>{text}</thinking>"

        if stage == "MESSAGE":
            if role == "A":
                text = (
                    "I learned from B that the categories overlap. I doubt the step where we simply "
                    "add the counts; we should subtract the intersection and check the boundary."
                )
            else:
                text = (
                    "I learned A's counting method. I doubt whether the counts are complete; let us "
                    "verify the overlap and the boundary before executing."
                )
            return f"<message>{text}</message>"

        if stage == "PLAN":
            return (
                "<plan>Method: use inclusion-exclusion after identifying the two categories. "
                "Key conditions: the categories overlap at the common multiples; check the boundary 1..N. "
                "Steps: count each category, count the intersection, then add the two counts and subtract "
                "the intersection.</plan>"
            )

        if stage == "CONFIRM":
            if self.accept_every_round:
                return "<confirm>accept</confirm>"
            return (
                f"<confirm>objection: round {round_no} needs an explicit check of the overlap"
                "</confirm>"
            )

        if stage == "EXECUTE":
            return f"<answer>The final answer is {self.answer}. \\boxed{{{self.answer}}}</answer>"

        return "<thinking>Mock response: unknown stage.</thinking>"
