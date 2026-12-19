#!/usr/bin/env python3
"""Generate a readable walkthrough of the current C4 model inputs.

This is a documentation/demo helper (not part of training or T5 scoring). It
runs the real ProtocolRunner once with a tiny hand-written "DemoPolicy" so we
can capture every prompt without loading a model.

The prompts are exactly what the current code gives Model A / Model B.  The
"Demo reply" blocks are short hand-written stand-ins, not Qwen outputs; the real
model would produce different replies.

Usage:
    python scripts/show_protocol_inputs.py
    # writes docs/protocol_prompt_walkthrough.md
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.environment import ProtocolRunner  # noqa: E402

PROBLEM = "If $2^8 = 4^x$, what is the value of $x$?"
OUTPUT = ROOT / "docs" / "protocol_prompt_walkthrough.md"


class DemoPolicy:
    """Record every prompt and return short, readable replies for one episode."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self._context: dict[str, object] = {}

    def set_call_context(self, *, stage: str, role: str, round_no: int = 0) -> None:
        self._context = {"stage": stage, "role": role, "round_no": int(round_no)}

    def generate(self, prompt, max_tokens=None, seed=None, prefix=None):
        stage = str(self._context.get("stage", ""))
        role = str(self._context.get("role", ""))
        round_no = int(self._context.get("round_no", 0))
        reply = self._reply(stage, role, round_no)
        self.calls.append(
            {
                "kind": "generate",
                "stage": stage,
                "role": role,
                "round_no": round_no,
                "prompt": prompt,
                "reply": reply,
            }
        )
        return reply

    def choose(self, prompt, choices, seed=None):
        role = "A" if "You are Model A" in prompt else "B"
        round_no = 2 if "Feedback on the previous plan:" in prompt else 1
        chosen = {
            ("A", 1): 0,  # accept
            ("B", 1): 1,  # object
            ("A", 2): 0,  # accept
            ("B", 2): 0, 0: 0,  # accept
        }[(role, round_no)]
        self.calls.append(
            {
                "kind": "choose",
                "stage": "CONFIRM",
                "role": role,
                "round_no": round_no,
                "prompt": prompt,
                "choices": list(choices),
                "chosen_index": chosen,
                "chosen": choices[chosen],
                "decision": "accept" if chosen == 0 else "objection",
            }
        )
        return chosen

    @staticmethod
    def _reply(stage: str, role: str, round_no: int) -> str:
        if stage == "INITIAL_THINKING":
            if role == "A":
                return (
                    "Rewrite 4^x as (2^2)^x = 2^{2x}, then equate the exponents of 2 "
                    "on both sides."
                )
            return (
                "Write 4 as 2^2, so 4^x = 2^{2x}. Equating the exponents gives 8 = 2x; "
                "I still need to divide both sides by 2."
            )

        if stage == "MESSAGE":
            if round_no == 1:
                if role == "A":
                    return (
                        "I learned from B that both sides can be written with base 2. "
                        "I want to check our exponent equation 8 = 2x."
                    )
                return (
                    "I learned A's base-2 rewrite. My doubt is the final step: we need "
                    "to show explicitly that dividing 8 = 2x by 2 gives x = 4."
                )
            if role == "A":
                return (
                    "B asked to make the division step explicit. I agree: divide both "
                    "sides of 8 = 2x by 2 to get x = 4."
                )
            return (
                "The revised plan now states the division step explicitly; I no longer "
                "doubt that step."
            )

        if stage == "PLAN":
            if round_no == 1:
                return (
                    "Method: rewrite both sides with base 2.\n"
                    "Key conditions: 4^x = 2^{2x}; equating exponents is valid for base 2.\n"
                    "Steps: write 2^8 = 2^{2x}; set 8 = 2x; solve for x."
                )
            return (
                "Method: rewrite both sides with base 2.\n"
                "Key conditions: 4^x = 2^{2x}; equating exponents is valid for base 2.\n"
                "Steps: write 2^8 = 2^{2x}; set 8 = 2x; divide both sides by 2 to get x = 4."
            )

        if stage == "CONFIRM_REASON":
            return (
                "The plan jumps from 8 = 2x to 'solve for x' without explicitly stating "
                "that we divide both sides by 2."
            )

        if stage == "EXECUTE":
            return (
                "Since 4 = 2^2, the equation is 2^8 = 2^{2x}. Hence 8 = 2x, so x = 4. "
                "\\boxed{4}"
            )

        return "Demo reply."


def build_markdown(policy: DemoPolicy) -> str:
    lines: list[str] = [
        "# Protocol prompt walkthrough: what Model A and Model B receive",
        "",
        "This file is generated by `python scripts/show_protocol_inputs.py` from the",
        "**current Code**. The prompts are the exact strings built for the model.",
        "The `Demo reply` blocks are short hand-written responses from a",
        "`DemoPolicy`, not Qwen outputs; they keep this example readable.",
        "",
        f"**Example problem:** {PROBLEM}",
        "",
        "## Flow in this example",
        "",
        "- Round 1: A and B think independently; both write messages; A writes the",
        "  first plan. A accepts it; B objects because the division step is not",
        "  stated explicitly.",
        "- Round 2: both message prompts see B's objection reason; B writes the",
        "  revised plan; A and B both accept.",
        "- Execution: both answer from the problem and the revised plan.",
        "",
        "## Who sees what",
        "",
        "| Call | What is passed in the prompt |",
        "|---|---|",
        "| Initial thinking (A/B separately) | Problem, that model's role, task instruction only; no peer thought |",
        "| Message round 1 | Problem, own initial thought, peer initial thought, task instruction |",
        "| Plan round 1 | Problem, both initial thoughts, both round-1 messages, task instruction |",
        "| Confirmation round 1 | Problem, plan, both initial thoughts, both messages, binary Y/N question |",
        "| Objection reason (B only) | Same context plus B's objection decision and a request for one specific reason |",
        "| Message round 2 | Previous plan + round-1 decisions/reasons, plus initial thoughts and problem |",
        "| Plan round 2 | Both initial thoughts, round-2 messages, previous plan + objection reason |",
        "| Confirmation round 2 | Problem, revised plan, both initial thoughts, round-2 messages, previous feedback |",
        "| Execution (A/B separately) | Problem and final plan only |",
        "",
        "No model-visible prompt in plain mode contains `[STAGE]`, `[ROLE]`, `[ROUND]`",
        "or the old `[PREVIOUS_ROUNDS]` labels. The environment knows the stage from",
        "the call order.",
        "",
        "## Exact inputs and demo replies",
        "",
    ]

    for index, call in enumerate(policy.calls, start=1):
        kind = str(call["kind"])
        stage = str(call["stage"])
        role = str(call["role"])
        round_no = int(call["round_no"])

        if kind == "choose":
            title = f"{index}. Confirmation (round {round_no}) — Model {role} — likelihood choice"
            lines += [
                f"### {title}",
                "",
                "**Input (exact prompt):**",
                "",
                "```text",
                str(call["prompt"]).rstrip(),
                "```",
                "",
                f"**Demo choice:** candidate labels = `{call['choices']}`; selected = `{call['chosen']}` "
                f"→ **{call['decision']}**",
                "",
            ]
        else:
            label = stage.replace("_", " ").title()
            if stage == "INITIAL_THINKING":
                label = "Independent thinking"
                round_label = "initial"
            elif stage == "CONFIRM_REASON":
                label = "Objection reason"
                round_label = f"round {round_no}"
            elif stage == "EXECUTE":
                label = "Execution"
                round_label = "final"
            else:
                round_label = f"round {round_no}"
            lines += [
                f"### {index}. {label} — Model {role} — {round_label}",
                "",
                "**Input (exact prompt):**",
                "",
                "```text",
                str(call["prompt"]).rstrip(),
                "```",
                "",
                f"**Demo reply:** {call['reply']}",
                "",
            ]

    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    policy = DemoPolicy()
    runner = ProtocolRunner(policy, cfg=load_config())
    result = runner.run_episode(PROBLEM, problem_index=0)

    markdown = build_markdown(policy)
    OUTPUT.write_text(markdown, encoding="utf-8")

    print(f"wrote {OUTPUT}")
    print(
        f"calls={len(policy.calls)} rounds={result.rounds} "
        f"consensus={result.consensus} parsed_ok={result.parsed_ok}"
    )
    for index, call in enumerate(policy.calls, start=1):
        print(
            f"  {index:2d}. {call['stage']:<16} role={call['role']} "
            f"round={call['round_no']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
