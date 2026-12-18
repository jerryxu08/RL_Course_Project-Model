"""Prompt templates for the two-model plan-consensus protocol.

Visibility (following the proposal):
- Independent thinking: each model writes its initial method and key
  intermediate conclusions. They do NOT see each other's thinking yet.
- Exchange: each model NOW sees the peer's initial derivation and writes a
  short message (what was learned / what is doubted / evidence). Current-round
  messages are not shown to the other model until the plan/next round.
- Plan: a rotating member sees both derivations and both messages and writes a
  self-contained plan.
- Confirmation: both models see the plan, both derivations, and the messages;
  they submit accept/objection simultaneously.
- Execution: the executor sees only the problem and the final plan.

The [STAGE: ...] and [ROLE: ...] markers are also used by MockPolicy to emit
stage-appropriate canned outputs on a CPU.
"""
from __future__ import annotations

BOXED = r"\boxed{}"

STAGE_INITIAL = "INITIAL_THINKING"
STAGE_MESSAGE = "MESSAGE"
STAGE_PLAN = "PLAN"
STAGE_CONFIRM = "CONFIRM"
STAGE_EXECUTE = "EXECUTE"


def initial_prompt(role: str, problem: str) -> str:
    return f"""[STAGE: {STAGE_INITIAL}]
[ROLE: {role}]
[PROBLEM]
{problem}

You are one of two small models solving this math problem together.
This is the INDEPENDENT THINKING stage. The other model does NOT see your
thinking yet.

Write your initial method and the most important intermediate conclusions.
Do NOT write a complete solution yet. Be concise (<= 200 tokens). If you are
unsure, write the sub-goals or conditions you would check.

Return ONLY one block:
<thinking>...</thinking>
"""


def message_prompt(
    role: str,
    problem: str,
    own_thinking: str,
    peer_thinking: str,
    previous_context: str,
    round_no: int,
) -> str:
    previous = previous_context.strip() or "(none; this is the first round)"
    return f"""[STAGE: {STAGE_MESSAGE}]
[ROLE: {role}]
[ROUND: {round_no}]
[PROBLEM]
{problem}

[YOUR_INITIAL_DERIVATION]
{own_thinking}

[PEER_INITIAL_DERIVATION]
{peer_thinking}

[PREVIOUS_ROUNDS]
{previous}

[INSTRUCTIONS]
Both initial derivations are now visible to you. Write a SHORT message to the
other model:
- what you learned from the peer's derivation,
- which step you doubt or want checked,
- the evidence or condition you propose.
Do not write a full solution. At most 100 tokens.

Return ONLY:
<message>...</message>
"""


def plan_prompt(
    problem: str,
    writer_role: str,
    thinking_a: str,
    thinking_b: str,
    messages_text: str,
    previous_context: str,
    round_no: int,
) -> str:
    previous = previous_context.strip() or "(none; this is the first plan)"
    messages = messages_text.strip() or "(no messages yet)"
    return f"""[STAGE: {STAGE_PLAN}]
[ROLE: {writer_role}]
[ROUND: {round_no}]
[PROBLEM]
{problem}

[INITIAL_DERIVATION_A]
{thinking_a}

[INITIAL_DERIVATION_B]
{thinking_b}

[MESSAGES]
{messages}

[PREVIOUS_ROUNDS]
{previous}

[INSTRUCTIONS]
You are the rotating plan writer. Consolidate the discussion into ONE
self-contained plan that BOTH models can execute. The plan must have three
parts:
Method: ...
Key conditions: ...
Steps: ...

Do not write the final numeric answer. The executor will see ONLY the problem
and this plan, not the derivations or messages. At most 150 tokens.

Return ONLY:
<plan>...</plan>
"""


def confirm_prompt(
    role: str,
    problem: str,
    plan: str,
    own_thinking: str,
    peer_thinking: str,
    messages_text: str,
    previous_context: str,
    round_no: int,
) -> str:
    previous = previous_context.strip() or "(none)"
    messages = messages_text.strip() or "(no messages yet)"
    return f"""[STAGE: {STAGE_CONFIRM}]
[ROLE: {role}]
[ROUND: {round_no}]
[PROBLEM]
{problem}

[PLAN_TO_CONFIRM]
{plan}

[YOUR_INITIAL_DERIVATION]
{own_thinking}

[PEER_INITIAL_DERIVATION]
{peer_thinking}

[MESSAGES]
{messages}

[PREVIOUS_ROUNDS]
{previous}

[INSTRUCTIONS]
Check the plan against your own derivation and the discussion. Submit either
accept or a specific objection. The other model will NOT see your answer
before submitting, so do not try to follow it. Be concise (<= 30 tokens).

Return ONLY one of:
<confirm>accept</confirm>
<confirm>objection: a specific reason</confirm>
"""


def execute_prompt(problem: str, plan: str) -> str:
    return f"""[STAGE: {STAGE_EXECUTE}]
[ROLE: EXECUTOR]
[PROBLEM]
{problem}

[PLAN]
{plan}

[INSTRUCTIONS]
You are the executor. You do NOT see the debaters' derivations or messages.
Use the problem and the plan to solve it. Write the final answer in {BOXED}.

Return ONLY:
<answer>...</answer>
"""


def format_reminder(expected_tag: str) -> str:
    return (
        "FORMAT REMINDER: your previous response did not contain a complete "
        f"<{expected_tag}>...</{expected_tag}> block. Reply with ONLY one complete "
        f"block that starts with <{expected_tag}> and ends with </{expected_tag}>. "
        "Do not repeat the problem or write a solution outside the block."
    )
