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

The legacy tag prompts contain [STAGE: ...] / [ROLE: ...] markers. The default
plain prompts do not expose such control labels to the model; MockPolicy gets
stage/role/round out-of-band from ProtocolRunner.
"""
from __future__ import annotations

BOXED = r"\boxed{}"

STAGE_INITIAL = "INITIAL_THINKING"
STAGE_MESSAGE = "MESSAGE"
STAGE_PLAN = "PLAN"
STAGE_CONFIRM = "CONFIRM"
STAGE_CONFIRM_REASON = "CONFIRM_REASON"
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


# ---------------------------------------------------------------------------
# Plain-text protocol prompts (default since the 2026-12-18 T5 rerun).
#
# The 1.5B math model follows the chat template but does not reliably close
# XML-like tags (it writes a full solution, repeats tags, or omits closing
# tags). Stage boundaries are already enforced by separate model calls, so the
# tags are unnecessary; the model only has to write the content for the stage.
# ---------------------------------------------------------------------------


def initial_prompt_plain(role: str, problem: str) -> str:
    return f"""You are Model {role} in a two-model math collaboration.

Problem:
{problem}

This is your independent thinking turn. The other model cannot see your response yet.

Write two or three sentences stating your initial method and the key intermediate conclusions. Do not write a complete solution or compute the final numeric answer. Keep it under 60 words.

Reply with plain text only. Do not add headings, stage labels, round labels, or tags.
"""


def message_prompt_plain(
    role: str,
    problem: str,
    own_thinking: str,
    peer_thinking: str,
    previous_context: str,
    round_no: int,
) -> str:
    previous = previous_context.strip()
    prior = f"{previous}\n\n" if previous else ""
    return f"""You are Model {role} in a two-model math collaboration.

Problem:
{problem}

Your initial thought:
{own_thinking}

Other model's initial thought:
{peer_thinking}

{prior}Write one short message to the other model, under 50 words. State what you learned from their thought, name one step you doubt or want checked, and give your evidence. Do not write a full solution. Reply with plain text only; do not add headings, stage labels, round labels, or tags.
"""


def plan_prompt_plain(
    problem: str,
    writer_role: str,
    thinking_a: str,
    thinking_b: str,
    messages_text: str,
    previous_context: str,
    round_no: int,
) -> str:
    previous = previous_context.strip()
    prior = f"{previous}\n\n" if previous else ""
    messages = messages_text.strip() or "(no messages yet)"
    return f"""You are Model {writer_role}, the plan writer in a two-model math collaboration.

Problem:
{problem}

Model A's initial thought:
{thinking_a}

Model B's initial thought:
{thinking_b}

Current messages:
{messages}

{prior}Write one self-contained plan that both models can execute. Use exactly these three section headings:
Method: ...
Key conditions: ...
Steps: ...
Do not give the final numeric answer. The executor will see only the problem and this plan. Keep it under 120 words. Reply with plain text only; do not add stage labels, round labels, or tags.
"""


def confirm_prompt_plain(
    role: str,
    problem: str,
    plan: str,
    own_thinking: str,
    peer_thinking: str,
    messages_text: str,
    previous_context: str,
    round_no: int,
) -> str:
    previous = previous_context.strip()
    prior = f"{previous}\n\n" if previous else ""
    messages = messages_text.strip() or "(no messages yet)"
    return f"""You are Model {role} in a two-model math collaboration.

Problem:
{problem}

Plan to confirm:
{plan}

Your initial thought:
{own_thinking}

Other model's initial thought:
{peer_thinking}

Current messages:
{messages}

{prior}Decide whether you accept this plan. If you accept, reply exactly:
ACCEPT
If you object, reply exactly:
OBJECTION: one specific reason
Do not write anything else. Do not solve the problem. Reply with plain text only; do not add stage labels, round labels, or tags.
"""


def confirm_choice_prompt_plain(
    role: str,
    problem: str,
    plan: str,
    own_thinking: str,
    peer_thinking: str,
    messages_text: str,
    previous_context: str,
    round_no: int,
) -> str:
    """Full-context prompt for the two one-letter confirmation choices."""
    previous = previous_context.strip()
    prior = f"{previous}\n\n" if previous else ""
    messages = messages_text.strip() or "(no messages yet)"
    return f"""You are Model {role} in a two-model math collaboration.

Problem:
{problem}

Plan to confirm:
{plan}

Your initial thought:
{own_thinking}

Other model's initial thought:
{peer_thinking}

Current messages:
{messages}

{prior}Should you accept this plan? If you accept it, reply Y. If you object, reply N. Reply with one letter only.
"""


def confirm_reason_prompt_plain(
    role: str,
    problem: str,
    plan: str,
    own_thinking: str,
    peer_thinking: str,
    messages_text: str,
    previous_context: str,
    round_no: int,
) -> str:
    """Prompt used only after a role chose to object to the plan."""
    previous = previous_context.strip()
    prior = f"{previous}\n\n" if previous else ""
    messages = messages_text.strip() or "(no messages yet)"
    return f"""You are Model {role} in a two-model math collaboration.

Problem:
{problem}

Plan you objected to:
{plan}

Your initial thought:
{own_thinking}

Other model's initial thought:
{peer_thinking}

Current messages:
{messages}

{prior}You decided to object to this plan. In two or three sentences, under 60 words, state one specific reason: which step, condition, or assumption is wrong, missing, or inconsistent? Do not solve the problem or repeat the whole plan. Reply with plain text only; do not add stage labels, round labels, or tags.
"""


def execute_prompt_plain(problem: str, plan: str) -> str:
    return f"""You are the executor in a two-model math collaboration. You do not see the models' initial thoughts or messages.

Problem:
{problem}

Plan:
{plan}

Use the problem and this plan to solve it. Keep the solution concise and put the final answer in {BOXED}. Reply with plain text only; do not add stage labels, round labels, or tags.
"""


def format_reminder_plain(expected_tag: str) -> str:
    if expected_tag == "confirm":
        return (
            "Your previous reply was not a valid decision. Reply with exactly "
            "ACCEPT, or OBJECTION: one specific reason. Do not add labels or tags."
        )
    if expected_tag == "confirm_reason":
        return (
            "Your previous reply was empty. State one specific reason for "
            "objecting to the plan in one or two sentences. Reply with plain "
            "text only; do not add labels or tags."
        )
    if expected_tag == "answer":
        return (
            "Your previous reply was empty or did not answer. Use the plan and "
            f"put the final answer in {BOXED}. Reply with plain text only; do not add labels or tags."
        )
    return (
        "Your previous reply was empty or did not follow the instruction. "
        "Reply in plain text only; do not write a full solution and do not add labels or tags."
    )
