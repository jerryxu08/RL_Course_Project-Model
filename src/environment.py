"""Minimal protocol runner for the two-model shared-plan experiment.

This module implements the C4 (confirmed shared plan) protocol:

    independent thinking -> exchange -> plan -> simultaneous confirmation
    -> (second round if needed) -> execution

The three-way fork for C2/C3/C4 (same discussion record: individual plan vs.
direct common plan vs. confirmed common plan) will be added on top of the same
building blocks. The building blocks here (run_initial / run_exchange /
run_plan / run_confirm / run_execute) are intentionally separate so that the
fork can reuse them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import load_config
from .parser import parse_confirmation, parse_plain_stage, parse_stage
from .prompts import (
    STAGE_CONFIRM,
    STAGE_CONFIRM_REASON,
    STAGE_EXECUTE,
    STAGE_INITIAL,
    STAGE_MESSAGE,
    STAGE_PLAN,
    confirm_choice_prompt_plain,
    confirm_prompt,
    confirm_prompt_plain,
    confirm_reason_prompt_plain,
    execute_prompt,
    execute_prompt_plain,
    format_reminder,
    format_reminder_plain,
    initial_prompt,
    initial_prompt_plain,
    message_prompt,
    message_prompt_plain,
    plan_prompt,
    plan_prompt_plain,
)


class TokenCounter(Protocol):
    def count(self, text: str | None) -> int: ...


class WhitespaceTokenCounter:
    """Cheap placeholder; use the model tokenizer for real runs."""

    def count(self, text: str | None) -> int:
        return len((text or "").split())


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    comm_tokens: int = 0
    by_stage: dict[str, int] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(
        self,
        stage: str,
        prompt: str,
        response: str,
        counter: TokenCounter,
        *,
        is_comm: bool = False,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> None:
        inp = int(input_tokens) if input_tokens is not None else counter.count(prompt)
        out = int(output_tokens) if output_tokens is not None else counter.count(response)
        self.input_tokens += inp
        self.output_tokens += out
        self.by_stage[stage] = self.by_stage.get(stage, 0) + inp + out
        if is_comm:
            self.comm_tokens += out

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "comm_tokens": self.comm_tokens,
            "by_stage": dict(self.by_stage),
        }


@dataclass
class EpisodeResult:
    problem: str
    thinking: dict[str, str]
    messages: list[dict[str, str]]
    plans: list[str]
    confirmations: list[dict[str, Any]]
    consensus: bool
    rounds: int
    final_plan: str
    answers: dict[str, str]
    usage: Usage
    parsed_ok: bool
    writer_log: list[str]
    raw_log: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem": self.problem,
            "thinking": self.thinking,
            "messages": self.messages,
            "plans": self.plans,
            "confirmations": self.confirmations,
            "consensus": self.consensus,
            "rounds": self.rounds,
            "final_plan": self.final_plan,
            "answers": self.answers,
            "usage": self.usage.to_dict(),
            "parsed_ok": self.parsed_ok,
            "writer_log": self.writer_log,
            "raw_log": self.raw_log,
        }


class ProtocolRunner:
    """Run the C4 protocol with a policy object that exposes generate()."""

    def __init__(
        self,
        policy: Any,
        executor: Any | None = None,
        cfg: dict[str, Any] | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self.policy = policy
        self.executor = executor or policy
        self.cfg = cfg or load_config()
        self.counter = token_counter or WhitespaceTokenCounter()

        self.protocol = self.cfg["protocol"]
        self.max_tokens = self.protocol["max_tokens"]
        self.max_rounds = int(self.protocol["max_rounds"])
        self.parse_retries = int(self.protocol.get("parse_retries", 1))
        self.output_format = str(self.protocol.get("output_format", "tag")).lower()
        self.force_tag_prefix = bool(self.protocol.get("force_tag_prefix", True))
        self.base_seed = int(self.cfg.get("decoding", {}).get("seed", 0))

        self.usage = Usage()
        self.raw_log: list[dict[str, Any]] = []
        self._parsed_ok = True
        self._call_index = 0

    # ------------------------------------------------------------------
    # Low-level generation with parse retry + token accounting
    # ------------------------------------------------------------------
    def _generate_with(
        self,
        policy: Any,
        prompt: str,
        stage: str,
        role: str,
        expected_tag: str,
        max_tokens: int,
        round_no: int = 0,
    ) -> str:
        text = ""
        for attempt in range(self.parse_retries + 1):
            reminder = (
                format_reminder_plain(expected_tag)
                if self.output_format == "plain"
                else format_reminder(expected_tag)
            )
            attempt_prompt = prompt if attempt == 0 else prompt + "\n\n" + reminder
            seed_value = self.base_seed + self._call_index
            self._call_index += 1
            prefix = (
                f"<{expected_tag}>"
                if self.output_format == "tag" and self.force_tag_prefix
                else None
            )
            set_context = getattr(policy, "set_call_context", None)
            if callable(set_context):
                set_context(stage=stage, role=role, round_no=round_no)
            text = policy.generate(
                attempt_prompt,
                max_tokens=max_tokens,
                seed=seed_value,
                prefix=prefix,
            )
            reported_input_tokens = getattr(policy, "last_input_tokens", None)
            reported_output_tokens = getattr(policy, "last_output_tokens", None)
            self.usage.add(
                stage,
                attempt_prompt,
                text,
                self.counter,
                is_comm=stage
                in {STAGE_MESSAGE, STAGE_PLAN, STAGE_CONFIRM, STAGE_CONFIRM_REASON},
                input_tokens=reported_input_tokens,
                output_tokens=reported_output_tokens,
            )
            parsed = (
                parse_plain_stage(text, expected_tag)
                if self.output_format == "plain"
                else parse_stage(text, expected_tag)
            )
            self.raw_log.append(
                {
                    "stage": stage,
                    "role": role,
                    "attempt": attempt,
                    "raw": text,
                    "parsed_ok": parsed.ok,
                    "method": "generate",
                    "max_tokens": int(max_tokens),
                    "input_tokens": (
                        int(reported_input_tokens)
                        if reported_input_tokens is not None
                        else int(self.counter.count(attempt_prompt))
                    ),
                    "output_tokens": (
                        int(reported_output_tokens)
                        if reported_output_tokens is not None
                        else int(self.counter.count(text))
                    ),
                    "finish_reason": getattr(policy, "last_finish_reason", None),
                    "hit_max_tokens": getattr(policy, "last_hit_max_tokens", None),
                }
            )
            if parsed.ok:
                return (parsed.get(expected_tag) or "").strip()

        self._parsed_ok = False
        parsed = (
            parse_plain_stage(text, expected_tag)
            if self.output_format == "plain"
            else parse_stage(text, expected_tag)
        )
        return (parsed.get(expected_tag) or "").strip()

    @staticmethod
    def _other(role: str, roles: list[str]) -> str:
        for candidate in roles:
            if candidate != role:
                return candidate
        return role

    @staticmethod
    def _format_messages(message_round: dict[str, str]) -> str:
        """Render only the current round's messages in natural language."""
        return (
            f"Model A wrote:\n{message_round.get('A', '')}\n\n"
            f"Model B wrote:\n{message_round.get('B', '')}"
        )

    @staticmethod
    def _format_previous(
        plans: list[str],
        confirmations: list[dict[str, Any]],
    ) -> str:
        """Render the last plan and its feedback; omit old transcript copies."""
        if not plans:
            return ""
        parts = [
            "The previous plan was not accepted by both models.",
            f"Previous plan:\n{plans[-1]}",
        ]
        if confirmations:
            feedback: list[str] = []
            confirmation = confirmations[-1]
            for role in ("A", "B"):
                item = confirmation.get(role, {})
                decision = item.get("decision")
                reason = (item.get("reason") or "").strip()
                if decision == "accept":
                    feedback.append(f"Model {role} accepted the previous plan.")
                elif decision == "objection":
                    feedback.append(
                        f"Model {role} objected to the previous plan: "
                        f"{reason or 'no reason was recorded'}"
                    )
                else:
                    feedback.append(f"Model {role} did not give a valid decision.")
            parts.append("Feedback on the previous plan:\n" + "\n".join(feedback))
        return "\n\n".join(parts)

    @staticmethod
    def _both_accept(confirmations: dict[str, dict[str, Any]]) -> bool:
        return len(confirmations) >= 2 and all(
            item.get("decision") == "accept" for item in confirmations.values()
        )

    # ------------------------------------------------------------------
    # Protocol building blocks
    # ------------------------------------------------------------------
    def run_initial(self, problem: str) -> dict[str, str]:
        thinking: dict[str, str] = {}
        prompt_builder = (
            initial_prompt_plain if self.output_format == "plain" else initial_prompt
        )
        for role in self.protocol["roles"]:
            prompt = prompt_builder(role, problem)
            thinking[role] = self._generate_with(
                self.policy,
                prompt,
                STAGE_INITIAL,
                role,
                "thinking",
                int(self.max_tokens["thinking"]),
            )
        return thinking

    def run_exchange(
        self,
        problem: str,
        thinking: dict[str, str],
        previous_context: str,
        round_no: int,
    ) -> dict[str, str]:
        roles = self.protocol["roles"]
        messages: dict[str, str] = {}
        prompt_builder = (
            message_prompt_plain if self.output_format == "plain" else message_prompt
        )
        for role in roles:
            other = self._other(role, roles)
            prompt = prompt_builder(
                role=role,
                problem=problem,
                own_thinking=thinking.get(role, ""),
                peer_thinking=thinking.get(other, ""),
                previous_context=previous_context,
                round_no=round_no,
            )
            messages[role] = self._generate_with(
                self.policy,
                prompt,
                STAGE_MESSAGE,
                role,
                "message",
                int(self.max_tokens["message"]),
                round_no=round_no,
            )
        return messages

    def run_plan(
        self,
        problem: str,
        thinking: dict[str, str],
        messages_text: str,
        previous_context: str,
        round_no: int,
        writer: str,
    ) -> str:
        roles = self.protocol["roles"]
        prompt_builder = plan_prompt_plain if self.output_format == "plain" else plan_prompt
        prompt = prompt_builder(
            problem=problem,
            writer_role=writer,
            thinking_a=thinking.get(roles[0], ""),
            thinking_b=thinking.get(roles[1], "") if len(roles) > 1 else "",
            messages_text=messages_text,
            previous_context=previous_context,
            round_no=round_no,
        )
        return self._generate_with(
            self.policy,
            prompt,
            STAGE_PLAN,
            writer,
            "plan",
            int(self.max_tokens["plan"]),
            round_no=round_no,
        )

    def run_confirm(
        self,
        problem: str,
        thinking: dict[str, str],
        messages_text: str,
        previous_context: str,
        plan: str,
        round_no: int,
    ) -> dict[str, dict[str, Any]]:
        roles = self.protocol["roles"]
        confirmations: dict[str, dict[str, Any]] = {}

        # Plain mode + a policy with choose(): decide from the log-likelihood
        # of two equal-length one-token labels (Y = accept, N = object) using
        # the full protocol context. All decisions are collected before any
        # objection reason is generated (simultaneous confirmation).
        if self.output_format == "plain" and hasattr(self.policy, "choose"):
            labels = ["Y", "N"]
            choices: dict[str, int] = {}
            for role in roles:
                other = self._other(role, roles)
                prompt = confirm_choice_prompt_plain(
                    role=role,
                    problem=problem,
                    plan=plan,
                    own_thinking=thinking.get(role, ""),
                    peer_thinking=thinking.get(other, ""),
                    messages_text=messages_text,
                    previous_context=previous_context,
                    round_no=round_no,
                )
                seed_value = self.base_seed + self._call_index
                self._call_index += 1
                best = int(self.policy.choose(prompt, labels, seed=seed_value))
                choices[role] = best
                content = "ACCEPT" if best == 0 else "OBJECTION"
                choice_input_tokens = getattr(self.policy, "last_input_tokens", None)
                choice_output_tokens = getattr(self.policy, "last_output_tokens", None)
                self.usage.add(
                    STAGE_CONFIRM,
                    prompt,
                    content,
                    self.counter,
                    is_comm=True,
                    input_tokens=choice_input_tokens,
                    output_tokens=choice_output_tokens,
                )
                token_counts = getattr(self.policy, "last_choice_token_counts", [])
                self.raw_log.append(
                    {
                        "stage": STAGE_CONFIRM,
                        "role": role,
                        "attempt": 0,
                        "raw": content,
                        "parsed_ok": True,
                        "method": "choice_scoring",
                        "max_tokens": None,
                        "input_tokens": (
                            int(choice_input_tokens)
                            if choice_input_tokens is not None
                            else int(self.counter.count(prompt))
                        ),
                        "output_tokens": (
                            int(choice_output_tokens)
                            if choice_output_tokens is not None
                            else int(self.counter.count(content))
                        ),
                        "finish_reason": None,
                        "hit_max_tokens": None,
                        "choice_labels": labels,
                        "chosen_label": labels[best],
                        "choice_scores": getattr(
                            self.policy, "last_choice_scores", []
                        ),
                        "choice_token_counts": token_counts,
                        "choice_tokenization_equal": (
                            len(token_counts) == 2
                            and token_counts[0] == token_counts[1]
                        ),
                        "choice_token_ids": getattr(
                            self.policy, "last_choice_token_ids", []
                        ),
                        "choice_tokens": getattr(
                            self.policy, "last_choice_tokens", []
                        ),
                    }
                )
                confirmations[role] = {
                    "raw": content,
                    "decision": "accept" if best == 0 else "objection",
                    "reason": "",
                }

            # Generate a specific reason only for roles that objected. This
            # happens after both choices are fixed, so decisions stay
            # simultaneous and one role's reason cannot influence the other.
            for role in roles:
                if choices[role] == 0:
                    continue
                other = self._other(role, roles)
                prompt = confirm_reason_prompt_plain(
                    role=role,
                    problem=problem,
                    plan=plan,
                    own_thinking=thinking.get(role, ""),
                    peer_thinking=thinking.get(other, ""),
                    messages_text=messages_text,
                    previous_context=previous_context,
                    round_no=round_no,
                )
                reason = self._generate_with(
                    self.policy,
                    prompt,
                    STAGE_CONFIRM_REASON,
                    role,
                    "confirm_reason",
                    int(self.max_tokens.get("confirm_reason", 128)),
                    round_no=round_no,
                )
                confirmations[role]["reason"] = reason
            return confirmations

        prompt_builder = (
            confirm_prompt_plain if self.output_format == "plain" else confirm_prompt
        )
        for role in roles:
            other = self._other(role, roles)
            prompt = prompt_builder(
                role=role,
                problem=problem,
                plan=plan,
                own_thinking=thinking.get(role, ""),
                peer_thinking=thinking.get(other, ""),
                messages_text=messages_text,
                previous_context=previous_context,
                round_no=round_no,
            )
            content = self._generate_with(
                self.policy,
                prompt,
                STAGE_CONFIRM,
                role,
                "confirm",
                int(self.max_tokens["confirm"]),
                round_no=round_no,
            )
            parsed = parse_confirmation(content)
            confirmations[role] = {
                "raw": content,
                "decision": parsed.decision,
                "reason": parsed.reason,
            }
        return confirmations

    def run_execute(self, problem: str, plan: str) -> dict[str, str]:
        roles = self.protocol["roles"]
        answers: dict[str, str] = {}
        prompt_builder = (
            execute_prompt_plain if self.output_format == "plain" else execute_prompt
        )
        for role in roles:
            prompt = prompt_builder(problem, plan)
            answers[role] = self._generate_with(
                self.executor,
                prompt,
                STAGE_EXECUTE,
                role,
                "answer",
                int(self.max_tokens["execute"]),
            )
        return answers

    # ------------------------------------------------------------------
    # Full C4 episode
    # ------------------------------------------------------------------
    def run_episode(self, problem: str, problem_index: int = 0) -> EpisodeResult:
        """Run C4: independent -> exchange -> plan -> confirm -> execute."""
        self.usage = Usage()
        self.raw_log = []
        self._parsed_ok = True
        self._call_index = 0

        roles = self.protocol["roles"]
        thinking = self.run_initial(problem)
        messages: list[dict[str, str]] = []
        plans: list[str] = []
        confirmations: list[dict[str, Any]] = []
        writer_log: list[str] = []
        consensus = False
        rounds = 0
        final_plan = ""

        for round_idx in range(self.max_rounds):
            round_no = round_idx + 1
            previous_context = self._format_previous(plans, confirmations)

            message_round = self.run_exchange(problem, thinking, previous_context, round_no)
            messages.append(message_round)
            messages_text = self._format_messages(message_round)

            writer = roles[(problem_index + round_idx) % len(roles)]
            plan = self.run_plan(
                problem=problem,
                thinking=thinking,
                messages_text=messages_text,
                previous_context=previous_context,
                round_no=round_no,
                writer=writer,
            )
            plans.append(plan)

            confirmation_round = self.run_confirm(
                problem=problem,
                thinking=thinking,
                messages_text=messages_text,
                previous_context=previous_context,
                plan=plan,
                round_no=round_no,
            )
            confirmations.append(confirmation_round)

            writer_log.append(writer)
            rounds = round_no
            final_plan = plan

            if self._both_accept(confirmation_round):
                consensus = True
                break

        answers = self.run_execute(problem, final_plan)

        return EpisodeResult(
            problem=problem,
            thinking=thinking,
            messages=messages,
            plans=plans,
            confirmations=confirmations,
            consensus=consensus,
            rounds=rounds,
            final_plan=final_plan,
            answers=answers,
            usage=self.usage,
            parsed_ok=self._parsed_ok,
            writer_log=writer_log,
            raw_log=self.raw_log,
        )
