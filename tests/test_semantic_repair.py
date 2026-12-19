"""CPU tests for T5 semantic repair steps 3-5 (prompts/history/confirmation)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.environment import ProtocolRunner  # noqa: E402
from src.mock_policy import MockPolicy  # noqa: E402
from src.prompts import (  # noqa: E402
    confirm_choice_prompt_plain,
    confirm_prompt_plain,
    confirm_reason_prompt_plain,
    execute_prompt_plain,
    format_reminder_plain,
    initial_prompt_plain,
    message_prompt_plain,
    plan_prompt_plain,
)

BANNED_PROMPT_TOKENS = (
    "[STAGE:",
    "[ROLE:",
    "[ROUND:",
    "[PROBLEM]",
    "[PREVIOUS_ROUNDS]",
    "[INITIAL_THOUGHT",
    "[PEER_INITIAL",
    "[YOUR_INITIAL",
    "[MESSAGES]",
    "[PLAN_TO_CONFIRM]",
    "[PLAN]",
    "Round 1",
    "Round 2",
)


def _plain_prompts() -> list[str]:
    return [
        initial_prompt_plain("A", "What is 6 * 7?"),
        message_prompt_plain("A", "What is 6 * 7?", "own", "peer", "", 1),
        plan_prompt_plain("What is 6 * 7?", "A", "a", "b", "Model A wrote: hi", "", 1),
        confirm_prompt_plain("A", "What is 6 * 7?", "plan", "own", "peer", "msgs", "", 1),
        confirm_choice_prompt_plain(
            "A", "What is 6 * 7?", "plan", "own", "peer", "msgs", "", 1
        ),
        confirm_reason_prompt_plain(
            "A", "What is 6 * 7?", "plan", "own", "peer", "msgs", "", 1
        ),
        execute_prompt_plain("What is 6 * 7?", "plan"),
        format_reminder_plain("thinking"),
        format_reminder_plain("confirm_reason"),
    ]


def test_plain_prompts_have_no_control_markers():
    prompts = _plain_prompts()
    for prompt in prompts:
        for token in BANNED_PROMPT_TOKENS:
            assert token not in prompt, (token, prompt[:200])
    choice_prompt = confirm_choice_prompt_plain(
        "A", "What is 6 * 7?", "plan", "own", "peer", "msgs", "", 1
    )
    assert "reply Y" in choice_prompt
    assert "reply N" in choice_prompt


def test_mock_context_is_out_of_band():
    policy = MockPolicy(plain=True)
    policy.set_call_context(stage="PLAN", role="A", round_no=2)
    text = policy.generate("a prompt with no markers at all")
    assert text.startswith("Method:")
    assert "Key conditions:" in text
    assert "Steps:" in text


class RecordingChoicePolicy(MockPolicy):
    def __init__(self) -> None:
        super().__init__(plain=True, accept_every_round=False)
        self.generated_prompts: list[str] = []
        self.choose_calls: list[tuple[str, list[str]]] = []
        self.last_input_tokens = 5
        self.last_output_tokens = 1
        self.last_choice_scores = [0.0, 0.0]
        self.last_choice_token_counts = [1, 1]
        self.last_choice_token_ids = [[1], [2]]
        self.last_choice_tokens = [["Y"], ["N"]]

    def choose(self, prompt, choices, seed=None):
        self.choose_calls.append((prompt, list(choices)))
        return 1  # always object

    def generate(self, prompt, max_tokens=None, seed=None, prefix=None):
        self.generated_prompts.append(prompt)
        return super().generate(
            prompt, max_tokens=max_tokens, seed=seed, prefix=prefix
        )


def test_round_two_sees_objection_reason_and_clean_history():
    policy = RecordingChoicePolicy()
    runner = ProtocolRunner(policy, cfg=load_config())
    result = runner.run_episode("What is 6 * 7?")
    assert result.parsed_ok
    assert result.consensus is False
    assert result.rounds == 2

    reason = "The plan does not explicitly check the overlap condition."
    for decision_round in result.confirmations:
        for role in ("A", "B"):
            assert decision_round[role]["decision"] == "objection"
            assert decision_round[role]["reason"] == reason

    # Round-2 message/plan/confirmation prompts must carry the reason in plain
    # natural-language history, and must not carry old control markers/history.
    feedback_prompts = [
        prompt
        for prompt in policy.generated_prompts
        if "Feedback on the previous plan:" in prompt
    ]
    assert feedback_prompts
    assert all(reason in prompt for prompt in feedback_prompts)
    assert all("The previous plan was not accepted" in prompt for prompt in feedback_prompts)
    assert all("Round " not in prompt for prompt in policy.generated_prompts)
    assert all("[STAGE:" not in prompt for prompt in policy.generated_prompts)

    choice_prompts = [prompt for prompt, choices in policy.choose_calls]
    assert all("Feedback on the previous plan:" in prompt for prompt in choice_prompts[2:])
    assert all(choices == ["Y", "N"] for _, choices in policy.choose_calls)

    reason_entries = [
        entry for entry in result.raw_log if entry["stage"] == "CONFIRM_REASON"
    ]
    assert len(reason_entries) == 4
    assert all(entry["parsed_ok"] for entry in reason_entries)
    assert all(entry["finish_reason"] != "length" for entry in reason_entries)


TESTS = [
    test_plain_prompts_have_no_control_markers,
    test_mock_context_is_out_of_band,
    test_round_two_sees_objection_reason_and_clean_history,
]


def main() -> None:
    for test in TESTS:
        test()
        print(f"ok  {test.__name__}")


if __name__ == "__main__":
    main()
