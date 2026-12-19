"""CPU tests for the mock protocol runner."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.environment import ProtocolRunner  # noqa: E402
from src.mock_policy import MockPolicy  # noqa: E402
from src.reward import ExactMatchVerifier, compute_reward  # noqa: E402


def _run(
    mock: MockPolicy,
    *,
    problem_index: int = 0,
    max_rounds: int | None = None,
    output_format: str = "tag",
):
    cfg = load_config()
    cfg["protocol"]["output_format"] = output_format
    if max_rounds is not None:
        cfg["protocol"]["max_rounds"] = max_rounds
    runner = ProtocolRunner(mock, cfg=cfg)
    return runner.run_episode("What is 6 * 7?", problem_index=problem_index)


class ChoiceMockPolicy(MockPolicy):
    """Plain mock with choose(), like HFCausalLMPolicy's confirmation path."""

    def __init__(self, accept: bool = True) -> None:
        super().__init__(plain=True, accept_every_round=accept)
        self.accept = accept
        self.choose_calls = []
        self.last_input_tokens = 5
        self.last_output_tokens = 1
        self.last_choice_scores = [0.0, 0.0]
        self.last_choice_token_counts = [1, 1]
        self.last_choice_token_ids = [[1], [2]]
        self.last_choice_tokens = [["Y"], ["N"]]

    def choose(self, prompt, choices, seed=None):
        self.choose_calls.append((prompt, choices))
        return 0 if self.accept else 1


def test_plain_choice_confirmation_accept():
    policy = ChoiceMockPolicy(accept=True)
    cfg = load_config()
    cfg["protocol"]["output_format"] = "plain"
    runner = ProtocolRunner(policy, cfg=cfg)
    result = runner.run_episode("What is 6 * 7?")
    assert result.parsed_ok
    assert result.consensus is True
    assert result.rounds == 1
    assert policy.choose_calls
    prompt, choices = policy.choose_calls[0]
    assert "Should you accept this plan" in prompt
    assert "Other model's initial thought:" in prompt
    assert "Current messages:" in prompt
    assert choices == ["Y", "N"]
    assert result.confirmations[0]["A"]["decision"] == "accept"
    choice_entries = [
        entry for entry in result.raw_log if entry.get("method") == "choice_scoring"
    ]
    assert choice_entries
    assert choice_entries[0]["choice_scores"] == [0.0, 0.0]
    assert choice_entries[0]["choice_labels"] == ["Y", "N"]
    assert choice_entries[0]["chosen_label"] == "Y"
    assert choice_entries[0]["choice_token_counts"] == [1, 1]
    assert choice_entries[0]["choice_tokenization_equal"] is True
    assert choice_entries[0]["choice_tokens"] == [["Y"], ["N"]]
    assert not [entry for entry in result.raw_log if entry["stage"] == "CONFIRM_REASON"]


def test_plain_choice_confirmation_objection():
    policy = ChoiceMockPolicy(accept=False)
    cfg = load_config()
    cfg["protocol"]["output_format"] = "plain"
    runner = ProtocolRunner(policy, cfg=cfg)
    result = runner.run_episode("What is 6 * 7?")
    assert result.parsed_ok
    assert result.consensus is False
    assert result.rounds == 2
    for decision_round in result.confirmations:
        for role in ("A", "B"):
            assert decision_round[role]["decision"] == "objection"
            assert decision_round[role]["reason"]
    reason_entries = [
        entry for entry in result.raw_log if entry["stage"] == "CONFIRM_REASON"
    ]
    assert len(reason_entries) == 4  # 2 objecting roles x 2 rounds
    assert all(entry["parsed_ok"] for entry in reason_entries)
    assert policy.choose_calls[0][1] == ["Y", "N"]


def test_mock_episode_consensus():
    result = _run(MockPolicy(answer="42", accept_every_round=True))
    assert result.parsed_ok
    assert result.consensus is True
    assert result.rounds == 1
    assert result.writer_log == ["A"]
    assert "Method:" in result.final_plan
    assert "42" in result.answers["A"]
    assert "42" in result.answers["B"]
    assert result.usage.comm_tokens > 0
    assert result.usage.total_tokens > 0


def test_mock_episode_timeout():
    result = _run(MockPolicy(answer="42", accept_every_round=False), max_rounds=2)
    assert result.parsed_ok
    assert result.consensus is False
    assert result.rounds == 2
    assert result.writer_log == ["A", "B"]
    assert result.final_plan
    assert len(result.plans) == 2
    assert len(result.confirmations) == 2


def test_plain_mock_episode_consensus():
    result = _run(
        MockPolicy(answer="42", accept_every_round=True, plain=True),
        output_format="plain",
    )
    assert result.parsed_ok
    assert result.consensus is True
    assert result.rounds == 1
    assert "Method:" in result.final_plan
    assert "\\boxed{42}" in result.answers["A"]


def test_plain_mock_episode_timeout():
    result = _run(
        MockPolicy(answer="42", accept_every_round=False, plain=True),
        output_format="plain",
        max_rounds=2,
    )
    assert result.parsed_ok
    assert result.consensus is False
    assert result.rounds == 2


def test_writer_rotation_depends_on_problem_index():
    result = _run(MockPolicy(), problem_index=1, max_rounds=1)
    assert result.writer_log == ["B"]


def test_reward_shape():
    verifier = ExactMatchVerifier()
    assert verifier("The answer is \\boxed{42}", "42")
    assert not verifier("\\boxed{41}", "42")
    reward = compute_reward(
        correct_a=True,
        correct_b=True,
        comm_tokens=100,
        comm_budget=400,
        lam=0.1,
        total_tokens=1000,
        total_budget=3000,
    )
    assert reward.correctness == 1.0
    assert abs(reward.cost_penalty - 0.025) < 1e-9
    assert abs(reward.reward - 0.975) < 1e-9
    assert reward.total_budget_ok is True


def test_reward_partial_and_budget():
    reward = compute_reward(
        correct_a=True,
        correct_b=False,
        comm_tokens=800,
        comm_budget=400,
        lam=0.1,
        total_tokens=4000,
        total_budget=3000,
    )
    assert reward.correctness == 0.5
    assert abs(reward.cost_penalty - 0.2) < 1e-9
    assert reward.total_budget_ok is False


TESTS = [
    test_plain_choice_confirmation_accept,
    test_plain_choice_confirmation_objection,
    test_mock_episode_consensus,
    test_mock_episode_timeout,
    test_plain_mock_episode_consensus,
    test_plain_mock_episode_timeout,
    test_writer_rotation_depends_on_problem_index,
    test_reward_shape,
    test_reward_partial_and_budget,
]


def main() -> None:
    for test in TESTS:
        test()
        print(f"ok  {test.__name__}")


if __name__ == "__main__":
    main()
