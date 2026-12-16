"""Correctness verification and the proposal reward.

The final evaluation should use Math-Verify. ExactMatchVerifier is a simple
placeholder for the CPU/mock skeleton and for smoke tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .parser import extract_answer, normalize_answer


class Verifier(Protocol):
    def __call__(self, prediction: str, gold: str) -> bool: ...


class ExactMatchVerifier:
    """Normalize and compare; fall back to float equality."""

    def __call__(self, prediction: str, gold: str) -> bool:
        pred = normalize_answer(extract_answer(prediction) or prediction)
        target = normalize_answer(gold)
        if pred == target:
            return True
        try:
            return float(pred) == float(target)
        except (TypeError, ValueError):
            return False


@dataclass
class RewardBreakdown:
    correctness: float
    cost_penalty: float
    reward: float
    comm_tokens: int
    total_tokens: int
    comm_budget: int
    total_budget: int | None
    total_budget_ok: bool


def compute_reward(
    correct_a: bool,
    correct_b: bool,
    comm_tokens: int,
    comm_budget: int,
    *,
    lam: float = 0.1,
    total_tokens: int | None = None,
    total_budget: int | None = None,
) -> RewardBreakdown:
    """R = 0.5 * (1[A correct] + 1[B correct]) - lambda * C_comm / B_comm.

    ``total_budget_ok`` is a diagnostic flag for the hard total-compute cap;
    the proposal's reward itself only penalizes communication.
    """
    correctness = 0.5 * (int(bool(correct_a)) + int(bool(correct_b)))
    safe_comm_budget = max(int(comm_budget), 1)
    cost_penalty = lam * (max(int(comm_tokens), 0) / safe_comm_budget)

    total_ok = True
    if total_budget is not None and total_tokens is not None:
        total_ok = total_tokens <= total_budget

    return RewardBreakdown(
        correctness=correctness,
        cost_penalty=cost_penalty,
        reward=correctness - cost_penalty,
        comm_tokens=int(comm_tokens),
        total_tokens=int(total_tokens or 0),
        comm_budget=safe_comm_budget,
        total_budget=total_budget,
        total_budget_ok=total_ok,
    )
