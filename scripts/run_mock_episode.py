"""Run one complete C4 episode with MockPolicy on CPU.

Usage:
    python scripts/run_mock_episode.py

This does not load any model weights. It tests the protocol, parser, token
accounting and reward plumbing end to end.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.environment import ProtocolRunner  # noqa: E402
from src.mock_policy import MockPolicy  # noqa: E402
from src.reward import ExactMatchVerifier, compute_reward  # noqa: E402


def main() -> None:
    cfg = load_config(ROOT / "configs" / "protocol.yaml")
    plain = cfg["protocol"].get("output_format", "plain") == "plain"
    policy = MockPolicy(answer="42", accept_every_round=True, plain=plain)
    runner = ProtocolRunner(policy, cfg=cfg)
    result = runner.run_episode("What is 6 * 7?", problem_index=0)

    verifier = ExactMatchVerifier()
    correct_a = verifier(result.answers["A"], "42")
    correct_b = verifier(result.answers["B"], "42")
    reward = compute_reward(
        correct_a=correct_a,
        correct_b=correct_b,
        comm_tokens=result.usage.comm_tokens,
        comm_budget=int(cfg["protocol"]["communication_budget"]),
        lam=float(cfg["protocol"]["lambda_comm"]),
        total_tokens=result.usage.total_tokens,
        total_budget=int(cfg["protocol"]["total_token_budget"]),
    )

    print("MOCK ONLY: no model weights were loaded.")
    print("=" * 72)
    print("Problem:", result.problem)
    print("Consensus:", result.consensus, "| rounds:", result.rounds, "| writer:", result.writer_log)
    print("Final plan:\n" + result.final_plan)
    print("Answers:", result.answers)
    print("Parsed OK:", result.parsed_ok)
    print("Tokens:", json.dumps(result.usage.to_dict(), ensure_ascii=False))
    print("Reward:", json.dumps(reward.__dict__, ensure_ascii=False, default=str))
    print("=" * 72)
    print("Full episode (JSON):")
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
