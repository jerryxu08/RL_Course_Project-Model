"""CPU tests for T5 instrumentation summaries (no torch / model needed)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_smoke import (  # noqa: E402
    choice_diagnostics,
    make_summary,
    stage_cap_diagnostics,
)


def _episodes():
    raw_log = [
        {
            "stage": "INITIAL_THINKING",
            "role": "A",
            "attempt": 0,
            "raw": "truncated thought",
            "parsed_ok": True,
            "method": "generate",
            "max_tokens": 200,
            "input_tokens": 100,
            "output_tokens": 200,
            "finish_reason": "length",
            "hit_max_tokens": True,
        },
        {
            "stage": "MESSAGE",
            "role": "A",
            "attempt": 0,
            "raw": "short message",
            "parsed_ok": True,
            "method": "generate",
            "max_tokens": 100,
            "input_tokens": 120,
            "output_tokens": 30,
            "finish_reason": "stop",
            "hit_max_tokens": False,
        },
        {
            "stage": "CONFIRM",
            "role": "A",
            "attempt": 0,
            "raw": "OBJECTION",
            "parsed_ok": True,
            "method": "choice_scoring",
            "max_tokens": None,
            "input_tokens": 50,
            "output_tokens": 1,
            "finish_reason": None,
            "hit_max_tokens": None,
            "choice_scores": [-15.0, -9.0],
            "choice_token_counts": [1, 1],
            "choice_tokens": [["ACC"], ["OBJ"]],
        },
    ]
    return [
        {
            "problem_index": 0,
            "parsed_ok": True,
            "consensus": False,
            "rounds": 2,
            "tokens_per_s": 10.0,
            "input_tokens": 270,
            "output_tokens": 231,
            "result": {"raw_log": raw_log},
            "failed_attempts": [],
        }
    ]


def test_stage_cap_diagnostics():
    diagnostics = stage_cap_diagnostics(_episodes())
    assert diagnostics["generated_attempts_by_stage"] == {
        "INITIAL_THINKING": 1,
        "MESSAGE": 1,
    }
    assert diagnostics["cap_hits_total"] == 1
    assert diagnostics["cap_hits_by_stage"] == {"INITIAL_THINKING": 1, "MESSAGE": 0}
    assert diagnostics["episodes_with_cap_hits"] == 1
    assert diagnostics["finish_reason_by_stage"] == {
        "INITIAL_THINKING": {"length": 1},
        "MESSAGE": {"stop": 1},
    }
    assert diagnostics["max_tokens_by_stage"] == {
        "INITIAL_THINKING": 200,
        "MESSAGE": 100,
    }
    assert diagnostics["max_output_tokens_by_stage"] == {
        "INITIAL_THINKING": 200,
        "MESSAGE": 30,
    }


def test_choice_diagnostics():
    diagnostics = choice_diagnostics(_episodes())
    assert diagnostics["n_calls"] == 1
    assert diagnostics["decision_counts"] == {"OBJECTION": 1}
    assert diagnostics["n_scored"] == 1
    assert diagnostics["mean_accept"] == -15.0
    assert diagnostics["mean_objection"] == -9.0
    assert diagnostics["mean_gap_accept_minus_objection"] == -6.0
    assert diagnostics["token_count_pairs_observed"] == [[1, 1]]
    assert diagnostics["tokenizations_observed"] == [[["ACC"], ["OBJ"]]]


def test_make_summary_includes_diagnostics():
    episodes = _episodes()
    summary = make_summary({}, episodes, 10)
    assert summary["cap_hits_total"] == 1
    assert summary["choice_diagnostics"]["n_calls"] == 1
    json.dumps(summary)


TESTS = [
    test_stage_cap_diagnostics,
    test_choice_diagnostics,
    test_make_summary_includes_diagnostics,
]


def main() -> None:
    for test in TESTS:
        test()
        print(f"ok  {test.__name__}")


if __name__ == "__main__":
    main()
