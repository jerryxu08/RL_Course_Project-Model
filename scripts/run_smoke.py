#!/usr/bin/env python3
"""T5 10-problem C4 smoke test runner.

This is an instrumentation wrapper around the existing model and protocol code:

  HFCausalLMPolicy (float16) + HFTokenCounter + ProtocolRunner

It does not change the C4 prompts, parser, reward, or protocol. It selects a
deterministic smoke subset from the T3-processed MATH-500 test file, runs the
existing protocol for each problem, and records:

  * per-problem wall time, input/output tokens, tokens/s
  * torch CUDA peak allocated/reserved memory
  * nvidia-smi sampled peak GPU memory
  * parse status, failed-stage attempts, consensus rounds, answers, raw_log

The raw JSON is written incrementally after each episode so a failed or killed
job still leaves partial evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

# Allow running `python scripts/run_smoke.py` from the repository root without
# needing to set PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.environment import ProtocolRunner
from src.hf_policy import HFCausalLMPolicy

STAGE_TO_TAG = {
    "INITIAL_THINKING": "thinking",
    "MESSAGE": "message",
    "PLAN": "plan",
    "CONFIRM": "confirm",
    "CONFIRM_REASON": "confirm_reason",
    "EXECUTE": "answer",
}


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default="models/Qwen2.5-Math-1.5B-Instruct",
        help="local model directory (or HF repo id)",
    )
    parser.add_argument(
        "--model-id",
        default="Qwen/Qwen2.5-Math-1.5B-Instruct",
        help="model identifier recorded in the metadata",
    )
    parser.add_argument(
        "--model-revision",
        default="aafeb0fc6f22cbf0eaeed126eff8be45b0360a35",
        help="model revision recorded in the metadata",
    )
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/math500_test.jsonl"),
        help="processed MATH-500 test JSONL",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/protocol.yaml"),
        help="protocol config",
    )
    parser.add_argument("--num-problems", type=int, default=10)
    parser.add_argument(
        "--max-level",
        type=int,
        default=2,
        help="only problems with numeric level <= this value are eligible",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/raw/smoke_2026-12-17.json"),
        help="raw JSON output",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("results/summary/t5_smoke_2026-12-17.json"),
        help="aggregate summary JSON",
    )
    parser.add_argument("--run-label", default="smoke_2026-12-17")
    parser.add_argument("--nvidia-smi-interval", type=float, default=0.5)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate selection and print the selected ids without loading a model",
    )
    parser.add_argument(
        "--no-chat-template",
        action="store_true",
        help="Diagnostic only: feed the raw prompt without the tokenizer chat template.",
    )
    parser.add_argument(
        "--no-tag-prefix",
        action="store_true",
        help="Diagnostic only: disable the forced expected-tag prefix (tag mode only).",
    )
    parser.add_argument(
        "--output-format",
        choices=["plain", "tag"],
        default=None,
        help="Override protocol.output_format for this run (default: config).",
    )
    return parser.parse_args(argv)


def load_problems(path: Path, max_level: int, num_problems: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: row is not an object")
            try:
                level = int(row["level"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid level") from exc
            if level <= max_level:
                rows.append(row)
    rows.sort(key=lambda row: str(row.get("id", "")))
    if len(rows) < num_problems:
        raise ValueError(
            f"{path}: only {len(rows)} rows with level <= {max_level}; "
            f"need {num_problems}"
        )
    return rows[:num_problems]


class HFTokenCounter:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def count(self, text: str | None) -> int:
        return len(self.tokenizer(text or "", add_special_tokens=False).input_ids)


class NvidiaSmiSampler(threading.Thread):
    """Poll nvidia-smi memory.used and remember the peak (MB)."""

    def __init__(self, interval_s: float = 0.5) -> None:
        super().__init__(name="nvidia-smi-sampler", daemon=True)
        self.interval_s = max(0.1, float(interval_s))
        self.stop_event = threading.Event()
        self.peak_mb = 0
        self.samples = 0
        self.error: str | None = None

    def _sample_once(self) -> None:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        values = []
        for line in output.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                values.append(int(line.split(",")[0].strip()))
            except ValueError:
                continue
        if values:
            self.peak_mb = max(self.peak_mb, max(values))
            self.samples += 1

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                self._sample_once()
            except Exception as exc:  # noqa: BLE001 - sampler should not kill the run
                self.error = f"{type(exc).__name__}: {exc}"
            self.stop_event.wait(self.interval_s)

    def stop(self) -> None:
        self.stop_event.set()
        self.join(timeout=5)


def nvidia_smi_metadata() -> dict[str, Any]:
    result: dict[str, Any] = {"lines": [], "error": None}
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        result["lines"] = [line.strip() for line in output.splitlines() if line.strip()]
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def failed_stage_attempts(result_dict: dict[str, Any]) -> list[dict[str, Any]]:
    failed = []
    for entry in result_dict.get("raw_log", []):
        if entry.get("parsed_ok"):
            continue
        failed.append(
            {
                "stage": entry.get("stage"),
                "role": entry.get("role"),
                "attempt": entry.get("attempt"),
                "expected_tag": STAGE_TO_TAG.get(entry.get("stage"), None),
            }
        )
    return failed


def stage_cap_diagnostics(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize generated-attempt length / cap-hit / finish-reason data."""
    attempts: Counter[str] = Counter()
    cap_hits: Counter[str] = Counter()
    finish_reasons: dict[str, Counter[str]] = defaultdict(Counter)
    max_tokens_by_stage: dict[str, int] = {}
    max_output_tokens_by_stage: dict[str, int] = {}
    episodes_with_cap_hits = 0

    for episode in episodes:
        raw_log = (episode.get("result") or {}).get("raw_log", [])
        episode_hit = False
        for entry in raw_log:
            if entry.get("method") == "choice_scoring" or "choice_scores" in entry:
                continue
            stage = entry.get("stage") or "unknown"
            attempts[stage] += 1
            max_tokens = entry.get("max_tokens")
            if max_tokens is not None:
                max_tokens_by_stage[stage] = max(
                    max_tokens_by_stage.get(stage, 0), int(max_tokens)
                )
            output_tokens = entry.get("output_tokens")
            if output_tokens is not None:
                max_output_tokens_by_stage[stage] = max(
                    max_output_tokens_by_stage.get(stage, 0), int(output_tokens)
                )
            if entry.get("hit_max_tokens") is True:
                cap_hits[stage] += 1
                episode_hit = True
            reason = entry.get("finish_reason")
            if reason:
                finish_reasons[stage][str(reason)] += 1
        if episode_hit:
            episodes_with_cap_hits += 1

    return {
        "generated_attempts_by_stage": {
            stage: int(attempts[stage]) for stage in sorted(attempts)
        },
        "cap_hits_total": int(sum(cap_hits.values())),
        "cap_hits_by_stage": {
            stage: int(cap_hits.get(stage, 0)) for stage in sorted(attempts)
        },
        "episodes_with_cap_hits": int(episodes_with_cap_hits),
        "finish_reason_by_stage": {
            stage: dict(sorted(finish_reasons[stage].items()))
            for stage in sorted(finish_reasons)
        },
        "max_tokens_by_stage": dict(sorted(max_tokens_by_stage.items())),
        "max_output_tokens_by_stage": dict(sorted(max_output_tokens_by_stage.items())),
    }


def choice_diagnostics(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate likelihood-choice scores and candidate tokenizations."""
    score_rows: list[list[float]] = []
    decisions: Counter[str] = Counter()
    counts_observed: set[tuple[int, ...]] = set()
    tokenizations_observed: set[tuple[tuple[str, ...], ...]] = set()

    for episode in episodes:
        raw_log = (episode.get("result") or {}).get("raw_log", [])
        for entry in raw_log:
            if entry.get("method") != "choice_scoring" and "choice_scores" not in entry:
                continue
            scores = entry.get("choice_scores") or []
            if len(scores) == 2:
                score_rows.append([float(scores[0]), float(scores[1])])
            decisions[str(entry.get("raw", "")).upper()] += 1
            counts = entry.get("choice_token_counts") or []
            if counts:
                counts_observed.add(tuple(int(item) for item in counts))
            tokens = entry.get("choice_tokens") or []
            if tokens:
                tokenizations_observed.add(
                    tuple(tuple(str(token) for token in choice) for choice in tokens)
                )

    result: dict[str, Any] = {
        "n_calls": int(sum(decisions.values())),
        "decision_counts": dict(sorted(decisions.items())),
    }
    if score_rows:
        accept_scores = [row[0] for row in score_rows]
        objection_scores = [row[1] for row in score_rows]
        result.update(
            {
                "n_scored": len(score_rows),
                "mean_accept": sum(accept_scores) / len(accept_scores),
                "mean_objection": sum(objection_scores) / len(objection_scores),
                "mean_gap_accept_minus_objection": (
                    sum(a - b for a, b in zip(accept_scores, objection_scores))
                    / len(score_rows)
                ),
            }
        )
    if counts_observed:
        result["token_count_pairs_observed"] = [
            list(pair) for pair in sorted(counts_observed)
        ]
    if tokenizations_observed:
        result["tokenizations_observed"] = [
            [list(choice) for choice in pair] for pair in sorted(tokenizations_observed)
        ]
    return result


def make_summary(
    meta: dict[str, Any],
    episodes: list[dict[str, Any]],
    n_problems_planned: int,
) -> dict[str, Any]:
    attempted = len(episodes)
    parsed_ok = sum(1 for episode in episodes if episode.get("parsed_ok"))
    consensus = sum(1 for episode in episodes if episode.get("consensus"))
    total_wall = sum(float(episode.get("wall_time_s") or 0.0) for episode in episodes)
    total_out = sum(int(episode.get("output_tokens", 0)) for episode in episodes)
    total_in = sum(int(episode.get("input_tokens", 0)) for episode in episodes)
    per_problem = [float(episode.get("tokens_per_s", 0.0)) for episode in episodes]
    failed_by_tag: Counter[str] = Counter()
    episodes_with_failed_attempts = 0
    for episode in episodes:
        failed = episode.get("failed_attempts") or []
        if failed:
            episodes_with_failed_attempts += 1
        for item in failed:
            tag = item.get("expected_tag") or "unknown"
            failed_by_tag[tag] += 1
    summary = {
        "n_problems_planned": n_problems_planned,
        "n_problems_attempted": attempted,
        "n_parsed_ok": parsed_ok,
        "parse_rate": parsed_ok / attempted if attempted else 0.0,
        "n_consensus": consensus,
        "consensus_rate": consensus / attempted if attempted else 0.0,
        "n_errors": sum(1 for episode in episodes if episode.get("error")),
        "episodes_with_failed_attempts": episodes_with_failed_attempts,
        "failed_attempts_by_tag": dict(failed_by_tag),
        "round_histogram": dict(
            sorted(Counter(str(episode.get("rounds")) for episode in episodes).items())
        ),
        "total_wall_time_s": total_wall,
        "mean_wall_time_s": total_wall / attempted if attempted else 0.0,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "tokens_per_s": total_out / total_wall if total_wall else 0.0,
        "mean_per_problem_tokens_per_s": (
            sum(per_problem) / len(per_problem) if per_problem else 0.0
        ),
        "max_torch_peak_allocated_bytes": meta.get("torch_peak_allocated_bytes", 0),
        "max_torch_peak_reserved_bytes": meta.get("torch_peak_reserved_bytes", 0),
        "nvidia_smi_peak_mb": meta.get("nvidia_smi_peak_mb", 0),
        "nvidia_smi_samples": meta.get("nvidia_smi_samples", 0),
    }
    summary.update(stage_cap_diagnostics(episodes))
    summary["choice_diagnostics"] = choice_diagnostics(episodes)
    return summary


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.num_problems <= 0:
        raise ValueError("--num-problems must be positive")
    if args.max_level < 0:
        raise ValueError("--max-level must be non-negative")

    problems = load_problems(args.data, args.max_level, args.num_problems)
    if args.dry_run:
        print("dry-run selection")
        print(f"data: {args.data}")
        print(f"selection: first {args.num_problems} rows with level <= {args.max_level}, sorted by id")
        for problem in problems:
            print(
                f"  {problem.get('id')} | level={problem.get('level')} | "
                f"{problem.get('subject')}"
            )
        return 0

    config = load_config(args.config)
    if args.no_tag_prefix:
        config["protocol"]["force_tag_prefix"] = False
    if args.output_format:
        config["protocol"]["output_format"] = args.output_format
    if args.dtype not in {"float16", "bfloat16"}:
        raise ValueError("--dtype must be float16 or bfloat16")

    import torch
    import transformers
    import accelerate
    import huggingface_hub

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available; this T5 smoke must run on the 2080 Ti allocation"
        )
    device_name = torch.cuda.get_device_name(0)
    properties = torch.cuda.get_device_properties(0)

    meta: dict[str, Any] = {
        "run_label": args.run_label,
        "started_at": now_iso(),
        "status": "running",
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "gpu": {
            "device_index": torch.cuda.current_device(),
            "name": device_name,
            "capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": int(properties.total_memory),
            "nvidia_smi": nvidia_smi_metadata(),
        },
        "runtime": {
            "python": sys.version.replace("\n", " "),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "accelerate": accelerate.__version__,
            "huggingface_hub": huggingface_hub.__version__,
        },
        "model": {
            "path": str(args.model_path),
            "id": args.model_id,
            "revision": args.model_revision,
            "dtype": args.dtype,
        },
        "data": {
            "path": str(args.data),
            "sha256": sha256_file(args.data),
            "selection_rule": (
                f"first {args.num_problems} rows with level <= {args.max_level}, "
                "sorted by id"
            ),
            "selected_ids": [problem.get("id") for problem in problems],
        },
        "protocol_config": config,
        "torch_peak_allocated_bytes": 0,
        "torch_peak_reserved_bytes": 0,
        "nvidia_smi_peak_mb": 0,
        "nvidia_smi_samples": 0,
        "load_time_s": None,
        "load_error": None,
    }

    episodes: list[dict[str, Any]] = []
    output_payload: dict[str, Any] = {
        "meta": meta,
        "episodes": episodes,
        "summary": {},
    }

    sampler = NvidiaSmiSampler(args.nvidia_smi_interval)
    load_started = time.perf_counter()
    policy = None
    try:
        sampler.start()
        torch.cuda.reset_peak_memory_stats()
        policy = HFCausalLMPolicy(
            str(args.model_path),
            dtype=args.dtype,
            use_chat_template=not args.no_chat_template,
        )
        meta["chat_template"] = bool(policy.use_chat_template)
        meta["system_prompt"] = policy.system_prompt
        meta["output_format"] = config["protocol"].get("output_format", "plain")
        meta["confirmation_method"] = (
            "choice_scoring"
            if config["protocol"].get("output_format", "plain") == "plain"
            and hasattr(policy, "choose")
            else "generate"
        )
        meta["force_tag_prefix"] = bool(config["protocol"].get("force_tag_prefix", True))
        meta["policy_class"] = type(policy).__name__
        meta["load_time_s"] = round(time.perf_counter() - load_started, 3)
        counter = HFTokenCounter(policy.tokenizer)
        runner = ProtocolRunner(
            policy,
            cfg=config,
            token_counter=counter,
        )
        for index, problem in enumerate(problems):
            episode: dict[str, Any] = {
                "problem_index": index,
                "id": problem.get("id"),
                "source_id": problem.get("source_id"),
                "subject": problem.get("subject"),
                "level": problem.get("level"),
                "error": None,
            }
            try:
                start = time.perf_counter()
                result = runner.run_episode(problem["problem"], problem_index=index)
                elapsed = time.perf_counter() - start
                torch.cuda.synchronize()
                result_dict = result.to_dict()
                input_tokens = int(result.usage.input_tokens)
                output_tokens = int(result.usage.output_tokens)
                episode.update(
                    {
                        "wall_time_s": round(elapsed, 3),
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "tokens_per_s": (
                            output_tokens / elapsed if elapsed > 0 else 0.0
                        ),
                        "torch_peak_allocated_bytes": int(
                            torch.cuda.max_memory_allocated()
                        ),
                        "torch_peak_reserved_bytes": int(
                            torch.cuda.max_memory_reserved()
                        ),
                        "nvidia_smi_peak_mb": int(sampler.peak_mb),
                        "parsed_ok": bool(result.parsed_ok),
                        "consensus": bool(result.consensus),
                        "rounds": int(result.rounds),
                        "answers": result.answers,
                        "failed_attempts": failed_stage_attempts(result_dict),
                        "result": result_dict,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - record the failing question and continue
                episode.update(
                    {
                        "wall_time_s": None,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "tokens_per_s": 0.0,
                        "torch_peak_allocated_bytes": int(
                            torch.cuda.max_memory_allocated()
                        ),
                        "torch_peak_reserved_bytes": int(
                            torch.cuda.max_memory_reserved()
                        ),
                        "nvidia_smi_peak_mb": int(sampler.peak_mb),
                        "parsed_ok": False,
                        "consensus": False,
                        "rounds": 0,
                        "answers": {},
                        "failed_attempts": [],
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                torch.cuda.empty_cache()
            episodes.append(episode)
            torch.cuda.synchronize()
            meta["torch_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
            meta["torch_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
            meta["nvidia_smi_peak_mb"] = int(sampler.peak_mb)
            meta["nvidia_smi_samples"] = int(sampler.samples)
            output_payload["summary"] = make_summary(meta, episodes, len(problems))
            write_json(args.output, output_payload)
            print(
                f"[{index + 1}/{len(problems)}] {problem.get('id')} "
                f"parsed_ok={episode.get('parsed_ok')} "
                f"consensus={episode.get('consensus')} "
                f"rounds={episode.get('rounds')} "
                f"error={episode.get('error')}",
                flush=True,
            )
        meta["status"] = "complete" if len(episodes) == len(problems) else "partial"
    except Exception as exc:  # noqa: BLE001 - preserve the error in the raw file
        meta["status"] = "error"
        meta["load_error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                meta["torch_peak_allocated_bytes"] = int(
                    torch.cuda.max_memory_allocated()
                )
                meta["torch_peak_reserved_bytes"] = int(
                    torch.cuda.max_memory_reserved()
                )
        except Exception:  # noqa: BLE001
            pass
        sampler.stop()
        meta["nvidia_smi_peak_mb"] = int(sampler.peak_mb)
        meta["nvidia_smi_samples"] = int(sampler.samples)
        if sampler.error:
            meta["nvidia_smi_error"] = sampler.error
        meta["finished_at"] = now_iso()
        output_payload["summary"] = make_summary(meta, episodes, len(problems))
        write_json(args.output, output_payload)
        write_json(
            args.summary,
            {"meta": meta, "summary": output_payload["summary"]},
        )
        print(f"raw: {args.output}")
        print(f"summary: {args.summary}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - make the Slurm log self-explanatory
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
