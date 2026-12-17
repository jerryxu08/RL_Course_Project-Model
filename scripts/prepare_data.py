#!/usr/bin/env python3
"""Prepare the T3 data artifacts: validate, normalize, deduplicate, and sample.

This script is intentionally dependency-free (Python standard library only) so
it can run on a CPU Slurm node without the model stack. It reads the already
downloaded MATH-500 test JSONL and DeepScaleR JSON array, then writes:

  data/processed/math500_test.jsonl
  data/processed/deepscaler_train_pool.jsonl
  data/processed/data_manifest.json
  results/summary/t3_data_stats.json

The MATH-500 test set is never modified. All de-duplication removes training
rows only. Exact duplicates use a normalized SHA-256; near duplicates use
character n-gram Jaccard similarity (default 5-gram, threshold > 0.8).

The full DeepScaleR file is exact-deduplicated. A deterministic seed-based
candidate sample (default 5,000 rows, within the Project_Guide's 2k-5k
recommendation) is then checked for near duplicates against MATH-500 and
within itself. The 5k pool is a candidate pool; the model-based 20%-60%
difficulty filter and the final 200-500 training subset are later tasks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

_LATEX_SPACING = re.compile(r"\\(?:qquad|quad|,|!|;|:)")
_WHITESPACE = re.compile(r"\s+")

MATH500_SOURCE = "MATH-500"
DEEPSCALER_SOURCE = "DeepScaleR-Preview-Dataset"
MATH500_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
DEEPSCALER_REVISION = "b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29"


@dataclass
class Record:
    id: str
    source: str
    source_id: str
    split: str
    problem: str
    solution: str
    answer: str
    subject: str | None
    level: int | str | None
    raw_index: int
    normalized: str = field(repr=False)
    problem_hash: str = field(repr=False)

    def output_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "source_id": self.source_id,
            "split": self.split,
            "problem": self.problem,
            "solution": self.solution,
            "answer": self.answer,
            "subject": self.subject,
            "level": self.level,
        }


@dataclass
class Candidate:
    record: Record
    shingles: set[str]


def normalize_problem(text: str) -> str:
    """Normalize problem text for duplicate detection only.

    The original text is always preserved in the output JSONL.
    """
    value = unicodedata.normalize("NFKC", text)
    value = value.casefold()
    value = _LATEX_SPACING.sub(" ", value)
    value = value.replace("~", " ").replace("$", " ")
    value = _WHITESPACE.sub(" ", value).strip()
    return value


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shingles(text: str, n: int) -> set[str]:
    if not text:
        return set()
    if len(text) <= n:
        return {text}
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    union = len(left) + len(right) - intersection
    return intersection / union if union else 0.0


def size_compatible(left: set[str], right: set[str], threshold: float) -> bool:
    """Necessary condition for Jaccard > threshold; cheap pre-filter."""
    if not left or not right:
        return False
    small, large = sorted((len(left), len(right)))
    return small > threshold * large


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--math500",
        type=Path,
        default=Path("data/MATH-500/test.jsonl"),
        help="MATH-500 test JSONL",
    )
    parser.add_argument(
        "--deepscaler",
        type=Path,
        default=Path("data/DeepScaleR-Preview-Dataset/deepscaler.json"),
        help="DeepScaleR JSON array",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="directory for processed JSONL and the manifest",
    )
    parser.add_argument(
        "--stats",
        type=Path,
        default=Path("results/summary/t3_data_stats.json"),
        help="path for the dedup statistics JSON",
    )
    parser.add_argument(
        "--train-candidates",
        type=int,
        default=5000,
        help="number of DeepScaleR candidates to sample before near-dedup",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--near-ngram", type=int, default=5)
    parser.add_argument("--near-threshold", type=float, default=0.8)
    parser.add_argument("--max-near-examples", type=int, default=10)
    parser.add_argument(
        "--math500-revision",
        default=MATH500_REVISION,
        help="pinned source revision recorded in the manifest",
    )
    parser.add_argument(
        "--deepscaler-revision",
        default=DEEPSCALER_REVISION,
        help="pinned source revision recorded in the manifest",
    )
    return parser.parse_args(argv)


def load_math500(path: Path) -> list[Record]:
    records: list[Record] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: row is not an object")
            problem = row.get("problem")
            answer = row.get("answer")
            solution = row.get("solution", "")
            subject = row.get("subject")
            level = row.get("level")
            unique_id = row.get("unique_id")
            if not isinstance(problem, str) or not problem.strip():
                raise ValueError(f"{path}:{line_no}: missing/blank problem")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError(f"{path}:{line_no}: missing/blank answer")
            if not isinstance(solution, str):
                raise ValueError(f"{path}:{line_no}: solution is not a string")
            if subject is not None and not isinstance(subject, str):
                raise ValueError(f"{path}:{line_no}: subject is not a string")
            if level is not None and not isinstance(level, (int, str)):
                raise ValueError(f"{path}:{line_no}: level has an unsupported type")
            if not isinstance(unique_id, str) or not unique_id.strip():
                raise ValueError(f"{path}:{line_no}: missing unique_id")

            normalized = normalize_problem(problem)
            if not normalized:
                raise ValueError(f"{path}:{line_no}: problem is empty after normalization")
            records.append(
                Record(
                    id=f"math500:{unique_id}",
                    source=MATH500_SOURCE,
                    source_id=unique_id,
                    split="test",
                    problem=problem.strip(),
                    solution=solution.strip(),
                    answer=answer.strip(),
                    subject=subject,
                    level=level,
                    raw_index=len(records),
                    normalized=normalized,
                    problem_hash=sha256_text(normalized),
                )
            )
    if not records:
        raise ValueError(f"{path}: no records found")
    return records


def deepscaler_record(index: int, row: Any) -> Record | None:
    if not isinstance(row, dict):
        return None
    problem = row.get("problem")
    answer = row.get("answer")
    solution = row.get("solution", "")
    if not isinstance(problem, str) or not problem.strip():
        return None
    if not isinstance(answer, str) or not answer.strip():
        return None
    if solution is None:
        solution = ""
    if not isinstance(solution, str):
        return None
    normalized = normalize_problem(problem)
    if not normalized:
        return None
    return Record(
        id=f"deepscaler:{index:06d}",
        source=DEEPSCALER_SOURCE,
        source_id=str(index),
        split="train_candidate",
        problem=problem.strip(),
        solution=solution.strip(),
        answer=answer.strip(),
        subject=None,
        level=None,
        raw_index=index,
        normalized=normalized,
        problem_hash=sha256_text(normalized),
    )


def load_deepscaler(path: Path) -> tuple[list[Record], Counter[str]]:
    with path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a JSON array")
    records: list[Record] = []
    invalid: Counter[str] = Counter()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            invalid["not_object"] += 1
            continue
        problem = row.get("problem")
        answer = row.get("answer")
        solution = row.get("solution", "")
        if not isinstance(problem, str) or not problem.strip():
            invalid["missing_or_blank_problem"] += 1
            continue
        if not isinstance(answer, str) or not answer.strip():
            invalid["missing_or_blank_answer"] += 1
            continue
        if solution is not None and not isinstance(solution, str):
            invalid["bad_solution_type"] += 1
            continue
        record = deepscaler_record(index, row)
        if record is None:
            invalid["normalized_problem_empty"] += 1
            continue
        records.append(record)
    return records, invalid


def near_duplicate(
    left: set[str], right: set[str], threshold: float
) -> tuple[bool, float]:
    """Return (is_near_duplicate, jaccard) using the size pre-filter."""
    if not size_compatible(left, right, threshold):
        return False, 0.0
    score = jaccard(left, right)
    return score > threshold, score


def write_jsonl(path: Path, records: Iterable[Record]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.output_dict(), ensure_ascii=False, sort_keys=True))
            handle.write("\n")
            count += 1
    return count


def validate_jsonl(path: Path) -> dict[str, Any]:
    required = {"id", "source", "source_id", "split", "problem", "solution", "answer", "subject", "level"}
    rows = 0
    ids: set[str] = set()
    empty_problem = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no}: row is not an object")
            missing = required - set(record)
            if missing:
                raise ValueError(f"{path}:{line_no}: missing fields {sorted(missing)}")
            if record["id"] in ids:
                raise ValueError(f"{path}:{line_no}: duplicate id {record['id']}")
            ids.add(record["id"])
            if not isinstance(record["problem"], str) or not record["problem"].strip():
                empty_problem += 1
            rows += 1
    if empty_problem:
        raise ValueError(f"{path}: {empty_problem} empty problems")
    return {"rows": rows, "unique_ids": len(ids)}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.train_candidates <= 0:
        raise ValueError("--train-candidates must be positive")
    if not 0 < args.near_threshold <= 1:
        raise ValueError("--near-threshold must be in (0, 1]")
    if args.near_ngram <= 0:
        raise ValueError("--near-ngram must be positive")

    math500_records = load_math500(args.math500)
    deep_records, invalid = load_deepscaler(args.deepscaler)
    if not deep_records:
        raise ValueError("DeepScaleR: no valid records")

    # The MATH-500 test set is fixed. Report internal exact duplicates but do
    # not remove anything from it.
    test_hashes: set[str] = set()
    test_duplicate_hashes = 0
    test_ids: set[str] = set()
    test_duplicate_ids = 0
    for record in math500_records:
        if record.problem_hash in test_hashes:
            test_duplicate_hashes += 1
        test_hashes.add(record.problem_hash)
        if record.id in test_ids:
            test_duplicate_ids += 1
        test_ids.add(record.id)

    # Exact de-duplication over the full DeepScaleR pool:
    #   1) drop exact duplicates of the MATH-500 test set;
    #   2) keep the first occurrence of internal exact duplicates.
    seen_train: set[str] = set()
    exact_test = 0
    exact_internal = 0
    exact_survivors: list[Record] = []
    for record in deep_records:
        if record.problem_hash in test_hashes:
            exact_test += 1
            continue
        if record.problem_hash in seen_train:
            exact_internal += 1
            continue
        seen_train.add(record.problem_hash)
        exact_survivors.append(record)

    # Deterministic candidate sample. Sorting after sampling keeps the output
    # in DeepScaleR source order while making the selected ids reproducible.
    rng = random.Random(args.seed)
    sample = rng.sample(
        exact_survivors, min(args.train_candidates, len(exact_survivors))
    )
    sample.sort(key=lambda record: record.raw_index)

    test_shingles = [
        (record, shingles(record.normalized, args.near_ngram))
        for record in math500_records
    ]
    candidates = [
        Candidate(record=record, shingles=shingles(record.normalized, args.near_ngram))
        for record in sample
    ]

    near_test_examples: list[dict[str, Any]] = []
    near_test_removed = 0
    after_near_test: list[Candidate] = []
    for candidate in candidates:
        matched = None
        for test_record, test_set in test_shingles:
            is_near, score = near_duplicate(
                candidate.shingles, test_set, args.near_threshold
            )
            if is_near:
                matched = (test_record, score)
                break
        if matched is None:
            after_near_test.append(candidate)
            continue
        near_test_removed += 1
        if len(near_test_examples) < args.max_near_examples:
            near_test_examples.append(
                {
                    "train_id": candidate.record.id,
                    "test_id": matched[0].id,
                    "jaccard": round(matched[1], 6),
                }
            )

    # Greedy internal near-duplicate removal in source order. A later record is
    # dropped when it is a near duplicate of an already kept record. This is
    # deterministic and leaves at most one representative of a near-dup group.
    kept: list[Candidate] = []
    near_internal_examples: list[dict[str, Any]] = []
    near_internal_removed = 0
    for candidate in after_near_test:
        matched = None
        for previous in kept:
            is_near, score = near_duplicate(
                candidate.shingles, previous.shingles, args.near_threshold
            )
            if is_near:
                matched = (previous, score)
                break
        if matched is None:
            kept.append(candidate)
            continue
        near_internal_removed += 1
        if len(near_internal_examples) < args.max_near_examples:
            near_internal_examples.append(
                {
                    "removed_id": candidate.record.id,
                    "kept_id": matched[0].record.id,
                    "jaccard": round(matched[1], 6),
                }
            )

    final_records = [candidate.record for candidate in kept]
    if not final_records:
        raise ValueError("no training records remain after de-duplication")

    # Write and validate the processed artifacts.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    math500_out = args.output_dir / "math500_test.jsonl"
    train_out = args.output_dir / "deepscaler_train_pool.jsonl"
    manifest_out = args.output_dir / "data_manifest.json"

    math500_count = write_jsonl(math500_out, math500_records)
    train_count = write_jsonl(train_out, final_records)
    math500_validation = validate_jsonl(math500_out)
    train_validation = validate_jsonl(train_out)
    if math500_count != len(math500_records):
        raise ValueError("MATH-500 output count mismatch")
    if train_count != len(final_records):
        raise ValueError("training output count mismatch")
    test_ids_out = {record.id for record in math500_records}
    if test_ids_out & {record.id for record in final_records}:
        raise ValueError("test/train id overlap")

    stats: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "near_duplicate": {
            "metric": "character_ngram_jaccard",
            "ngram": args.near_ngram,
            "threshold_strictly_greater_than": args.near_threshold,
            "scope": "candidate pool vs MATH-500, and internal to candidate pool",
        },
        "math500": {
            "rows_read": len(math500_records),
            "rows_written": math500_count,
            "unique_ids": math500_validation["unique_ids"],
            "internal_exact_duplicate_hashes": test_duplicate_hashes,
            "duplicate_ids": test_duplicate_ids,
            "modified": False,
        },
        "deepscaler": {
            "rows_read": len(deep_records) + sum(invalid.values()),
            "valid_rows": len(deep_records),
            "invalid_rows": sum(invalid.values()),
            "invalid_reasons": dict(invalid),
            "exact_duplicates_of_math500": exact_test,
            "internal_exact_duplicates": exact_internal,
            "exact_dedup_survivors": len(exact_survivors),
            "candidate_sample_requested": args.train_candidates,
            "candidate_sample_size": len(sample),
            "near_duplicates_of_math500": near_test_removed,
            "internal_near_duplicates": near_internal_removed,
            "final_train_pool": len(final_records),
        },
        "near_duplicate_examples": {
            "vs_math500": near_test_examples,
            "internal": near_internal_examples,
        },
        "outputs": {
            "math500_test": str(math500_out),
            "deepscaler_train_pool": str(train_out),
            "manifest": str(manifest_out),
        },
        "not_done_in_t3": [
            "final 10/100/300 evaluation subsets",
            "model-based 20%-60% difficulty filtering",
            "Math-Verify scoring",
            "T5 smoke test",
        ],
    }

    args.stats.parent.mkdir(parents=True, exist_ok=True)
    stats_json = json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    args.stats.write_text(stats_json, encoding="utf-8")

    manifest: dict[str, Any] = {
        "generated_at": stats["generated_at"],
        "inputs": {
            "math500": {
                "path": str(args.math500),
                "revision": args.math500_revision,
                "sha256": sha256_file(args.math500),
                "bytes": args.math500.stat().st_size,
            },
            "deepscaler": {
                "path": str(args.deepscaler),
                "revision": args.deepscaler_revision,
                "sha256": sha256_file(args.deepscaler),
                "bytes": args.deepscaler.stat().st_size,
            },
        },
        "parameters": {
            "seed": args.seed,
            "train_candidates": args.train_candidates,
            "near_ngram": args.near_ngram,
            "near_threshold": args.near_threshold,
            "normalization": (
                "NFKC; casefold; remove '$' and LaTeX spacing commands; "
                "collapse whitespace"
            ),
        },
        "dedup_stats": stats,
        "output_files": {
            "math500_test": {
                "path": str(math500_out),
                "rows": math500_count,
                "sha256": sha256_file(math500_out),
                "bytes": math500_out.stat().st_size,
            },
            "deepscaler_train_pool": {
                "path": str(train_out),
                "rows": train_count,
                "sha256": sha256_file(train_out),
                "bytes": train_out.stat().st_size,
            },
        },
    }
    manifest_out.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("T3 data preparation complete")
    print(f"MATH-500 test rows: {math500_count}")
    print(f"DeepScaleR rows read/valid/invalid: {stats['deepscaler']['rows_read']}/"
          f"{stats['deepscaler']['valid_rows']}/{stats['deepscaler']['invalid_rows']}")
    print(f"Exact duplicates vs MATH-500: {exact_test}")
    print(f"Internal exact duplicates: {exact_internal}")
    print(f"Candidate sample: {len(sample)}")
    print(f"Near duplicates vs MATH-500: {near_test_removed}")
    print(f"Internal near duplicates: {near_internal_removed}")
    print(f"Final train pool: {len(final_records)}")
    print(f"Stats: {args.stats}")
    print(f"Manifest: {manifest_out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001 - command-line script should print a useful error
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
