# Task Board

**Board last updated:** 2026-12-19
**Week 1 primary:** P1  
**Remote agent:** read `AGENTS.md` → `HANDOFF.md`; T5 **Blocked**; cap escalation stopped; semantic repair steps 4/3/5 implemented (Y/N equal-token confirmation + objection reason; marker removal; clean round-2 history); caps restored to safe 19b values + reason 128; next: rerun T5 `smoke_2026-12-19d`; T6/RL wait.
**WIP limit:** 1 Doing card per person.  
**Done definition:** artifact exists + acceptance met + one-line result.  
**Daily update:** `Done / Doing / Blocker` in the group chat.

## Doing

| ID | Card | Owner | Due | Acceptance | Note |
|---|---|---|---|---|---|
| — | — | — | — | — | — |

## Blocked

| ID | Card | Owner | Due | Blocker | Next step |
|---|---|---|---|---|---|
| T5 | Smoke test (1.5B, 10 problems) | P2/agent | 12/19 | Rerun #4 (`32b6c0d`) stage-valid 10/10 but T5 **reverted to Blocked**; step 1 diagnostic 66/100 cap hits; step 2 calibration stopped (22/100 then 11/100, peak VRAM 10.49 GiB); remaining hits mostly round-2 echo; **semantic repair steps 4/3/5 implemented** (equal-token Y/N confirmation in full context, separate objection reason, marker removal, clean history) | Do not raise caps; run `smoke_2026-12-19d` with safe 19b caps + confirm_reason 128; verify choice tokenization, reasons, round-2 prompts, cap hits; if role compliance remains weak → SFT cold start; T6/RL wait |

**T5 acceptance (revised 2026-12-19):** 10 problems; every episode completes C4 (thinking → exchange → plan → simultaneous confirmation → round 2 when needed → execute); every stage output is complete (not cut by max_new_tokens), meaningful for its role, and contains no model-emitted stage/round labels; an objection includes a specific non-empty reason that is fed into round 2; correctness, consensus rate and cooperation gain are **not** T5 gates. Record tokens/s, peak VRAM, wall time, command, errors; results file + DEVLOG + TASKS update.

## TODO

| ID | Card | Owner | Due | Acceptance |
|---|---|---|---|---|
| T6 | Pilot 50–100 problems (C2/C3/C4) | P1/P2 | 12/21 | stage-valid rate ≥90% or fix plan |
| T7 | Gate 1 review + freeze prompt v1 | all | 12/22 | decision recorded |
| T8 | C2/C3/C4 three-way fork + validation | P1 | 12/23 | same-discussion-record test passes |
| T9 | Main inference C1b/C2/C3/C4 | P2 | 12/28 | ≥200-problem main table |
| T10 | 7B baseline | P2/P3 | 12/27 | 100–200 problems; token/time |
| T11 | Heterogeneous ablation C6 | P3 | 12/27 | 100 problems; coverage/error correlation |
| T12 | p/r/h decomposition + simulation | P3 | 12/28 | table + figure |
| T13 | Gate 2 review + freeze main results | all | 12/29 | decision recorded |
| T14 | SFT cold start | P2 | 12/31 | 100–200 demos; format eval |
| T15 | RL rollout/reward/env + tests | P1/P2 | 01/02 | 2 problems run end to end |
| T16 | GRPO stage 1 | P2 | 01/04 | training curves/checkpoint |
| T17 | RL before/after eval + baseline RL (optional) | P2/P3 | 01/05 | 200-problem comparison |
| T18 | Gate 3 review + freeze RL | all | 01/05 | decision recorded |
| T19 | Case study / mechanism analysis | P3 | 01/06 | 20–30 trajectory excerpts |
| T20 | Report | all | 01/08 | English report |
| T21 | Slides + code + package | all | 01/09 | submission bundle v1 |
| T22 | Final submission | P1 | 01/10 | submitted before 22:59 |

## Done

| ID | Card | Owner | Completed | Result |
|---|---|---|---|---|
| T3 | Data prep/dedup (MATH-500, DeepScaleR subset) | P3/agent | 12/17 | 500 MATH-500 test rows frozen; DeepScaleR 40,315 raw (40,309 valid, 6 missing answer); removed 3 exact + 5 near test matches, 1,237 exact internal; seed-0 5,000 candidate → 4,973 after 22 internal near duplicates. JSONL validated; stats in `results/summary/t3_data_stats.json`. |
| T2 | School cluster GPU access + download test | P2 | 12/17 | Slurm login and one 2080 Ti CUDA check passed (`ai_gpu24`); `si252` env created beside `cs172`; Qwen2.5-Math-1.5B-Instruct rev `aafeb0f` (SHA verified) and MATH-500 `test.jsonl` (500 lines) downloaded. Budget rule: school cluster default; paid cloud only if GRPO/RL OOMs. `sist_gpu60` CUDA caveat recorded in DEVLOG. |
| T4 | Protocol prompts + parser + MockPolicy + CPU tests | P1 | 12/16 | Skeleton created; `python tests/test_parser.py` and `python tests/test_environment.py` pass; `scripts/run_mock_episode.py` runs end to end. Real-model format validation is deferred to T5/T6. |
| T1 | Day 0 bootstrap: repo + board + TA message + protocol spec | P1 | 12/17 | Repo initialized; commit `d36026a`; protocol spec v0; scope confirmed (existing settings: homogeneous main + heterogeneous ablation; two nodes). |

## Rules

- Move a card to **Doing** only when you start it; move to **Done** only when the acceptance is met.
- If blocked >24h, say so in the group chat and tag the weekly primary.
- If a card slips, update `DEVLOG.md` and adjust the next day's `Project_Plan.md` daily list.
- The weekly primary rotates: Week 1 P1; Week 2 P2; Week 3 P3; Week 4 P3/P1.
