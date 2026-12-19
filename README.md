# Learning to Agree on a Plan — project skeleton

**Course:** SI252 Reinforcement Learning: Networked Model Collaboration  
**Project:** Learning to Agree on a Plan for Collaborative Reasoning with Small Language Models  
**Status:** 2026-12-19 — T2/T3 done; T5 **Blocked** (reverted after human review of rerun #4); step 1 diagnostic confirmed 66/100 cap hits and choice-tokenization bias; step 2 temporary diagnostic caps (thinking 512, message 256, plan 512, execute 768) implemented; diagnostic rerun `smoke_2026-12-19b` pending. C2/C3 fork and RL not started.

This is the starting point for the course project. It implements the **C4**
protocol (independent thinking → exchange → plan → simultaneous confirmation →
execution) with a `MockPolicy`, so the protocol, parser, token accounting and
reward can be tested on a CPU before a GPU is rented.

## Remote agent handoff

If you are an agent taking over on the cluster, read [`AGENTS.md`](AGENTS.md)
first, then [`HANDOFF.md`](HANDOFF.md), `TASKS.md`, `DEVLOG.md`,
[`CLUSTER.md`](CLUSTER.md), and `docs/protocol.md`. **T5 is Blocked**; step 1
diagnostic confirmed truncation and choice-tokenization bias, and step 2
temporary diagnostic caps are implemented. The next action is the diagnostic
rerun `smoke_2026-12-19b`. Follow the T5 repair plan in `HANDOFF.md` §0 and
do not start T6 or RL. See `HANDOFF.md` §0.

## Quick start (CPU, no model)

From the repository root:

```bash
python scripts/run_mock_episode.py
python tests/test_parser.py
python tests/test_environment.py
```

Optional (if you prefer pytest / want PyYAML to read the config):

```bash
pip install -r requirements-mock.txt
python -m pytest -q
```

The commands above use the standard library only and do **not** require
torch/transformers. `MockPolicy` is not a math solver; it only tests the
plumbing. Its token counts use a whitespace placeholder, not the real model
tokenizer.

## What works now

- `src/prompts.py` — stage prompts and output tags.
- `src/parser.py` — tag extraction, confirmation normalization, boxed answer extraction.
- `src/mock_policy.py` — deterministic mock for CPU tests.
- `src/environment.py` — C4 runner: max two rounds, simultaneous confirmation, timeout, writer rotation, token accounting, raw logs.
- `src/reward.py` — proposal reward and an exact-match placeholder verifier.
- `src/hf_policy.py` — Hugging Face wrapper; uses the tokenizer chat template, accepts a forced expected-tag prefix, and reports exact input/output token counts.
- `configs/protocol.yaml`, `configs/models.yaml` — editable defaults and model placeholders.
- `tests/` — parser, mock-runner, and chat-template/prefix tests.
- `scripts/run_smoke.py` — T5 smoke runner (Slurm-side; requires a GPU).
- `scripts/prepare_data.py` — T3 data prep/dedup pipeline.
- `scripts/download_models.sh`, `scripts/download_data.sh` — HF mirror/ModelScope download helpers.
- `docs/protocol.md` — protocol specification.

## Not implemented yet

- T5 rerun after the 2026-12-18 chat-template fix (parse was 0/10 before the fix).
- C2/C3 three-way fork (T8).
- Math-Verify evaluation.
- 7B baseline with 4-bit/vLLM.
- SFT, GRPO, baseline RL.
- Report and slides.

## Layout

```text
README.md
requirements.txt          # cloud GPU environment
requirements-mock.txt     # CPU/mock only
.gitignore
TASKS.md                  # TODO / Doing / Done board
DEVLOG.md                 # decisions and daily log
configs/
  protocol.yaml
  models.yaml
docs/
  protocol.md
src/
  config.py
  prompts.py
  parser.py
  mock_policy.py
  environment.py
  reward.py
  hf_policy.py
tests/
  test_parser.py
  test_environment.py
scripts/
  run_mock_episode.py
  download_models.sh
  download_data.sh
results/
  raw/
  summary/
  figures/
```

Workspace-level docs (not part of the repo if you move it): `Project_Guide.md`
and `Project_Plan.md`.

## Protocol in one paragraph

Two roles A/B first write their initial method and key intermediate
conclusions without seeing each other. They then see each other's derivation
and write a short message (what was learned, what is doubted, evidence). A
rotating plan writer turns the round into one self-contained plan
(`Method` / `Key conditions` / `Steps`). Both models submit
`accept` or a specific `objection` simultaneously; if both accept, the plan is
final. Otherwise a second round is run; after the second round, each executes
the latest plan anyway and the episode is marked `consensus=False`. The
executor sees only the original problem + the final plan, not the derivations
or messages.

See [docs/protocol.md](docs/protocol.md) for the full specification.

## Important visibility rule

The initial thinking is private **only during the independent phase**. At the
exchange stage, each model sees the peer's initial derivation — this follows
the proposal's wording “A、B 同时看到对方的推导，各发一条短消息”. The executor
never sees the derivations or messages; it sees only the problem and the final
plan.

## Configuration

- `configs/protocol.yaml` — max rounds, per-stage token limits, communication
  budget, lambda, total budget, parse retries, decoding defaults.
- `configs/models.yaml` — main/hetero/large-baseline/teacher/executor
  placeholders. Edit after the TA answer and the cloud download test.

Initial values: `B_comm = 400`, `lambda = 0.1`, total token cap `3000`. These
are placeholders; calibrate them after the 50–100 problem pilot.

## Next steps

1. **T1 (you, in parallel):** create the actual Git repo, send the TA message
   (see `Project_Plan.md` §2.4 / Appendix A), commit this skeleton.
2. **T2 (cloud):** create/rent a 24GB cloud GPU, test the HF mirror, run
   `scripts/download_models.sh` with `DOWNLOAD_EXTRA=0`, and do a 10-problem
   smoke test.
3. **T3 (data):** run `scripts/download_data.sh`, write `scripts/prepare_data.py`
   for deduplication and the MATH-500/test split.
4. **T4–T6:** wire the real policy, run 50–100 problems, check the parse rate
   (≥90%) before scaling.
5. **T8:** implement the C2/C3/C4 three-way fork on the same discussion record.

The detailed week plan and gates are in `Project_Plan.md`; the beginner
walkthrough is in `Project_Guide.md`.

## Constraints / assumptions

- No local GPU; use a rented cloud GPU.
- No strong-model API; use the local 7B model as teacher/baseline.
- Hugging Face needs a proxy; use `HF_ENDPOINT=https://hf-mirror.com` or
  ModelScope.
- 3 people, 8–15 hours/week each, rotating.
- Final report and slides in English.

## Note on Git

The files were created in the workspace root. No `git init` was run here; once
you create the repository, add/commit the files (models/data/checkpoints are
already ignored by `.gitignore`).
