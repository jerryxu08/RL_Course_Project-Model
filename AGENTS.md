# AGENTS.md — standing instructions for agents

This repository is the SI252 course project **“Learning to Agree on a Plan for
Collaborative Reasoning with Small Language Models”**. Any coding agent taking
over (including the remote cluster agent) should follow this file. For the
current state and next task, read `HANDOFF.md` immediately after this file.

## Read order

1. `AGENTS.md` (this file)
2. `HANDOFF.md` — current state and the next task
3. `TASKS.md` — TODO / Doing / Done board
4. `DEVLOG.md` — decisions and daily log
5. `CLUSTER.md` — GPU inventory and cluster notes
6. `docs/protocol.md` — the C4 protocol specification
7. `README.md` — repo layout and quick start
8. `Project_Plan.md` (sections 0, 1, 2, 4, 6) and `Project_Guide.md` if terms are unclear

## Fixed project constraints

- **Scope confirmed (2026-12-17):** main experiment = two instances of the
  same base model (shared LoRA) + heterogeneous models as an inference
  ablation; two-node network. Do not change the experiment matrix without a
  `DEVLOG.md` record.
- The implemented protocol is **C4** (independent thinking -> exchange ->
  plan -> simultaneous confirmation -> execution). The C2/C3 three-way fork
  is **T8**, not implemented yet.
- **No strong-model API.** Downloads use `HF_ENDPOINT=https://hf-mirror.com`
  or ModelScope. No API keys in the repo.
- **2080 Ti 11GB and V100 16GB have no BF16.** Use `dtype="float16"`.
  M40 24GB and TITAN Xp are not suitable for LLM work. 2080 Ti 11GB is for
  inference/pilot only; V100 16GB for 7B 4-bit, SFT, and small GRPO attempts.
  The 72GB Blackwell node is currently drained.
- **Never commit** models, datasets, checkpoints, or secrets. `.gitignore`
  already covers `models/`, `data/`, `results/raw/*`, and checkpoints.
- **Do not run heavy jobs on the login node.** Use the cluster scheduler.
- **Do not start RL** (T16) until T6 pilot passes parse rate ≥90% and T7 Gate 1
  is recorded.

## Working rules

- Take the next card from `TASKS.md`; move it to Doing. One Doing per
  person/agent.
- After running anything, add a `DEVLOG.md` entry: date, GPU, command, seed,
  result, next step.
- Save raw results under `results/raw/` (git-ignored) and summaries/figures
  under `results/summary/` / `results/figures/`.
- If a code or protocol change is needed, write a `DEVLOG.md` note and flag it;
  do not silently change the protocol or experiment design.
- Report blockers early. If an OOM or parse failure occurs, record the exact
  command, GPU, config, and error text.

## Current remote task

**T5 rerun #4 (likelihood-choice confirmation):** pull the 2026-12-18
confirmation fix, then rerun the 10-problem smoke test on one 2080 Ti 11GB with
`Qwen/Qwen2.5-Math-1.5B-Instruct` in `float16`. Plain mode made the
non-confirmation stages valid (rerun #3), but free-form confirmation still
failed; `run_confirm` now uses `HFCausalLMPolicy.choose()` to compare the
log-probability of ACCEPT vs OBJECTION instead of parsing generated text. See
`HANDOFF.md` §0 for the status and rerun command. After T5 passes (stage-valid
≥90%; report consensus), the next card is T6 (50–100 problem pilot).
