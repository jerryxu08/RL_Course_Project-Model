# HANDOFF — remote cluster agent

**As of:** 2026-12-17 17:12 (Asia/Shanghai)  
**From:** local agent / team  
**To:** the agent working on the school cluster  
**Source of truth:** this repository. The local chat history is not required and
is not available to you; the state you need is distilled here and in
`AGENTS.md`, `TASKS.md`, `DEVLOG.md`, `CLUSTER.md`, `docs/protocol.md`, and
`Project_Plan.md`.

> **If you read only one thing:** run **T5 — a 10-problem smoke test with
> `Qwen/Qwen2.5-Math-1.5B-Instruct` in `float16` on one 2080 Ti 11GB**, save the
> results, and report parse rate, wall time, tokens/s, and VRAM. Update
> `DEVLOG.md` and `TASKS.md`. Do not start RL.

## 1. Project in one paragraph

Two small math models (A/B) solve a problem as follows: independent thinking
→ exchange → a rotating member writes a shared plan → both models
simultaneously accept/object → each model executes the final plan. The project
studies whether **forced agreement on a shared plan** helps, and trains the
debaters with RL using a team reward (correctness minus communication cost).
The current skeleton implements C4 with a MockPolicy and CPU tests. See
`docs/protocol.md` and `Project_Plan.md` for the full design.

## 2. Current state

| Item | Status |
|---|---|
| T1 (repo + scope + protocol spec) | **Done** (2026-12-17) |
| T4 (prompt/parser/MockPolicy/CPU tests) | **Done** (2026-12-16) |
| T2 (cluster/cloud setup + download test) | In progress; cluster account now available |
| T3 (data prep/dedup) | TODO |
| **T5 (10-problem smoke on 2080 Ti)** | **Next; your first task** |
| T6 (50–100 problem pilot) | Blocked on T5 |
| T7 (Gate 1) | After T6 |
| T8 (C2/C3 fork) | TODO |
| RL (T14–T18) | Not started; do not start before Gate 1 |

**Confirmed on 2026-12-17:** project scope may proceed with the existing
settings (same-base main pair + heterogeneous inference ablation; two-node
network). **Storage:** the account has 100GB in `$HOME`; this is sufficient for
the core work. **Cluster GPU inventory:** see `CLUSTER.md`. 2080 Ti 11GB is the
right card for T5; V100 16GB is reserved for training/7B later; the 72GB
Blackwell node is currently down.

## 3. What already exists and is verified

- Repository skeleton and protocol prompts/parser/mock policy/C4 runner
  (`src/`, `tests/`, `docs/protocol.md`).
- `python tests/test_parser.py` → 11/11 pass; `python tests/test_environment.py`
  → 5/5 pass; `python scripts/run_mock_episode.py` → one mock C4 episode reaches
  consensus.
- Commit `d36026a` is the initial skeleton. Later local changes (scope
  confirmation + these handoff docs) are committed by the team.
- **Not yet verified:** real model loading, real tag parse rate, real token
  counts, data dedup, C2/C3 fork, Math-Verify evaluation, 7B baseline, SFT/RL.
- `src/hf_policy.py` (`HFCausalLMPolicy`) is a wrapper; it has not been tested
  on a GPU yet.
- The default `WhitespaceTokenCounter` is a mock placeholder. For T5, use a
  tokenizer-based counter (snippet below).

## 4. Your first task: T5 — 10-problem smoke test

**Objective:** prove the real 1.5B model can follow the C4 protocol and the
parser can extract all stages. This is a plumbing test, not a research result.

**Hardware:** one **2080 Ti 11GB** (50 available). Do not take a V100 for this.
Titan V 12GB is a backup. Do not use M40 or TITAN Xp.

**Steps**

1. Request one GPU via the cluster scheduler (do not run on the login node):
   check `nvidia-smi`, `python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"`.
2. `export HF_ENDPOINT=https://hf-mirror.com` (or use ModelScope). Put cache in
   `$HOME`, e.g. `export HF_HOME=$HOME/hf_cache`.
3. Download only the 1.5B model:
   ```bash
   bash scripts/download_models.sh
   ```
   (Do not set `DOWNLOAD_EXTRA=1` yet.) If the node has no internet, download
   locally and upload the model directory to `$HOME`.
4. Pick 10 easy math problems (a few from MATH-500 or hand-written); no need
   to download the full DeepScaleR/OpenR1 datasets for T5.
5. Run with `dtype="float16"` and a tokenizer-based counter:

   ```python
   from src.config import load_config
   from src.environment import ProtocolRunner
   from src.hf_policy import HFCausalLMPolicy

   class HFTokenCounter:
       def __init__(self, tokenizer):
           self.tokenizer = tokenizer
       def count(self, text):
           return len(self.tokenizer(text or "", add_special_tokens=False).input_ids)

   policy = HFCausalLMPolicy(
       "Qwen/Qwen2.5-Math-1.5B-Instruct",
       dtype="float16",   # 2080 Ti / V100: no bfloat16
   )
   runner = ProtocolRunner(
       policy,
       cfg=load_config("configs/protocol.yaml"),
       token_counter=HFTokenCounter(policy.tokenizer),
   )
   result = runner.run_episode(problem, problem_index=i)
   # save result.to_dict() to results/raw/smoke_<date>.json
   ```

6. Record for all 10 problems:
   - GPU type and `nvidia-smi` peak VRAM;
   - wall time per problem and/or tokens/s;
   - `parsed_ok` and which tag failed (raw output in `raw_log`);
   - consensus rounds and answers;
   - any OOM or parsing error (exact command + error text).
7. Save results as `results/raw/smoke_<date>.json` and add a `DEVLOG.md`
   entry. Update `TASKS.md`: T5 → Done (or Blocked with a note).

**Acceptance for T5**

- 10 problems attempted; no crash/OOM;
- parse rate ≥90% (or a clear report of which tags fail and why);
- results file + `DEVLOG.md` entry + `TASKS.md` update;
- a proposed next step: T6 pilot, or a specific fix.

**After T5:** T6 = 50–100 problem pilot on 2080 Ti with C2/C3/C4 (see
`Project_Plan.md`); then T7 Gate 1. Do not start RL before Gate 1.

## 5. Hardware / environment notes

- 2080 Ti 11GB and V100 16GB: **no BF16** → `float16`. Do not use `bfloat16`.
- 2080 Ti 11GB: 1.5B inference/pilot, many cards available for parallel
  conditions/seeds. **Do not run GRPO on 11GB.**
- V100 16GB (4 available): reserve for 1.5B LoRA SFT, 7B 4-bit baseline, and
  later a small GRPO attempt. Do not use V100 for wide inference.
- 72GB Blackwell is currently **0 available** (node drain/driver issue). Ask
  the admin for ETA; it is the best card for GRPO/7B BF16 once fixed.
- vLLM support on Turing/Volta is uncertain; start with the HF wrapper above.
  Test vLLM only after the HF smoke test works.
- No API. All downloads via mirror/ModelScope or local upload.
- 100GB `$HOME` is sufficient; avoid downloading OpenR1-Math-220k in full.

## 6. Do not do

- Do not start GRPO (T16) or change the experiment design.
- Do not use M40 24GB or TITAN Xp for LLM work; do not use 2080 Ti 11GB for
  GRPO; do not use V100 for 7B BF16.
- Do not commit models/data/checkpoints/secrets.
- Do not silently change `src/prompts.py`, `docs/protocol.md`, or the reward;
  write a `DEVLOG.md` note first if a change is needed.
- Do not run on the login node.

## 7. Reporting back

After T5, append a `DEVLOG.md` entry and update `TASKS.md`. If you can commit,
use a message like:

```
exp: run 10-problem smoke test on 2080 Ti
```

and push (or produce a `git bundle`/tarball if the cluster cannot reach the
git remote). Include in the report: GPU, dtype, model path, 10-problem
summary, parse rate, wall time/tokens/s, peak VRAM, errors, next step.
