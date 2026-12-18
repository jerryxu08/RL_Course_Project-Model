# HANDOFF — remote cluster agent

**As of:** 2026-12-18 16:50 (Asia/Shanghai)  
**From:** local agent / team  
**To:** the agent working on the school cluster  
**Source of truth:** this repository. The local chat history is not required and
is not available to you; the state you need is distilled here and in
`AGENTS.md`, `TASKS.md`, `DEVLOG.md`, `CLUSTER.md`, `docs/protocol.md`, and
`Project_Plan.md`.

> **If you read only one thing:** T5 is blocked after rerun #3: plain mode made
> thinking/message/plan/answer valid, but free-form confirmation still fails
> (70/74 invalid). Pull the likelihood-choice fix and **rerun T5** with
> `--run-label smoke_2026-12-18c`. Report stage-valid rate, consensus, boxed
> coverage, tokens/s, VRAM. Do not start T6 or RL until T5 passes.

## 0. CURRENT (2026-12-18 16:50) — rerun #3: plain mode works except confirmation; use likelihood choice

- T5 rerun #3 (job `1130454`, 2080 Ti 11GB, FP16, commit `44bbe07`,
  `output_format=plain`, `chat_template=true`): 10/10 no OOM; `parsed_ok 1/10`;
  consensus 1/10. Non-confirm stages valid: thinking 20/20, message 38/38,
  plan 19/19, answer 20/20 attempts. **Only confirm fails: 70/74 invalid**;
  outputs are prompt echoes/fragments (`[STative: None]`, repeated `[round: 1]`,
  `(none)`), not ACCEPT/OBJECTION. `\boxed{}` coverage 7/10; the sole valid
  episode #10 has no boxed answer.
- **Decision:** don't parse free-form confirmation text any more. Plain mode
  now uses a **likelihood-based binary choice**: a short confirm prompt asks
  "Should you accept this plan? Answer ACCEPT or OBJECTION", and
  `HFCausalLMPolicy.choose()` compares the mean log-probability of the
  `ACCEPT` vs `OBJECTION` continuations. The environment records the chosen
  decision and choice scores. This minimizes dependence on the 1.5B model
  following an exact output format. `run_smoke.py` meta now has
  `confirmation_method`.
- **Next task: `git pull`, then rerun T5** with new labels (do not overwrite
  the previous three failed runs):

  ```bash
  python scripts/run_smoke.py --model-path models/Qwen2.5-Math-1.5B-Instruct \
    --dtype float16 --num-problems 10 --max-level 2 \
    --output results/raw/smoke_2026-12-18c.json \
    --summary results/summary/t5_smoke_2026-12-18c.json \
    --run-label smoke_2026-12-18c
  ```

  Use the same Slurm partition / 1x 2080 Ti as before. Confirm meta has
  `"output_format": "plain"`, `"confirmation_method": "choice_scoring"`,
  `"chat_template": true`.
- **T5 acceptance:** stage-valid rate ≥90% (non-confirm stages non-empty;
  confirm decision valid via choice scoring); report consensus and `\boxed{}`
  coverage separately (boxed is a diagnostic, not a T5 gate). Update
  `results/summary/t5_smoke_2026-12-18c.md`, `DEVLOG.md`, `TASKS.md`.
- If consensus is still 0 or messages/plans are still full solutions, the next
  step is SFT cold start / stronger prompts, not more parser tweaks. Do not
  start T6/RL until T5 passes.

## 0a. Previous update (2026-12-18 16:30) — rerun #2: plain-text switch

- T5 rerun #2 (job `1130234`, 2080 Ti 11GB, FP16, commit `1b0a083`) completed
  without crash/OOM. `chat_template=true`, `force_tag_prefix=true`; still
  `parsed_ok 0/10`, `consensus 0/10`. The model now starts the requested
  opening tag, but writes a full solution and often does not close
  `<thinking>` within the 200-token cap; message/plan/confirm outputs include
  repeated tags, empty content, and invalid decisions. See the 2026-12-18
  rerun entry in `DEVLOG.md` and `results/summary/t5_smoke_2026-12-18.md`.
- **Decision:** stop requiring XML tags. The environment already calls the
  model separately per stage, so stage boundaries are enforced by the
  harness; tags are redundant for a 1.5B model. Default protocol is now
  `output_format: plain`:
  - thinking / message / plan = short plain text (plan uses
    Method / Key conditions / Steps headings);
  - confirm = exactly `ACCEPT` or `OBJECTION: one specific reason`;
  - execute = plain solution with the final answer in `\boxed{}`.
  Prompts simplified; `parse_plain_stage` validates non-empty content and
  confirm decisions. Old tag mode remains via `--output-format tag` for
  diagnostics only. See `docs/protocol.md`.
- **Next task: `git pull`, then rerun T5** with the default plain config and
  new labels (do not overwrite the two failed runs):

  ```bash
  python scripts/run_smoke.py --model-path models/Qwen2.5-Math-1.5B-Instruct \
    --dtype float16 --num-problems 10 --max-level 2 \
    --output results/raw/smoke_2026-12-18b.json \
    --summary results/summary/t5_smoke_2026-12-18b.json \
    --run-label smoke_2026-12-18b
  ```

  Use the same Slurm partition / 1x 2080 Ti as before; do not run on the login
  node. Confirm the output meta has `"output_format": "plain"` and
  `chat_template: true`.
- **T5 rerun acceptance:** stage-valid rate ≥90% (thinking/message/plan
  non-empty; confirm valid ACCEPT/OBJECTION; answer non-empty/boxed); report
  consensus, tokens/s, VRAM, wall time; fill
  `results/summary/t5_smoke_2026-12-18b.md` from the template and update
  `DEVLOG.md` / `TASKS.md`. T5 → Done only if accepted. If stage-valid passes
  but consensus is 0, T6 still waits for a confirmation-format fix.
- If plain mode still has low confirmation validity: next fallback is SFT cold
  start / a dedicated binary confirmation prompt. Do not start T6/RL until T5
  passes.

## 0b. Earlier update (2026-12-18 15:30) — chat-template fix applied

- T5 (job `1128116`, 2080 Ti 11GB, FP16) ran 10/10 without crash/OOM, but
  `parsed_ok 0/10`, `consensus 0/10`, 2 rounds for all; message/plan never
  parsed. Raw outputs were complete natural-language solutions starting with
  `[PROBLEM]`, not tagged blocks.
- Root cause: `HFCausalLMPolicy` had fed the raw protocol prompt directly to
  `tokenizer` / `model.generate`, without `tokenizer.apply_chat_template`.
  Qwen2.5-Math-1.5B-Instruct is a chat/instruct model; raw prompt continuation
  does not follow the tag format.
- Fix in this commit: chat template (system+user messages) in
  `src/hf_policy.py`; the expected opening-tag prefix (e.g. `<thinking>`)
  is passed by `ProtocolRunner`; `configs/protocol.yaml` has
  `force_tag_prefix: true`; `run_smoke.py` records `chat_template`,
  `system_prompt`, `force_tag_prefix`, `policy_class` in meta; tests added.
- **Your next task: `git pull`, then rerun T5** on a healthy 2080 Ti with new
  labels (keep the blocked 2026-12-17 results):

  ```bash
  python scripts/run_smoke.py --model-path models/Qwen2.5-Math-1.5B-Instruct \
    --dtype float16 --num-problems 10 --max-level 2 \
    --output results/raw/smoke_2026-12-18.json \
    --summary results/summary/t5_smoke_2026-12-18.json \
    --run-label smoke_2026-12-18
  ```

  (use the same Slurm command/partition as the earlier T5 job; do not run on
  the login node). After the run: fill `results/summary/t5_smoke_2026-12-18.md`
  from `results/summary/T5_smoke_TEMPLATE.md`, add a `DEVLOG.md` entry, and
  update `TASKS.md` (T5 → Done only if parse ≥90%; else Blocked with details).
- If parse is still <90%: next options are exact few-shot format examples,
  simpler prompts / higher per-stage token cap, or SFT cold start. Do not
  start T6/RL.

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
| T2 (cluster/cloud setup + download test) | **Done** (2026-12-17) |
| T3 (data prep/dedup) | **Done** (2026-12-17) |
| **T5 (10-problem smoke on 2080 Ti)** | **Blocked: rerun #3 plain-mode stage-valid 1/10; non-confirm valid; confirm fails; likelihood-choice fix applied; rerun pending** |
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
- `python tests/test_parser.py` → 15/15 pass; `python tests/test_environment.py`
  → 9/9 pass; `python tests/test_hf_policy_format.py` → 5/5 pass;
  `python scripts/run_mock_episode.py` → one mock C4 episode reaches consensus.
- Commit `d36026a` is the initial skeleton. Later local changes (scope
  confirmation + these handoff docs) are committed by the team.
- T2/T3 are Done (cluster access, model/download, data dedup; see `DEVLOG.md`).
- T5 real-model runs exist: `results/summary/t5_smoke_2026-12-17.json`
  (blocked, parse 0/10), `results/summary/t5_smoke_2026-12-18.json`
  (rerun #2, parse 0/10, tags not closed), and
  `results/summary/t5_smoke_2026-12-18b.json` (rerun #3, plain mode,
  stage-valid 1/10, confirm fails); raw logs are in `results/raw/` on the
  cluster.
- **Not yet verified:** stage-valid rate and consensus after likelihood-based
  confirmation, boxed coverage, C2/C3 fork, Math-Verify evaluation, 7B
  baseline, SFT/RL.
- `src/hf_policy.py` (`HFCausalLMPolicy`) uses the chat template; the
  2026-12-18 rerun confirmed `chat_template=true`, but XML tags still failed.
  The new plain mode avoids tags.
- The default `WhitespaceTokenCounter` is a mock placeholder. For T5, use a
  tokenizer-based counter (snippet below); after 2026-12-18 the policy also
  reports exact input/output token counts to `Usage`.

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
7. Save the full JSON as `results/raw/smoke_<date>.json` (git-ignored) and a
   **committed** summary in `results/summary/t5_smoke_<date>.md` (template:
   `results/summary/T5_smoke_TEMPLATE.md`). The small 10-problem JSON may also
   be copied to `results/summary/` so that it is tracked. Add a `DEVLOG.md`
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
