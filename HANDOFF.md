# HANDOFF — remote cluster agent

**As of:** 2026-12-19 23:50 (Asia/Shanghai)  
**From:** local agent / team  
**To:** the agent working on the school cluster  
**Source of truth:** this repository. The local chat history is not required and
is not available to you; the state you need is distilled here and in
`AGENTS.md`, `TASKS.md`, `DEVLOG.md`, `CLUSTER.md`, `docs/protocol.md`, and
`Project_Plan.md`.

> **If you read only one thing:** T5 remains **Blocked**. Semantic repair
> steps 4, 3, 5 are now implemented in code: full-context equal-token
> confirmation (`Y`/`N`), separate objection reasons, no model-visible control
> markers, and clean natural-language history. Repo caps are restored to the
> safe 19b values (512/256/512/768; reason 128) — no more cap escalation.
> **Next: pull and rerun T5 as `smoke_2026-12-19d`**; inspect choice
> tokenization, objection reasons, round-2 prompts and cap hits. Do not start
> T6 or RL. SFT cold start remains the fallback.

## 0. CURRENT (2026-12-19) — T5 reverted to Blocked; repair plan

- **Diagnostic run 2026-12-19a** (job `1135989`, 2080 Ti 11GB, commit
  `452530b`): 10/10 no OOM; **66/100 generated stage calls hit their caps**
  (thinking 12/20, message 30/40, plan 18/20, execute 6/20); every cap hit has
  `finish_reason=length`; the old caps were thinking 200, message 100, plan 150,
  execute 300. Choice diagnostics: 40/40 OBJECTION; tokenization is unequal
  (`ACCEPT` 1 token vs `OBJECTION` 3 tokens), so the per-token mean comparator
  is likely biased (summed log-prob would favor ACCEPT). See
  `results/summary/t5_smoke_2026-12-19a.md`. T5 remains Blocked.
- Latest result (rerun #4): job `1130592`, 2080 Ti 11GB, FP16, commit
  `32b6c0d`, `output_format=plain`, `confirmation_method=choice_scoring`,
  `chat_template=true`. 10/10 stage-valid (non-empty), 0/10 consensus; all 40
  confirmation choices were OBJECTION (mean ACCEPT log-prob -15.87 vs
  OBJECTION -9.61); `\boxed{}` 7/10; no OOM. T5 had been moved to Done on the
  stage-valid criterion; after human review it is **reverted to Blocked**.
- Why: stage-valid only checks non-empty output. It does not check that the
  content is the requested stage (initial method / message / plan), complete,
  not truncated, or that an objection has a reason. Observed problems:
  thinking/message/plan are cut off; messages sometimes contain misread or
  fabricated errors; outputs include stage/round labels such as `[round 1]`;
  the confirmation choice prompt omits peer thinking, messages and history and
  generates no objection reason; round 2 often repeats prompt/history
  (`A: objective` loops).
- **Revised T5 goal:** the model must execute the whole C4 flow end to end
  (independent thinking -> exchange -> plan -> simultaneous confirm -> round 2
  when needed -> execution), and every stage must produce meaningful, complete
  content. T5 does **not** gate on correctness, consensus rate, or cooperation
  gain. T6/RL wait.

### T5 repair plan (2026-12-19; no T5 rerun until these land)

1. **Instrument first.** Record `finish_reason` (or equivalent), input/output
   token counts and per-stage max tokens; measure how many stage calls hit the
   cap. Confirm the truncation diagnosis before choosing final caps.
2. **Raise/calibrate token caps.** Use temporary diagnostic caps large enough
   to eliminate truncation (draft: thinking 512, message 256, plan 512,
   execute 768, objection reason 128), then calibrate to the smallest caps with
   zero cap-hits. Longer caps alone do not fix role compliance or prompt echo.
3. **Remove model-visible stage markers.** Stop sending `[STAGE: ...]`,
   `[ROLE: ...]`, `[ROUND: ...]`, `[PREVIOUS_ROUNDS]` markers and machine-style
   history labels; stage/role/round are out-of-band environment state. Update
   MockPolicy/tests so they no longer depend on markers in the real prompt.
   Also avoid re-injecting model-emitted `[round ...]` labels next round.
4. **Fix confirmation.** Restore all protocol-visible context (both initial
   thoughts, both messages, plan, relevant history) in confirmation; keep the
   prompt concise. When the decision is OBJECTION, generate a specific
   non-empty reason in a separate call and include it in round 2. Re-check the
   likelihood-choice decision: all 40 OBJECTION with a uniform log-prob gap
   suggests a systematic bias (tokenization / prompt wording), not case-by-case
   judgment; validate/calibrate it.
5. **Protect the iteration loop.** Ensure round 2 sees the objection reason;
   keep only relevant history in a natural-language, non-machine format; check
   that round-2 outputs are new content rather than prompt echoes.
6. **Define and apply a T5 content rubric.** All 10 episodes: flow completes;
   stage outputs complete (no cap truncation); thinking is an initial method,
   message is a meaningful exchange, plan has Method / Key conditions / Steps
   and is self-contained, confirmation has a decision and (when objecting) a
   specific reason, round 2 incorporates the reason, execution ends with an
   answer; no model-emitted stage/round labels. No accuracy/consensus gate.
7. **Rerun and report.** After unit tests and a small diagnostic check, run 10
   problems with a fresh label (e.g. `smoke_2026-12-19`), preserve old results,
   fill the summary + DEVLOG + TASKS. T5 stays Blocked until the revised rubric
   is met.

### Step 1 status (completed 2026-12-19; instrumentation, no behavior change)

- `HFCausalLMPolicy.generate()` now records `last_finish_reason` (derived
  `stop` / `length` / `other`), `last_hit_max_tokens`, `last_max_new_tokens`
  and still records exact input/output token counts. `choose()` now records
  `last_choice_token_counts`, `last_choice_token_ids`, `last_choice_tokens`
  in addition to scores.
- Every `raw_log` entry now has `method` (`generate` / `choice_scoring`),
  `max_tokens`, `input_tokens`, `output_tokens`, `finish_reason`,
  `hit_max_tokens`; choice entries also record labels, scores, token IDs,
  token strings and token counts.
- `run_smoke.py` summary now includes: `generated_attempts_by_stage`,
  `cap_hits_total`, `cap_hits_by_stage`, `episodes_with_cap_hits`,
  `finish_reason_by_stage`, `max_tokens_by_stage`,
  `max_output_tokens_by_stage`, and `choice_diagnostics` (decision counts,
  mean ACCEPT / OBJECTION scores, token-count pairs and tokenizations).
- CPU tests: parser 15/15, environment 9/9, hf format 6/6, new diagnostics
  tests 3/3; mock episode passes.
- No prompt, token-cap, parser or decoding changes. T5 remains Blocked.
- **Used by the diagnostic T5 rerun 2026-12-19a** (same config; it only
  instruments; it does not fix behavior):

  ```bash
  python scripts/run_smoke.py --model-path models/Qwen2.5-Math-1.5B-Instruct \
    --dtype float16 --num-problems 10 --max-level 2 \
    --output results/raw/smoke_2026-12-19a.json \
    --summary results/summary/t5_smoke_2026-12-19a.json \
    --run-label smoke_2026-12-19a
  ```

  Inspect summary `cap_hits_total`, `cap_hits_by_stage`,
  `finish_reason_by_stage`, `max_output_tokens_by_stage`, and
  `choice_diagnostics` (`token_count_pairs_observed`, `tokenizations_observed`,
  `mean_accept` / `mean_objection`). The old 2026-12-18c JSON has only the old
  choice scores: 40 calls, all OBJECTION, mean ACCEPT -15.868 / OBJECTION
  -9.608, gap -6.260; tokenization was not recorded then.
### Step 2 cap calibration — STOPPED 2026-12-19 late (not completed)

- 19b (job `1136122`; caps 512/256/512/768 = commit `9409e0a`): cap hits
  66 -> 22/100; peak nvidia-smi 8.72 GiB; 8/10 episodes still had a cap hit.
- 19c (job `1136211`; uncommitted higher caps 768/512/768/768): cap hits
  22 -> 11/100; peak nvidia-smi **10.49 GiB** of 11.26 GB; all four generated
  stages still hit at least once; only ~0.5 GiB headroom.
- **Breakdown matters:** at 19b, 17/22 cap hits are round-2 message/plan and at
  19c, 8/11 are round-2 message/plan (19c round-1 thinking 1, message 1,
  plan 0, execute 1). Those round-2 outputs are largely prompt echo / label
  repetition. All 10 episodes are forced into round 2 because 40/40
  confirmation choices are biased OBJECTION (ACCEPT 1 token vs OBJECTION 3).
- **Decision:** stop raising caps. The repo keeps the 19b values (512/256/
  512/768); 19c's higher caps were an uncommitted override and must not be
  adopted. Further cap increases risk OOM without fixing semantics.
- Revised order: do repair steps 3-5 first (clean prompt/history/stage
  markers; restore confirmation context and generate a specific objection
  reason; fix the choice comparator using equal-token candidates), then
  re-evaluate cap hits under the safe 19b limits. If role compliance remains
  weak after those prompt changes, move SFT cold start (T14) earlier; do not
  keep tuning caps.
- `communication_budget` 400 and `total_token_budget` 3000 are unchanged; T5
  does not gate cost, and budgets will be calibrated after the pilot.
- T5 remains Blocked; do not start T6 or RL until the revised content rubric
  passes.

### Semantic repair steps 4/3/5 — implemented 2026-12-19 late (not yet GPU-tested)

- **Step 4 (confirmation):** `confirm_choice_prompt_plain` now carries the full
  protocol context (both initial thoughts, both current messages, plan and
  previous feedback). `run_confirm` scores equal-token one-letter candidates
  `Y`/`N` (instead of biased `ACCEPT` vs `OBJECTION`), logs `choice_labels`,
  `chosen_label` and `choice_tokenization_equal`, and collects both decisions
  before generating reasons. An OBJECTION produces a separate plain-text
  reason via `confirm_reason_prompt_plain` (stage `CONFIRM_REASON`,
  `max_tokens.confirm_reason = 128`), stored in
  `confirmations[role]["reason"]`.
- **Step 3 (markers):** plain prompts no longer contain `[STAGE]`, `[ROLE]`,
  `[ROUND]`, `[PROBLEM]`, `[PREVIOUS_ROUNDS]` etc. `ProtocolRunner` supplies
  stage/role/round to `MockPolicy` out-of-band (`set_call_context`); marker
  parsing remains only as a legacy fallback for tag prompts. Tag mode is
  unchanged.
- **Step 5 (history):** `_format_previous` returns only the previous plan and
  the two decisions/reasons in natural language. `_format_messages` renders
  only the current round's messages. Round-2 message/plan/confirmation/reason
  prompts include "Feedback on the previous plan" with the objection reasons;
  old transcript copies and marker labels are no longer re-injected.
- **Config correction:** repo caps are restored to the safe 19b values
  (thinking 512, message 256, plan 512, execute 768, confirm 30) plus
  `confirm_reason: 128`. The 19c higher caps are not retained.
- CPU tests: parser 16/16, environment 9/9, hf format 6/6, t5 diagnostics 3/3,
  semantic repair 3/3; mock episode passes.
- **Next:** push, remote pull, rerun T5 with these safe caps, label
  `smoke_2026-12-19d` (same data/config otherwise). Check
  `choice_diagnostics` (decision counts, Y/N token counts,
  `choice_tokenization_equal`), `CONFIRM_REASON` entries for objectors,
  round-2 prompts (reason present; no prompt echo/stage labels), and
  `cap_hits_total`. If role compliance remains weak, SFT cold start (T14) is
  the next lever; do not raise caps.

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
| **T5 (10-problem smoke on 2080 Ti)** | **Blocked: rerun #4 content incomplete; step 1 66/100 cap hits; step 2 cap calibration stopped at 11/100 hits and 10.49 GiB VRAM; semantic repair steps 4/3/5 implemented (equal-token Y/N confirmation + reason, marker cleanup, clean history); rerun `smoke_2026-12-19d` pending; no more cap increases; SFT fallback** |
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
- `python tests/test_parser.py` → 16/16 pass; `python tests/test_environment.py`
  → 9/9 pass; `python tests/test_hf_policy_format.py` → 6/6 pass;
  `python tests/test_t5_diagnostics.py` → 3/3 pass;
  `python tests/test_semantic_repair.py` → 3/3 pass;
  `python scripts/run_mock_episode.py` → one mock C4 episode reaches consensus.
- Commit `d36026a` is the initial skeleton. Later local changes (scope
  confirmation + these handoff docs) are committed by the team.
- T2/T3 are Done (cluster access, model/download, data dedup; see `DEVLOG.md`).
- T5 real-model runs exist: `results/summary/t5_smoke_2026-12-17.json`
  (blocked, parse 0/10), `results/summary/t5_smoke_2026-12-18.json`
  (rerun #2, parse 0/10, tags not closed),
  `results/summary/t5_smoke_2026-12-18b.json` (rerun #3, plain mode,
  stage-valid 1/10, confirm fails),
  `results/summary/t5_smoke_2026-12-18c.json` (rerun #4, likelihood choice,
  stage-valid 10/10, consensus 0/10), and
  `results/summary/t5_smoke_2026-12-19a.json` (diagnostic, 66/100 cap hits,
  choice tokenization 1 vs 3 tokens),
  `results/summary/t5_smoke_2026-12-19b.json` (step-2 caps 512/256/512/768,
  22/100 cap hits, peak 8.72 GiB), and
  `results/summary/t5_smoke_2026-12-19c.json` (higher caps 768/512/768/768,
  11/100 cap hits, peak 10.49 GiB, all stages still hit); raw logs are in
  `results/raw/` on the cluster.
- **Not yet verified:** complete, meaningful C4 flow after the semantic repair
  (steps 4/3/5), post-repair cap hits, validated comparator, C2/C3 fork,
  Math-Verify evaluation, 7B baseline, SFT/RL.
- `src/hf_policy.py` (`HFCausalLMPolicy`) uses the chat template; the
  2026-12-18 rerun confirmed `chat_template=true`, but XML tags still failed.
  The new plain mode avoids tags.
- The default `WhitespaceTokenCounter` is a mock placeholder. For T5, use a
  tokenizer-based counter (snippet below); after 2026-12-18 the policy also
  reports exact input/output token counts to `Usage`.

## 4. T5 — 10-problem smoke test (background; current status in §0)

**2026-12-19 status:** T5 is **Blocked**; see §0 for the revised goal, repair
plan, and acceptance. The old stage-valid-only acceptance is superseded.

**Objective:** execute the C4 flow end to end with meaningful, complete content
at every stage. Correctness, consensus and cooperation gain are not T5 gates.
This is a plumbing/protocol-behavior test, not a research result.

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
