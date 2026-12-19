# DEVLOG

## 2026-12-20 — T5 semantic-repair run (2026-12-19d): consensus 10/10; message truncation and reason/round-2 quality still fail

- Slurm job `1137902` (`ai_gpu21`, 2080 Ti 11GB, FP16, commit `57b1ab7`, safe caps thinking 512 / message 256 / plan 512 / execute 768 / confirm_reason 128) completed 2026-12-20 00:26:02, 12:50 elapsed, no crash/OOM.
- 10/10 `parsed_ok`; **consensus 10/10** (9 one-round, 1 two-round). Choice repair worked: 22 calls, 20 ACCEPT / 2 OBJECTION; Y/N are equal 1-token candidates; mean ACCEPT -2.49 vs OBJECTION -4.06. The previous systemic OBJECTION bias is gone.
- Remaining blockers: message still hit the 256-token cap **12/22 calls across 9/10 episodes**; `CONFIRM_REASON` hit 1/2 calls; all other generated stages have zero cap hits. Total cap hits 13.
- The only two-round episode (#8) produced objection reasons for both roles, then both accepted. Reasons are prompt/system-text echoes, not specific objections, and one reason is truncated at 128 tokens. Round-2 message outputs likewise echo prompt-like text (`You are Model B ...`, `As an AI language model ...`), so round-2 content quality still fails step 5. Bracket control markers are absent from generated outputs, so step 3 label leakage appears fixed.
- Peak VRAM 10566 MiB (10.32 GiB of 11.26 GB; ~698 MiB free); torch allocated 6.64 GiB, reserved 10.13 GiB. `\boxed{}` 9/10.
- Metrics: wall 735.3s; tokens/s 23.72; total tokens 99,323 (input 81,883 + output 17,440); C_comm 7,283.
- Artifacts: `results/raw/smoke_2026-12-19d.json`, `results/summary/t5_smoke_2026-12-19d.json`, `results/summary/smoke_2026-12-19d.json`, `results/summary/t5_smoke_2026-12-19d.md`.
- T5 remains Blocked. Next: message length/truncation, specific objection reason generation, and round-2 echo; no blind cap increase given the low VRAM headroom; SFT cold start (T14) may be needed. T6/RL wait.
- Consistency note: `scripts/run_smoke.py` explicitly loads `configs/protocol.yaml` (safe caps 512/256/512/768) for this run. `src/config.py` `DEFAULT_CONFIG` still has the old 19c values 768/512/768 plus `confirm_reason`; this does not affect the T5 run but should be aligned separately.

## 2026-12-19 late — T5 semantic repair steps 4/3/5 implemented (not yet GPU-tested)

- Step 4 (confirmation): `confirm_choice_prompt_plain` now includes both initial thoughts, current messages, plan and previous feedback; confirmation choices are equal-token one-letter labels `Y`/`N`; `run_confirm` records `choice_labels`, `chosen_label`, `choice_tokenization_equal`, and collects both decisions before reasons. On OBJECTION, a separate reason is generated (`confirm_reason_prompt_plain`, stage `CONFIRM_REASON`, cap 128) and stored in the confirmation record.
- Step 3 (markers): plain prompts no longer contain `[STAGE]`, `[ROLE]`, `[ROUND]`, `[PROBLEM]`, `[PREVIOUS_ROUNDS]`, etc. `ProtocolRunner` passes stage/role/round to `MockPolicy` out-of-band via `set_call_context`; tag mode and marker parsing remain legacy-only.
- Step 5 (history): `_format_previous` returns only the previous plan and the decisions/reasons; `_format_messages` renders only current-round messages. Round-2 prompts receive the objection reason as natural-language feedback; old transcript copies are not re-injected.
- Config correction: restored safe 19b caps (thinking 512, message 256, plan 512, execute 768; confirm 30) and added `confirm_reason: 128` in configs/protocol.yaml and src/config.py. The 19c higher caps are not retained.
- CPU tests: parser 16/16, environment 9/9, hf format 6/6, t5 diagnostics 3/3, semantic repair 3/3; mock episode passes.
- Next: push, remote pull, rerun T5 with safe caps, label `smoke_2026-12-19d`; inspect choice tokenization/decisions, reason entries, round-2 prompt content and cap hits. T5 remains Blocked; T6/RL wait.

## 2026-12-19 late — Step 2 cap escalation stopped; round-2 echo / comparator first

- 19b (job 1136122; caps 512/256/512/768 = commit 9409e0a): cap hits 66→22/100; peak nvidia-smi 8.72 GiB; 8/10 episodes still hit.
- 19c (job 1136211; uncommitted higher caps 768/512/768/768): cap hits 22→11/100; peak 10.49 GiB of 11.26 GB; all four stages still hit at least once. Further cap increase risks OOM without fixing content.
- Round breakdown: 19b round-2 message/plan accounts for 17/22 cap hits; 19c round-2 for 8/11 (round-1: thinking 1, message 1, plan 0, execute 1). The round-2 outputs are largely prompt echo/label loops. All 10 episodes are forced into round 2 because 40/40 confirmation choices are biased OBJECTION (ACCEPT 1 token vs OBJECTION 3 tokens; per-token mean comparator).
- Decision: **stop raising caps**. Keep repo caps at 19b (9409e0a) and do not adopt 19c's higher values. Next: repair steps 3-5 (clean prompt/history/stage markers, restore confirmation context + objection reason, equal-token choice comparator) before reassessing caps; if role compliance remains weak, move SFT cold start (T14) earlier.
- T5 remains Blocked; T6/RL wait. This entry records the decision; no code changes in this step.

## 2026-12-19 — T5 cap-calibration run (2026-12-19c): cap hits 22→11, VRAM 10.49 GiB

- Raised the temporary diagnostic caps (uncommitted working tree on top of `9409e0a`) to thinking 768, message 512, plan 768, execute 768; confirm 30. No prompt/parser/comparator changes.
- Slurm job `1136211` (`ai_gpu21`, 2080 Ti 11GB, FP16) completed 2026-12-19 18:58:37, 20:04 elapsed, no crash/OOM.
- `parsed_ok 10/10`, consensus 0/10, all 2 rounds. Cap hits fell **22/100 → 11/100**, but 7/10 episodes still hit at least one cap: thinking 1/20, message 7/40, plan 2/20, execute 1/20. Finish reasons (length/stop): thinking 1/19, message 7/33, plan 2/18, execute 1/19. Every generated stage reached its cap at least once.
- Peak VRAM is now **10.49 GiB of 11.26 GB** (`nvidia-smi` 10746 MiB; torch allocated 5.46 GiB, reserved 10.30 GiB), leaving about 518 MiB. Further cap increases risk OOM.
- Choice diagnostics unchanged: 40/40 OBJECTION; mean ACCEPT -15.38 vs OBJECTION -9.17; tokenization still ACCEPT 1 token vs OBJECTION 3 tokens. `\boxed{}` 10/10.
- Metrics: wall 1161.3s; tokens/s 24.19; total tokens 154,297 (input 126,203 + output 28,094); C_comm 16,382.
- Artifacts: `results/raw/smoke_2026-12-19c.json`, `results/summary/t5_smoke_2026-12-19c.json`, `results/summary/smoke_2026-12-19c.json`, `results/summary/t5_smoke_2026-12-19c.md`.
- T5 remains Blocked. Step-2 cap calibration is not zero. Do not keep raising blindly given the VRAM headroom; next should be prompt/role cleanup (step 3), confirmation/comparator (step 4), round-2 echo (step 5), then reassess caps. T6/RL wait.

## 2026-12-19 — T5 cap-calibration run (2026-12-19b): cap hits 66→22, not zero

- Slurm job `1136122` (`sist_gpu53`, 2080 Ti 11GB, FP16, commit `9409e0a`, step-2 caps thinking 512 / message 256 / plan 512 / execute 768) completed 2026-12-19 18:29:31, 15:08 elapsed, no crash/OOM.
- 10/10 attempted; `parsed_ok 10/10`; consensus 0/10; all 2 rounds. Cap hits fell from 66/100 to **22/100**, but 8/10 episodes still hit at least one cap.
- Cap hits by stage: thinking 1/20, message 15/40, plan 6/20, execute 0/20. Finish reasons (length/stop): thinking 1/19, message 15/25, plan 6/14, execute 0/20. Max observed output tokens: thinking 512 (cap), message 256 (cap), plan 512 (cap), execute 699 (< 768).
- Choice diagnostics unchanged: 40/40 OBJECTION; mean ACCEPT -15.19 vs OBJECTION -9.38; tokenization still 1 token vs 3 tokens (step 4).
- Metrics: nvidia-smi peak 8928 MiB (8.72 GiB); wall 871.8s; tokens/s 28.73; total tokens 147,142 (input 122,095 + output 25,047); C_comm 14,487. `\boxed{}` 10/10.
- Artifacts: `results/raw/smoke_2026-12-19b.json`, `results/summary/t5_smoke_2026-12-19b.json`, `results/summary/smoke_2026-12-19b.json`, `results/summary/t5_smoke_2026-12-19b.md`.
- T5 remains Blocked. Step-2 diagnostic data recorded. Next: raise temporary caps again for zero hits (draft thinking 768, message 512, plan 768, execute 768), then calibrate downward; steps 3–5 still pending. T6/RL wait.

## 2026-12-19 — T5 repair step 2: temporary diagnostic caps raised

- Step-1 diagnostic (`smoke_2026-12-19a`, job `1135989`) confirmed truncation: 66/100 generated stage calls hit caps (thinking 12/20, message 30/40, plan 18/20, execute 6/20); all cap hits had `finish_reason=length`. Choice diagnostics: 40/40 OBJECTION, `ACCEPT` = 1 token vs `OBJECTION` = 3 tokens; per-token mean comparator is likely biased (step 4).
- Step 2 change: temporary diagnostic caps in `configs/protocol.yaml` and `src/config.py`: thinking 200→512, message 100→256, plan 150→512, execute 300→768; confirm remains 30 (not used by plain choice path). No prompt/parser/comparator changes.
- CPU tests updated for the new thinking cap and pass: parser 15/15, environment 9/9, hf format 6/6, diagnostics 3/3; mock episode passes. No prompt/parser/comparator changes.
- Next: remote pull, then rerun T5 with the same prompts but these caps, label `smoke_2026-12-19b`; inspect `cap_hits_total` / `cap_hits_by_stage` / `finish_reason_by_stage`. If still cap hits, raise again; if zero, calibrate downward, then proceed to step 3 (prompt cleanup). T5 remains Blocked; T6/RL wait.

## 2026-12-19 — T5 diagnostic rerun completed: truncation + choice tokenization bias confirmed

- Slurm job `1135989` (`sist_gpu67`, 2080 Ti 11GB, FP16, commit `452530b`, instrumentation only, label `smoke_2026-12-19a`) completed 2026-12-19 17:50:21, 9:42 elapsed, no crash/OOM.
- `parsed_ok 10/10` (non-empty only), consensus 0/10, all 2 rounds. The stage-valid metric is misleading: all 10 episodes hit at least one cap.
- Cap hits: **66/100 generated stage calls** — thinking 12/20, message 30/40, plan 18/20, execute 6/20. Finish reasons by stage (length/stop): thinking 12/8, message 30/10, plan 18/2, execute 6/14. Caps were unchanged: thinking 200, message 100, plan 150, execute 300.
- Choice diagnostics: 40/40 confirmation calls chose `OBJECTION`; mean log-probability `ACCEPT` -15.87 vs `OBJECTION` -9.61. Tokenization is unequal: `ACCEPT` = 1 token, `OBJECTION` = 3 tokens (`OBJ`/`E`/`CTION`). Summed log-probability would favour `ACCEPT` (-15.87 vs about -28.82), so the per-token mean comparison is likely biased by the 1-vs-3 tokenization.
- Raw evidence: first message ends mid-sentence (`... rewrite the eq`); round-2 messages begin with `[ round 1 confirmations]` and copied content; confirmation choices still omit peer thoughts/messages/history and no objection reason is generated.
- Metrics: peak nvidia-smi 7610 MiB (7.43 GiB); wall 531.2s; tokens/s 27.84; total tokens 98,452; C_comm 6,302.
- Artifacts: `results/raw/smoke_2026-12-19a.json`, `results/summary/t5_smoke_2026-12-19a.json`, `results/summary/smoke_2026-12-19a.json`, `results/summary/t5_smoke_2026-12-19a.md`.
- T5 remains Blocked. Step 1 diagnostic data is recorded; no caps/prompts were changed. Next repair steps in HANDOFF §0: calibrate caps, remove model-visible stage markers, restore confirmation context + objection reason, validate the choice comparator, fix round-2 echo, then rerun. T6 and RL wait.

## 2026-12-19 — T5 diagnostic rerun blocked by CUDA failures on GPU nodes

- Diagnostic job `1135962` (1x 2080 Ti, same config, label `smoke_2026-12-19a`) was scheduled on `sist_gpu58` at 17:33:36 and failed after 22s with `RuntimeError: CUDA is not available; this T5 smoke must run on the 2080 Ti allocation`. No `smoke_2026-12-19a` output was written.
- Probe job `1135982` on `sist_gpu58` (no exclusion) completed immediately and reported `cuda_available False`. `sist_gpu58` is unusable for CUDA, like `sist_gpu60`.
- Resubmitted the same diagnostic as job `1135989`, excluding both `sist_gpu60` and `sist_gpu58`; it is currently `RUNNING` on `sist_gpu67`. T5 remains Blocked; T6/RL wait.

## 2026-12-19 — T5 repair step 1: instrumentation only (no behavior change)

- Implemented instrumentation for the T5 repair plan:
  - `HFCausalLMPolicy.generate()` records `last_finish_reason` (`stop` / `length` / `other`), `last_hit_max_tokens`, `last_max_new_tokens` plus existing exact input/output tokens.
  - `choose()` records candidate token counts, token IDs and token strings.
  - `ProtocolRunner.raw_log` now stores `method` (`generate` / `choice_scoring`), `max_tokens`, `input_tokens`, `output_tokens`, `finish_reason`, `hit_max_tokens`; choice entries also record labels, scores and tokenizations.
  - `run_smoke.py` summary adds cap-hit / finish-reason summaries and `choice_diagnostics`.
- No prompt, token-cap, parser or decoding changes. T5 remains Blocked.
- Existing 2026-12-18c data (new aggregate over old `choice_scores` only): 40 calls, all OBJECTION; mean ACCEPT -15.868, mean OBJECTION -9.608, mean gap -6.260. Tokenization was not recorded in that run.
- CPU tests: parser 15/15, environment 9/9, hf format 6/6, new diagnostics tests 3/3; mock episode passes.
- Next: remote pull and run diagnostic T5 with the same config/label `smoke_2026-12-19a`, then inspect cap hits, finish reasons and choice tokenization before deciding cap/prompt changes.

## 2026-12-19 — T5 reverted to Blocked after human review; repair plan

- Rerun #4 (`32b6c0d`, job `1130592`) reached stage-valid 10/10 (non-empty / choice-valid), consensus 0/10; all 40 confirmation choices were OBJECTION (mean log-prob ACCEPT -15.87 vs OBJECTION -9.61); `\boxed{}` 7/10; no OOM. T5 had been moved to Done on the stage-valid criterion.
- Human review: stage-valid only checks non-empty. Thinking/message/plan are truncated; messages sometimes contain misread/fabricated errors; outputs include stage/round labels such as `[round 1]`; the confirmation choice prompt lacks peer thinking, messages and history and generates no objection reason; round 2 is often prompt echo/history contamination. The all-OBJECTION choice result also looks systematically biased and needs validation.
- T5 **reverted to Blocked**. Revised T5 goal: every episode must execute the complete C4 flow (thinking → exchange → plan → simultaneous confirmation → round 2 when needed → execution) with meaningful, complete content at every stage; correctness, consensus and cooperation gain are **not** T5 gates.
- Repair plan recorded in `HANDOFF.md` §0: instrument finish_reason/token caps; raise/calibrate caps; remove model-visible stage markers and machine history labels; restore confirmation context and generate a specific objection reason; validate choice scoring; fix round-2 echo; define content rubric; rerun with fresh labels. T6/RL wait.
- No code fixes in this step; this entry records the status/plan change.

## 2026-12-18 — T5 rerun #4: stage-valid 10/10; consensus 0/10 (all OBJECTION)

- Slurm job `1130592` (`ai_gpu24`, 2080 Ti 11GB, FP16, commit `25a881a`, `output_format=plain`, `confirmation_method=choice_scoring`, `chat_template=true`) completed 2026-12-18 17:20:50, 11:00 elapsed, no crash/OOM; model load 19.6s.
- 10/10 attempted; `parsed_ok 10/10`; stage-valid rate 100%; consensus 0/10; all 10 ran 2 rounds. No stage-format failures.
- Choice scoring selected `OBJECTION` in all 40 confirmation calls; mean log-probability -15.87 for `ACCEPT` vs -9.61 for `OBJECTION`. Consensus remains unresolved.
- Answer `\boxed{}` coverage is 7/10 (diagnostic; not a T5 gate).
- Peak VRAM: nvidia-smi 7610 MiB (7.43 GiB); torch allocated 4.31 GiB, reserved 7.24 GiB. Wall time 621.4s; tokens/s 23.80; total tokens 98,452 (input 83,661 + output 14,791); C_comm 6,302.
- Artifacts: `results/raw/smoke_2026-12-18c.json`, `results/summary/t5_smoke_2026-12-18c.json`, `results/summary/smoke_2026-12-18c.json`, `results/summary/t5_smoke_2026-12-18c.md`.
- T5 stage-valid acceptance is met and T5 is moved to Done in TASKS. Consensus 0/10 remains a C4 issue: per HANDOFF, next step is SFT cold start / stronger prompts, not more parser tweaks. T6 and RL wait for that decision.

## 2026-12-18 — T5 rerun #3: plain mode fixes non-confirm; confirmation via likelihood choice

**Finding**

- Rerun #3 (job `1130454`, 2080 Ti 11GB, FP16, commit `44bbe07`, `output_format=plain`, `chat_template=true`): 10/10 no OOM; `parsed_ok 1/10`; consensus 1/10; 9 episodes 2 rounds, #10 1 round.
- Non-confirm stages are valid: thinking 20/20, message 38/38, plan 19/19, answer 20/20 attempts. Only **confirm** fails: 70/74 attempts invalid; outputs are prompt echoes/fragments (`[STative: None]`, repeated `[round: 1]`, `(none)`), not ACCEPT/OBJECTION. Answer `\boxed{}` coverage is 7/10; the sole stage-valid episode #10 lacks a boxed answer.
- So plain mode removed the tag problem; confirmation is the remaining blocker. The long free-form confirm prompt was too brittle for a 1.5B model; parsing exact text is the wrong interface.

**Change (local, awaiting push + rerun)**

- `HFCausalLMPolicy.choose(prompt, choices)`: computes the mean log-probability of `ACCEPT` vs `OBJECTION` continuations and returns the better index; records `last_choice_scores`, `last_input_tokens`, `last_output_tokens`. No free-form confirmation output or parsing.
- `src/prompts.py`: `confirm_choice_prompt_plain` — a short prompt with plan + own initial thought and a binary question.
- `src/environment.py`: `run_confirm` in plain mode uses `policy.choose()` when available (records choice scores in `raw_log`); mock/tag mode falls back to generation.
- `scripts/run_smoke.py`: meta records `confirmation_method`.
- Tests: 2 choice-confirmation tests added; parser 15/15, environment 9/9, format/prefix 5/5.

**Next**

- Commit/push; remote agent pulls and reruns T5 with plain labels `smoke_2026-12-18c` (command in `HANDOFF.md` §0).
- T5 gate: stage-valid rate ≥90% (non-confirm non-empty; confirm always valid via choose); report consensus and `\boxed{}` coverage separately. Do not require boxed as a T5 gate; T6 evaluation will need an answer-extraction fallback.
- If consensus is still 0 or messages/plans remain full solutions, next step is SFT cold start / stronger prompts, not more parser tweaks.

## 2026-12-18 — T5 rerun #3 blocked: plain-mode stage-valid 1/10; confirm format is the blocker

- Slurm job `1130454` (`sist_gpu58`, 2080 Ti 11GB, FP16, commit `44bbe07`, `output_format=plain`, `chat_template=true`) completed 2026-12-18 16:36:15, 10:21 elapsed, no crash/OOM; model load 18.5s.
- 10/10 attempted; runner `parsed_ok 1/10`; stage-valid rate 10%; consensus 1/10; 9 episodes used 2 rounds, episode #10 used 1 round.
- Non-confirmation stages are now valid: thinking 20/20, message 38/38, plan 19/19, answer 20/20 attempts parsed. Only `confirm` fails: 70/74 attempts invalid; outputs are fragments/prompt echoes such as `[STative: None]`, repeated `[round: 1]`, and `(none)` instead of `ACCEPT` / `OBJECTION: ...`.
- Answer `\boxed{}` coverage is 7/10; the only stage-valid episode (#10) lacks a boxed answer, so a strict all-stage + boxed test would be 0/10.
- Peak VRAM: nvidia-smi 10694 MiB (10.44 GiB); torch allocated 4.51 GiB, reserved 10.25 GiB. Wall time 578.8s; tokens/s 28.13; total tokens 168,583 (input 152,301 + output 16,282); C_comm 7,770.
- Artifacts: `results/raw/smoke_2026-12-18b.json`, `results/summary/t5_smoke_2026-12-18b.json`, `results/summary/smoke_2026-12-18b.json`, `results/summary/t5_smoke_2026-12-18b.md`.
- T5 remains Blocked. T6 and RL wait. Next fix: a dedicated binary confirmation prompt (optionally a forced ACCEPT/OBJECTION prefix or higher confirm token cap), plus an answer-boxed check; SFT cold start if that still fails. Rerun T5 after the fix.

## 2026-12-18 — T5 rerun #2 diagnosis: switch to plain-text stage output

**Finding**

- Rerun #2 (job `1130234`, 2080 Ti 11GB, FP16, commit `1b0a083`, `chat_template=true`, `force_tag_prefix=true`): 10/10 no OOM; `parsed_ok 0/10`; `consensus 0/10`; 2 rounds each. `thinking` parsed 0/10.
- The model now starts the expected `<thinking>` opening tag (prefix works), but writes a complete solution and never closes the tag within the 200-token cap. `message`/`plan`/`confirm` often repeat tags, return only `<message> <message>`, or degenerate into `\end{block}` / tag loops; confirm is often not ACCEPT/OBJECTION. So strict XML-tag following is not robust for a 1.5B model.
- Design fix: the environment already calls the model separately per stage, so stage boundaries are enforced by the harness; XML tags are redundant. Use plain-text stage outputs.

**Change (local, awaiting push + rerun)**

- `protocol.output_format: plain` default (`configs/protocol.yaml`, `src/config.py`); legacy tag mode remains selectable via `run_smoke.py --output-format tag` for diagnostics.
- `src/prompts.py`: plain prompts for all stages: thinking/message short plain text; plan asks Method / Key conditions / Steps headings; confirm asks exactly `ACCEPT` or `OBJECTION: one specific reason`; execute asks a plain solution with `\boxed{}`.
- `src/parser.py`: `parse_plain_stage` (non-empty stage content; confirm validated; tolerates leftover old tags).
- `src/environment.py`: chooses plain/tag prompts, parser, reminders; tag prefix only in tag mode.
- `src/hf_policy.py`: system prompt no longer says "XML-like tagged block"; generic format-following prompt. Chat template unchanged.
- `src/mock_policy.py`: `plain=True` mock outputs; `scripts/run_smoke.py`: `--output-format` and meta `output_format`.
- Tests: parser 15/15, environment 7/7, format/prefix 5/5; plain mock episode works.

**Next**

- Commit/push; remote agent pulls and reruns T5 with plain labels `smoke_2026-12-18b` (command in `HANDOFF.md` §0).
- Acceptance: stage-valid rate ≥90% (thinking/message/plan non-empty; confirm valid ACCEPT/OBJECTION; answer non-empty/boxed); report consensus. If consensus is 0, T6 still waits for a confirmation-format fix.
- Fallback if still low: SFT cold start / dedicated binary confirmation prompt.

## 2026-12-18 — T5 rerun blocked: chat template + tag prefix still parse 0/10

- Slurm job `1130234` (`sist_gpu53`, 2080 Ti 11GB, FP16, commit `1b0a083`) completed 2026-12-18 15:57:50 with exit 0, 12:48 elapsed, no crash/OOM; model load 19.9s.
- `chat_template=true` and `force_tag_prefix=true` were active. 10/10 attempted; `parsed_ok 0/10`; consensus 0/10; all 10 ran 2 rounds.
- Peak VRAM: nvidia-smi 6742 MiB (6.58 GiB); torch allocated 3.55 GiB, reserved 6.39 GiB. Wall time 720.8s; tokens/s 28.79; total tokens 100,485 (input 79,729 + output 20,756); C_comm 9,828.
- Failure: the model now starts the requested opening tag, but writes a full solution and does not close `<thinking>` within the 200-token stage cap. `thinking` parsed 0/10 (0/40 attempts); message failed 58/74 attempts, plan 26/37, confirm 65/74, answer 15/30. Missing-tag per episode is in `results/summary/t5_smoke_2026-12-18.md`. No exceptions/OOM.
- Artifacts: `results/raw/smoke_2026-12-18.json`, `results/summary/t5_smoke_2026-12-18.json`, `results/summary/smoke_2026-12-18.json`, `results/summary/t5_smoke_2026-12-18.md`.
- T5 remains Blocked. T6 and RL wait. Next fix options: exact few-shot format examples, simpler prompts / higher per-stage token caps, or SFT cold start; rerun T5 after the fix.

## 2026-12-18 — T5 rerun queued; 2080 Ti probe

- Rerun job `1130234` (CS172, 1x 2080 Ti, 4 CPUs / 16GB / 1h, excluding `sist_gpu60`, chat-template fix `1b0a083`) is submitted and `PENDING`. Outputs are labeled `smoke_2026-12-18` / `t5_smoke_2026-12-18`.
- Probe job `1130245` (same partition, 1x 2080 Ti, **no** exclusion) was scheduled immediately on `sist_gpu60` at 15:31:25 and completed in 3s. It reported `cuda_available False` with `CUDA initialization: CUDA unknown error`; logs are `results/raw/t5_gpu_probe_1130245.log` and `.err`.
- Diagnosis: the scheduler is not stuck; a 2080 Ti was available, but it was the unusable `sist_gpu60`. All healthy 2080 Ti nodes have all GPUs allocated, so T5 has no eligible node and waits. T5's exclusion of `sist_gpu60` is correct. T6 and RL still wait.

## 2026-12-18 — T5 diagnosis: chat template missing; fix applied

**Finding**

- T5 job `1128116` (`sist_gpu69`, 2080 Ti 11GB, FP16): 10/10 ran without OOM; `parsed_ok 0/10`; consensus 0/10; 2 rounds each; message/plan never parsed. Raw outputs begin with `[PROBLEM]` and are full natural-language solutions, not tagged blocks.
- Root cause: `HFCausalLMPolicy.generate()` fed the raw protocol prompt to the tokenizer / `model.generate` without `tokenizer.apply_chat_template`. Qwen2.5-Math-1.5B-Instruct is an instruction/chat model; raw continuation mode does not follow the tag format. Not a parser/protocol bug.

**Fix (awaiting push + remote rerun)**

- `src/hf_policy.py`: default `use_chat_template=True`; system+user messages rendered with `tokenizer.apply_chat_template(..., add_generation_prompt=True)`; `DEFAULT_SYSTEM_PROMPT`; optional `prefix=` appended to the assistant turn; record exact `last_input_tokens` / `last_output_tokens`.
- `src/environment.py`: `ProtocolRunner` passes the expected opening-tag prefix (e.g. `<thinking>`) to the policy; `Usage` uses policy-reported token counts when available. New `protocol.force_tag_prefix: true` in `configs/protocol.yaml` / `src/config.py`.
- `src/prompts.py`: clearer `format_reminder`.
- `scripts/run_smoke.py`: `--no-chat-template` / `--no-tag-prefix` diagnostic switches; meta records `chat_template`, `system_prompt`, `force_tag_prefix`, `policy_class`.
- Tests: `tests/test_hf_policy_format.py` added; parser 11/11, environment 5/5, format/prefix 5/5; mock episode still works.
- No protocol, reward, or experiment-design change.

**Next**

- Commit/push; remote agent pulls and reruns T5 with `smoke_2026-12-18` labels (command in `HANDOFF.md` §0). T6/RL wait for parse ≥90%.
- If parse is still <90% after chat template + prefix: add exact few-shot format examples / simplify prompts or raise per-stage token cap / SFT cold start.

## 2026-12-18 — T5 blocked: 10-problem smoke parse rate 0%

**Run**
- Commit: cdb7f8f (T5 runner and docs were uncommitted at run time; run used the working tree).
- GPU: RTX 2080 Ti 11GB (`sist_gpu69`, 11264 MiB, driver 615.71.09); dtype: float16; model: Qwen/Qwen2.5-Math-1.5B-Instruct.
- Command: Slurm job `1128116` (2026-12-17 21:53:55–22:30:24): `python scripts/run_smoke.py --model-path models/Qwen2.5-Math-1.5B-Instruct --dtype float16 --num-problems 10 --max-level 2 --output results/raw/smoke_2026-12-17.json --summary results/summary/t5_smoke_2026-12-17.json`.
- Config: configs/protocol.yaml (seed=0, max_rounds=2, parse_retries=1, temperature=0.7, top_p=0.95).
- Problems: 10 from [data/processed/math500_test.jsonl](data/processed/math500_test.jsonl), first 10 level 1-2 rows sorted by id (all Algebra); selected IDs are in the raw JSON.
- Summary: [results/summary/t5_smoke_2026-12-17.json](results/summary/t5_smoke_2026-12-17.json)
- Raw: [results/raw/smoke_2026-12-17.json](results/raw/smoke_2026-12-17.json)

**Result**
- 10/10 attempted; no crash/OOM: yes. Slurm job completed with exit 0 on `sist_gpu69` (36:59 elapsed, 24.6 s model load).
- parsed_ok: 0/10 (parse rate 0%)
- consensus: 0/10; rounds: 2 for all 10
- peak VRAM: nvidia-smi 7234 MiB (7.06 GiB); torch peak allocated 3.42 GiB, reserved 6.87 GiB.
- wall time: 2164.1 s total episode time (mean 216.4 s/problem, range 193.9–230.8 s); tokens/s: 15.88 overall (15.90 mean per problem).
- total tokens: 93,263 (input 58,888 + output 34,375); C_comm: 16,098.
- failures: all 10 episodes failed at least one required tag. Failed attempts by tag: thinking 39, message 80, plan 40, confirm 72, answer 36 (attempt counts include the one parse retry); message and plan never parsed. Raw outputs are natural-language solutions/continuations, not the required tagged blocks. No exceptions or OOM.

**Next**
- T6 50–100 problem pilot (if parse ≥90%); otherwise fix: first investigate the prompt/chat-template mismatch and format compliance; no prompt, parser, or protocol changes were made in T5. Rerun T5 after a format fix; T6 and RL must wait. T5 is marked Blocked in TASKS.

## 2026-12-17 — T5 started: 10-problem smoke runner

**Reason**

- T5 has no runnable smoke entry point: `scripts/run_smoke.py` does not exist. The HANDOFF snippet must be wrapped in a reproducible runner that records the required per-problem metrics and raw output.
- No protocol, prompt, parser, reward, or experiment-design change. The runner calls the existing `HFCausalLMPolicy` and `ProtocolRunner` unchanged.

**Preflight**

- T2/T3 Done; `data/processed/math500_test.jsonl` has 500 rows (133 at levels 1-2); model and `si252` environment are present and importable.
- GPU: only idle 2080 Ti is `sist_gpu60`, but PyTorch CUDA initialization fails there for both cu118 and cu121 and for GPU0/GPU1. Other 2080 Ti nodes are fully allocated. T5 will queue for a healthy 2080 Ti and exclude `sist_gpu60`.

**Plan**

- Add `scripts/run_smoke.py`: select the first 10 MATH-500 rows with `level <= 2` (sorted by id), run C4 with `dtype="float16"`, tokenizer-based counter, and log per-question wall time, input/output tokens, tokens/s, torch peak allocation, nvidia-smi sampled peak, parsed_ok / failed-stage attempts, consensus, rounds, answers and raw_log.
- Write the raw JSON to `results/raw/smoke_2026-12-17.json` and the aggregate summary to `results/summary/t5_smoke_2026-12-17.json`.
- Submit one Slurm job to one healthy 2080 Ti, excluding `sist_gpu60`; if no GPU is free the job remains pending. Do not start RL.

**Runner / queue status**

- Added `scripts/run_smoke.py`; `py_compile` and `--dry-run` passed. The selected 10 rows are those 10 level 1-2 entries sorted by id (currently all Algebra); a helper test for the summary/error path also passed.
- Submitted job `1128116` at 21:52 to `CS172`: 1x 2080 Ti, 4 CPUs, 16GB, 1h, excluding `sist_gpu60`. It was pending initially, then ran on `sist_gpu69` from 21:53:55 to 22:30:24. Final outcome is recorded in the 2026-12-18 blocked entry above.

## 2026-12-17 — T3 closed: data prep and dedup

**Result**

- Slurm job `1128080` on `sist_gpu60`, 23s elapsed, 4 CPUs / 16GB. The `CS172` GPU partition requires a positive GPU request, and the account is not in the `cpu` partition allow-list; therefore the job took a 1-GPU allocation but is CPU-only (`CUDA_VISIBLE_DEVICES=""`, no torch/CUDA import). The first CPU-only submission (`1128062`, no GPU) was rejected by Slurm with `GPU partitions require a positive GPU request; CPU-only jobs must use cpu`, then canceled. Data processing did not run on the login node.
- DeepScaleR: 40,315 rows read; 40,309 valid; 6 rows dropped for a missing/blank answer; 3 exact duplicates of MATH-500 removed; 1,237 internal exact duplicates removed; 39,069 exact-dedup survivors. Seed-0 sample: 5,000 candidates.
- MATH-500: 500 rows, no internal exact duplicates, test set not modified.
- Near duplicates (character 5-gram Jaccard > 0.8): 5 removed against MATH-500, 22 removed internally from the 5,000 candidates. Final training candidate pool: 4,973.
- Validation: both output JSONL files reloaded with the expected row counts (500 and 4,973), unique IDs, and all required fields. A synthetic-fixture smoke test also passed.
- Outputs: `data/processed/math500_test.jsonl` (SHA-256 `6552cecd...`, 500 rows), `data/processed/deepscaler_train_pool.jsonl` (SHA-256 `8b5c0332...`, 4,973 rows), `data/processed/data_manifest.json`, and `results/summary/t3_data_stats.json`.

**Not in T3**

- No final 10/100/300 evaluation subsets, no model-based 20%-60% difficulty filtering, no Math-Verify scoring, no T5 smoke test, no RL.
- Near-duplicate checks were scoped to the 5,000-candidate pool; full 40k near-dedup was not run because only the candidate pool is used for training.

**Next**

- T5 is unblocked. Do not start RL.

## 2026-12-17 — T3 started: data prep and dedup

**Reason**

- T2 is closed; T3 is the next card and T5 must wait for T3. The data pipeline and dedup artifacts do not yet exist: `scripts/prepare_data.py` is absent. This entry records the reason for adding that script before writing it.
- No protocol, prompt, parser, or experiment-design change. This entry only prepares the data artifacts.

**Plan**

- Download `agentica-org/DeepScaleR-Preview-Dataset` rev `b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29` (`deepscaler.json`, 21.5MB, ~40k rows; fields `problem`, `solution`, `answer`). Reuse the T2 MATH-500 `test.jsonl` (500 rows).
- Normalize problem text: NFKC, lowercase, remove `$` and LaTeX spacing tokens, collapse whitespace. Use normalized problem text only for dedup.
- Dedup: exact SHA-256 after normalization; character 5-gram Jaccard >0.8 for near duplicates. Remove training rows that are duplicates of MATH-500, and internal duplicates. Never alter the MATH-500 test set.
- Run exact dedup over the full DeepScaleR pool, then take a deterministic seed-0 candidate sample of 5,000 problems for the course (Project_Guide recommends 2k-5k). Run near-duplicate checks against MATH-500 and internally on that candidate pool.
- Outputs: `data/processed/math500_test.jsonl`, `data/processed/deepscaler_train_pool.jsonl`, `data/processed/data_manifest.json`, `results/summary/t3_data_stats.json`.
- Not in T3: final 10/100/300 evaluation subsets, model-based 20%-60% difficulty filtering, Math-Verify scoring, T5, RL.
- Run the data job on a Slurm compute node, not on the login node.

## 2026-12-17 — T2 closed: school cluster access + download test

**Provider / budget**

- Provider: school cluster. Budget rule confirmed by user: use the school cluster by default; only rent a paid cloud GPU for heavy jobs (GRPO/RL training) if the school cluster OOMs. No paid cloud was used in T2.
- Storage: 100GB `$HOME`; model 2.9GB, MATH-500 0.45MB.

**Environment**

- New env: `/public/home/CS172/xujq2024-cs172/.conda/envs/si252`, cloned from `cs172` in the same envs directory; `cs172` was not modified. Size 6.1GB.
- Added: transformers 4.44.2, accelerate 0.34.2, huggingface_hub 0.36.2, tokenizers 0.19.1, safetensors 0.8.0. Existing: Python 3.12.16, torch 2.5.1+cu121, PyYAML 6.0.3.
- `hf` / `huggingface-cli` available.
- Use `HF_HOME=/public/home/CS172/xujq2024-cs172/RL_Course_Project-Model/models/.hf_cache` (or another writable cache); `~/.cache/huggingface` is not writable in this session.
- Compute nodes cannot reach hf-mirror.com (curl timed out); downloads ran on the login node into the shared workspace.

**GPU / Slurm**

- `srun --account=xujq2024-cs172 --partition=CS172 --nodelist=ai_gpu24 --gres=gpu:NVIDIAGeForceRTX2080Ti:1 --ntasks=1 --cpus-per-task=4 --mem=16G --time=00:10:00 ...` (job 1128026).
- 1x NVIDIA GeForce RTX 2080 Ti, 11264 MiB, driver 615.71.09; `torch 2.5.1+cu121` CUDA available; FP16 matmul passed. Seed: N/A (no generation).
- Caveat: on `sist_gpu60`, `nvidia-smi` sees the 2080 Ti but both `cs172` and `si252` PyTorch report `CUDA initialization: CUDA unknown error` with `CUDA_VISIBLE_DEVICES=0` (jobs 1128000/1128024). Avoid `sist_gpu60` for T5 until rechecked. Successful 2080 Ti checks were on `ai_gpu24` (si252) and `sist_gpu58` (cs172).

**Download test**

- MATH-500: `HF_ENDPOINT=https://hf-mirror.com HF_HOME=... hf download HuggingFaceH4/MATH-500 test.jsonl --repo-type dataset --local-dir data/MATH-500 --revision 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`; 500 lines, 446,564 bytes; local SHA256 `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132`.
- Model: `hf download` initially failed with `429 Too Many Requests` on the mirror API (`10000 API requests per 5 minutes` quota). Fallback: downloaded the 10 files via `https://hf-mirror.com/Qwen/Qwen2.5-Math-1.5B-Instruct/resolve/aafeb0fc6f22cbf0eaeed126eff8be45b0360a35/<file>` (start 20:41:39, finish 20:53:31).
- Model revision `aafeb0fc6f22cbf0eaeed126eff8be45b0360a35`; `model.safetensors` 3,087,467,144 bytes, SHA256 `08faf1e950173bb44c11d26df28c55da7237dc55c77dbc1cbae4a5d7584540d9`, matching the mirror LFS hash. The revision is pinned in `configs/models.yaml` (`main.revision`).
- Offline `AutoConfig` / `AutoTokenizer` load and safetensors header (338 tensors) passed. ModelScope also exposes the same file size/SHA256 as a fallback.
- Raw logs: `results/raw/t2_*.log` (git-ignored).

**Result / acceptance**

- Login, small-dataset download, and budget confirmation: met. T2 moved to Done in TASKS.
- Not run: 10-problem C4 smoke, VRAM/tokens/s measurements (T5); data prep/dedup (T3).

**Next**

- Wait for T3; then T5. Do not start RL.

## 2026-12-17 — Scope confirmed; T1 closed

**Scope**

- Project scope confirmed: proceed with the existing settings — main experiment uses two instances of the same base model (shared LoRA), heterogeneous models are an ablation, and the network is two-node. No change to the experiment matrix.

**T1 closed**

- Repository initialized; `d36026a feat: scaffold the confirmed shared-plan (C4) protocol` is committed and `origin/main` is present; working tree clean at the time of this entry.
- Protocol spec v0 in `docs/protocol.md`; CPU/mock skeleton verified (T4 Done).
- T1 moved to Done in `TASKS.md`.
- Added `AGENTS.md`, `HANDOFF.md`, and `CLUSTER.md` for the remote cluster agent; README links them. First remote task: T5 (10-problem smoke on one 2080 Ti 11GB, FP16).

**Still open**

- Cloud GPU budget cap and provider (T2, still Doing).
- HF mirror/ModelScope download test (T2).
- Data download/dedup for MATH-500 + DeepScaleR (T3, TODO).
- Real-model format/parse rate; 7B quantization; heterogeneous model choice.

**Next (12/17)**

- Test HF mirror/ModelScope; download MATH-500 + DeepScaleR subset.
- Decide cloud GPU provider and budget cap; prepare the 12/18 smoke test.

## 2026-12-16 — Repository skeleton created

**Done**

- Created the repository skeleton: `README.md`, `TASKS.md`, `DEVLOG.md`, `docs/protocol.md`, `src/`, `tests/`, `configs/`, `scripts/`, `results/`.
- Implemented the C4 protocol runner with a `MockPolicy`:
  - independent thinking → exchange → plan → simultaneous confirmation → execution;
  - max two rounds; timeout falls back to the latest plan and marks `consensus=False`;
  - writer rotation by `(problem_index + round) % 2`;
  - token accounting (`input`, `output`, `total`, `C_comm`) and raw-output logging.
- Implemented parser helpers: tag extraction, `parse_confirmation`, `extract_boxed` (nested braces), `normalize_answer`.
- Added the proposal reward and an `ExactMatchVerifier` placeholder.
- Added optional `HFCausalLMPolicy` wrapper (not tested locally; test on the cloud GPU).
- Added `scripts/download_models.sh`, `scripts/download_data.sh`.
- Added CPU tests and a mock smoke script.

**Verified locally**

- `python tests/test_parser.py` — 11/11 pass.
- `python tests/test_environment.py` — 5/5 pass.
- `python scripts/run_mock_episode.py` — one C4 episode, consensus in 1 round, both answers correct, `parsed_ok=True`.
- Mock episode accounting (whitespace placeholder, not a real tokenizer): total 1280 tokens, `C_comm=88`, reward `0.978`.

**Decisions**

1. **Visibility** follows the proposal: initial thinking is private only during the independent phase; at the exchange stage each model sees the peer's initial derivation. The executor sees only the problem + final plan.
2. The skeleton implements **C4**; C2/C3 fork is T8.
3. `C_comm` = generated tokens of messages + plans + confirmations. Re-reading is counted in total compute, not `C_comm`.
4. Max two rounds; simultaneous confirmation; timeout executes the latest plan and is counted as no-consensus.
5. Writer rotation: `roles[(problem_index + round) % 2]`.
6. `WhitespaceTokenCounter` is a placeholder; real runs must use the model tokenizer.
7. No API; downloads use `HF_ENDPOINT=https://hf-mirror.com` or ModelScope.

**Open questions**

- Cloud GPU budget cap (assumed ¥300–600; minimum ¥150).
- ~~TA answer on homogeneous main + heterogeneous ablation and two-node scope.~~ **Resolved 2026-12-17: proceed with existing settings.**
- Cloud provider; heterogeneous model choice.
- Real-model format/parse rate on the first 50–100 problems.
- 7B baseline quantization/vLLM setup on the chosen GPU.

**Next**

- P1: send TA message (T1) and commit the skeleton.
- P2: cloud GPU account + download test (T2), then smoke test (T5).
- P3: data download/prep/dedup (T3).
- After T5: run the first real-model 20-problem protocol test and compare parse rate.

**Commands**

```bash
python scripts/run_mock_episode.py
python tests/test_parser.py
python tests/test_environment.py
```
