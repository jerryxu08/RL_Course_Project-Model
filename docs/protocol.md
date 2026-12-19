# Protocol Spec (v0.2)

Status: 2026-12-18. Default output is now **plain text** (`output_format:
plain`); stage boundaries are enforced by separate model calls. This skeleton
implements the **C4** protocol (independent thinking → exchange → plan →
simultaneous confirmation → execution). The three-way fork for C2/C3/C4 is task
**T8** and will be built on top of the same building blocks.

## 1. Roles

| Role | Description |
|---|---|
| A, B | Two small-model instances. Main experiment: same base model, shared LoRA, different role prompts/seeds. Heterogeneous ablation: different base models. |
| Plan writer | One of A/B, rotating by problem index and round. Consolidates the round into one plan. |
| Executor | A frozen checkpoint. Sees only the original problem + final plan; never the derivations or messages. |
| Environment | State machine, parser, token accounting, logging, reward. |
| Trainer (later) | GRPO/RL updates to A/B's communication/plan/confirmation behavior. |

## 2. Visibility (important)

This follows the proposal's wording: “A、B 同时看到对方的推导，各发一条短消息”.

| Phase | What each model sees |
|---|---|
| Independent thinking | The problem and its own thinking only. This is the **only** phase where the two derivations are private. |
| Exchange | Own derivation, **peer's initial derivation**, and previous-round messages/plans/confirmations. Current-round messages are not shown to the other model until the plan/next round. |
| Plan | The rotating writer sees both derivations and both messages. |
| Confirmation | Each sees the plan, both derivations, and the messages. Current confirmations are submitted simultaneously and are not shown until both exist. |
| Execution | Executor sees only the problem and the final plan. |

The executor is the strict bottleneck: if the plan is incomplete, the executor
cannot recover the missing derivation.

## 3. Stages, outputs, limits

Since the 2026-12-18 T5 rerun, default `output_format` is **plain** (XML tags
were too brittle for the 1.5B model). Stage boundaries are enforced by
separate model calls; the model writes only the stage content.

| Stage | Plain output (default) | Limit (T5 diagnostic, 2026-12-19) | Content |
|---|---|---|---|
| Independent thinking | plain text | 512 tokens | Initial method + key intermediate conclusions; not a full solution |
| Exchange | plain text | 256 tokens | What was learned from the peer / what is doubted / evidence |
| Plan | plain text with `Method:` / `Key conditions:` / `Steps:` headings | 512 tokens | self-contained; no final numeric answer |
| Confirmation | full-context likelihood choice between equal-token letters `Y` (accept) and `N` (object) | — | Simultaneous decisions; if OBJECTION, a separate specific reason is generated |
| Objection reason | plain text | 128 tokens | Generated only after an OBJECTION; fed into round 2 |
| Execution | plain solution with `\boxed{...}` | 768 tokens | Uses only problem + final plan |

The 2026-12-19a diagnostic showed 66/100 generated stage calls hit the old caps
(thinking 12/20, message 30/40, plan 18/20, execute 6/20). Raising caps reduced
this to 22/100 (19b) then 11/100 (19c) while peak VRAM rose from 8.72 to
10.49 GiB, and every stage still hit once. Cap escalation is therefore
stopped; these limits are the safe 19b working caps, not a zero-hit target.
The remaining cap hits are mostly round-2 prompt echo.

**Semantic repair (2026-12-19 late, steps 4/3/5):**

- Plain prompts contain no `[STAGE]`, `[ROLE]`, `[ROUND]`, `[PREVIOUS_ROUNDS]`
  or other control markers; `MockPolicy` receives call context out-of-band.
- Confirmation sees the full protocol context (both initial thoughts, both
  messages, current plan, previous feedback) and the comparator uses
  equal-token, one-letter candidates `Y` (accept) / `N` (object) after
  `HFCausalLMPolicy.choose()`. This replaces the biased `ACCEPT` 1-token vs
  `OBJECTION` 3-token mean-log-prob comparison.
- If a role objects, `ProtocolRunner.run_confirm` generates a separate
  plain-text objection reason (stage `CONFIRM_REASON`, cap 128) after both
  decisions are collected. The reason is included in the next round's
  previous-plan feedback.
- History is natural language and reduced to the previous plan plus the
  decisions/reasons; the current round's messages are passed separately. Old
  transcript copies and marker labels are not re-injected.
- `MockPolicy` and tag mode still have the generation fallback (`ACCEPT` /
  `OBJECTION: reason`) for tests/legacy.

Legacy **tag mode** (`output_format: tag`, diagnostic only) uses
`<thinking>`, `<message>`, `<plan>`, `<confirm>`, `<answer>` blocks and the same
limits. The old tag prompts remain in `src/prompts.py`.

Additional rules:

- **Max 2 rounds.** If both accept after round 1, stop. Otherwise run round 2.
- **Timeout.** If round 2 still has an objection (or an invalid confirmation),
  each model executes the latest plan. The episode is marked
  `consensus=False` and is still counted in all results.
- **Writer rotation.** `writer = roles[(problem_index + round_index) % 2]`.
  This balances A/B across problems and rounds.
- **Submission rule.** The episode returns both answers. If the system must
  submit one answer, use a pre-registered rule (e.g., odd problem → A, even →
  B). Never pick the better answer after seeing it.
- **Parse failure.** Retry once (config `parse_retries`) by appending a format
  reminder; if it still fails, mark `parsed_ok=False`, count the missing
  content as empty, and log the raw output.

## 4. Parser

`src/parser.py`:

- `parse_plain_stage(text, expected_tag)` is the default for generated stages:
  it uses the reply as the stage content (tolerating leftover old-style tags),
  requires non-empty content, and validates confirmation as ACCEPT/OBJECTION.
  It also has a `confirm_reason` field for the reason generated after an
  OBJECTION. (In the default HFCausalLMPolicy path, the decision itself
  bypasses this parser via `choose()`; the parser path is the mock/tag
  fallback.)
- `parse_stage(text, expected_tag)` is the legacy tag parser: tags are
  case-insensitive, may span newlines, and the **last** occurrence wins.
- `parse_confirmation` normalizes to `accept`, `objection`, or `invalid`.
- `extract_boxed` handles nested braces (e.g., `\boxed{\frac{1}{2}}`).
- `normalize_answer` is a placeholder for the mock; real evaluation must use
  Math-Verify.

## 5. Token and cost accounting

- `C_comm` = **generated** tokens of messages + plans + confirmations +
  objection reasons. Private thinking and execution are not communication.
  Re-reading peer content is part of total compute, not `C_comm`.
- Total tokens = input + output tokens across every model call (thinking,
  exchange, plans, confirmations, execution), including retries.
- Initial config: `B_comm = 400`, `lambda_comm = 0.1`,
  `total_token_budget = 3000`. Calibrate after the pilot.
- Reward:

  \[
  R = \frac{\mathbf 1[y_A=y^\star]+\mathbf 1[y_B=y^\star]}{2}
  - \lambda \frac{C_{\mathrm{comm}}}{B_{\mathrm{comm}}}
  \]

- The total compute cap is a hard constraint/diagnostic (`total_budget_ok`);
  the reward itself only penalizes communication.
- **Important:** `WhitespaceTokenCounter` is a placeholder for the CPU mock.
  Real runs must plug in the model tokenizer; report both token counts and
  FLOPs approximations. The equal-budget baseline C1b uses the same budget.

## 6. Three-way fork (planned, T8)

Same problem, same A/B, same discussion record up to a plan version:

```
├─ C2: A and B each write/select their own plan -> each executes
├─ C3: give the shared plan version directly to both -> execute (no confirmation)
└─ C4: A and B simultaneously accept/object to the shared plan version -> execute
```

- **C3 − C2** = value of having one common plan.
- **C4 − C3** = value of independent confirmation / objection handling.
- **C4 − C1b** = full protocol vs. same-budget independent solving.
- Fork at the same plan version. Do not add extra rounds in C2/C3; C4's second
  round is part of the treatment. Log whether the second round was triggered.

## 7. MockPolicy

`src/mock_policy.py` emits stage-appropriate content. `plain=True` emits the
plain-text protocol; the default `plain=False` keeps legacy tagged outputs for
tests. `ProtocolRunner` supplies stage/role/round out-of-band via
`set_call_context`; marker parsing remains only as a legacy fallback for tag
prompts. It is **not** a math solver; it exists to test the protocol, parser,
token accounting and reward on a CPU. `accept_every_round=False` exercises the
timeout branch.

## 8. Real policy / next steps

- `src/hf_policy.py` is an optional Hugging Face wrapper (not imported by the
  CPU tests). It applies the tokenizer's chat template by default and records
  exact input/output token counts. In **tag mode only** it accepts an
  expected-tag `prefix` from `ProtocolRunner` (e.g. `<thinking>`); plain mode
  does not use a prefix.
- **2026-12-18 findings:** the first T5 run (0/10) bypassed the chat template
  (raw continuation). The second run enabled `chat_template=true` and
  `force_tag_prefix=true`: outputs started with the expected tag, but the 1.5B
  model wrote full solutions without closing tags (message/plan/confirm often
  malformed), so parse was still 0/10. Plain-text output became the default:
  `configs/protocol.yaml` has `output_format: plain`; system prompt is generic;
  `run_smoke.py --output-format {plain,tag}` can override. Rerun #3 with plain
  mode made thinking/message/plan/answer valid, but free-form confirmation
  still failed (70/74 invalid prompt echoes). The comparator previously compared
  per-token mean log-prob for `ACCEPT` (1 token) vs `OBJECTION` (3 tokens),
  which was biased. The current plain path uses `HFCausalLMPolicy.choose()`
  with equal-token one-letter labels `Y`/`N` and the full protocol context;
  an OBJECTION triggers a separate reason generation (stage `CONFIRM_REASON`).
  `run_smoke.py` meta records `confirmation_method`.
- `--no-chat-template` / `--no-tag-prefix` are diagnostic-only switches.
- Test it on the cloud GPU before a large run.
- Download via `scripts/download_models.sh` / `scripts/download_data.sh`
  (HF mirror or ModelScope).
- 7B baseline / 4-bit quantization and vLLM rollout are separate next steps;
  the 1.5B pilot should come first.
- No API is required. If a strong API becomes available later, it can be used
  as an optional teacher, but it is not on the critical path.

## 9. Open questions

- Cloud GPU budget cap.
- TA answer on homogeneous main vs. heterogeneous main, and two-node scope.
- Heterogeneous model choice.
- Real tokenizer and actual per-stage token distribution.
- 7B baseline memory/quantization on the chosen GPU.
- Whether the pilot supports one or two rounds as the default.
