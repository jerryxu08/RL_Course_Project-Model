# Protocol Spec (v0 skeleton)

Status: 2026-12-16. This skeleton implements the **C4** protocol (independent
thinking → exchange → plan → simultaneous confirmation → execution). The
three-way fork for C2/C3/C4 is task **T8** and will be built on top of the same
building blocks.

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

## 3. Stages, tags, limits

| Stage | Tag | Limit (initial) | Content |
|---|---|---|---|
| Independent thinking | `<thinking>...</thinking>` | 200 tokens | Initial method + key intermediate conclusions; not a full solution |
| Exchange | `<message>...</message>` | 100 tokens | What was learned from the peer / what is doubted / evidence |
| Plan | `<plan>...</plan>` | 150 tokens | `Method: ...` / `Key conditions: ...` / `Steps: ...`; self-contained; no final numeric answer |
| Confirmation | `<confirm>accept</confirm>` or `<confirm>objection: ...</confirm>` | 30 tokens | Simultaneous; specific objection |
| Execution | `<answer>...</answer>` with `\boxed{...}` | 300 tokens | Uses only problem + final plan |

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

- Tags are case-insensitive and may span newlines.
- If a tag appears more than once, the **last** occurrence wins.
- `parse_stage(text, expected_tag)` reports the missing tag.
- `parse_confirmation` normalizes to `accept`, `objection`, or `invalid`.
- `extract_boxed` handles nested braces (e.g., `\boxed{\frac{1}{2}}`).
- `normalize_answer` is a placeholder for the mock; real evaluation must use
  Math-Verify.

## 5. Token and cost accounting

- `C_comm` = **generated** tokens of messages + plans + confirmations.
  Private thinking and execution are not communication. Re-reading peer
  content is part of total compute, not `C_comm`.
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

`src/mock_policy.py` emits a valid tagged block for each stage. It reads the
`[STAGE: ...]`, `[ROLE: ...]`, and `[ROUND: ...]` markers. It is **not** a math
solver; it exists to test the protocol, parser, token accounting and reward on
a CPU. `accept_every_round=False` exercises the timeout branch.

## 8. Real policy / next steps

- `src/hf_policy.py` is an optional Hugging Face wrapper (not imported by the
  CPU tests). It applies the tokenizer's chat template by default and accepts
  an expected-tag `prefix` from `ProtocolRunner` (e.g. `<thinking>`).
- **Important (2026-12-18):** the first T5 run (0/10 parse) fed the raw protocol
  prompt directly to the tokenizer without the chat template, so
  Qwen2.5-Math-1.5B-Instruct continued the text with full solutions. Use
  `use_chat_template=True` (default); `configs/protocol.yaml` has
  `force_tag_prefix: true`. `run_smoke.py --no-chat-template/--no-tag-prefix`
  are diagnostic-only switches.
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
