# DEVLOG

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
