# DEVLOG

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
