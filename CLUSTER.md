# CLUSTER — available GPU resources and notes

Last updated: 2026-12-17 (from the team's cluster account inventory).

## GPU inventory

| GPU | Nodes | GPUs total | Currently available | Architecture / VRAM | Role for this project |
|---|---:|---:|---:|---|---|
| NVIDIA GeForce RTX 2080 Ti | 15 | 62 | **50** (3 nodes down/drain) | Turing / 11GB GDDR6, no BF16 | **Main inference/pilot card**; 1.5B in FP16; many cards → parallel conditions/seeds |
| Tesla M40 24GB | 4 | 15 | 15 | Maxwell / 24GB, no tensor cores, no BF16 | **Do not use** for LLM; old and slow |
| NVIDIA TITAN V | 2 | 8 | 8 | Volta / 12GB HBM2, no BF16 | Backup inference only |
| NVIDIA TITAN Xp | 2 | 8 | 8 | Pascal / 12GB, no tensor cores, no BF16 | **Do not use** for LLM |
| Tesla V100-PCIE-16GB | 1 | 4 | 4 | Volta / 16GB HBM2, tensor cores, no BF16 | **Reserve for training**: 1.5B LoRA SFT, 7B 4-bit, small GRPO attempt |
| RTX PRO 5000 72GB Blackwell | 1 | 4 | **0** (node drain, driver issue) | Blackwell / 72GB | Ask admin for ETA; best card for GRPO/7B BF16 when fixed |

## Storage

- The account has **100GB in `$HOME`**; this is sufficient for the core work.
- Estimated usage: 1.5B model ~3GB; 7B weights ~15GB (BF16 on disk; 4-bit is a
  runtime saving unless a pre-quantized model is downloaded); heterogeneous 3B
  ~6–8GB; MATH-500 + DeepScaleR subset ~1–2GB; environment/cache ~10GB;
  logs/checkpoints 1–5GB.
- Recommended: reserve ~80–100GB. Avoid downloading OpenR1-Math-220k in full
  (optional, several GB or more); use a subset.
- Set `HF_HOME=$HOME/hf_cache` or another `$HOME` path; avoid duplicate HF cache
  copies. Do not commit models/data/checkpoints (`gitignore` covers them).

## Environment notes

- 2080 Ti and V100 have **no BF16**: use `dtype="float16"` in
  `HFCausalLMPolicy`; do not use `bfloat16`.
- 2080 Ti 11GB: 1.5B inference/pilot fits; use short context (≤2k) and small
  batches. **Do not run GRPO on 11GB.**
- V100 16GB (4 cards, 1 node): reserve for SFT/7B 4-bit/small GRPO attempt. Do
  not use for wide inference; use 2080 Ti for that.
- vLLM support on Turing/Volta may be limited; start with `HFCausalLMPolicy`
  (HF transformers) for the T5 smoke test.
- 7B 4-bit on V100: test bitsandbytes/vLLM compatibility; if it fails, defer
  the 7B baseline to the 72GB Blackwell or a cloud 24–48GB instance.
- 72GB Blackwell node is currently drained (0 available) due to a driver
  issue; ask the administrator for ETA and the required CUDA/PyTorch stack.
- No strong-model API. Use `HF_ENDPOINT=https://hf-mirror.com` or ModelScope;
  if a node has no internet, download locally and upload to `$HOME`.

## Scheduling reminders

- Do not run GPU jobs on the login node. Use the cluster scheduler
  (`srun`/`sbatch`/interactive job; check the cluster docs for partition and
  `--gres=gpu:1`).
- Request **one** GPU for the smoke test; do not reserve all V100s.
- Check walltime/preemption rules; save checkpoints to `$HOME` regularly.
- 2080 Ti has 3 nodes down/drain; availability is still high (50 GPUs).
- Include GPU model, dtype, peak VRAM, tokens/s, and command in every report.

## Do not

- Do not use M40 24GB or TITAN Xp for LLM work even though the VRAM number
  looks large.
- Do not use 2080 Ti 11GB for GRPO.
- Do not use V100 for 7B BF16 (memory/architecture).
- Do not put cluster credentials, SSH keys, or API tokens in the repository.
