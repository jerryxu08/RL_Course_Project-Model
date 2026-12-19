# T5 smoke test — results

**Status:** (pass / fail / partial)  
**Date:**  
**Operator:**  
**GPU:** (e.g., RTX 2080 Ti 11GB)  
**dtype:** float16  
**Model:** Qwen/Qwen2.5-Math-1.5B-Instruct  
**Commit:**  
**Command:**  
**Config:** `configs/protocol.yaml`  
**Data:** (which 10 problems; link)  
**Raw JSON:** `results/raw/smoke_<date>.json`

## Summary

| Metric | Value |
|---|---:|
| Problems attempted | 10 |
| Completed without crash | |
| Parse rate (all required tags) | |
| `parsed_ok` count | |
| Consensus count | |
| Cap-hit attempts (generated stages) | |
| Cap-hit attempts by stage | |
| Finish reasons by stage | |
| Choice decisions (ACCEPT / OBJECTION) | |
| Choice mean scores (ACCEPT / OBJECTION) | |
| Peak VRAM (GB) | |
| Total wall time (s) | |
| Tokens/s (total generated / wall) | |
| Total tokens (sum) | |
| C_comm (sum) | |

## Per-problem

| # | Problem | parsed_ok | Missing tags | Rounds | Consensus | Total tokens | C_comm | Wall (s) | Notes |
|---:|---|---|---|---:|---|---:|---:|---:|---|
| 1 | | | | | | | | | |
| 2 | | | | | | | | | |
| 3 | | | | | | | | | |
| 4 | | | | | | | | | |
| 5 | | | | | | | | | |
| 6 | | | | | | | | | |
| 7 | | | | | | | | | |
| 8 | | | | | | | | | |
| 9 | | | | | | | | | |
| 10 | | | | | | | | | |

## Instrumentation diagnostics (2026-12-19+)

- `cap_hits_total` / `cap_hits_by_stage`: ...
- `finish_reason_by_stage`: ...
- `max_output_tokens_by_stage` vs `max_tokens_by_stage`: ...
- `choice_diagnostics`: decision counts, mean scores, token-count pairs, tokenizations...

## Failures / raw output

- ...

## Acceptance check

- [ ] 10 problems attempted; no crash/OOM
- [ ] parse rate ≥90% (or clear failure report)
- [ ] results file committed
- [ ] `DEVLOG.md` entry
- [ ] `TASKS.md` updated

## Next step

- [ ] T6 50–100 problem pilot
- [ ] fix: ...
