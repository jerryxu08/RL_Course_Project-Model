# Results layout

This directory holds experiment results.

- `raw/` — full per-episode JSON/logs. **Git-ignored by design** (can be large).
  For the small 10-problem T5 smoke, copy the JSON to `summary/` if you want it
  committed.
- `summary/` — committed tables/metrics (Markdown, CSV, small JSON).
- `figures/` — committed figures.

Naming examples:

- `summary/t5_smoke_2026-12-17.md`
- `summary/t6_pilot_2026-12-20.csv`
- `figures/accuracy_cost_2026-12-28.png`

Every result should also have a `DEVLOG.md` entry and a `TASKS.md` status
update. Include: GPU model, dtype, model path, commit, command, config, seeds,
wall time, peak VRAM, tokens/s, parse rate, errors.

Do not commit models, datasets, or checkpoints (`.gitignore` covers them).
