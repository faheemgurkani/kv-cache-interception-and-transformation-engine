# Results

**No valid study results exist yet.** Everything at this level is current work in progress;
everything stale, superseded or invalid is under [`archive/`](archive/README.md).
Validity: [`docs/audits/GEMMA3_POST_OVERHAUL_AUDIT.md`](../docs/audits/GEMMA3_POST_OVERHAUL_AUDIT.md).
Status: [`docs/RESEARCH_REDESIGN_PLAN.md` → Part 0](../docs/RESEARCH_REDESIGN_PLAN.md#part-0--reframe-adoption-and-master-status-2026-11-24).

## Current

| Path | Contents | Status |
|---|---|---|
| `c2_pilot/` | C2 pilot (R12): per-job payloads, ctx 2048, Qwen3-0.6B / Gemma3-270M / Falcon-H1-0.5B | Exploratory, complete (45 of 45 cells, all on an NVIDIA A10); see its README |
| `c2_grid/` | Clean grid R13 (ctx 2048, amendment (c)): commit `f78ffaa`, A10; bundles are written to the locked launch worktree `../kvbench-launch/results/` (do not delete; REPRODUCIBILITY §11 "Launch worktree") and filed here: per-job JSON per model, `_merged_bundles/`, `_logs/<wave>/`, `MANIFEST.csv`, `COVERAGE.md` (from `scripts/organize_r13_results.py`) | **In progress** (205 of 520 jobs: seeds 0–1 everywhere, seed 2 on all but Falcon-H1, seed 3 on Gemma3/Qwen3.5); not analysable for H1 yet |
| `h2_memory/` | H2 memory-only jobs, Falcon-H1 + Qwen3.5, 512 + 2048, commit `f78ffaa` | Complete (20/20) |
| `grid_smoke_2026-11-29/` | Setup smoke for the clean grid: OLMo2, Qwen3.5, TinyDeepSeek (expanded + native), ctx 128, clean commit `4aff379`, A10 | Setup check only, not a study result |
| `audit_verify_b3_20261126T222732Z.*` | R2: Modal verification of audit fixes B3/B8 (Gemma3, ctx 128, clean commit `3523079`) | Verification only, not a study result |

Analyse the pilot with the command in `c2_pilot/README.md` (pass the three model folders).

## Archive

| Path | Contents |
|---|---|
| `archive/2026-07_legacy_phase5/` | Qwen3-1.7B / OLMo2-1B Phase-5 bundles and early runs (invalid) |
| `archive/2026-09_gemma3_pre_audit/` | Gemma3 bundles the Oct-2026 audit was performed on (invalid) |
| `archive/2026-11_c2_pilot_pre_fix/` | Pilot eviction cells from before the B10–B13 fixes (invalid) |
| `archive/2026-11_c2_pilot_replaced/` | Pilot cells replaced on 2026-11-29: old Palu (B14) and cells that ran on an A10G |
| `archive/2026-11-29_modal_i220485_volume_backup/` | Raw backup of the retired `i220485` Modal results volumes, with a per-file `MANIFEST.md` |

Legacy human-readable tables: [`docs/results/archive/`](../docs/results/archive/).

## Git

Everything under `results/` is gitignored except this README, `archive/README.md` and the
legacy published summary bundles under `archive/2026-07_legacy_phase5/`
(`phase5_modal_*`, `olmo2_phase5_*`, without `jobs/`). Pilot and new-grid payloads stay local
until a clean-commit bundle is published.

Fetch a results volume (requires the right Modal profile, passed per command):

```bash
mkdir -p results/<dest> && MODAL_PROFILE=<profile> .venv/bin/python -m modal volume get <volume> / results/<dest>/ --force
```
