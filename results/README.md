# Results

**Valid study results: the R13 clean grid** (`c2_grid/`, `h2_memory/`, `h6_speed/` at commit
`f78ffaa`; `h4_fidelity/` at `de515c8`; analyses in `analysis_r13/`). Verdicts:
[reframe doc §5.3](../docs/RESEARCH_REFRAME_AND_PRIOR_ART.md#53-r13-results-frozen-rules-applied-first-pass-2026-12-01).
Everything stale, superseded or invalid is under [`archive/`](archive/README.md) (kept for learning).
Validity: [`docs/audits/GEMMA3_POST_OVERHAUL_AUDIT.md`](../docs/audits/GEMMA3_POST_OVERHAUL_AUDIT.md).
Status: [`docs/RESEARCH_REDESIGN_PLAN.md` → Part 0](../docs/RESEARCH_REDESIGN_PLAN.md#part-0--reframe-adoption-and-master-status-2026-11-24).

## Current

| Path | Contents | Status |
|---|---|---|
| `c2_pilot/` | C2 pilot (R12): per-job payloads, ctx 2048, Qwen3-0.6B / Gemma3-270M / Falcon-H1-0.5B | Exploratory, complete (45 of 45 cells, all on an NVIDIA A10); used only for design (seed count), not in the paper; see its README |
| `c2_grid/` | Clean grid R13 (ctx 2048, amendment (c)): commit `f78ffaa`, A10; bundles are written to the locked launch worktree `../kvbench-launch/results/` (do not delete; REPRODUCIBILITY §11 "Launch worktree") and filed here: per-job JSON per model, `_merged_bundles/`, `_logs/<wave>/`, `MANIFEST.csv`, `COVERAGE.md` (from `scripts/organize_r13_results.py`) | **Complete** (520/520 jobs, seeds 0–7 on all seven architecture runs, 2026-12-01) |
| `h6_speed/` | H6 decode-speed jobs (ctx 512 + 2048, seed 0, SYSTEM only), commit `f78ffaa`, account `i220485`, A10; same layout as `c2_grid/` | **Complete** (130/130 jobs on all seven architecture runs, 2026-12-01) |
| `h4_fidelity/` | H4 proxy rerun (amendment (d)): FIDELITY only, grid configs, seeds 0–7, ctx 2048, commit `de515c8` from `../kvbench-launch-h4`, account `seecs`, A10; same layout as `c2_grid/` | **Complete** (464/464 jobs on all seven architecture runs, 2026-12-02; ≈ $7.9) |
| `analysis_r13/` | Every R13 analysis output (H1–H6, C1 table, H4 rerun and sensitivity analyses); commands in its README and in `docs/results/r13/R13_LOCAL_ANALYSIS_LOG.md` | **Current**: source of every number in the R16 paper |
| `_migration_2026-12-01/` | Volume freeze/hash/link checks and scripts used when R13 moved between Modal accounts (REPRODUCIBILITY §11) | Provenance evidence only |
| `modal_volume_snapshots/` | Raw `modal volume get` mirrors of the Modal results volumes (`2026-12-01_i220485/`, `2026-12-01_seecs/`) | Backup only; every file is also in the organized folders (see its README) |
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
