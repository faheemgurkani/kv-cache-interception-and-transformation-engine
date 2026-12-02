# Archive: stale, superseded or invalid results

Nothing here is a study result. Do not cite or analyse these files as current findings.
Validity is tracked in [`docs/audits/GEMMA3_POST_OVERHAUL_AUDIT.md`](../../docs/audits/GEMMA3_POST_OVERHAUL_AUDIT.md).
Current results live one level up (see [`../README.md`](../README.md)).

| Folder | Period | What it is | Why archived |
|---|---|---|---|
| `2026-07_legacy_phase5/` | 2026-06 to 2026-08 | Qwen3-1.7B and OLMo2-1B Phase-5 bundles (`phase5_modal_*`, `olmo2_phase5_*`), early smoke runs, raw Modal mirrors (`modal_volume*`), the Aug cross-dimensional and method-dimension exports, shortlist identity checks | Invalidated by the Oct-2026 audit (B1–B8). The published summary bundles stay in git for history |
| `2026-09_gemma3_pre_audit/` | 2026-09 | Gemma3 `gemma3_full_eval_*` and `taxonomy_smoke_*` runs | The bundle the Oct-2026 audit was performed on; invalid |
| `2026-11_c2_pilot_pre_fix/` | 2026-11-27 | C2 pilot SnapKV/RocketKV cells on Qwen3-0.6B and Falcon-H1 from before #214 | Audit B10–B13 (eviction on sliding layers, RocketKV scoring and indices, Falcon-H1 key scaling) |
| `2026-11_c2_pilot_replaced/` | 2026-11-27 | Old pilot Palu cells (per-step cache SVD, audit B14) and cells that ran on an A10G (Falcon-H1 identity s0–s1, Qwen3 SnapKV / RocketKV s2) | Replaced on 2026-11-29 so every pilot cell runs on one GPU model (NVIDIA A10) |
| `2026-11-29_modal_i220485_volume_backup/` | to 2026-11-27 | Full download of the `i220485` Modal results volumes before that account was retired | Raw and mixed; per-file verdicts in its `MANIFEST.md`. Valid cells are duplicated in `results/c2_pilot/` |
| `2026-11-29_seecs_setup_smoke_9ca218f/` | 2026-11-29 | ctx-128 setup smoke (identity, TurboQuant 4-bit, Palu 4x) on Qwen3-0.6B, Gemma3-270M, Falcon-H1-0.5B, account `seecs`, commit `9ca218f`, A10 | Setup check only, superseded by the clean grid; recovered from the 2026-12-01 `i220485` volume snapshot |
| `2026-11-29_local_run_eval_cd814d7/` | 2026-11-29 | `eval_results.{json,csv}`: one local `run_eval.py` TurboQuant run at ctx 256, commit `cd814d7` (the default output path of `run_eval.py`) | Local scratch output, not a study result; moved out of `results/` on 2026-12-02 so the default path is not mistaken for a result |
| `2026-12-01_h6_speedup_partial/` | 2026-12-01 | `h6_speedup.{json,md}` written before all H6 jobs were in (Qwen3 rows missing) | Superseded by `results/analysis_r13/h6_speedup.*` (all 130 H6 jobs) |

Only this README and the legacy published summary bundles under `2026-07_legacy_phase5/` are
tracked in git; everything else is local only (`.gitignore`).
