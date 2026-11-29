# Phase 5 Evaluation Results

> ⚠️ **Historical — invalidated by the Oct-2026 audit (banner added 2026-11-24). Do not cite.** Invalid here: TurboQuant `full`-stage value metrics and PPL (B8), all QJL results incl. the August ProdQJL re-sweep (B3, B8), RocketKV `generate()`-based metrics (B6), SYSTEM baselines (S1), and any reasoning / instruction-following numbers (B7). Probably still valid: TurboQuant key metrics, the `wht_quant` ablation, byte accounting. The legacy PPL protocol (token-stepped, whole window) is not comparable with the post-audit protocol. These legacy runs are not re-measured; the clean grid replaces them (R3 → R13 in [Part 0](../../../RESEARCH_REDESIGN_PLAN.md#part-0--reframe-adoption-and-master-status-2026-11-24)). See [audit](../../../audits/GEMMA3_POST_OVERHAUL_AUDIT.md) §L1.

Case-study numbers for the **KV Cache Interception and Transformation Engine** on Qwen3-1.7B. Methods are compared under one pipeline — not as standalone paper reproductions.

Qwen3-1.7B · WikiText-2 test · ctx **128 / 256 / 512** · Modal A10G · July 2026 (post-fix sweeps).

Raw JSON/CSV: `results/` (gitignored). **Full tables (every stat + per-layer + logs):** [RESULTS_COMPLETE.md](RESULTS_COMPLETE.md). To reproduce: [REPRODUCIBILITY.md](../../../reproducibility/REPRODUCIBILITY.md).

## Identity baseline

| ctx | PPL | tok/s |
|---:|---:|---:|
| 128 | 14.21 | 23.68 |
| 256 | 17.66 | 17.68 |
| 512 | 14.11 | 13.85 |

## Cross-method @ ctx=512

| Method | Config | PPL | vs baseline | Memory | tok/s |
|---|---|---:|---:|---:|---:|
| Identity | — | 14.11 | 1.0× | 1.0× | 13.85 |
| TurboQuant | `tq_full_b4` | 18.6 | 1.3× | 3.1× | 0.08 |
| QJL | `qjl_default` | 219K | ~15.5k× | 1.9× | 0.36 |
| RocketKV | `rocketkv_r256` | 6.76M | ~479k× | 2.0× | 9.25 |

## TurboQuant — perplexity (Section B)

| config | ctx=128 | ctx=256 | ctx=512 |
|---|---:|---:|---:|
| tq_full_b2 | 19,414 | 86,998 | 50,875 |
| tq_full_b3 | 96.5 | 454.4 | 214.8 |
| tq_full_b4 | 18.1 | 25.3 | **18.6** |
| tq_mse_b4 | 21.7 | 25.3 | 18.8 |

Baseline PPL at each ctx: 14.21 / 17.66 / 14.11.

**ctx=512 fidelity:** `tq_full_b4` — 3.12× compression, key RMSE 0.36, attn cosine 0.602, 0.08 tok/s.

## QJL (`qjl_default`)

Literature ProdQJL online estimator (float `S q`, sign only on keys) + per-query-head GQA scoring. Re-swept August 2026 on Modal profile `i220485`.

| ctx | compress | attn cos | PPL | tok/s |
|---:|---:|---:|---:|---:|
| 128 | 1.84× | 0.647 | 178K | 1.08 |
| 256 | 1.85× | 0.617 | 275K | 0.66 |
| 512 | 1.85× | 0.597 | 219K | 0.36 |

Key RMSE ~6.7–6.9; attn RMSE ~7.6–8.0. PPL remains orders of magnitude above baseline under 1-bit key signs on Qwen3-1.7B GQA.

Source: `results/archive/2026-07_legacy_phase5/phase5_modal_qjl/phase5_modal_qjl_20260810T144126Z.csv` · bundle: `results/archive/2026-07_legacy_phase5/phase5_modal_qjl_prodqjl/`

## RocketKV

Post-fix: token budgets `r256` / `r512` / `r1024` + stage-1 lock + online HSA (`framework/rocketkv_online.py`).

| config | ctx=128 PPL | ctx=256 PPL | ctx=512 PPL | ctx=512 compress | ctx=512 tok/s |
|---|---:|---:|---:|---:|---:|
| r256 | 11.1M | 8.75M | **6.76M** | 1.98× | 9.25 |
| r512 | 11.1M | 8.75M | 7.20M | 0.99× | 7.46 |
| r1024 | 11.1M | 8.74M | 7.21M | 0.99× | 18.1 |

Section A now reports post-selection fidelity (e.g. `r256` @ ctx=512: attn cosine 0.44, attn RMSE 29.8). At ctx≤256, token budget ≥ sequence length → compression ratio ≈1.0 and near-identity Section A.

Source: `results/archive/2026-07_legacy_phase5/phase5_modal_rocketkv/phase5_modal_rocketkv_20260705T202549Z.csv`

## Findings (framework lens)

- **TurboQuant 4-bit** is the only method with paper-plausible quality (~1.3× baseline PPL, ~3× memory) at ctx≥256 in this pipeline; online inference is very slow.
- **QJL** saves ~1.9× memory with literature ProdQJL estimator; attn cosine 0.60–0.65 but PPL remains catastrophic vs baseline ($\sim$10$^5$ vs $\sim$14).
- **RocketKV** preserves near-baseline throughput but PPL stays in the millions even with largest budgets; smallest budget (`r256`) yields best PPL at ctx=512.
- These results illustrate **what the framework exposes**, not final claims about each upstream paper.

Shared identity baseline from preset `baseline` in `configs/modal_sweeps.yaml` — not re-run per method.
