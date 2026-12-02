# Known Limits

Scope and caveats for the **KV Cache Interception and Transformation Engine** (compression analysis / benchmark). The evaluation protocol and paper use the name **KVBench**. Setup: [README](../README.md). Architecture: [SYSTEM_DESIGN.md](../architecture/SYSTEM_DESIGN.md).

## Research scope

> **Status source of truth:** [`RESEARCH_REDESIGN_PLAN.md` → Part 0](../RESEARCH_REDESIGN_PLAN.md#part-0--reframe-adoption-and-master-status-2026-11-24). Research framing (adopted 2026-11-24): [`RESEARCH_REFRAME_AND_PRIOR_ART.md`](../RESEARCH_REFRAME_AND_PRIOR_ART.md). This page lists known limits only.

| Status | Item |
|---|---|
| ✅ | Unified KV interception + plug-in compressors + FIDELITY/BEHAVIOR/SYSTEM eval (supporting artifact under the reframe) |
| ✅ | Phase 6–7 controlled conditions + Phase 9 Pareto (`eval/pareto/`, `scripts/analyze_pareto.py`) |
| ✅ | Compression taxonomy (Phase 4) + SnapKV + Palu plug-ins |
| ✅ | Engine support for 6 attention classes: `olmo2_1b` (MHA), `qwen3_0.6b` (GQA), `gemma3_270m` (MQA + sliding/global), `tinydeepseek_0.5b` (MLA: the expanded KV cache fails Gate C by design; the native latent cache (E4) is the MLA class in the study), `falcon_h1_0.5b` (Mamba-2 hybrid; FIDELITY includes a **recurrent** sub-metric), `qwen3_5_0.8b` (Gated-DeltaNet hybrid). "Supported" = gates + reference tests pass; study results come only from the R13 grid (next row). See [MODEL_ARCHITECTURE_MATRIX.md](../architecture/MODEL_ARCHITECTURE_MATRIX.md) |
| ✅ | **Valid study results: the R13 clean grid** (2026-12-01/02; 520 grid + 20 H2 + 130 H6 jobs at `f78ffaa`, 464 H4 FIDELITY jobs at `de515c8`; NVIDIA A10, bf16). Verdicts: [reframe doc §5.3](../RESEARCH_REFRAME_AND_PRIOR_ART.md); local log: [`R13_LOCAL_ANALYSIS_LOG.md`](../results/r13/R13_LOCAL_ANALYSIS_LOG.md). Everything earlier (legacy Phase-5, Gemma3 bundle) stays invalid per [GEMMA3_POST_OVERHAUL_AUDIT.md](../audits/GEMMA3_POST_OVERHAUL_AUDIT.md) |
| ✅ / 🔜 | 2K context runs on all six models (grid at 2,048); 4K is future work |
| ✅ | GDN hybrid (Qwen3.5-0.8B-Base, E3) |
| ✅ | Native MLA latent interception (TinyDeepSeek, E4; `--mla-cache native`) |
| ✅ | Rank statistics with bootstrap CIs in `eval/cross_dim/` (Kendall τ-b, Spearman; R8 / E5) |
| 🔜 | More algorithms (KIVI, AdaKV); external benchmarks beyond a RULER/NIAH-style task |
| ✅ | Paper rewrite to the reframe (R16): draft `docs/research_paper_writeup/main.tex` (2026-12-02, local) |
| ⏸ | H4 redesign (R17): the frozen H4 rule could not fire at 2×/4× (too few configurations per family, a ceiling on its within-vs-across gap, degenerate CIs). A fix with 12 more configurations is planned but deferred by user decision (2026-12-02); H4 stays inconclusive. See [reframe doc §5.4](../RESEARCH_REFRAME_AND_PRIOR_ART.md#54-h4-redesign-planned-deferred-not-run-2026-12-02) |

## Implementation limits

| Topic | Limit |
|---|---|
| **KIVI** | Stub only (`NotImplementedError`) |
| **SnapKV** | Prefill-only eviction; standard attention on retained FP16 K/V; no decode-time eviction |
| **Palu** | G-LRD latent cache via truncated SVD; full fused RoPE Triton kernel not yet ported — reconstructs K/V at decompress |
| **QJL BEHAVIOR** | Literature ProdQJL online (`framework/qjl_online.py`): float `S q`, sign only on keys; FIDELITY uses the same estimator via `attention_fidelity`. The August 2026 re-sweep bundles (`results/*_qjl_prodqjl/`, `phase5_modal_qjl`, `olmo2_phase5_qjl`) are **invalid** (audit B3 double-append, B8 decode transpose); historical only. |
| **RocketKV** | R13 budgets are fractions of the context (`rocketkv_x2`: `token_budget` 0.5 L, `hsa_budget` 0.25 L; `rocketkv_x4`: 0.25 L / 0.125 L) + online HSA; the legacy configs used fixed budgets `r256`/`r512`/`r1024`. Legacy PPL (~7–11M @ ctx=512) and `generate()`-based metrics predate audit fixes B2/B6 (causality, decode positions) — not trustworthy |
| **TurboQuant `full` stage** | All legacy `tq_full_b*` value metrics and PPL are invalid (audit B8, residual decode bug); `wht_quant` and key metrics unaffected. The old "2-bit @ ctx=128 anomaly" note predates B8 and should be re-checked |
| **TurboQuant online speed** | Unfused plug-in with per-step compress/decompress: in R13 TurboQuant and QJL decode at 0.3–0.6× the identity speed at 512 and 2,048 tokens (H6). Legacy figure (~0.08 tok/s @ ctx=512, pre-audit) kept for history |
| **Modal WHT** | Scipy fallback; no CUDA `fast-hadamard-transform` |
| **Attention** | `attn_implementation="eager"` required — FlashAttention breaks KV intercept |
| **Baseline eval order** | Baseline PPL runs before RocketKV attention patch (`eval/runner.py`) |
| **FIDELITY vs BEHAVIOR** | Whether FIDELITY predicts BEHAVIOR is an open, **conditional** question (hypothesis H4); published work reports both outcomes (KV-CoRE, KVDiagnosis vs Pitfalls, *Does Accuracy Equal Evidence?*). Do not claim a blanket "does not predict" |
| **BEHAVIOR retrieval/reasoning/instruction-following** | In-repo generators: the RULER-style NIAH suite on a natural WikiText-2 haystack (R14, medium scale: 3 tasks × 3 depths × 2 trials; used in R13), plus synthetic needle, add/subtract chains and yes/no format compliance. Not full RULER, LongBench or MMLU-scale coverage |
| **SYSTEM peak VRAM / GPU utilization** | **CUDA:** allocator peaks via `torch.cuda.max_memory_*`. **MPS:** `torch.mps.current_allocated_memory` / `driver_allocated_memory` (polled peak). **CPU:** process RSS peak via `psutil`. GPU util uses NVML on CUDA; **MPS/CPU fall back to process CPU %** during inference (`eval/system/device_metrics.py`). |
| **SYSTEM kernel_cost for RocketKV** | Timed wrapper now includes `compress_layer_from_kv` and layer `decompress` (no longer reads as pure attention time). |

Raw job JSON: `results/` (gitignored). Current study results: [R13 log](../results/r13/R13_LOCAL_ANALYSIS_LOG.md). Legacy, invalid (kept for learning): [Qwen3-1.7B](../results/archive/qwen3_1.7b/PHASE5_EVAL_RESULTS.md) · [OLMo2-1B](../results/archive/olmo2_1b/PHASE5_EVAL_RESULTS.md) · [5-model shortlist](../results/shortlist_5model_eval/). Methodology: [METHODOLOGY.md](METHODOLOGY.md).
