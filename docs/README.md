# Documentation

Public documentation for the **KV Cache Interception and Transformation Engine** (Apache-2.0). The reproducible benchmarking protocol and case-study write-up are branded **KVBench** (research manuscript: `research_paper_writeup/main.tex`, R16 draft of 2026-12-02 on the R13 clean grid; the folder is local and gitignored).

See also the root [README.md](../README.md), [ROADMAP.md](../ROADMAP.md), and [CONTRIBUTING.md](../CONTRIBUTING.md).

## Start here: framing and status

| Doc | Purpose |
|---|---|
| [RESEARCH_REFRAME_AND_PRIOR_ART.md](RESEARCH_REFRAME_AND_PRIOR_ART.md) | **Adopted research framing (2026-11-24)**: transfer across attention architectures + full-state accounting; contributions C1–C3, hypotheses H1–H6, prior-art survey, venue verdict |
| [RESEARCH_REDESIGN_PLAN.md → Part 0](RESEARCH_REDESIGN_PLAN.md#part-0--reframe-adoption-and-master-status-2026-11-24) | **Master status**: work packages R0–R17 (done / not done / deferred) and which Phase 1–33 items still apply |
| [ENGINE_AND_EVALUATION_FRAMEWORKS_REDESIGN_PLAN.md → Part 0](ENGINE_AND_EVALUATION_FRAMEWORKS_REDESIGN_PLAN.md#part-0--post-audit-status-and-reframe-engine-work-2026-11-24) | Engine work items E1–E8 and per-model support vs valid results |
| [audits/GEMMA3_POST_OVERHAUL_AUDIT.md](audits/GEMMA3_POST_OVERHAUL_AUDIT.md) | Oct-2026 evaluation audit: bugs, fixes, which results are invalid |
| [literature/FRAMING_VALIDATION_2026-11-24.md](literature/FRAMING_VALIDATION_2026-11-24.md) | Evidence behind the framing decision (2025–2026 literature, 46 PDFs in `literature/papers/`) |

**Results status:** the valid study results are the R13 clean grid (2026-12-01/02; commits `f78ffaa` + `de515c8`). Verdicts: [reframe doc §5.3](RESEARCH_REFRAME_AND_PRIOR_ART.md#53-r13-results-frozen-rules-applied-first-pass-2026-12-01); local log: [results/r13/R13_LOCAL_ANALYSIS_LOG.md](results/r13/R13_LOCAL_ANALYSIS_LOG.md). The legacy Qwen3-1.7B / OLMo2-1B pages under `results/archive/` are historical and invalid (kept for learning).

## architecture/ — what the engine is and what it supports

| Doc | Purpose |
|---|---|
| [SYSTEM_DESIGN.md](architecture/SYSTEM_DESIGN.md) | Interception engine architecture (high-level, shortest entry point) |
| [ENGINE_INTERNALS.md](architecture/ENGINE_INTERNALS.md) | Complete implementation walkthrough — every file, the full execution flow, and the tier-based engineering plan (§8) for supporting model architectures beyond dense transformers |
| [SLM_COMPATIBILITY.md](architecture/SLM_COMPATIBILITY.md) | Historical: the original 6-candidate probe (Qwen3-1.7B, OLMo2-1B, Granite, Gemma3, MiniCPM4, Qwen3.5) that preceded the current shortlist |
| [MODEL_ARCHITECTURE_MATRIX.md](architecture/MODEL_ARCHITECTURE_MATRIX.md) **Current** model set: the six study models (MHA, GQA, MQA + sliding window, MLA, Mamba-2 hybrid, Gated-DeltaNet hybrid) plus the legacy models; engine-support status per model |

Deep per-model probe (measured params/dtypes, live module/cache internals): [`models/ARCHITECTURE_REPORT.md`](../models/ARCHITECTURE_REPORT.md).

## methodology/ — how evaluation works

| Doc | Purpose |
|---|---|
| [METHODOLOGY.md](methodology/METHODOLOGY.md) | Experimental setup, per-compressor methodology, FIDELITY/BEHAVIOR/SYSTEM protocol — the authoritative version of this content |
| [MATHEMATICS_AND_ALGORITHMS.md](methodology/MATHEMATICS_AND_ALGORITHMS.md) | Equations and pseudocode for every compressor and metric |
| [CURRENT_STATE.md](methodology/CURRENT_STATE.md) | Known limits and research scope |

## reproducibility/ — running it yourself

| Doc | Purpose |
|---|---|
| [REPRODUCIBILITY.md](reproducibility/REPRODUCIBILITY.md) | Local + Modal reproduction steps, seeds, config source-of-truth, verification checklist, and (§11) the Modal GPU infra reference |

## results/ — measured numbers

> ⚠️ Only the R13 log holds current study results. The legacy Phase-5 pages are invalid per the Oct-2026 audit (kept for learning), and the shortlist pages are engine-compatibility checks, not study results.

| Doc | Purpose |
|---|---|
| [results/archive/qwen3_1.7b/PHASE5_EVAL_RESULTS.md](results/archive/qwen3_1.7b/PHASE5_EVAL_RESULTS.md) | Qwen3-1.7B Phase-5 summary tables (historical, invalid) |
| [results/archive/qwen3_1.7b/RESULTS_COMPLETE.md](results/archive/qwen3_1.7b/RESULTS_COMPLETE.md) | Qwen3-1.7B full metrics, per-layer stats, run logs (historical, invalid) |
| [results/archive/olmo2_1b/PHASE5_EVAL_RESULTS.md](results/archive/olmo2_1b/PHASE5_EVAL_RESULTS.md) | OLMo2-1B (`allenai/OLMo-2-0425-1B`) Phase-5 summary tables incl. the August ProdQJL re-sweep (historical, invalid) |
| [results/archive/olmo2_1b/RESULTS_COMPLETE.md](results/archive/olmo2_1b/RESULTS_COMPLETE.md) | OLMo2-1B full metrics + run logs (historical, invalid) |
| [results/r13/R13_LOCAL_ANALYSIS_LOG.md](results/r13/R13_LOCAL_ANALYSIS_LOG.md) | **Current (R13, clean grid):** every local analysis, check and test after the Modal runs, with commands, choices and findings (verdicts live in the reframe doc §5.3) |
| [results/shortlist_5model_eval/](results/shortlist_5model_eval/) | Engine-compatibility runs against the original 5-model shortlist, before the GDN hybrid joined (identity smoke tests, gates, reference tests) — not study results |

Merged CSV/JSON summary bundles: [`../results/`](../results/README.md) (repo-root `results/`, distinct from `docs/results/` above — the root directory holds gitignored raw job JSON/CSV, current work at top level and stale bundles under `results/archive/`; `docs/results/` holds the version-controlled written tables).

## Directory layout

```
docs/
  README.md                        — this file
  architecture/                    — what the engine is, what models it supports
  methodology/                     — how evaluation works (protocol, math, limits)
  reproducibility/                 — how to run it yourself (local + Modal)
  results/
    archive/qwen3_1.7b/            — legacy model, Phase-5 write-ups (historical, invalid)
    archive/olmo2_1b/              — legacy model, Phase-5 write-ups (historical, invalid)
    r13/                           — R13 clean grid: local analysis log (current study results)
    shortlist_5model_eval/         — original 5-model shortlist, engine-compatibility runs (not study results)
  audits/                          — post-overhaul audit checklists (Gemma3 run: bugs found, fixes, verification log);
                                     DOCS_PLANS_RESULTS_ALIGNMENT_AUDIT.md (plans/results vs RESEARCH_REFRAME_AND_PRIOR_ART.md, 2026-11-24)
  literature/                      — literature alignment, staging bib, FRAMING_VALIDATION_2026-11-24.md,
                                     papers/ (downloaded PDFs + extracted text; not for commit)
  misc_research/                   — side research notes outside the main study (per-topic folders with NOTES.md,
                                     downloaded papers, extracted text; local only, gitignored)
  research_paper_writeup/          — manuscript source (local, gitignored): main.tex + references.bib (R16, 2026-12-02),
                                     scripts/make_figures.py; archive/ holds the pre-reframe draft (invalid results)
  RESEARCH_REFRAME_AND_PRIOR_ART.md — research framing, prior-art survey, publication verdict
                                     (formerly MISC_Research.md; updated 2026-11-24)
```
