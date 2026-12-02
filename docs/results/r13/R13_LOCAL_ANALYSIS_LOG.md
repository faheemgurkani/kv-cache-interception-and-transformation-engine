# R13 local analysis log (2026-12-01 → 2026-12-02)

What was run **locally** after the R13 Modal data collection finished: every analysis, check and
test, the exact commands, the choices made where the frozen rules left room, and what each one found.
Verdicts are recorded once, in `docs/RESEARCH_REFRAME_AND_PRIOR_ART.md` §5.3; this log is the
working record behind them. Numeric outputs live in `results/analysis_r13/` (gitignored, local);
the tables below are copied from those files.

## 1. Inputs and provenance

| Data | Jobs | Source |
|---|---|---|
| `c2_grid` (10 configs, seeds 0–7, ctx 2048, 7 architecture runs) | 520 | `results/c2_grid/<model>/` |
| `h2_memory` (Falcon-H1, Qwen3.5; 512 + 2048; FIDELITY only) | 20 | `results/h2_memory/` |
| `h6_speed` (all configs, 512 + 2048, SYSTEM only) | 130 | `results/h6_speed/` |
| `h4_fidelity` (rerun, amendment (d), commit `de515c8`; §6 below) | 464 | `results/h4_fidelity/` |

All grid/H2/H6 jobs: clean commit `f78ffaa` (`git_state.dirty = false`), NVIDIA A10, bf16,
filed by `scripts/organize_r13_results.py` (only ok + clean + A10 jobs are filed; it refuses to
overwrite a differing file). Every file on both Modal accounts' result volumes is also in the
organized tree (checked by SHA-256, 2026-12-01).

Local environment: macOS, `.venv` (Python 3.11), CPU/MPS only. No analysis needs a GPU; the
analyses read result JSON. ΔNLL is always the paired per-token difference against the identity job
of the same architecture and seed run through the engine (amendment 2026-11-27).

## 2. Data checks (before any test)

| Check | Result |
|---|---|
| Coverage (`COVERAGE.md` per preset) | 520/520, 130/130, 20/20; no missing (architecture, config, seed) cell |
| Identity through the engine vs the full forward | within 0.012 nats on every architecture run and seed |
| Provenance in every analysed payload | one commit (`f78ffaa`), dirty = false |
| Duplicate payloads per (architecture, config, seed) | none (the loaders reject duplicates) |

## 3. Tests run locally

| Suite | Tests | Result |
|---|---|---|
| `tests/test_organize_r13_results.py` (filing, idempotence, no overwrite) | 3 | pass |
| `tests/test_proxy_validity.py` (H4 statistics and verdict) | 4 | pass |
| `tests/test_context_output_fidelity.py` (amendment (d) metric) | 5 | pass |
| FIDELITY / Modal / MLA suites touched by the H4 change (attention score error, fidelity window, KPI plan, native MLA, merge, pinning, profile guard, Palu fidelity, SnapKV MLA dims, plus the two above) | 47 | 45 pass, 2 skipped (need weights not on this path) |

## 4. Analyses and findings (frozen rules)

Reproduce every row with the commands in `results/analysis_r13/README.md`.

### 4.1 H1: rankings across architectures (C2)

`scripts/analyze_rank_transfer.py --context-length 2048 --n-contexts 1`. Choice the frozen text left
open: the six classes take TinyDeepSeek's **native** latent run as the MLA class (amendment (b)
item 3); the script ranks only configurations present in every class, so QJL and Palu (undefined on
native MLA) drop out and 6 configurations remain. Sensitivity (not the test): the five non-MLA
classes with all 9 configurations.

Rankings (best → worst by mean ΔNLL, primary):

| Architecture | Ranking |
|---|---|
| Qwen3 (GQA) | TQ8 > SnapKV×2 > RocketKV×2 > SnapKV×4 > RocketKV×4 > TQ4 |
| Qwen3.5 (GDN hybrid) | TQ4 > TQ8 > RocketKV×2 > SnapKV×2 > SnapKV×4 > RocketKV×4 |
| Falcon-H1 (Mamba2 hybrid) | TQ8 > TQ4 > SnapKV×2 > RocketKV×2 > SnapKV×4 > RocketKV×4 |
| OLMo2 (MHA) | TQ8 > TQ4 > SnapKV×2 > RocketKV×2 > SnapKV×4 > RocketKV×4 |
| TinyDeepSeek native (MLA) | TQ8 > SnapKV×2 > TQ4 > RocketKV×2 > SnapKV×4 > RocketKV×4 |
| Gemma3 (MQA + SWA) | TQ8 > SnapKV×2 > RocketKV×2 > TQ4 > SnapKV×4 > RocketKV×4 |

Kendall τ-b over 15 pairs: 0.20 (Qwen3 vs Qwen3.5) to 1.00 (Falcon-H1 vs OLMo2); Bonferroni-adjusted
CIs (0.997) all contain 0.6 or reach above it. P(τ < 1) ≥ 0.95 for every pair.
Sensitivity: τ 0.44–1.00, lowest upper bound 0.72 (Qwen3 vs Qwen3.5). **Verdict: inconclusive.**
Finding: rankings do move (Qwen3 puts TurboQuant 4-bit last; Qwen3.5 puts it first), but 6–9 items
cannot separate a large from a small change under the frozen threshold.

Process note: a first run included the expanded MLA cache as a seventh class and dropped Palu/QJL
globally; it was redone per amendment (b) before recording anything. No rule or code changed.

### 4.2 H3: expanded vs native MLA cache

(a) Architecture arithmetic: the expanded cache holds 384 elements per token vs 288 for the native
latent, so every expanded-cache ratio overstates the deployable saving by 1.333× (holds).
(b) `analyze_rank_transfer.py` on the two TinyDeepSeek runs (6 shared configs, 95% CI, one
comparison): τ-b = 0.60, CI [−0.07, 0.87]; the upper bound is not < 0.8. **Verdict: not supported.**

### 4.3 C1 and H2: claimed vs realized savings

`scripts/export_realized_savings.py` on `h2_memory` (H2, 512 + 2048) and on the grid (C1, 2048, 8 seeds).

| Effect (4× nominal, 2048) | Realized share of nominal |
|---|---|
| Hybrids (recurrent state uncompressed), all methods | 46–54% |
| Eviction on Gemma3 (SWA layers stay uncompressed, audit B10) | 36–38% |
| TurboQuant 4-bit (per-vector metadata), every architecture | 67–86% |
| Expanded MLA cache vs native latent | overstated 1.33× |

H2 (frozen, amendment (c)): every 4× config must have R/4 ≤ 0.9 at 512, R(2048) > R(512), and
|R − R̂|/R̂ ≤ 10% at both. Qwen3.5 passes; Falcon-H1 fails on TurboQuant 4-bit at 2048 (−14.6%,
KV-only ratio 2.78× instead of 4×). **Verdict: split.**

### 4.4 H5: calibration break-even

`scripts/analyze_break_even.py`. N\* is defined only where Palu's ΔNLL is within 0.05 nats of
TurboQuant's: one cell, Qwen3.5 at 2× (0.022 vs 0.003), N\* = 0 (Palu's offline SVD ≈ 30 s is cheaper
than TurboQuant's 8-bit codebook ≈ 190 s, and Palu is cheaper per token). Elsewhere the quality gap
is 0.16–2.7 nats. **Verdict: supported by the rule, weakly.** Per-token costs come from simulated,
non-fused plug-ins.

### 4.5 H6: speedup vs context

`scripts/analyze_speedup.py` (median of 5 repeats). 32 of 51 runs have speedup(2048)/speedup(512)
≥ 1.1. Eviction drives it (SnapKV, RocketKV ×1.3–4.0); TurboQuant and QJL decode at 0.3–0.6× of
identity at both lengths. **Verdict: supported.**

### 4.6 H4: conditional proxy validity, first pass (grid data)

> **Superseded by §6.3** (amendment (d) rerun). Kept as the record of how the instrument gap was found.

`scripts/analyze_proxy_validity.py` (new, #237; `eval/cross_dim/proxy_validity.py`). Spearman ρ per
architecture across configurations (pairs bootstrap, `rank_correlation_ci`) and within taxonomy
families with ≥ 4 configurations; the gap Δ = ρ_within − ρ_across with a family-stratified bootstrap.

Finding 1 (instrument gap): the grid never recorded the frozen proxy, attention-output RMSE, for QJL,
SnapKV or RocketKV (their FIDELITY hooks return score distortion only). Only 4 configurations per
architecture (2 on native MLA) carry it.
Finding 2 (design): at 2×/4× no primary family has 4 configurations, so the within-family half
cannot be computed.

| Proxy | ρ_across range | Verdict |
|---|---|---|
| output RMSE (frozen; TQ + Palu only) | 0.80–1.00 (Qwen3, Qwen3.5 CI low 0.33) | inconclusive |
| KL (frozen secondary) | 0.40–1.00 | inconclusive |
| key cosine (frozen secondary; 1.0 for eviction by construction) | −0.70–0.70 | inconclusive |
| score RMSE, all 9 (exploratory) | 0.27–0.53, every CI spans 0 | inconclusive |
| score 1 − cosine, SnapKV + RocketKV grouped (exploratory) | 0.17–0.58; gap holds on Qwen3.5 and Falcon-H1 only | inconclusive |

Leave-one-architecture-out (reported only): ΔNLL predicted from log output RMSE misses by
0.25–1.26 nats. Process note found while reading the hooks: SnapKV's grid score metric compares
kept and original tokens position by position (index-aligned, not token-aligned), so the exploratory
score metrics are weak for SnapKV.

## 5. Decisions taken locally

- Analyses applied the rules as frozen; open choices were fixed from the amendments, not the data,
  and alternatives are labelled sensitivity or exploratory.
- H4 needed a measurement fix, pre-registered as amendment (d) before any rerun data (§6).

## 6. H4 rerun (amendment (d))

### 6.1 The metric

`eval/fidelity/attention.py::context_output_fidelity` → `fidelity.attention.context_output_rmse`
(and `context_kl_divergence`). Trailing FIDELITY query window (128 queries at 2048), every stored key,
causal mask, reference softmax(qKᵀ)V vs what the method attends with. Per method: TurboQuant
dequantized K/V; QJL's estimator scores with its stored values; Palu and native MLA through their
reconstruction; SnapKV masks to its stored set from its online vote (per KV head; summed over heads
on the native latent); RocketKV masks to stage 1, then per query its own token plus the top
`hsa_budget` − 1 earlier stored tokens by its stage-2 score. Each query keeps its own token. Sliding-
window layers that are already truncated are left uncompressed by eviction (B10). The metric only
calls each method's own selection code; no compressor or engine code changed, and the grid's fields
are computed exactly as before.

Rerun mechanics: preset `h4_fidelity` (FIDELITY only), `sweep.py --batch-by-seed` runs one
container per (architecture run, seed) and executes the unchanged per-job worker in-process for each
configuration (new `eval_worker_batch`), so container start is paid 56 times instead of 464.

### 6.2 Local smoke (CPU, small context, budgets scaled to ctx/4)

Script: `h4_local_smoke.py` (session scratch; FIDELITY only through `EvaluationRunner`, SnapKV/RocketKV
budget ctx/4 with window 16, RocketKV `hsa_budget` ctx/8, Palu with 4 calibration samples). Columns:
grid score RMSE, grid `output_rmse`, new `context_output_rmse` / `context_kl_divergence`.

| Run (ctx) | Config | score RMSE | output RMSE | **context output RMSE** | context KL |
|---|---|---|---|---|---|
| Qwen3 (256) | identity | 0 | 0 | **0** | 0 |
| | TQ4 / TQ8 | 0.649 / 0.120 | 0.214 / 0.039 | **0.144 / 0.027** | 0.169 / 0.010 |
| | QJL | 8.95 | — | **1.279** | 5.22 |
| | SnapKV / RocketKV | 3.58 / 4.64 | — / — | **0.324 / 0.339** | 3.74 / 3.98 |
| | Palu 0.25 | 0.756 | 0.258 | **0.874** | 1.38 |
| OLMo2 (256) | TQ4 / TQ8 | 0.167 / 0.023 | 0.017 / 0.003 | **0.020 / 0.003** | 0.009 / 0.000 |
| | QJL | 2.30 | — | **0.155** | 0.97 |
| | SnapKV / RocketKV | **0.000** / 2.37 | — / — | **0.101 / 0.104** | 4.47 / 4.73 |
| | Palu 0.25 | 0.727 | 0.048 | **0.144** | 0.31 |
| Gemma3 (768, SWA truncated) | TQ4 / TQ8 | 0.438 / 0.055 | 0.228 / 0.026 | **0.180 / 0.022** | 0.088 / 0.002 |
| | QJL | 5.45 | — | **1.335** | 4.77 |
| | SnapKV / RocketKV | 6.08 / 5.13 | — / — | **0.047 / 0.047** | 1.25 / 1.26 |
| | Palu 0.25 | 0.861 | 0.383 | **0.732** | 0.74 |
| Falcon-H1 (256) | TQ4 / TQ8 | 0.250 / 0.035 | 0.124 / 0.019 | **0.096 / 0.015** | 0.018 / 0.001 |
| | QJL | 3.69 | — | **1.094** | 2.11 |
| | SnapKV / RocketKV | 3.62 / 2.65 | — / — | **0.481 / 0.496** | 4.86 / 5.05 |
| | Palu 0.25 | 0.963 | 0.380 | **0.598** | 0.70 |
| TinyDeepSeek native (256) | TQ4 / TQ8 | 0.177 / 0.026 | 0.013 / 0.002 | **0.015 / 0.002** | 0.015 / 0.000 |
| | SnapKV / RocketKV | **0.000** / 1.88 | — / — | **0.109 / 0.113** | 8.94 / 9.11 |

Identity is 0 on every run (each run also had identity; omitted after Qwen3).

Findings: (1) the new metric is defined and finite for every method; 8-bit < 4-bit everywhere.
(2) A first version returned NaN for SnapKV: a query whose earlier tokens were all evicted had nothing
to attend to (only possible when the window starts near position 0); fixed by letting every query
attend to its own token, as a decode query does. (3) Gemma3's eviction error is small because only
its 3 global layers are compressed (B10), matching its 1.5× realized ratio. (4) **Audit B18:** the
grid's SnapKV score metric is 0 on OLMo2 and native TinyDeepSeek (no eviction happens in that offline
path when query and KV head counts are equal); confirmed in the grid data (OLMo2 and both TinyDeepSeek
caches: score RMSE 0, cosine 1 at every seed checked). The exploratory score-level H4 variants in §4.6
are therefore unreliable for SnapKV.

Targeted suites after the change: 45 passed, 2 skipped (model-gated), plus the 9 new tests.

### 6.3 Modal rerun and results

**Run.** Preset `h4_fidelity`, 9 configurations (identity excluded), seeds 0–7, ctx 2048, all seven
architecture runs, from the locked worktree `../kvbench-launch-h4` at `de515c8` (account `seecs`).
Seed 0 first (58 jobs, 7 containers, 45 container-min ≈ $0.90), checked, then seeds 1–7 (406 jobs,
49 containers). 464/464 ok, 0 errors, all NVIDIA A10, clean. Total ≈ 396 container-min ≈ $7.9
(billing for the complete hour: $6.06; the rest from the job-time monitor). Filed with
`organize_r13_results.py --bundles ../kvbench-launch-h4/results` → `results/h4_fidelity/` (waves
`h4_s0`, `h4_s1-7`).

**Reproducibility check (before the analysis).** For every rerun job, the grid's FIDELITY fields
(score RMSE and cosine, output RMSE and KL where defined, key/value RMSE, compression ratio) were
compared with the same (architecture, config, seed) in `c2_grid`: 3,248 fields, 0 mismatches, max
relative difference 0. The new code changed nothing it should not have, and the proxy comes from the
same inputs as the grid's ΔNLL.

**H4 (frozen rule, amendment (d) proxy).** `analyze_proxy_validity.py <grid dirs> --proxy-inputs
<h4_fidelity dirs> --proxy context_output_rmse`:

| Architecture | n | ρ_across [95% CI] |
|---|---|---|
| Qwen3 (GQA) | 9 | 1.00 [1.00, 1.00] |
| Falcon-H1 (Mamba2 hybrid) | 9 | 1.00 [1.00, 1.00] |
| TinyDeepSeek native (MLA) | 6 | 0.94 [0.52, 1.00] |
| OLMo2 (MHA) | 9 | 0.93 [0.58, 1.00] |
| Gemma3 (MQA + SWA) | 9 | 0.73 [0.03, 1.00] |
| Qwen3.5 (GDN hybrid) | 9 | 0.68 [−0.08, 1.00] |

Rule: within-family not computable (as pre-stated); no two CIs disjoint; universal validity fails
(4 CI lower bounds < 0.6). **Verdict: inconclusive.** Secondary (context KL): ρ 0.60–0.95,
inconclusive. Sensitivity (SnapKV + RocketKV as eviction): ρ_within 0.80–1.00, Δ −0.13 to 0.12, every
CI spans 0. Leave-one-architecture-out: 0.45–1.74 nats mean absolute error.

**Findings.**
1. Measured properly, the proxy is a good *within-architecture* ranker (ρ ≥ 0.93 on four of six).
   The first pass's weak exploratory correlations (0.17–0.58) came from degenerate score metrics
   (B18), not from the models.
2. No evidence for H4's conditional form: inside the one family that can be formed (eviction), the
   proxy does not rank better than across all methods.
3. The failures are cross-mechanism offsets. Gemma3: eviction has the smallest proxy (0.007–0.014,
   only 3 of 18 layers compressed) yet ΔNLL 0.03–0.21, above TurboQuant 8-bit (0.029 / 0.011).
   Qwen3.5: TurboQuant 4-bit (0.059 / 0.001) and Palu 0.5 (0.120 / 0.022) cost less than eviction at
   a similar proxy. So a given attention-output error costs different amounts of quality depending on
   mechanism and architecture. This is the qualitative H4 pattern, but it shows up as a level shift,
   not as weaker within-family correlation, so the frozen statistic cannot detect it.
4. The proxy's scale does not transfer between architectures (LOAO error up to 1.74 nats), consistent
   with C2: a FIDELITY number from one architecture does not tell you the quality cost on another.
5. Power: 6–9 configurations per architecture leave CIs that reach 0 on Qwen3.5 and Gemma3; a decisive
   test needs ≥ 4 configurations per family (the deferred 8× budget, or more methods per family).

Outputs: `results/analysis_r13/h4_rerun_primary_context_output_rmse.*`,
`h4_rerun_secondary_context_kl.*`, `h4_rerun_sensitivity_evictgrp.*`.

## 7. H4 design review (2026-12-02, after the verdict; nothing run)

A review of the frozen H4 rule found it could not fire on this grid, for design reasons:
(1) the within-family branch needs ≥ 4 configurations per family and 2×/4× gives at most 3;
(2) it needs ρ_within − ρ_across ≥ 0.2, so ρ_across ≤ 0.8, which holds only on Gemma3 (0.73) and
Qwen3.5 (0.68), two of six architectures, short of the required half, so it could not fire even
with enough configurations; (3) a perfect ranking over 6–9 configurations gives a zero-width
[1.00, 1.00] CI, so the disjoint-CI branch cannot fire; (4) the bootstrap ignores seed noise;
(5) the 10⁻³ ΔNLL floor on log scales is arbitrary. Point 5 above (power) is therefore only part
of the reason. A fix (12 more configurations, ~600 FIDELITY + perplexity jobs, roughly $15–30,
ceiling-free tests) is planned but **deferred by user decision**; the H4 verdict stays
inconclusive. Plan: reframe doc §5.4; status: `docs/RESEARCH_REDESIGN_PLAN.md` R17.
