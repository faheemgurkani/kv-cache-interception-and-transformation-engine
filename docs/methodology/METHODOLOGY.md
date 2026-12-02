# Methodology

Complete methodology for the **KV Cache Interception and Transformation Engine**: system architecture, compression plug-ins, online inference paths, and evaluation protocol. Verified against the implementation in `framework/`, `compressors/`, `quantizers/`, and `eval/`.

Equations: [MATHEMATICS_AND_ALGORITHMS.md](MATHEMATICS_AND_ALGORITHMS.md) · Results: [R13 clean grid](../results/r13/R13_LOCAL_ANALYSIS_LOG.md) (current; verdicts in the [reframe doc §5.3](../RESEARCH_REFRAME_AND_PRIOR_ART.md#53-r13-results-frozen-rules-applied-first-pass-2026-12-01)) · legacy, invalid: [Qwen3-1.7B](../results/archive/qwen3_1.7b/RESULTS_COMPLETE.md), [OLMo2-1B](../results/archive/olmo2_1b/RESULTS_COMPLETE.md) · Reproduce: [REPRODUCIBILITY.md](../reproducibility/REPRODUCIBILITY.md)

---

## 1. Experimental setup

Study setup (R13 clean grid, 2026-12-01/02; amendments (b)–(d) in the [reframe doc §5.1–5.2](../RESEARCH_REFRAME_AND_PRIOR_ART.md#51-hypotheses-frozen-2026-11-25)):

| Parameter | Value | Source |
|---|---|---|
| Models | OLMo2-1B (`allenai/OLMo-2-0425-1B`, MHA), Qwen3-0.6B (GQA), Gemma3-270M (MQA + sliding window), TinyDeepSeek-0.5B (MLA; expanded and native latent cache), Falcon-H1-0.5B-Base (Mamba-2 hybrid), Qwen3.5-0.8B-Base (Gated-DeltaNet hybrid); each pinned to an HF revision | `configs/model_<name>.yaml` |
| Precision | bf16 on the GPU for every model (checkpoint dtype; OLMo2's fp32 weights are loaded as bf16) | `framework/model.py::_resolve_load_dtype` |
| Attention | `attn_implementation="eager"` | Required for KV interception |
| Dataset | WikiText-2 test (`wikitext-2-raw-v1`, pinned revision) | `configs/eval.yaml` |
| Context length | 2,048 tokens (512 in addition for H2 and H6); 4,096 is future work | preset `c2_grid` in `configs/modal_sweeps.yaml` |
| Budgets, seeds | Nominal 2× and 4× (8× is future work); seeds 0–7 | preset `c2_grid` |
| Quality metric | ΔNLL: prefill `L − 64`, then 64 tokens teacher-forced through the compressed cache, against the identity run of the same seed | `eval/behavior/task_quality.py` |
| FIDELITY attention window | Trailing `min(attention_fidelity_tokens, L, 128)` positions, i.e. 128 at 2,048 tokens | `eval/fidelity/__init__.py::attention_fidelity_window` |
| Throughput (SYSTEM) | 64 generated tokens | `generated_tokens` |
| Batch size | 1 | `configs/eval.yaml` |
| GPU | Modal NVIDIA A10 only (the worker fails a job on any other device) | `configs/modal_<name>.yaml` (`require_reference_gpu`) |

R13 grid configurations (preset `c2_grid`, 10 per architecture; QJL and Palu are undefined on the native MLA cache):

| Label | Method | Setting |
|---|---|---|
| `identity_baseline` | identity | uncompressed reference |
| `tq_full_b8`, `tq_full_b4` | TurboQuant, full stage | 8-bit, 4-bit |
| `qjl_default` | QJL | 1-bit key signs |
| `snapkv_x2`, `snapkv_x4` | SnapKV | keep L/2, L/4 (`max_capacity_prompt` 0.5, 0.25; window 32, kernel 5) |
| `rocketkv_x2`, `rocketkv_x4` | RocketKV | `token_budget` 0.5 / 0.25 of L, `hsa_budget` 0.25 / 0.125 (window 32) |
| `palu_cal_cr50`, `palu_cal_cr25` | Palu, calibrated (WikiText-2 train, 256 × 1,024 tokens) | rank 50%, 25% |

The legacy Phase-5 setup (Qwen3-1.7B, fp16, contexts 128–512, Modal A10G) is described in §7; its results are invalid per the Oct-2026 audit and kept for learning only. `configs/model.yaml` still points at that legacy model as the local default.

Context construction: WikiText-2 test split is tokenized and concatenated to exactly `context_length` tokens via `data/loader.py` (`build_long_context_ids`).

### 1.1 Controlled experimental conditions (Phases 6–7)

KVBench’s methodological contribution is the **controlled interception environment**, not any single compressor. Every evaluation run holds these axes fixed and varies **only the KV transformation** (compressor plug-in + its compression budget):

```text
                    SAME MODEL
                        │
                    SAME INPUT / TOKENIZER
                        │
                 SAME DECODE LOOP  (KVCacheEngine, incremental, no re-compression)
                        │
                 SAME HARDWARE PROFILE
                        │
                ┌───────┴───────┐
                │               │
          Method A          Method B   ← only compressor + budget change
                │               │
                └───────┬───────┘
                        ↓
                  SAME INFERENCE
                        ↓
             FIDELITY / BEHAVIOR / SYSTEM
                        ↓
                 FAIR COMPARISON
```

**Principle (Phase 7):** same model + same input + same decode loop + same hardware + different KV transformation.

**Code:** `eval/controlled_conditions.py` builds a validated `ControlledInterceptionContract` per run; `EvaluationRunner.run()` attaches it to `EvaluationResult.controlled_conditions` and exports it in JSON as `controlled_conditions`.

| Held fixed (`fixed`) | May vary (`variable`) |
|---|---|
| Model metadata, tokenizer id/vocab | Compressor name |
| Dataset (WikiText-2 test), context length | Compression budget (bitwidth, stage, token budget, …) |
| Input construction (WikiText concat; synthetic retrieval/instruction prompts) | — |
| Batch size, generation length, PPL stride | — |
| Decode loop + greedy decoding config (`argmax`, no sampling) | — |
| Hardware profile (runtime device + reference GPU label) | — |
| FIDELITY / BEHAVIOR / SYSTEM metric definitions enabled for the run | — |

**Environment overrides:** set `KV_EVAL_DEVICE=cuda|mps|cpu` for device selection; set `KV_HARDWARE_PROFILE=NVIDIA A10G` (or any label) to stamp reference-sweep hardware in exported JSON when running locally.

The R16 manuscript (`docs/research_paper_writeup/main.tex`, 2026-12-02) uses FIDELITY / BEHAVIOR / SYSTEM like the code; the archived pre-reframe draft used Section A/B.

---

## 2. System architecture

### 2.1 Fixed pipeline

```text
Tokenizer → Model forward → past_key_values → KVCacheEngine → KVCompressor → Attention → logits
```

Only `KVCompressor` (and its quantizer backend) changes between methods. Model weights, eval orchestrator, and metric definitions are shared.

### 2.2 KVCacheEngine (`framework/kv_engine.py`)

**Purpose:** Intercept KV tensors between autoregressive steps; store compressed payloads; decompress before each forward.

**Incremental compression:** Each new token position is compressed **once** when produced. Prior positions are never re-compressed (re-compressing the full cache caused NaN PPL in early development).

**Step loop (`engine.step`):**

1. Decompress `CompressedCache` → HuggingFace `DynamicCache` (if cache exists).
2. Forward one token with `past_key_values`, explicit `attention_mask`, and `position_ids`.
3. Extract new K/V slices from `past_key_values`; append compressed payloads per layer.
4. Return logits and updated `CompressedCache`.

**Method-specific online hooks:**

| Compressor | Hook | File |
|---|---|---|
| RocketKV | Patches eager attention: stage-1 eviction of what is stored, stage-2 HSA subset for each decode step's attention | `framework/rocketkv_online.py` |
| SnapKV | Patches eager attention: prefill eviction after full causal attention | `framework/snapkv_online.py` |
| QJL | Patches attention to use asymmetric QJL estimator (stacked sketches reused per layer) | `framework/qjl_online.py` |
| Palu | Factorized `k_proj` / `v_proj` (instance overrides) | `framework/palu_online.py` |
| Native MLA (any compressor, `mla_cache: native`) | Caches `c_kv` + `k_pe`, expands through `kv_b_proj` each step | `framework/mla_native.py` |
| TurboQuant / identity | Standard decompress → full attention | — |

**Attention layers only (2026-11-29).** The engine iterates the cache layers that hold K/V, by model layer index (`iter_attention_kv`); each `CompressedKV.layer` maps a payload back to its layer. Interleaved hybrids (Qwen3.5: Gated-DeltaNet layers hold conv + recurrent state, no K/V) keep that state untouched, as Falcon-H1 keeps its Mamba state. Patches skip layers without `self_attn`.

### 2.3 Compressor interface (`compressors/base.py`)

Every plug-in implements:

- `compress_kv(tensor, layer, mode)` / `decompress_kv(payload, mode)` — per-tensor path
- `compress(key, value, layer)` / `decompress(compressed)` — paired K/V path
- Optional: `reconstruction_error`, `attention_fidelity`, `estimate_attention_scores`, `reset_state`, `shared_storage_bytes`

### 2.4 Storage accounting (`framework/storage_accounting.py`)

Compressed size includes:

- Payload bits (indices, sign bits, norms, FP16 tensors)
- Per-payload metadata (TurboQuant 32 B, QJL 24 B, RocketKV 32 B)
- Shared metadata (TurboQuant Lloyd-Max centroids, QJL projection seeds)

Memory ratio: `uncompressed_bytes / compressed_bytes` where uncompressed is FP16 K+V for all layers and tokens from one forward pass.

---

## 3. TurboQuant methodology

**Reference implementation:** `quantizers/turboquant_pipeline.py` → `compressors/turboquant.py`

### 3.1 Pipeline stages

| Stage | Name | Stored |
|---|---|---|
| `wht_only` | WHT ablation | Rotated unit-norm coefficients `y` |
| `wht_quant` | WHT + Lloyd-Max | Quantized indices + γ scale + vector norm |
| `wht_quant_residual` | + residual norm | Above + ‖residual‖ (no QJL bits) |
| `full` | Production | Lloyd-Max + QJL on residual |

### 3.2 Per-vector procedure

1. **Pad** last dimension to next power of two (`quantizers/hadamard.py`).
2. **Unit normalize:** \( \hat{x} = x / \|x\|_2 \).
3. **WHT:** \( y = H \hat{x} \) (orthonormal Hadamard).
4. **Feature normalize:** \( y \leftarrow y / \sqrt{d} \).
5. **γ scaling:** per-vector amax scale so coefficients fit Lloyd-Max codebook.
6. **Quantize:** nearest centroid index (2/3/4-bit → 4/8/16 centroids from KMeans on Gaussian samples, seed 42).
7. **Residual (full stage):** \( r = y - \hat{y}_{\text{MSE}} \); QJL sign-encode \( r \) with Gaussian projection \( S \).
8. **Decompress:** inverse chain — dequantize → add QJL decode of residual → inverse WHT → multiply by stored vector norm → unpad.

### 3.3 Modal vs local WHT

- **CUDA Modal:** scipy Sylvester Hadamard (`scipy.linalg.hadamard`) — no `fast-hadamard-transform` in image.
- **Local CUDA (optional):** `fast-hadamard-transform` if installed.

### 3.4 Sweep configs (Phase 5, legacy; R13 configurations are in §1)

| Label | bitwidth | stage |
|---|---|---|
| `tq_full_b2` | 2 | full |
| `tq_full_b3` | 3 | full |
| `tq_full_b4` | 4 | full |
| `tq_mse_b4` | 4 | wht_quant (no QJL residual) |

---

## 4. QJL methodology

**Reference implementation:** `quantizers/qjl_pipeline.py` → `compressors/qjl.py` · Online: `framework/qjl_online.py`

### 4.1 Key compression

For each key vector \( k \in \mathbb{R}^d \):

1. Store \( \|k\|_2 \) (FP32).
2. Draw fixed Gaussian \( S \in \mathbb{R}^{m \times d} \) (seed 42 + head_dim; default \( m = d \)).
3. Encode \( b = \mathrm{sign}(S k) \in \{-1,+1\}^m \) (strict sign, not round/threshold).
4. Values: FP16 passthrough (uncompressed).

### 4.2 Decode (offline / baseline path)

Reconstruct \( \hat{k} = \frac{\sqrt{\pi/2}}{m} S^\top b \cdot \|k\| \).

### 4.3 Asymmetric attention estimator (FIDELITY + BEHAVIOR)

Do **not** decompress keys for attention. Use the literature ProdQJL estimator (Zandieh et al., Def. 3.1 / Eq. 4):

\[
q \cdot k \approx \frac{\sqrt{\pi/2}}{m} \|k\|_2 \cdot \langle S q,\, \mathrm{sign}(S k) \rangle
\]

where \( S q \in \mathbb{R}^m \) is the **float** JL projection of the query (never sign-quantized). Only the key sketch is binarized. Signing both sides estimates angle, not an unbiased inner product, and is therefore incorrect for attention.

**GQA:** Scores computed **per query head**; each query head maps to its KV head group (`qi // group`). Query heads within a GQA group are **not** averaged (earlier bug fix).

**Batched keys:** Online path concatenates per-token key payloads along sequence dim for efficient matmul.

### 4.4 Sweep config (same label in Phase 5 and R13)

| Label | bitwidth | seed |
|---|---|---|
| `qjl_default` | 1 (sign bits) | 42 |

---

## 5. RocketKV methodology

**Reference implementation:** `quantizers/rocketkv.py` → `compressors/rocketkv.py` · Online: `framework/rocketkv_online.py`

Token eviction — not vector quantization. Kept tokens remain FP16.

### 5.1 Stage 1 — permanent token filter (`TokenSelector`)

SnapKV-inspired prefix scoring:

1. Split sequence into **prefix** (all but last `window_size` tokens) and **window** (trailing `window_size`).
2. Score each prefix position: mean over heads of \( \langle k_i, \bar{k}_{\text{window}} \rangle \) where \( \bar{k}_{\text{window}} \) is mean window key per head.
3. Keep top `prefix_budget = token_budget - window_size` prefix tokens + entire window.
4. **Lock after budget:** Once global sequence length ≥ `token_budget`, selected prefix indices become **permanent** and are unioned with the trailing window on subsequent steps (`maintain_with_permanent`).

### 5.2 Stage 2 — Hybrid Sparse Attention (`HybridSparseAttention`)

At decode time, select up to `hsa_budget` tokens for attention:

1. Approximate scores: mean over GQA query groups of \( Q K^\top \) at the current query position (exact scores, not RocketKV's reduced-dimension approximation).
2. Take the top-`hsa_budget` stored tokens by score; the newest token (the query's own key) is always included.
3. Attention for this step runs over that subset only; the **cache keeps stage 1's selection** (audit B15, 2026-11-29: the subset used to be written back, and the whole permanent prefix was forced in, so `hsa_budget < token_budget` evicted permanently and dropped the recent window).

### 5.3 Global index tracking

Local cache indices differ from global sequence positions after eviction. The compressor maintains `current_global` and `permanent_prefix_global` per layer; attention masks are aligned/truncated to stored cache length.

### 5.4 FIDELITY

`RocketKVCompressor.reconstruction_error` and `attention_fidelity` measure **post-selection** kept tokens (not identity on full cache). This avoids misleading RMSE = 0 when tokens are evicted offline.

### 5.5 Sweep configs (Phase 5, legacy; R13 configurations are in §1)

| Label | token_budget | hsa_budget | window_size |
|---|---:|---:|---:|
| `rocketkv_r256` | 256 | 256 | 32 |
| `rocketkv_r512` | 512 | 512 | 32 |
| `rocketkv_r1024` | 1024 | 1024 | 32 |

When `token_budget ≥ seq_len`, no eviction occurs (compression ratio ≈ 1.0).

---

## 5a. SnapKV methodology

**Reference:** `quantizers/snapkv.py` → `compressors/snapkv.py` · Online: `framework/snapkv_online.py` · Taxonomy: **A (eviction)**

Prefill-only token eviction. Observation-window queries vote over prefix keys; 1D max-pool clusters neighbors; per-head top-k selects prefix tokens; trailing window always retained. Standard FP16 attention on compacted cache. No calibration.

Default hyperparameters: `max_capacity_prompt=1024`, `window_size=16`, `kernel_size=5`.

---

## 5b. Palu methodology

**Reference:** `quantizers/palu.py` → `compressors/palu.py` · Online: `framework/palu_online.py` · Taxonomy: **C (projection) + E (RoPE reconstruct path)**

G-LRD group-head low-rank factorization of the `k_proj` / `v_proj` weights (`group_size=4`, `compression_rate=0.5` defaults; the C2 pilot uses group size 1, rate 0.25).

- **Calibration (default, audit B14):** each layer's attention-input covariance `XᵀX` is accumulated over `calibration_samples × calibration_seq_len` (default 256 × 1024) tokens from the WikiText-2 **train** split, at seeded offsets (`calibration_seed`, fixed across eval seeds), disjoint from the test split BEHAVIOR scores. Each head group is factorized by a whitened SVD, `W S = U Σ Vᵀ` with `S Sᵀ = XᵀX / n` (Cholesky, damped), `A = U_r Σ_r^{1/2}`, `B = Σ_r^{1/2} V_rᵀ S⁻¹`, which minimizes `‖(W − AB) Xᵀ‖` on the calibration inputs (Palu's use of SVD-LLM whitening). `calibration="none"` gives the data-free weight SVD, far lossier (Qwen3-0.6B at rate 0.25 on CPU: 13.3 nats vs 2.5 calibrated).
- **Online (BEHAVIOR / SYSTEM):** `framework/palu_online.py` runs the factorized projections (`h = x Bᵀ`, `K = h Aᵀ`, then the model's own k-norm and RoPE). Each token's K/V is stored once, never recompressed, and counted at the latent width. Reconstruction cost over the cache is not separately timed, so SYSTEM understates Palu's overhead.
- **FIDELITY (2026-11-29):** scores the online reconstruction, not a cache SVD: `palu_fidelity_reconstruction` passes each layer's attention input from the reference forward through the factorized projections, k-norm, key scaling and RoPE, so K̂/V̂ equal what the engine stores and differ from the cached K/V only by Palu's low-rank error on identical inputs.
- **MLA:** undefined (no `k_proj` / `v_proj`; MLA's `kv_b_proj` is already the low-rank factor). Sweeps skip it on MLA models.
- **Not implemented:** Fisher-information rank search and low-rank-aware quantization.
- **Offline cost:** `cost.offline` reports the calibration dataset, token count and measured time (calibration forward passes plus factorization).

---

## 6. Evaluation methodology

Orchestrator: `eval/runner.py` (`EvaluationRunner.run()`) · Modal worker: `modal_app/worker.py` (same code path). Every run produces three independent branches instead of an offline/online split — FIDELITY always runs (single forward pass, cheap); BEHAVIOR and SYSTEM sub-metrics are opt-in flags since each adds its own `KVCacheEngine.generate()` pass.

```text
KVBench
   │
   ├── FIDELITY   — did the transformation preserve the KV representation and attention behavior?
   ├── BEHAVIOR   — does the model still behave correctly after KV transformation?
   └── SYSTEM     — does the compression actually make inference better?
```

### 6.1 FIDELITY (`eval/fidelity/`)

Single forward pass with `use_cache=True`, `output_hidden_states=True`:

| Metric | Module | Definition |
|---|---|---|
| Key / value RMSE | `eval/fidelity/representation.py` | Mean over layers of RMSE(compress→decompress); uses the compressor's `reconstruction_error` hook when available (e.g. RocketKV's post-selection semantics), else the round trip directly |
| Relative reconstruction error | `eval/fidelity/representation.py` | \( \lVert x - \hat{x} \rVert_2 / \lVert x \rVert_2 \), always via `compress_kv` → `decompress_kv` round trip |
| Cosine similarity | `eval/fidelity/representation.py` | \( \cos(x, \hat{x}) \) on flattened K/V, always via the same round trip |
| Attention MSE/RMSE/cosine/max error | `eval/fidelity/attention.py` | Compare \(QK^\top/\sqrt{d}\) before vs after compression |
| Attention-output RMSE | `eval/fidelity/attention.py` | RMSE between \(\mathrm{softmax}(\text{scores})V\) computed from FP scores vs. quantized scores (same reconstructed V both sides) — what actually reaches the next layer, not just the raw score error |
| Attention-distribution KL divergence | `eval/fidelity/attention.py` | \( \mathrm{KL}(\mathrm{softmax}(\text{scores}_{fp}) \Vert \mathrm{softmax}(\text{scores}_{quant})) \), row-mean over query positions |
| Compression ratio / actual memory reduction / metadata overhead | `eval/fidelity/memory.py` | Uncompressed vs compressed bytes, ratio, eff. bits/KV, `shared_metadata_bytes`; hybrid models also report `kv_compression_ratio` + `recurrent_state_bytes` via `compress_state()` |
| Recurrent state preservation (hybrid only) | `eval/fidelity/recurrent.py` | Exact Mamba state preservation \(R'_t = R_t\) after K/V compress round-trip; `applicable=False` on conventional models |

**Attention fidelity window:** the last `min(attention_fidelity_tokens, L, 128)` query/key positions (`attention_fidelity_tokens` is 512 in `configs/eval.yaml`, capped at 128 by `ATTENTION_FIDELITY_MAX_TOKENS`) to limit \(O(n^2)\) memory. The H4 context proxy (amendment (d)) uses the same 128 trailing queries but attends to every stored key.

**Method-specific attention path:**

- QJL / RocketKV: `compressor.attention_fidelity()` (estimator or post-selection) — this hook returns distortion scalars only, not the raw quantized score tensor, so attention-output RMSE / KL divergence are `None` for these layers (documented in `eval/fidelity/attention.py`)
- Others (including QJL's `estimate_attention_scores` path and the default compress→decompress path): raw quantized scores are available, so attention-output RMSE / KL divergence are computed

**State isolation:** `compressor.reset_state()` after FIDELITY, before BEHAVIOR/SYSTEM.

### 6.2 BEHAVIOR (`eval/behavior/`)

Runs through `KVCacheEngine`, i.e. compressed KV actually driving autoregressive decode — not a single forward pass. **Order constraint:** baseline PPL runs **before** `KVCacheEngine` construction (RocketKV/QJL patch attention).

| Metric | Module | Protocol | Default |
|---|---|---|---|
| Perplexity (baseline) | `eval/behavior/task_quality.py` | One standard HF forward; NLL over the **same positions** as the compressed run (the last `DEFAULT_PPL_DECODE_TOKENS = 64`; ≤ half the sequence for short inputs) | on (`include_baselines`) |
| Perplexity (compressed) | `eval/behavior/task_quality.py` | Prefill `seq_len − 64` tokens via `engine.step` (logits unscored except the last), compress, then teacher-force the last 64 tokens one `engine.step` at a time reading the compressed cache; explicit mask + logical position_ids. Same protocol for every compressor (audit B1; see `docs/audits/GEMMA3_POST_OVERHAUL_AUDIT.md`). **Not comparable with PPL from before 2026-10-01.** | **on** |
| Retrieval | `eval/behavior/retrieval.py` | Needle-in-haystack: unique numeric code embedded at a controlled depth in a synthetic filler context; exact-match accuracy on recall via `engine.generate` | **on** (default; off in `c2_grid`) |
| RULER-style retrieval (R14, medium) | `eval/behavior/ruler.py` | NIAH single / multi-key (3 distractor keys) / multi-value (3 values), natural WikiText-2 *train* haystack, needle depths 0.1 / 0.5 / 0.9, `KV_RULER_TRIALS` (default 2) trials per cell, RULER base-model completion template; score = fraction of expected values in the completion | opt-in (`--ruler`; on in `c2_grid`) |
| Instruction following | `eval/behavior/instruction_following.py` | Yes/no format-constrained prompts; fraction of completions that are a single word from the allowed set, checked structurally (not content-correctness) | **on** (default) |
| Reasoning | `eval/behavior/reasoning.py` | Synthetic multi-step add/subtract chains; exact-match accuracy on the final integer | opt-in (`--reasoning`) |

**PPL formula:** \( \mathrm{PPL} = \exp\left(\frac{1}{N}\sum_i \mathrm{NLL}_i\right) \) over scored tokens in sliding windows.

**Compressed PPL scoring:** For each stride window, score tokens from `prev_end_loc + 1` through `end_loc - 1` using logits from incremental decode.

Retrieval/instruction-following/reasoning are synthetic, generated in-repo (no external benchmark dependency, no license/contamination risk) — deliberately simple so a compressor's BEHAVIOR failure mode is legible, not because the framework can't run LongBench/RULER-scale tasks. See `docs/CURRENT_STATE.md` for known coverage limits.

### 6.3 SYSTEM (`eval/system/`)

Also runs through `KVCacheEngine`. Answers whether compression actually helps inference, not just whether it shrinks the cache — a method with a higher compression ratio (FIDELITY/memory) can still lose here if it adds enough per-step compute.

| Metric | Module | Protocol | Default |
|---|---|---|---|
| TTFT | `eval/system/latency_throughput.py` | Wall-clock time of the first `engine.step()` call (prefill + compressing the full prompt's KV) | **on** |
| Inter-token latency (ITL: mean/p50/p99) | `eval/system/latency_throughput.py` | Wall-clock time of each subsequent `engine.step()` call | **on** |
| Decode latency, tokens/sec, end-to-end latency | `eval/system/latency_throughput.py` | Derived from the same step loop | **on** |
| Peak VRAM / device memory | `eval/system/vram.py` | CUDA peaks; MPS polled allocator; CPU/MPS also report process RSS | opt-in (`--peak-memory`) |
| GPU / compute utilization | `eval/system/gpu_utilization.py` | NVML GPU % on CUDA; process CPU % on MPS/CPU | opt-in (`--gpu-utilization`) |
| Compress/decompress time | `eval/system/kernel_cost.py` | Wraps `compress_kv`/`decompress_kv`, plus `compress_layer_from_kv` (RocketKV) and layer `decompress` | opt-in (`--kernel-cost`) |
| Attention execution time (proxy) | `eval/system/kernel_cost.py` | Total step time minus measured compress/decompress time | opt-in (`--kernel-cost`) |
| Memory bandwidth (analytical) | `eval/system/memory_bandwidth.py` | \( 2 \times \sum_{\text{steps}} \text{cache.nbytes} \) (decompress-read + recompress-write per step) ÷ elapsed time | opt-in (`--memory-bandwidth`) |
| Actual KV memory | `eval/runner.py` | `fidelity.memory.compressed_bytes`, threaded into `SystemMetrics.actual_kv_memory_bytes` | via `run_system=True` |

**Kernel-cost timing:** `evaluate_kernel_cost` wraps `compress_kv`, `decompress_kv`, optional `compress_layer_from_kv` (RocketKV online path), and layer-level `decompress`, with reentrancy guard so nested `decompress_kv` calls inside `decompress()` are not double-counted.

### 6.4 Shared baseline

Identity baseline (`identity_baseline`) runs once under Modal preset `baseline`. Method jobs report `perplexity_baseline` per job (should match shared baseline within noise).

### 6.5 COST (`eval/cost/`)

Every evaluation run produces a unified **cost** block (Phase 3) aggregating compression storage, offline calibration, and online inference timing. Enabled by default; disable with `--skip-cost`.

| Block | Fields | Source |
|---|---|---|
| Compression | `theoretical_compression_ratio`, `actual_compression_ratio`, `actual_memory_reduction_bytes`, `metadata_overhead_bytes` | Compressor hooks + FIDELITY/memory |
| Offline cost | `calibration_required`, `calibration_dataset`, `calibration_tokens`, `calibration_time_ms`, `calibration_memory_bytes` | `compressor.offline_cost_metadata()` |
| Online cost | `compression_time_ms`, `decompression_time_ms`, `attention_cost_ms`, `end_to_end_decode_cost_ms` | SYSTEM/kernel_cost (opt-in) + SYSTEM/latency_throughput |

**Offline calibration:** TurboQuant reports Lloyd-Max centroid build time (Gaussian synthetic, 1M samples) measured at compressor init. QJL and RocketKV declare calibration-free (fixed-seed projections / online token selection). Identity has no offline cost.

**Online detail:** Compress/decompress/attention breakdown requires `--kernel-cost`; end-to-end decode cost comes from default throughput metrics.

**Oaken taxonomy (Phase 26):** Every `cost` export includes `oaken_layers` — five layers separating *offline evaluation* (FIDELITY metrics, not monetary cost) from *offline preprocessing* (calibration), *online transformation*, *online attention*, and *end-to-end serving*. See `eval/cost/oaken_taxonomy.py`.

**Benchmark dimensions (Phase 27):** Every `cost` export includes `benchmark_dimensions`: `calibration_*`, `stateful`, `online_overhead_ms_per_token`. Table export: `python scripts/export_method_benchmark_table.py`. CSV columns also in `ResultReporter.save_summary_csv()`.

**Workload scope:** the R13 grid ran WikiText-2 ΔNLL (the quality metric every hypothesis uses), the RULER-style retrieval suite (R14, medium scale) and instruction following, plus SYSTEM throughput. Synthetic reasoning was off. One dataset family only, so do not claim multi-workload generalization. (Earlier Phase-28 note, superseded: the grid was once planned as PPL + throughput only.)

### 6.6 Taxonomy (`compressors/taxonomy.py`, Phase 4)

Every `EvaluationResult` includes a `taxonomy` block classifying the compressor by mechanism:

| Category | Code | Examples in repo |
|---|---|---|
| Eviction | A | SnapKV |
| Quantization | B | TurboQuant, QJL, identity |
| Projection | C | Palu |
| Hybrid | D | RocketKV |
| Modified attention | E (secondary) | QJL, RocketKV, Palu (RoPE path) |

### 6.7 Pareto analysis (`eval/pareto/`, Phase 9)

After sweeps, compute non-dominated trade-offs from job JSON or `EvaluationResult` lists:

| View | Axes | Use |
|---|---|---|
| **2D (paper figure)** | max compression ratio vs min `log10(PPL / baseline)` | `compute_frontier_2d()` — matches `plot_pareto.pdf` |
| **3D** | + max tokens/sec | `compute_pareto_frontier()` with quality / memory / speed |

**CLI:** `python scripts/analyze_pareto.py results/archive/2026-07_legacy_phase5/phase5_modal_baseline/*.json results/archive/2026-07_legacy_phase5/phase5_modal_sweep_128_256_512/*.json --context-length 512 --output-dir results/pareto`

**Reporter:** `ResultReporter.save_pareto(results, context_length=512)` writes `pareto_ctx512.json` and `plot_pareto_ctx512.pdf`.

Legacy Phase-5 bundles (`section_a_fidelity` / `section_b_inference`) and new three-branch `to_dict()` payloads are both supported.

### 6.8 Cross-dimensional analysis (`eval/cross_dim/`, Phases 24–25)

Compute Pearson correlations across metric axes and export trade-off figures from the same job JSON / `EvaluationResult` lists used for Pareto analysis.

> **2026-11-24:** Pearson alone is not sufficient evidence under the adopted reframe. Spearman/Kendall τ, bootstrap CIs, per-architecture grouping, cross-architecture ranking agreement and held-out prediction are planned (E5 / R8 in [`RESEARCH_REDESIGN_PLAN.md` → Part 0](../RESEARCH_REDESIGN_PLAN.md#part-0--reframe-adoption-and-master-status-2026-11-24)). The "Phase 23 finding" column below refers to the retired F1–F7 findings; the corresponding hypotheses are now H4 (proxy validity) and H6 (ratio vs speed) in [`RESEARCH_REFRAME_AND_PRIOR_ART.md` §5.1](../RESEARCH_REFRAME_AND_PRIOR_ART.md#51-hypotheses-frozen-2026-11-25).

| Pair | Metrics | Phase 23 finding |
|---|---|---|
| Theoretical ↔ measured compression | `cost.compression.theoretical_compression_ratio` ↔ `fidelity.memory.compression_ratio` | F2 |
| Compression ↔ quality | `compression_ratio` ↔ `perplexity_ratio` | F2 |
| Reconstruction ↔ quality | `attention_rmse` ↔ `perplexity_ratio` | F1 |
| Reconstruction ↔ task accuracy | `attention_rmse` ↔ `retrieval.exact_match_accuracy` | F1 (when BEHAVIOR tasks run) |
| Memory ↔ throughput | `compression_ratio` ↔ `tokens_per_second` | F3 |
| Online overhead ↔ throughput | `online_overhead_ms` ↔ `tokens_per_second` | F3 |

**Quality score** (trade-off plots): `1 / (1 + max(0, log10(PPL/baseline)))` — higher is better BEHAVIOR proxy.

**CLI:**

```bash
python scripts/analyze_cross_dim.py \
  results/archive/2026-07_legacy_phase5/phase5_modal_baseline/*.json \
  results/archive/2026-07_legacy_phase5/phase5_modal_sweep_128_256_512/*.json \
  results/archive/2026-07_legacy_phase5/phase5_modal_qjl/*.json \
  results/archive/2026-07_legacy_phase5/phase5_modal_rocketkv/*.json \
  --context-length 512 --exclude-identity \
  --output-dir results/cross_dim
```

**Outputs:** `correlations_ctx512.json`, `plot_tradeoff_ctx512.pdf` (Quality↔Memory + Quality↔Speed panels), `plot_correlation_ctx512.pdf` (Pearson bar chart). Optional `--3d` for `plot_tradeoff_3d_ctx512.pdf`.

**Reporter:** `ResultReporter.save_cross_dim(results, context_length=512)`.

**Tests:** `tests/test_cross_dim_analysis.py`.

Point IDs use job `label` when present (e.g. `rocketkv_r256_ctx512`) so distinct configs at the same context do not collapse during bundle merge.

### 6.9 Hardware-aware evaluation (`eval/hardware/`, Phase 10)

**Scope:** one **single NVIDIA GPU per job** on Modal (`gpu=a10g` with `[a10g, l4, any]` fallbacks). A multi-GPU tier matrix (A100 / H100 / RTX 4090) is **not** automated — change `configs/modal.yaml` and rerun manually if needed.

Every run exports a top-level `hardware` block (`EvaluationResult.hardware`) plus the hardware axis inside `controlled_conditions.fixed.hardware`:

| Field | Source |
|---|---|
| `device_name`, `total_memory_bytes`, `compute_capability`, `driver_version` | `nvidia-smi` + `torch.cuda` when CUDA available |
| `configured_gpu`, `gpu_fallbacks` | `configs/modal.yaml` / env |
| `execution_platform` | `KV_EXECUTION_PLATFORM` (`local` vs `modal`) |
| `single_gpu_policy`, `multi_gpu_matrix` | Always `true` / `false` (documents no multi-GPU matrix) |

**Modal reference path:** image sets `KV_EVAL_DEVICE=cuda`, `KV_EXECUTION_PLATFORM=modal`, `KV_HARDWARE_PROFILE=<reference_gpu from the Modal config>` (NVIDIA A10 for every R13 job; NVIDIA A10G in the legacy `configs/modal.yaml`), `KV_COLLECT_HARDWARE_METRICS=1`. Worker enables peak VRAM + GPU utilization on every job (`pynvml` in `requirements-modal.txt`).

**Local dev:** MPS/CPU by default; stamp a reference label with `KV_HARDWARE_PROFILE=NVIDIA A10` or pass `--hardware-metrics` on CUDA hosts to mirror Modal SYSTEM collection.

**Reporting:** `ResultReporter.save_summary_csv()` and `modal_app/merge.py` flatten hardware + `peak_vram_*` + `gpu_util_*` columns.

---

## 7. Phase 5 sweep design

> **Historical.** This is the 2026-07/08 legacy grid (Qwen3-1.7B, OLMo2-1B); its bundles are invalid per the Oct-2026 audit. The reframe grid that replaced it (six architectures, 2,048 tokens, 2×/4×, 8 seeds) ran as R13 (2026-12-01; design R11) in [`RESEARCH_REDESIGN_PLAN.md` → Part 0](../RESEARCH_REDESIGN_PLAN.md#part-0--reframe-adoption-and-master-status-2026-11-24).

| Preset | Jobs | Configs × contexts |
|---|---|---|
| `baseline` | 3 | identity × {128,256,512} |
| `turboquant` | 12 | 4 configs × {128,256,512} |
| `qjl` | 3 | qjl_default × {128,256,512} |
| `rocketkv` | 9 | r256/r512/r1024 × {128,256,512} |

Parallelism: one Modal GPU per job (`eval_worker.spawn_map`). Within-job PPL is sequential by design.

Result bundles: `results/archive/2026-07_legacy_phase5/phase5_modal_*/` with `jobs/*.json`, merged CSV/JSON, `manifest.json`.

---

## 8. Known methodological limits

See [CURRENT_STATE.md](CURRENT_STATE.md):

- Valid results come only from the R13 clean grid; the legacy bundles and the Gemma3 bundle were invalidated by the Oct-2026 audit ([GEMMA3_POST_OVERHAUL_AUDIT.md](../audits/GEMMA3_POST_OVERHAUL_AUDIT.md)) and are kept for learning
- Single dataset family (WikiText-2) and 2,048 tokens; 4,096 tokens and the 8× budget are future work (§11)
- H4 is inconclusive, partly because its frozen rule could not fire at 2×/4×; a redesign is planned but deferred ([reframe doc §5.4](../RESEARCH_REFRAME_AND_PRIOR_ART.md#54-h4-redesign-planned-deferred-not-run-2026-12-02))
- Whether FIDELITY predicts BEHAVIOR is an open, conditional question (hypothesis H4), not a settled "does not predict"
- TurboQuant online throughput dominated by per-step compress/decompress
- Legacy QJL/RocketKV catastrophic PPL on Qwen3-1.7B is **not** trustworthy: it predates audit fixes B2/B3/B6/B8
- BEHAVIOR's retrieval/reasoning/instruction-following are synthetic in-repo generators, not external benchmarks — legible failure modes, not benchmark-scale coverage
- SYSTEM's peak memory and utilization now work on MPS/CPU (MPS allocator polling + process RSS; process CPU % when NVML unavailable)

---

## 9. Historical run ordering and forward-looking scope

**Recommended first evaluation run** (the order the original TurboQuant Phase 1 validation actually used, before Phase 5's full sweep grid existed — still a reasonable order for smoke-testing a new compressor or model): (1) Memory Compression, (2) Attention Preservation, (3) Perplexity (WikiText-2), (4) Throughput — i.e. cheapest/fastest-to-compute FIDELITY metrics first, BEHAVIOR next, SYSTEM last.

**Long-context scaling (R5 / E2):** 2,048 tokens run on all six models (the R13 grid); 4,096 is future work. Earlier note (2026-11, before R5 landed): contexts then topped out at 512 in `configs/model.yaml`; the shortlist's common ceiling is ~4K (OLMo2-1B `max_position_embeddings` = 4096). The most valuable follow-up sweep is running all three branches (FIDELITY/memory, BEHAVIOR/perplexity+retrieval, SYSTEM/throughput+VRAM+bandwidth) at 4K/8K/16K/32K — this is where KV compression matters most, and where needle-in-haystack retrieval becomes a real test of "does compression lose buried information" rather than a near-trivial short-context check. Tracked as R5 in [`RESEARCH_REDESIGN_PLAN.md` → Part 0](../RESEARCH_REDESIGN_PLAN.md#part-0--reframe-adoption-and-master-status-2026-11-24).


## 10. MLA caches (E4, 2026-11-29)

HF's eager `DeepseekV3Attention` caches the expanded per-head K/V (TinyDeepSeek: 4 × (64 + 32) = 384 elements per token per layer). With `mla_cache: native` (`--mla-cache native`, `EvalJobSpec.mla_cache`), `framework/mla_native.py` caches only `c_kv = kv_a_layernorm(kv_a_proj_with_mqa(x)[:256])` and the rotated RoPE key `k_pe` (32): 288 elements, in the K and V slots. Each step expands them through `kv_b_proj`; with identity this equals HF's computation (test tolerance 1e-3 nats per token, observed 1.5e-5).

| Method | Expanded cache | Native latent |
|---|---|---|
| identity, TurboQuant | per-head K/V | `c_kv` (key slot) and `k_pe` (value slot), per token |
| SnapKV | per-head selection | one token set per layer: window votes over expanded keys, summed over heads |
| RocketKV | one stage-1 set per layer | same set, applied to latent rows; HSA over expanded keys |
| QJL | yes | **undefined** (QJL keeps values exact; the latent is also the value source) |
| Palu | **undefined** | **undefined** |

FIDELITY on the native cache: representation metrics on `c_kv` / `k_pe`; attention metrics on the expansion of the stored and of the round-tripped latents. `fidelity.memory` records `cache_representation`, `mla_expanded_kv_bytes`, `mla_native_kv_bytes` and `kv_ratio_vs_native_latent` (compressed bytes against a native deployment), for H3(a).

## 11. Scope limits and future work (amendment (c), 2026-11-29)

The clean grid runs at 2048 tokens with nominal budgets 2× and 4×. Not covered, and stated as limitations: 4096-token context (so H2 and H6 compare 512 with 2048), the 8× budget, full RULER at ≥ 4K, Palu's Fisher rank search and low-rank-aware quantization, RocketKV's reduced-dimension score approximation, and physically bit-packed storage (compressed sizes are accounted from payload bits, not measured from allocator memory).
