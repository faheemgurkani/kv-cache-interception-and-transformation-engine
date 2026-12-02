# System Design — KV Cache Interception and Transformation Engine

**Purpose:** controlled KV interception and transformation under matched conditions — not “run N compressors and pick a winner.” Fixed model + input + decode loop + eval stack; **only `compressors/` changes per method.**

This is a **controlled interception environment**, not a single-algorithm reproduction. The engine provides unified KV interception, plug-in compressors, and three evaluation branches — **FIDELITY** (did the transformation preserve the KV representation and attention behavior?), **BEHAVIOR** (does the model still behave correctly after KV transformation?), and **SYSTEM** (does the compression actually make inference better?). Published KV-compression papers propose new algorithms; this repo standardizes how those algorithms are measured under the same incremental inference path.

## Phase 6: controlled comparison

```text
                    SAME MODEL
                        │
                    SAME INPUT
                        │
                 SAME DECODE LOOP
                        │
          KV INTERCEPTION (KVCacheEngine)
                        │
          Compressor A  vs  Compressor B   ← only variable axis
                        │
             FIDELITY / BEHAVIOR / SYSTEM
```

Every run records the contract in `EvaluationResult.controlled_conditions` (`eval/controlled_conditions.py`): fixed axes (model, tokenizer, dataset, input construction, context/generation length, batch size, decode loop, greedy decoding config, hardware profile, enabled metrics) vs. variable axes (compressor + compression budget). Export via `to_dict()["controlled_conditions"]`. Override reference GPU label with `KV_HARDWARE_PROFILE`.

## Architecture

```text
Tokenizer → Model Forward → KV Cache → KVCacheEngine → KVCompressor → Attention → Next tokens
                                                                    │
                                              TurboQuant | QJL | RocketKV | SnapKV | Palu | identity
```

| Layer | Directory | Swappable? |
|---|---|---|
| Model | `framework/model.py` | No |
| KV interception | `framework/kv_engine.py`, `framework/kv_cache.py` | No |
| Compression | `compressors/`, `quantizers/` | **Yes** |
| Taxonomy | `compressors/taxonomy.py` | Metadata only |
| Evaluation | `eval/`, `reporting/` | No |

## Model

Six study models, one per attention class: OLMo2-1B (MHA), Qwen3-0.6B (GQA), Gemma3-270M (MQA + sliding window), TinyDeepSeek-0.5B (MLA; expanded or native latent cache), Falcon-H1-0.5B (Mamba-2 hybrid), Qwen3.5-0.8B (Gated-DeltaNet hybrid); see [MODEL_ARCHITECTURE_MATRIX.md](MODEL_ARCHITECTURE_MATRIX.md). `configs/model.yaml` still defaults to the legacy Qwen3-1.7B (GQA, 8 KV heads, head dim 128) for local runs.

```python
AutoModelForCausalLM.from_pretrained(..., dtype=<checkpoint dtype; bf16 on GPU for the grid models>, attn_implementation="eager")
```

**Eager attention is required.** FlashAttention / fused SDPA hide or fuse `past_key_values`; compression hooks need explicit per-layer K/V tensors.

## KVCacheEngine

`framework/kv_engine.py` intercepts between steps:

1. Decompress stored payloads → `DynamicCache`
2. Model forward with `past_key_values`
3. Compress **only new token positions** (incremental — re-compressing full cache caused NaN PPL)

Model always sees decompressed FP16 K/V. Swap compressors without touching the engine or eval code.

## KVCompressor interface

`compressors/base.py`:

```python
class KVCompressor(ABC):
    def compress_kv(self, tensor, layer=0, mode="key") -> object: ...
    def decompress_kv(self, payload, mode="key") -> Tensor: ...
    def compress(self, key, value, layer=0) -> CompressedKV: ...
    def decompress(self, compressed) -> tuple[Tensor, Tensor]: ...
```

## Compressors

### TurboQuant

`quantizers/turboquant_pipeline.py` → `compressors/turboquant.py`

Pipeline: pad → WHT → Lloyd-Max → residual → optional QJL on values → store.

Stages: `wht_only`, `wht_quant`, `wht_quant_residual`, `full`. Shared Lloyd-Max centroids via `shared_storage_bytes()`.

### QJL

`quantizers/qjl_pipeline.py` → `compressors/qjl.py`

Keys: `sign(S @ k) + ||k||` (Gaussian S, fixed seed; strict ±1 signs). Values: FP16 passthrough.

FIDELITY: `attention_fidelity()` / `estimate_attention_scores()`. BEHAVIOR: online **estimator** via `framework/qjl_online.py`.

### RocketKV

`quantizers/rocketkv.py` → `compressors/rocketkv.py`

Stage 1: permanent token filter (SnapKV-style). Stage 2: HSA dynamic top-k.

Online: `framework/rocketkv_online.py` patches Qwen3 eager attention. Baseline metrics run **before** engine construction.

### SnapKV

`quantizers/snapkv.py` → `compressors/snapkv.py` · Taxonomy: **A (eviction)**

Prefill-only observation-window voting + 1D max-pool + per-head top-k. Standard attention on retained FP16 K/V. Online: `framework/snapkv_online.py` (compress once when `q_len == kv_len ≥ max_capacity_prompt`).

### Palu

`quantizers/palu.py` → `compressors/palu.py` · Taxonomy: **C (projection) + E (modified attention under RoPE)**

G-LRD truncated-SVD on k/v projection weights; latent H cached via low-rank compression. Offline FIDELITY uses post-hoc SVD on K/V tensors; online binds weight factors via `framework/palu_online.py`.

### KIVI

Stub in `compressors/kivi.py` — not implemented.

## Evaluation

Three branches instead of an offline/online split — `eval/runner.py` (`EvaluationRunner.run()`) always runs FIDELITY; BEHAVIOR defaults to perplexity + retrieval + instruction following and SYSTEM to latency/throughput, with the other sub-metrics opt-in.

**FIDELITY** (`eval/fidelity/`, single offline forward pass): tensor RMSE/relative-error/cosine similarity (`representation.py`), QK^T score MSE/RMSE/cosine/max-error + attention-output RMSE + attention-distribution KL divergence (`attention.py`), compression ratio + actual bytes + metadata overhead (`memory.py`), hybrid recurrent exact-preservation (`recurrent.py`).

**BEHAVIOR** (`eval/behavior/`, through `KVCacheEngine`): perplexity with compressed KV driving a 64-token teacher-forced decode after prefill (`task_quality.py`, on by default), needle-in-haystack retrieval (`retrieval.py`, on by default), instruction-following format compliance (`instruction_following.py`, on by default), synthetic arithmetic reasoning (`reasoning.py`, opt-in).

**SYSTEM** (`eval/system/`, through `KVCacheEngine`): TTFT + inter-token latency (mean/p50/p99) + tokens/sec + end-to-end latency (`latency_throughput.py`, on by default), peak device/process memory (`vram.py`, opt-in; CUDA/MPS/CPU), analytical KV-bandwidth (`memory_bandwidth.py`, opt-in), compress/decompress vs. rest-of-forward-pass time including RocketKV `compress_layer_from_kv` (`kernel_cost.py`, opt-in), NVML GPU util or process CPU util fallback (`gpu_utilization.py`, opt-in).

Orchestrator: `eval/runner.py`. WikiText-2 samples concatenated to target length via `data/loader.py`.

Results: [R13 clean grid](../results/r13/R13_LOCAL_ANALYSIS_LOG.md) (current) · legacy, invalid: [Qwen3-1.7B](../results/archive/qwen3_1.7b/PHASE5_EVAL_RESULTS.md), [OLMo2-1B](../results/archive/olmo2_1b/PHASE5_EVAL_RESULTS.md) · engine checks: [5-model shortlist](../results/shortlist_5model_eval/) · Reproducibility: [REPRODUCIBILITY.md](../reproducibility/REPRODUCIBILITY.md). Known limits: [CURRENT_STATE.md](../methodology/CURRENT_STATE.md).

Methodology: [METHODOLOGY.md](../methodology/METHODOLOGY.md) · Equations: [MATHEMATICS_AND_ALGORITHMS.md](../methodology/MATHEMATICS_AND_ALGORITHMS.md).

## Runtimes

| | Local | Modal |
|---|---|---|
| Device | MPS / CPU | CUDA (`KV_EVAL_DEVICE=cuda`) |
| Use | pytest, smoke | Full sweeps |
| Entry | `scripts/run_eval.py` | `modal_app/sweep.py` |

Modal details: [REPRODUCIBILITY.md §11](../reproducibility/REPRODUCIBILITY.md)

## Phase 32: conceptual model (end-to-end story)

After Phases 1–28, the engine implements this pipeline (paper figure + narrative target):

```text
                         KVBench
                            │
                 KV INTERCEPTION LAYER          ← framework/kv_engine.py
                            │
                    Original KV Cache
                            │
             ┌──────────────┼──────────────┐
             │              │              │
          Eviction      Quantization    Projection   ← compressors/taxonomy.py A–E
             │              │              │
             └──────────────┼──────────────┘
                            │
                     Transformed KV
                            │
                    Same Decode Loop          ← eval/controlled_conditions.py
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
     FIDELITY            BEHAVIOR             SYSTEM
   eval/fidelity/      eval/behavior/       eval/system/
        │                   │                   │
    Reconstruction       PPL (paper)         TTFT / ITL
    Attention            Retrieval*          Throughput
    Memory               Instruction*        VRAM / GPU util*
                        Reasoning*           Kernel cost*
        │                   │                   │
        └───────────────────┼───────────────────┘
                            ↓
              eval/cost/ + eval/pareto/ + eval/cross_dim/
                            ↓
                 QUALITY / MEMORY / SPEED
                            ↓
                  Research Findings F1–F7

    * BEHAVIOR retrieval/IF/reasoning + extended SYSTEM metrics: engine default/opt-in;
      current paper grid = WikiText PPL + tok/s only (Phase 28 scope).
```

**Analysis exports:** `scripts/analyze_pareto.py` (F7), `scripts/analyze_cross_dim.py` (Pearson), and the hypothesis analyses with rank statistics and bootstrap CIs (E5): `scripts/analyze_rank_transfer.py` (H1, H3b), `scripts/analyze_proxy_validity.py` (H4), `scripts/export_realized_savings.py` (C1, H2), `scripts/analyze_break_even.py` (H5), `scripts/analyze_speedup.py` (H6), `scripts/export_method_benchmark_table.py` (Phase 27).

**Literature map:** [`docs/literature/LITERATURE_ALIGNMENT.md`](../literature/LITERATURE_ALIGNMENT.md) · **Research framing (adopted 2026-11-24):** [`docs/RESEARCH_REFRAME_AND_PRIOR_ART.md`](../RESEARCH_REFRAME_AND_PRIOR_ART.md) (supersedes the Phase 33 one-sentence identity).

## Non-goals

CoreML, Ollama/GGUF (no KV access), MLX, FlashAttention, multi-GPU layer split.

## File map

```text
framework/     model, kv_engine, kv_cache, device, rocketkv_online
compressors/   identity, turboquant, qjl, rocketkv, kivi (stub)
quantizers/    hadamard, lloyd_max, turboquant_pipeline, qjl_pipeline, rocketkv
eval/          fidelity/, behavior/, system/, runner
modal_app/     worker, sweep, job_spec, merge
configs/       model.yaml, eval.yaml, modal.yaml, modal_sweeps.yaml
```
