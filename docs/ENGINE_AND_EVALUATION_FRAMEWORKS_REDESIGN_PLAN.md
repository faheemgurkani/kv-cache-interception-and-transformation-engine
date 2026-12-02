# Engine and Evaluation Frameworks Redesign Plan

## Part 0 — Post-audit status and reframe engine work (2026-11-24)

> **Read this first.** Part 0 corrects the 2026-08-19 verdict below and lists the engine work that the adopted reframe needs. Master status for all work packages (R0–R17) lives in [`RESEARCH_REDESIGN_PLAN.md` → Part 0](RESEARCH_REDESIGN_PLAN.md#part-0--reframe-adoption-and-master-status-2026-11-24); this section only details the engine items (E1–E8), which map onto those IDs.

### 0.1 Correction to the 2026-08-19 verdict

The 2026-08-19 audit below says the redesign is "implemented, hardened, and tested" and that "all five shortlist models run end-to-end eval". Two corrections:

1. **"Run end-to-end eval" means the reference tests pass**, not that valid results exist. Only Gemma3-270M has a measured bundle (18 jobs), and the Gemma3 post-overhaul audit found it unusable. Falcon-H1 and TinyDeepSeek have no result files.
2. **"Hardened" was premature.** The Oct-2026 audit ([`audits/GEMMA3_POST_OVERHAUL_AUDIT.md`](audits/GEMMA3_POST_OVERHAUL_AUDIT.md)) found eight critical/high engine and eval bugs (B1–B8, S1, P1) after that verdict. All are fixed and committed (#201–#204); Modal verification passed on 2026-11-27 (E1 below).

The compatibility work itself (adapters, gates, hybrid state interface, MLA expanded path) remains correct and is the foundation the reframe needs.

### 0.2 Engine work packages for the reframe

Legend: ✅ done · 🟡 partial · ❌ not started · ⛔ blocked.

| ID | Maps to | Item | Status | Detail |
|---|---|---|---|---|
| **E1** | R1, R2 | Audit fixes (engine, eval, provenance, Modal guard) | ✅ local + Modal (2026-11-27) | Committed #201–#204, plus B9/M1 in #208. `audit_verify` passed on Modal account `i220485` at clean commit `3523079` (see the audit's verification log) |
| **E2** | R5 | Long-context support (≥ 2–4K) | 🟡 2K done (2026-11-29), 4K deferred | Jobs take ctx from the sweep CLI (`--context-lengths 2048`) or the preset (`c2_grid`: 2048; `h2_memory` and `h6_speed`: 512 and 2048). The full C2 pilot ran every method at 2K on Qwen3-0.6B, Gemma3-270M and Falcon-H1 and exposed B10–B14, all fixed. The engine caches each stored payload's decompressed tensor for pure compressors (#220, bit-identical): TurboQuant 4 / 14 / 19 min per 2K job (Gemma3 / Qwen3 / Falcon-H1, from 39 / 160 / > 180), calibrated Palu ≤ 10 min. **QJL (2026-11-29):** memoized key reconstruction plus per-layer reuse of the stacked sign/norm tensors (`quantizers/qjl_pipeline.py::_stacked_sketches`), bit-identical, 2.6× faster on CPU at 1K. 4K is future work (user decision, amendment (c)). Common ceiling ~4K (`max_position_embeddings`: OLMo2 4096, Falcon-H1 16384, Gemma3 32768, Qwen3-0.6B 40960, Qwen3.5 262144, TinyDeepSeek 163840) |
| **E3** | R6 | GDN hybrid (Qwen3.5-0.8B-Base) | ✅ local (2026-11-29) | `Qwen/Qwen3.5-0.8B-Base` loads as `Qwen3_5ForCausalLM` (text model of the multimodal checkpoint). K/V-bearing layers are iterated by model index (`framework/kv_cache.py::iter_attention_kv`; `CompressedKV.layer` maps payloads back), patches skip `linear_attn` layers (`framework/attention_patches.py::attention_layer_items`), the `qwen3_5_text` adapter applies the sigmoid output gate packed into `q_proj` (`finish_attention_output`), GDN conv + recurrent state passes through the hybrid merge. Capability manifest `qwen3_5_text` (hybrid). Tests: `tests/test_qwen3_5_reference.py` |
| **E4** | R7 | Native MLA latent interception (TinyDeepSeek Gate C) | ✅ local (2026-11-29) | `framework/mla_native.py`: per layer the cache holds `c_kv` [B,1,T,256] and rotated `k_pe` [B,1,T,32] (288 elements vs 384 expanded); attention expands them through `kv_b_proj` every step. Selected per job (`EvalJobSpec.mla_cache`, `--mla-cache native`, `KV_MLA_CACHE`); Gate C passes in native mode. SnapKV votes over expanded keys summed over heads (one token set, since the latent is shared), RocketKV keeps latent rows of its stage-1 set; QJL and Palu are refused. FIDELITY expands the latent round trip for attention metrics; memory reports `mla_expanded_kv_bytes`, `mla_native_kv_bytes`, `kv_ratio_vs_native_latent`. Tests: `tests/test_mla_native.py` |
| **E5** | R8 | Rank statistics in `eval/cross_dim/` | ✅ (C2 2026-11-25; C3/H4 2026-12-02) | `eval/cross_dim/rank_transfer.py`: Kendall τ-b / Spearman, two-level bootstrap (seeds × token blocks), Bonferroni CIs, frozen H1 rule; `scripts/analyze_rank_transfer.py`. Per-token NLLs and evaluation seeds added to the job JSON. C3/H4 added 2026-12-02: `eval/cross_dim/proxy_validity.py` (per-mechanism ρ, pairs bootstrap, frozen H4 rule, leave-one-architecture-out prediction) and `scripts/analyze_proxy_validity.py`. The redesigned H4 test (hierarchical bootstrap, family-offset and architecture tests) is planned but deferred (R17) |
| **E6** | R9 | Claimed-vs-realized savings export | ✅ (2026-11-29) | `eval/cost/realized_savings.py` + `scripts/export_realized_savings.py` (JSON / CSV / Markdown) with the frozen H2 check |
| **E7** | R10 | Calibration-cost break-even | ✅ (2026-11-29) | `eval/cost/break_even.py` + `scripts/analyze_break_even.py` (frozen H5 rule) |
| **E8** | R11 | Budgets × seeds grid presets | ✅ (2026-11-29) | `c2_grid` in `configs/modal_sweeps.yaml` (10 configs at 2× / 4×, `per_context` token budgets, seeds 0–7 and ctx 2048 via `get_preset_axes`), plus `h2_memory` (FIDELITY only) and `h6_speed` (SYSTEM only, 5 repeats) with `stem_tag`s that keep their files apart. H6 analysis: `eval/system/speedup.py`, `scripts/analyze_speedup.py` |

### 0.3 Model matrix under the reframe

| Model | Class | Engine support | Valid results |
|---|---|---|---|
| OLMo2-1B | MHA | ✅ Gates A–C | ✅ R13 grid (2026-12-01; the legacy OLMo2 Phase-5 bundles stay invalid) |
| Qwen3-0.6B | GQA | ✅ Gates A–C | ✅ R13 grid |
| Gemma3-270M | MQA + sliding/global | ✅ Gates A–C | ✅ R13 grid (the pre-audit 18-job bundle stays invalid) |
| TinyDeepSeek-0.5B | MLA | ✅ Gates A–C with native interception (E4); expanded path Gates A–B | ✅ R13 grid, native and expanded caches |
| Falcon-H1-0.5B | Attention + Mamba-2 hybrid | ✅ Gates A–C | ✅ R13 grid |
| Qwen3.5-0.8B-Base | Attention + Gated DeltaNet hybrid | ✅ Gates A–C (E3, 2026-11-29) | ✅ R13 grid |
| Qwen3-1.7B (legacy) | GQA | ✅ | ⤵ Historical only; not in the reframe grid |

---

## Original plan (2026-08-18/19)

Yes. Based on everything you have provided, the right way to approach this is **not to redesign KVBench around the five models**. The existing engine should remain the default path, and we should add **model-specific compatibility layers and narrowly scoped evaluation extensions** around it.

The five-model target matrix is:

| Model                 | Architecture                 | Current state                                                                 | Required work                                              |
| --------------------- | ---------------------------- | ----------------------------------------------------------------------------- | ---------------------------------------------------------- |
| **OLMo2-1B**          | MHA, 16Q/16KV                | ✅ Fully supported (all three gates pass)                                      | Compatibility validation only                              |
| **Qwen3-0.6B**        | GQA, 16Q/8KV                 | ✅ Fully supported (all three gates pass)                                      | Compatibility validation only                              |
| **Gemma3-270M**       | MQA + sliding/full attention | ✅ Fully supported (`gemma3_text` adapter + per-layer RoPE; 86th commit)       | Compatibility validation only                              |
| **TinyDeepSeek-0.5B** | MLA                          | ⚠️ Gate B pass; Gate C fails (expanded KV, not native latent)                  | Native-latent refinement; validation only for expanded path  |
| **Falcon-H1-0.5B**    | Attention + Mamba2 hybrid    | ✅ Fully supported (hybrid state + adapter; all three gates pass)              | Compatibility validation only                              |

The key architectural principle should be:

> **Existing model paths remain unchanged. New architectures are added through adapters, capability metadata, and specialized state handling only where required.**

This is particularly important because the current evaluation framework has **three distinct compatibility gates**: generic model/cache compatibility, attention-adapter compatibility, and model-specific attention quirks.

---

## Implementation verification audit (2026-08-19, hardened)

> ⤵ **Partly superseded (2026-11-24)** by [Part 0](#part-0--post-audit-status-and-reframe-engine-work-2026-11-24): "all five run end-to-end eval" means reference tests pass, not valid results; "hardening complete" predates the Oct-2026 audit bugs. Compatibility findings below remain valid.

**Executive verdict:** The **full §1–36 redesign is implemented, hardened, and tested**. All five shortlist models run end-to-end eval. TinyDeepSeek Gate C fails by design (expanded KV). **Documentation synced** (`CLAUDE.md`, eval correspondence, `model_qwen3.yaml` manifest).

**Evidence base:** live gate probe (all five checkpoints); reference tests per model; `tests/test_{state_compression,compatibility_probe,compatibility_manifest,regression_validation,tinydeepseek_conformance}.py`; `eval/fidelity/recurrent.py` (§25 Mamba metric in FIDELITY JSON).

### Live gate results (real checkpoints)

| Model | Gate A | Gate B | Gate C | attn bytes | visible bytes | hybrid |
| ----- | ------ | ------ | ------ | ---------- | ------------- | ------ |
| OLMo2-1B | PASS | PASS | PASS | 1,310,720 | 1,310,720 | no |
| Qwen3-0.6B | PASS | PASS | PASS | 573,440 | 573,440 | no |
| Gemma3-270M | PASS | PASS | PASS | 110,592 | 110,592 | no |
| TinyDeepSeek-0.5B | PASS | PASS | **FAIL** | 99,840 | 99,840 | no |
| Falcon-H1-0.5B | PASS | PASS | PASS | 92,160 | 14,764,032 | **yes** |

### Pillar 1 — system supports the full plan (§1–36)

| Plan block | Status | Code evidence |
| ---------- | ------ | ------------- |
| §1–2 Infrastructure | ✅ | Registry, gates, `iter_layer_states`, RoPE, configs |
| §3–28 All five models | ✅ | Per-model reference tests + conformance |
| §28 `compress_state` | ✅ | `eval/fidelity/memory.py` uses `compress_state()` → `compressed_attention_layers()` |
| §25 Mamba FIDELITY | ✅ | `eval/fidelity/recurrent.py`; reported in `FidelityMetrics.to_dict()` |
| §29–31 Probe + gates | ✅ | `eval/runner.py`; asserted in `test_eval_runner.py` |
| §30 YAML manifests | ✅ | All five shortlist + legacy `model_qwen3.yaml` |
| §33 Backward compat | ✅ | `test_regression_validation.py` |
| §36 WP5 regression | ✅ | Identity smoke + Phase-5 baseline drift (±35% PPL tolerance on local MPS) |

### Pillar 2 — doc ↔ code

**Opening table + §35 matrix:** ✅ Aligned with live gates and reference tests.

**Companion docs:** ✅ `CLAUDE.md`, `EVAL_FRAMEWORK_CORRESPONDENCE.md`, `CURRENT_STATE.md` updated.

### Pillar 3 — remaining (intentional / optional)

| Item | Status |
| ---- | ------ |
| TinyDeepSeek native latent (Tier 3) | Open research; Gate C fail by design. **2026-11-24: promoted to required for H3 → E4 in Part 0** |
| Unified five-model CI sweep | Optional (~2–50 min/model); no single orchestrator yet |
| `StateAdapter` naming in §36 | Doc alias for `state_interface` + `state_compression` |
| **Oaken cost in paper / result tables** | 📝 **Engine done; reporting deferred** — see [`RESEARCH_REDESIGN_PLAN.md` → Post-sweep reminder — Oaken cost](RESEARCH_REDESIGN_PLAN.md#post-sweep-reminder--oaken-cost-phases-3-26-27). After each sweep: pull `cost` + `oaken_layers` from job JSON; add **§COST** + `oaken2025` cite at paper rewrite; optional `--kernel-cost` subset for compress/decompress/attention split |

### Bottom line

1. **System ready for §1–36?** **Yes.**
2. **Grounded in reality?** **Yes** (code + docs).
3. **Hardening complete?** **Yes** — hot-path `compress_state`, FIDELITY recurrent metric, conformance coverage (Falcon + TinyDeepSeek partial), WP5 baseline checks.

---

## Implementation verification audit (2026-08-18) — superseded

<details>
<summary>Prior audit (commits 79–94, pre-§28–36 closure)</summary>

See git history for the 2026-08-18 three-pillar audit. Superseded by the 2026-08-19 section above.

</details>

---

# 1. First: establish the compatibility architecture

Before going model by model, I would make one small conceptual change to the engine.

Currently, the architecture is effectively:

```text
Model
  ↓
Model Adapter
  ↓
Attention Operations
  ↓
KV Cache
  ↓
Compressor
  ↓
Evaluation
```

Do **not** replace this.

Instead, extend it to:

```text
                         Model
                           │
                           ▼
                 Model Adapter Registry
                           │
             ┌─────────────┴─────────────┐
             │                           │
       Existing path               New adapter path
             │                           │
       Qwen3 / OLMo2          Gemma / DeepSeek / Falcon
             │                           │
             └─────────────┬─────────────┘
                           ▼
                    State Interface
                           │
              ┌────────────┼────────────┐
              │            │            │
          KV State      MLA State    Hybrid State
              │            │            │
              ▼            ▼            ▼
         Existing       Specialized   Specialized
         compressors    handling       handling
              │            │            │
              └────────────┼────────────┘
                           ▼
                    Evaluation Framework
```

The important part is that **the existing KV path remains the default**.

So something like:

```python
iter_layer_kv()
```

should continue working exactly as it does for OLMo2 and Qwen3.

You add capabilities around it rather than replacing it.

---

# 2. Compatibility contract

I recommend defining a lightweight internal contract for every supported model.

Something conceptually like:

```python
ModelCapabilities(
    attention_family="mha",
    kv_layout="standard",
    qk_norm_layout="per_head",
    rope_mode="global",
    has_recurrent_state=False,
    native_latent_cache=False,
)
```

The exact implementation is up to the existing code style, but the **capability information** is important.

For the five models:

| Capability               | OLMo2 | Qwen3    | Gemma3                | TinyDeepSeek          | Falcon-H1             |
| ------------------------ | ----- | -------- | --------------------- | --------------------- | --------------------- |
| Standard K/V cache       | ✓     | ✓        | ✓                     | ✓*                    | ✓*                    |
| MHA/GQA/MQA/MLA          | MHA   | GQA      | MQA                   | MLA                   | GQA (attention half)  |
| Q/K norm                 | flat  | per-head | per-head              | MLA-specific          | none                  |
| Global RoPE              | ✓     | ✓        | ✗                     | split (nope + rope)   | ✓ (attention half)    |
| Per-layer attention type | ✗     | ✗        | ✓ (sliding/full)      | ✗                     | ✗                     |
| Dual-state layer         | ✗     | ✗        | ✗                     | ✗                     | ✓ (attn + Mamba)      |
| Recurrent state          | ✗     | ✗        | ✗                     | ✗                     | ✓                     |
| Latent KV                | ✗     | ✗        | ✗                     | ✓ (native; cache expanded*) | ✗             |

`*` **TinyDeepSeek:** HF eager materializes expanded per-head K/V (`D_k ≠ D_v`); the visible cache is not the native `kv_lora_rank` latent. Gate C **fails** until MLA-native interception lands (expanded-cache accounting is still correct).

`*` **Falcon-H1:** Attention K/V is visible via `.keys`/`.values`; Mamba `recurrent_states` + `conv_states` live on the same cache layer. Memory accounting counts all visible components; compression policy remains attention-K/V only (Mamba passthrough).

This capability layer prevents future additions from turning the engine into:

```python
if qwen3:
elif olmo2:
elif gemma:
elif falcon:
...
```

everywhere.

---

# 3. Model 1: OLMo2-1B

## Current status

**No functional engine change is required.**

You have already demonstrated:

* 1,484,916,736 parameters
* 16 layers
* hidden size 2048
* 16 Q heads
* 16 KV heads
* genuine MHA
* standard cache
* `olmo2` adapter already registered
* `iter_layer_kv()` works
* global RoPE is correct
* FIDELITY works
* BEHAVIOR works
* SYSTEM works

The actual run produced:

* PPL: **13.98 @ context 128**
* attention cosine: **0.9998**
* throughput: **16.9 tok/s**
* identity compression ratio: **1.0×**

So OLMo2 is not a model that needs to be "made compatible."

It is your **compatibility baseline**.

---

## Engine: changes

### Required

**None.**

Do not touch the OLMo2 execution path.

That is important for backward compatibility.

The existing:

```text
model_type == "olmo2"
        ↓
existing attention adapter
        ↓
existing RoPE
        ↓
existing KV iteration
        ↓
existing compressor
```

should remain intact.

### Recommended addition

Add a **conformance test**, not a code modification.

For example:

```text
test_olmo2_adapter_conformance()
```

should verify:

1. Model loads.
2. Eager attention loads.
3. Forward pass succeeds.
4. Cache has 16 layers.
5. Every layer exposes K and V.
6. K/V heads = 16.
7. K/V shape is expected.
8. RoPE computation succeeds.
9. `iter_layer_kv()` returns exactly 16 pairs.
10. Identity reconstruction is exact.

This becomes the regression test for the legacy path.

---

# 4. OLMo2 evaluation framework changes

Again, **no functional changes**.

But OLMo2 should become the **reference implementation for evaluation correctness**.

The framework should record:

```text
Model: OLMo2-1B
Attention: MHA
Q heads: 16
KV heads: 16
RoPE: global
State: standard KV
Adapter: olmo2
```

Then all evaluation branches should run:

```text
FIDELITY
 ├── representation
 ├── memory
 └── attention

BEHAVIOR
 └── identity / TurboQuant / ...

SYSTEM
 └── QJL / RocketKV / ...
```

The existing framework already treats FIDELITY/attention and QJL/RocketKV as adapter-dependent while generic representation/memory and identity/TurboQuant use the generic cache path. 

### Acceptance criterion

The existing numbers should remain unchanged within normal run-to-run noise.

That gives you a very important regression guarantee:

> **Adding support for the new architectures must not alter the established OLMo2 results.**

---

# 5. Model 2: Qwen3-0.6B

## Current status

Again, **fully supported**.

You measured:

* 596,049,920 parameters
* 28 layers
* 16 Q heads
* 8 KV heads
* genuine 2:1 GQA
* bfloat16
* Qwen3 architecture
* standard cache
* global RoPE
* per-head Q/K normalization

And the existing `qwen3` adapter already handles the architecture.

The important point is that **Qwen3-1.7B and Qwen3-0.6B share the same engine path**.

Therefore Qwen3-0.6B should not receive a new model-specific implementation.

---

## Engine: changes

### Required

None.

Keep:

```python
if model_type == "qwen3":
```

as the common Qwen3 path.

Do not create:

```python
if model_name == "qwen3_0.6b":
```

That would be the wrong abstraction.

Architecture family, not checkpoint identity, should determine the adapter.

---

## What should be added instead?

A parameterized Qwen3 conformance test:

```text
Qwen3-1.7B
Qwen3-0.6B
       │
       ▼
same adapter
       │
       ▼
same attention implementation
```

Verify:

```text
Q heads = 16
KV heads = 8
KV/Q ratio = 0.5
```

and that:

```text
iter_layer_kv()
```

returns 28 layers.

---

# 6. Qwen3 evaluation framework

The evaluation framework should likewise require **no new algorithm-specific logic**.

But there should be a model metadata check.

For example:

```text
attention_family = GQA
num_q_heads = 16
num_kv_heads = 8
```

This is important for memory accounting.

For standard KV caching, ignoring datatype and batch size for simplicity:

[
M_{KV}
======

L \times T \times H_{KV} \times D \times 2 \times b
]

where:

* (L) = number of layers
* (T) = cached tokens
* (H_{KV}) = KV heads
* (D) = head dimension
* (b) = bytes per element
* factor 2 = K + V

Thus Qwen3's 8 KV heads versus OLMo2's 16 means, all else equal:

[
\frac{M_{Qwen}}{M_{OLMo2}}
==========================

# \frac{8}{16}

0.5
]

for the per-layer KV-head component.

That difference is **part of the scientific variable KVBench wants to study**, so the evaluation framework should report the actual architecture rather than normalize it away.

This aligns with the existing paper's observation that compression rankings can depend on attention layout, particularly GQA versus MHA. 

---

# 7. Model 3: Gemma3-270M

This is the first model requiring actual additions.

## Architecture

Gemma3 has:

```text
4 Q heads
1 KV head
```

so:

[
H_{KV}/H_Q = 1/4
]

This is genuine MQA.

But the more important feature is:

```text
Layer
 ├── sliding-window attention
 └── full attention
```

with the model alternating between local and global attention.

And the live model confirmed two separate RoPE buffers:

```text
sliding_attention_inv_freq
full_attention_inv_freq
```

Therefore the existing assumption:

```text
one model
    ↓
one RoPE table
    ↓
all layers
```

is invalid.

---

# 8. Gemma3 engine changes

There are **two required changes**.

## Change 1: adapter registration

Add:

```text
gemma3_text
```

to the model adapter registry.

Conceptually:

```python
if model_type == "qwen3":
    ...
elif model_type == "olmo2":
    ...
elif model_type == "gemma3_text":
    ...
```

But I would prefer eventually converting this registry into a mapping:

```python
ATTENTION_ADAPTERS = {
    "qwen3": Qwen3Adapter,
    "olmo2": Olmo2Adapter,
    "gemma3_text": Gemma3Adapter,
}
```

This is an **additive refactor**, provided the old dispatch behavior is preserved.

---

# 9. Gemma3 engine change 2: per-layer-type RoPE

This is the important part.

The current assumption is essentially:

```python
cos, sin = rotary_emb(hidden_states, position_ids)
```

Gemma3 needs:

```python
cos, sin = rotary_emb(
    hidden_states,
    position_ids,
    layer_type=...
)
```

or the equivalent API required by the actual Transformers implementation.

### Do not recompute RoPE for every layer

That would work conceptually but is unnecessarily expensive.

Instead:

```text
Initialize model
       │
       ▼
Compute two RoPE contexts
       │
       ├── sliding RoPE
       │
       └── full RoPE
       │
       ▼
During layer iteration
       │
       ├── sliding layer → sliding table
       │
       └── full layer → full table
```

So:

[
R_l =
\begin{cases}
R_{\text{sliding}}, & l \in \mathcal{S}\
R_{\text{full}}, & l \in \mathcal{F}
\end{cases}
]

where (\mathcal{S}) and (\mathcal{F}) are the layer-type sets.

---

# 10. Where Gemma3 RoPE changes are needed

This is especially important because fixing only the attention evaluator will **not** be sufficient.

You identified three relevant execution locations:

### A. `eval/fidelity/attention.py`

Currently assumes one global RoPE context.

Change:

```text
global rope
```

to:

```text
rope_context[layer_type]
```

---

### B. QJL online path

The QJL online attention computation eventually calls the attention adapter.

It must receive the correct layer-specific RoPE.

---

### C. RocketKV online path

Same requirement.

The RocketKV attention computation must not accidentally use the global/full or global/sliding table for every layer.

---

## Recommended abstraction

Instead of exposing:

```python
get_rope()
```

use:

```python
get_rope(layer_idx)
```

Internally:

```python
layer_type = model.config.layer_types[layer_idx]
return rope_context[layer_type]
```

This is backwards compatible because:

```python
get_rope(layer_idx)
```

for OLMo2/Qwen3 can simply return the same global context for every layer.

So:

```text
Old models:
layer 0 → same global RoPE
layer 1 → same global RoPE
...

Gemma3:
layer 0 → sliding
layer 1 → sliding
...
layer 5 → full
...
```

No old model changes behavior.

---

# 11. Gemma3 cache handling

The existing cache reader already succeeds.

That is significant.

You confirmed:

```text
sliding layer → DynamicSlidingWindowLayer
full layer    → DynamicLayer
```

and both expose K/V.

Therefore **do not rewrite `iter_layer_kv()` just for Gemma3.**

Instead, preserve:

```python
iter_layer_kv()
```

for standard KV extraction.

If needed, add metadata:

```python
iter_layer_states()
```

or:

```python
get_layer_attention_metadata(layer_idx)
```

that exposes:

```text
attention_type = sliding/full
window_size = ...
```

But do not force the existing KV iterator to become architecture-aware unless necessary.

---

# 12. Gemma3 evaluation framework

Gemma3 needs evaluation metadata beyond simply:

```text
KV cache exists
```

For every layer, record:

```text
layer_idx
attention_type
kv_heads
head_dim
window_size
rope_type
```

Then FIDELITY/attention must reconstruct attention using the same positional semantics as the original model.

This is essential because otherwise you could obtain a numerical "attention preservation" score against an attention calculation that does **not correspond to the model's actual attention mechanism**.

That would make the metric invalid.

---

# 13. Gemma3 evaluation acceptance test

Before allowing benchmark results:

```text
Load
 ↓
Forward
 ↓
Cache extraction
 ↓
Layer classification
 ↓
RoPE selection
 ↓
Original attention
 ↓
Reconstructed attention
 ↓
Identity compression
 ↓
Compare logits
```

Identity compression should establish:

[
\Delta_{\text{logit}}
\approx 0
]

and:

[
\text{cosine}(A_{\text{original}},A_{\text{identity}})
\approx 1
]

within the numerical tolerance appropriate for bfloat16.

Only after this should TurboQuant/QJL/RocketKV be enabled.

---

# 14. Model 4: TinyDeepSeek-0.5B

This is actually much easier than it initially appeared.

## Current status

The important correction you established is:

> The custom repository implementation failing does not mean the model is unusable by KVBench.

The engine's actual loading path succeeds.

You confirmed:

* model loads
* forward pass works
* MLA internals exist
* `kv_lora_rank=256`
* `kv_a_layernorm`
* `kv_b_proj`
* RoPE/non-RoPE Q/K components
* cache extraction works
* keys and values have structurally different final dimensions

The former blocker — `model_type='deepseek_v3'` not registered with the attention adapter — is **resolved** (94th commit). Gate B passes; full FIDELITY/BEHAVIOR/SYSTEM runs on the **expanded per-head K/V cache** path (`cache_representation="expanded_kv"`). Gate C still fails by design until native `kv_lora_rank` latent interception lands (§18).

---

# 15. TinyDeepSeek engine changes

## Change 1: adapter registration

Add:

```text
deepseek_v3
```

to the adapter registry.

Conceptually:

```python
ATTENTION_ADAPTERS = {
    ...
    "deepseek_v3": DeepSeekMLAAdapter,
}
```

The existing built-in implementation should remain the loader.

Do not activate the broken custom-code path merely to support the model.

---

# 16. MLA attention adapter

There is one important distinction here.

Do **not** pretend MLA is ordinary MHA/GQA.

The adapter should understand the model's attention projections sufficiently to compute the attention used by FIDELITY/attention.

The conceptual structure is:

```text
Hidden state
     │
     ├── latent KV projection
     │
     ├── decoupled RoPE component
     │
     └── query projections
```

The attention adapter must reproduce the model's native attention computation.

However, according to your current testing, the built-in implementation exposes an expanded cache:

```text
K → dimension 64
V → dimension 32
```

rather than the raw compact latent vector.

That means the **first implementation can support functional experimentation**, but it should not yet claim:

> "KVBench compresses MLA's native latent KV state."

It would actually be:

> "KVBench compresses the K/V representation exposed by the current implementation."

That distinction needs to be documented.

---

# 17. TinyDeepSeek evaluation framework

The framework needs a new architecture label:

```text
attention_family = MLA
```

and metadata such as:

```text
kv_lora_rank = 256
qk_nope_head_dim = ...
qk_rope_head_dim = ...
v_head_dim = ...
```

The memory accounting must use the **actual tensors being stored by the cache implementation**.

If the implementation exposes:

[
K \in \mathbb{R}^{T \times 64}
]

and:

[
V \in \mathbb{R}^{T \times 32}
]

then the reported cache memory must be based on those actual dimensions:

[
M =
T \cdot b \cdot
(H_KD_K + H_VD_V)
]

rather than blindly assuming:

[
M = 2TH_{KV}D b
]

because that conventional formula assumes identical K/V dimensions.

---

# 18. TinyDeepSeek: important methodological safeguard

Add a field to the evaluation report:

```text
cache_representation = expanded_kv
```

rather than:

```text
cache_representation = native_mla_latent
```

until the true latent-state implementation exists.

This prevents a scientifically misleading claim.

Then later:

```text
expanded KV
      ↓
native latent state
```

can become an explicit ablation.

That is actually potentially interesting research:

> Does compression of the expanded MLA representation provide the same benefit as compression of MLA's native latent state?

But that is **not required to establish basic TinyDeepSeek support**.

---

# 19. Model 5: Falcon-H1-0.5B

This is the most important model from an engine-design perspective.

## Architecture

Each layer contains:

```text
Falcon-H1 layer
       │
       ├── Attention
       │     ├── 8 Q heads
       │     └── 2 KV heads
       │
       └── Mamba2
             └── recurrent state
```

The two mechanisms operate **in parallel in the same layer**.

Therefore:

```text
one layer ≠ one KV pair
```

That is the fundamental difference.

---

# 20. Falcon-H1 engine change 1: adapter registration

Add:

```text
falcon_h1
```

to the adapter registry.

The attention adapter must support:

```text
Q heads = 8
KV heads = 2
Q/K normalization = none
```

The last item matters because the current implementation does not have a named path for "no Q/K norm."

So add an explicit enum/configuration:

```python
qk_norm_layout = "none"
```

rather than overloading another normalization mode.

This should be backwards compatible:

```text
existing:
flat
per_head

new:
none
```

---

# 21. Falcon-H1 engine change 2: dual-state cache representation

This is the substantial change.

The existing conceptual model is:

```python
layer -> (key, value)
```

Falcon requires:

```python
layer -> {
    attention_state,
    recurrent_state
}
```

But **do not break the existing `iter_layer_kv()` API.**

Instead, introduce an additional interface.

For example:

```python
iter_layer_states()
```

conceptually yielding:

```python
LayerState(
    layer_idx=0,
    attention=AttentionState(...),
    recurrent=MambaState(...),
)
```

Then retain:

```python
iter_layer_kv()
```

as a compatibility view:

```python
for state in iter_layer_states():
    if state.attention is not None:
        yield state.attention.key, state.attention.value
```

This is the key backward-compatibility decision.

Existing models continue to behave exactly as before.

---

# 22. Falcon-H1 compression policy

For the first supported version:

```text
Attention state → compress
Mamba state     → preserve exactly
```

This must be explicit.

You are **not** claiming to compress Falcon-H1's entire inference state.

You are testing:

> KV compression applied to the attention component of a hybrid architecture while preserving the recurrent state.

Mathematically, if total inference state is:

[
S_t = (K_t,V_t,R_t)
]

where (R_t) is the Mamba state, then your transformation is:

[
\mathcal{C}(S_t)
================

(\mathcal{C}_{KV}(K_t,V_t), R_t)
]

and not:

[
\mathcal{C}(S_t)
================

(\mathcal{C}*{KV}(K_t,V_t),\mathcal{C}*{R}(R_t))
]

The latter is explicitly outside the current scope.

---

# 23. Falcon-H1 memory accounting

This is where the existing implementation **must not simply be reused**.

If the framework reports:

[
M_{\text{reported}} = M_{KV}
]

while the actual state is:

[
M_{\text{actual}} =
M_{KV}+M_{Mamba}
]

then the framework systematically underestimates memory.

Your own live testing showed exactly this risk.

Therefore the framework should distinguish:

### Attention KV memory

[
M_{KV}
]

### Recurrent-state memory

[
M_R
]

### Total inference-state memory

[
M_{\text{state}}
================

M_{KV}+M_R
]

Then compression ratio should be reported carefully.

If only attention KV is compressed:

[
M_{\text{compressed}}
=====================

M_{KV,c}+M_R
]

and:

[
CR_{\text{total}}
=================

\frac{M_{KV}+M_R}
{M_{KV,c}+M_R}
]

This is fundamentally different from:

[
CR_{KV}
=======

\frac{M_{KV}}
{M_{KV,c}}
]

**Both can be useful, but they must not be conflated.**

I would report both:

```text
KV compression ratio
Total inference-state reduction
```

for Falcon-H1.

---

# 24. Falcon-H1 evaluation framework

The evaluation framework needs to become state-aware.

Instead of assuming:

```text
model → KV cache → compressor
```

the evaluator should conceptually execute:

```text
model
 ↓
inference state
 ↓
 ┌───────────────────────┐
 │                       │
Attention state      Mamba state
 │                       │
compress              preserve
 │                       │
 └───────────┬───────────┘
             ↓
       model continuation
```

---

# 25. Falcon-H1 FIDELITY

FIDELITY should report at least:

### Attention representation

[
RMSE(K,K')
]

[
RMSE(V,V')
]

### Attention preservation

[
\cos(A,A')
]

### Mamba preservation

Since the Mamba state is deliberately untouched:

[
R'_t = R_t
]

should be asserted rather than treated as a compression metric.

### Total memory

Report:

```text
Original attention state
Original recurrent state
Compressed attention state
Preserved recurrent state
Total original state
Total compressed state
```

This makes the benchmark honest.

---

# 26. Falcon-H1 BEHAVIOR

The online decode loop must preserve the recurrent state exactly.

At each token:

```text
Previous state
      │
      ├── compressed K/V
      │
      └── exact Mamba state
             │
             ▼
          next token
```

The evaluation should verify that introducing the KV compressor does not accidentally:

* reset Mamba state
* duplicate Mamba state
* move it to the wrong device
* change its dtype
* detach it incorrectly
* omit it during generation

This is especially important because these bugs could produce seemingly valid generations while actually changing the model's recurrent computation.

---

# 27. Falcon-H1 SYSTEM evaluation

Throughput should include the actual hybrid forward pass.

Do **not** report a throughput measurement based on an artificially simplified attention-only state.

Likewise, memory should include the preserved Mamba state.

The system evaluation should therefore distinguish:

```text
attention compression overhead
+
Mamba state overhead
+
overall generation throughput
```

This prevents the benchmark from making Falcon-H1 look artificially memory-efficient merely because it ignored half of its state.

---

# 28. What should happen to the compressor API?

This is one of the most important backwards-compatibility decisions.

Do **not** immediately rename:

```python
compress_kv()
```

to:

```python
compress_state()
```

throughout the repository.

That risks breaking the existing TurboQuant/QJL/RocketKV implementations.

Instead:

```text
Existing API
compress_kv(K, V)
        │
        ▼
Existing compressors
```

remains untouched.

Then add:

```text
State-aware dispatch
        │
        ├── AttentionState
        │       ↓
        │   compress_kv()
        │
        └── RecurrentState
                ↓
             passthrough
```

Thus:

```python
compress_state(state):
    if state.type == ATTENTION_KV:
        return compressor.compress_kv(...)
    elif state.type == RECURRENT:
        return state
```

Conceptually.

This gives Falcon-H1 support **without requiring every existing compressor to understand Mamba**.

---

# 29. Evaluation framework architecture I recommend

The evaluation framework should have a common execution protocol:

```text
                    Model
                      │
                      ▼
              Compatibility Probe
                      │
          ┌───────────┼────────────┐
          │           │            │
       Loader      Attention      State
                     adapter      adapter
          │           │            │
          └───────────┼────────────┘
                      ▼
                 FIDELITY
                      │
          ┌───────────┼─────────────┐
          │           │             │
      Representation Attention    Memory
          │           │             │
          └───────────┼─────────────┘
                      ▼
                 BEHAVIOR
                      │
                      ▼
                 SYSTEM
```

The important thing is that **Fidelity, Behavior, and System should not each independently rediscover how a model works.**

They should consume the same compatibility abstraction.

---

# 30. Add a model compatibility manifest

I strongly recommend adding something like:

```yaml
model: gemma3_270m

architecture:
  family: mqa
  q_heads: 4
  kv_heads: 1

attention:
  adapter: gemma3_text
  qk_norm: ...
  rope: per_layer_type

cache:
  type: standard_kv
  sliding_layers: true

evaluation:
  fidelity_attention: supported
  behavior_identity: supported
  behavior_turboquant: supported
  behavior_qjl: supported
  behavior_rocketkv: supported
  system: supported
```

For Falcon:

```yaml
model: falcon_h1_0.5b

architecture:
  family: hybrid

attention:
  adapter: falcon_h1
  q_heads: 8
  kv_heads: 2
  qk_norm: none

state:
  attention: compressible
  recurrent: passthrough

evaluation:
  total_state_accounting: required
```

This makes compatibility **declarative rather than scattered through the evaluator.**

---

# 31. The three compatibility gates should become explicit

Your current framework already effectively has three gates. 

I would formalize them:

## Gate A — Loader/state compatibility

```text
Can model load?
Can it forward?
Can state be discovered?
```

Required for:

* representation
* memory
* identity
* TurboQuant

---

## Gate B — Attention compatibility

```text
Can evaluator reproduce model attention correctly?
```

Required for:

* FIDELITY/attention
* QJL
* RocketKV

This is why a model can fail Gate B even when its cache is readable (historical example: Gemma3 before the `gemma3_text` adapter landed in the 86th commit).

---

## Gate C — State semantics compatibility

```text
Does the framework account for every inference state component?
```

This becomes essential for Falcon-H1.

A model should not be marked "supported" merely because:

```python
iter_layer_kv()
```

doesn't crash.

---

# 32. Final model-by-model implementation plan

Here is the practical implementation order I would use.

| Phase | Model        | Engine                                                 | Evaluation                              | Difficulty |
| ----- | ------------ | ------------------------------------------------------ | --------------------------------------- | ---------- |
| **0** | OLMo2        | No change                                              | Add regression/conformance test         | Very low   |
| **0** | Qwen3-0.6B   | No change                                              | Add regression/conformance test         | Very low   |
| **1** | TinyDeepSeek | Register `deepseek_v3` adapter                         | Add MLA metadata + tests                | Low        |
| **2** | Gemma3       | Register adapter + layer-aware RoPE                    | Layer-aware attention evaluation        | Medium     |
| **3** | Falcon-H1    | Register adapter + no-QK-norm + dual-state abstraction | Hybrid state/memory/behavior evaluation | High       |

This ordering is slightly different from simply implementing models in shortlist order because **TinyDeepSeek gives the largest architectural gain per engineering effort**.

---

# 33. The backward-compatibility strategy

This is the most important part of the whole plan.

### Rule 1 — Existing adapters remain untouched

```text
OLMo2Adapter → unchanged
Qwen3Adapter → unchanged
```

### Rule 2 — Existing compressor API remains unchanged

```python
compress_kv(K, V)
```

continues to work.

### Rule 3 — Existing KV iterator remains valid

```python
iter_layer_kv()
```

continues to work for conventional KV models.

### Rule 4 — New state API is additive

Add:

```python
iter_layer_states()
```

rather than replacing:

```python
iter_layer_kv()
```

### Rule 5 — Global RoPE remains the default

```python
get_rope(layer_idx)
```

can internally return the same global RoPE for OLMo2/Qwen3.

Gemma3 overrides the behavior.

### Rule 6 — Compressors remain unaware of model architectures

They receive the representation they already understand.

### Rule 7 — Unsupported state types fail explicitly

Never silently ignore them.

For example:

```text
Unsupported inference state:
Mamba recurrent state

Attention KV compression will not be evaluated
until state policy is explicitly declared.
```

That is much safer than Falcon's current silent undercount.

---

# 34. The final supported-state model

The engine should conceptually evolve from:

```text
Layer
 └── K,V
```

to:

```text
Layer
 └── InferenceState
       │
       ├── AttentionKV
       │
       ├── LatentKV
       │
       └── RecurrentState
```

But this does **not** mean you rewrite everything.

The compatibility hierarchy should be:

```text
InferenceState
      │
      ├── ConventionalKVState
      │      └── existing KVBench path
      │
      ├── MLAState
      │      └── MLA adapter
      │
      └── HybridState
             ├── AttentionKVState
             └── RecurrentState
```

The existing OLMo2/Qwen3 implementation effectively becomes the first subclass.

---

# 35. Final acceptance matrix

Before declaring the five-model benchmark ready, I would require this exact progression:

| Model        | Load | Forward | Cache/state | Attention | Identity | TurboQuant | QJL | RocketKV | Correct memory |
| ------------ | ---: | ------: | ----------: | --------: | -------: | ---------: | --: | -------: | -------------: |
| OLMo2        |    ✅ |       ✅ |           ✅ |         ✅ |        ✅ |          ✅ |   ✅ |        ✅ |              ✅ |
| Qwen3-0.6B   |    ✅ |       ✅ |           ✅ |         ✅ |        ✅ |          ✅ |   ✅ |        ✅ |              ✅ |
| Gemma3       |    ✅ |       ✅ |           ✅ |         ✅ |        ✅ |          ✅ |   ✅ |        ✅ |              ✅ |
| TinyDeepSeek |    ✅ |       ✅ |          ✅* |         ✅ |        ✅ |          ✅ |   ✅ |        ✅ |             ✅* |
| Falcon-H1    |    ✅ |       ✅ |           ✅ |         ✅ |        ✅ |          ✅ |   ✅ |        ✅ |              ✅ |

`*` **TinyDeepSeek — cache/state and memory:** Gate A passes (`iter_layer_kv` succeeds). Gate C fails because the visible cache is HF's expanded per-head K/V, not the native `kv_lora_rank` latent. "Correct memory" means **correct accounting of the exposed/expanded cache** until MLA-native interception lands.

`*` **TinyDeepSeek — eval branches (expanded cache):** FIDELITY/attention, identity, TurboQuant, QJL, and RocketKV all pass via `deepseek_v3` adapter + `project_attention_states()` (verified in `tests/test_tinydeepseek_reference.py`, 94th commit). Reports must disclose `cache_representation="expanded_kv"`.

For Falcon-H1, "correct memory" means:

[
M_{\text{total}}
================

M_{\text{attention}}
+
M_{\text{Mamba}}
]

not merely the attention KV component.

---

# 36. What I would actually implement

If the goal is to get from the **current repository to a scientifically defensible five-model KVBench**, I would make the work packages:

### WP1 — Compatibility infrastructure

Add:

```text
ModelCapabilities
StateType
StateAdapter
layer-aware attention metadata
compatibility/conformance tests
```

**No behavior change for existing models.**

---

### WP2 — TinyDeepSeek

Add:

```text
deepseek_v3 adapter
MLA attention handling
MLA metadata
expanded-KV disclosure
```

Then run the complete:

```text
FIDELITY → BEHAVIOR → SYSTEM
```

pipeline.

---

### WP3 — Gemma3

Add:

```text
gemma3_text adapter
per-layer-type RoPE
layer attention metadata
```

Then validate identity attention before running compression experiments.

---

### WP4 — Falcon-H1

Add:

```text
falcon_h1 adapter
qk_norm = none
InferenceState abstraction
dual-state layer representation
attention-state compression
Mamba-state passthrough
total-state memory accounting
```

Then validate that the recurrent state is unchanged through compressed decoding.

---

### WP5 — Regression validation

Run the existing configurations again:

```text
OLMo2
Qwen3-1.7B
Qwen3-0.6B
```

and confirm that the new architecture support did **not** change their:

* perplexity
* attention cosine
* memory
* throughput
* compression behavior

The original KVBench design deliberately fixes the model, decode loop, and metrics while changing only the compressor, so preserving that controlled execution protocol is important. 

---

# Bottom line

The correct engineering philosophy is:

> **Do not redesign KVBench to accommodate the five models. Extend KVBench's existing abstractions just enough to correctly represent the inference state of each architecture.**

That gives you:

```text
                    KVBench

                       │
          ┌────────────┼─────────────┐
          │            │             │
     Conventional    Latent        Hybrid
        KV            KV            State
          │            │             │
       ┌──┼──┐         │             │
       │  │  │         │             │
      MHA GQA MQA      MLA       Attention+Mamba
       │  │  │         │             │
     OLMo Qwen Gemma  DeepSeek     Falcon
```

with the **existing OLMo2/Qwen3 path preserved**, **TinyDeepSeek added through a small adapter**, **Gemma3 through adapter + layer-aware RoPE**, and **Falcon-H1 through a bounded dual-state extension**.

Most importantly, the evaluation framework should never equate **"the code ran"** with **"the measurement is valid."** Falcon-H1 is the clearest example: its current cache reader can run while silently ignoring the Mamba state. Your new compatibility layer should therefore establish **semantic correctness and memory-accounting correctness**, not merely eliminate exceptions.

That is what makes the five-model matrix defensible as a benchmark rather than just a collection of models.
