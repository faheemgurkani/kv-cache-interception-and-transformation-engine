# KV Cache Interception and Transformation Engine

**A unified interception engine and three-dimensional evaluation stack for KV-cache compression in small language models (SLMs).**

This repository implements the **KV Cache Interception and Transformation Engine**: a **controlled interception environment** where the same model, input, and incremental decode loop run under matched conditions and **only the KV compressor plug-in varies**. Results are measured on FIDELITY / BEHAVIOR / SYSTEM — not a coarse offline/online split. The reproducible case-study protocol is published under the name **[KVBench](docs/research_paper_writeup/conference_101719.tex)** (research manuscript in preparation; paper narrative update for Phase 6 deferred).

```text
Model (fixed) → KVCacheEngine (fixed) → KVCompressor (variable) → eval/ (fixed)
                              ↓
                  FIDELITY / BEHAVIOR / SYSTEM
```

The engine is **not** a single-algorithm reproduction. It fixes the model, incremental decode loop, and metrics while exposing KV-cache compressors as interchangeable plug-ins, and always reports three independent evaluation dimensions instead of a coarse offline/online split:

- **FIDELITY** *(did the transformation preserve the KV representation and attention behavior?)* — tensor RMSE, relative reconstruction error, cosine similarity, attention-score/output RMSE, attention-distribution KL divergence, compression ratio, actual memory reduction, metadata overhead.
- **BEHAVIOR** *(does the model still behave correctly after KV transformation?)* — sliding-window perplexity, needle-in-haystack retrieval, and instruction-following compliance by default; synthetic reasoning accuracy opt-in — all measured through real compressed-KV decoding, not a single forward pass.
- **SYSTEM** *(does the compression actually make inference better?)* — TTFT, inter-token latency, decode/end-to-end latency, tokens/sec, peak VRAM, actual KV memory, compress/decompress time, and (best-effort) memory bandwidth and GPU utilization. A method with a higher compression ratio can still lose here if it adds enough per-step compute.

SYSTEM exists as its own branch because a compression-ratio win on paper can be a runtime loss in practice. Whether cheap FIDELITY metrics predict BEHAVIOR is treated as an open, conditional question to be measured, not assumed.

**Research question (adopted 2026-11-24):** do published KV-cache compression results transfer across attention architectures (MHA, GQA, MQA + sliding window, MLA, attention-SSM hybrid), and what does a compression ratio actually buy once the full inference state and offline cost are counted? The engine is the instrument that makes this test controlled. See [docs/RESEARCH_REFRAME_AND_PRIOR_ART.md](docs/RESEARCH_REFRAME_AND_PRIOR_ART.md); status in [docs/RESEARCH_REDESIGN_PLAN.md → Part 0](docs/RESEARCH_REDESIGN_PLAN.md#part-0--reframe-adoption-and-master-status-2026-11-24).

**License:** [Apache-2.0](LICENSE) · **Status:** research manuscript in preparation · **Contributions:** welcome ([CONTRIBUTING.md](CONTRIBUTING.md)) · **Roadmap:** [ROADMAP.md](ROADMAP.md)

> We welcome contributions that improve the engine, expand evaluations, or add new KV-compression methods. Significant research contributions may be considered for co-authorship in accordance with academic authorship standards.

## Why this project?

Almost all KV-compression evaluations use dense GQA transformers at 7–8B and implicitly assume the results transfer to other attention designs. Small models (≤ ~1.7B) are where MHA, GQA, MQA + sliding window, MLA and attention-SSM hybrids all exist as open checkpoints, so a controlled cross-architecture comparison is feasible there. The interception-and-transformation engine holds the model, input, decode loop and metrics fixed so that only the compressor and the architecture vary. **KVBench** is the name we use for this evaluation framework and its empirical study.

## Main results (R13 clean grid, 2,048 tokens)

Six attention classes (OLMo2 MHA, Qwen3 GQA, Gemma3 MQA + sliding window, TinyDeepSeek MLA (expanded and native latent cache), Falcon-H1 Mamba-2 hybrid, Qwen3.5 Gated-DeltaNet hybrid), five compressors at nominal 2× and 4×, 8 seeds; one clean commit (`f78ffaa`, plus `de515c8` for the H4 proxy rerun), every job on an NVIDIA A10 in bf16. Hypotheses were frozen before the grid ran. Full verdicts: [reframe doc §5.3](docs/RESEARCH_REFRAME_AND_PRIOR_ART.md#53-r13-results-frozen-rules-applied-first-pass-2026-12-01); every local analysis: [R13_LOCAL_ANALYSIS_LOG.md](docs/results/r13/R13_LOCAL_ANALYSIS_LOG.md).

| Hypothesis | Verdict | In one line |
|---|---|---|
| H1 rankings are not invariant across architectures | Inconclusive | Rankings move between every pair of classes (P(τ < 1) ≥ 0.94), but the grid cannot say by how much |
| H2 hybrid realized savings | Split | At 4× nominal, hybrids realize 33–54% of the claimed saving (recurrent state is untouched); predicted within 10% on Qwen3.5, not on Falcon-H1 |
| H3 expanded MLA cache | Not supported | The expanded cache overstates every saving by 1.33×, but rankings on expanded and native caches do not clearly differ |
| H4 conditional proxy validity | Inconclusive | Attention-output RMSE ranks configurations well within an architecture (ρ 0.68–1.00), but its scale does not transfer; the frozen rule could not fire at 2×/4× (a fix is planned but deferred, [§5.4](docs/RESEARCH_REFRAME_AND_PRIOR_ART.md#54-h4-redesign-planned-deferred-not-run-2026-12-02)) |
| H5 calibration break-even | Supported, weakly | Defined in one cell only (Qwen3.5 at 2×) |
| H6 speed vs context | Supported | Eviction speeds up with context; quantization decodes at 0.3–0.6× identity in this (unfused) implementation |

## Historical results (invalid, kept for learning)

> ⚠️ **Not valid — do not cite.** These pre-audit Phase-5 runs (context 512) were invalidated by the October 2026 audit: the `tq_full_b4` PPL and value metrics (B8), all QJL results (B3, B8), RocketKV `generate()`-based metrics (B6) and the old SYSTEM baselines (S1). They are kept to show what the audit caught. Details: [docs/audits/GEMMA3_POST_OVERHAUL_AUDIT.md](docs/audits/GEMMA3_POST_OVERHAUL_AUDIT.md).

<details>
<summary>Legacy Qwen3-1.7B and OLMo2-1B tables (invalid)</summary>

### Qwen3-1.7B (GQA) · WikiText-2 · Modal A10G (2026-07)

| Method | Config | PPL | vs baseline | Memory | tok/s |
|---|---|---:|---:|---:|---:|
| Identity | — | 14.11 | 1.0× | 1.0× | 13.85 |
| TurboQuant | `tq_full_b4` | 18.6 | **1.3×** | **3.1×** | 0.08 |
| QJL | `qjl_default` | ~2.2e5 | ≫1 | 1.9× | 0.36 |
| RocketKV | `rocketkv_r256` | ~6.8e6 | ≫1 | 2.0× | 9.25 |

### OLMo 2 1B (MHA) · same protocol

| Method | Config | PPL | vs baseline | Memory | tok/s |
|---|---|---:|---:|---:|---:|
| Identity | — | 8.31 | 1.0× | 1.0× | 22.49 |
| TurboQuant | `tq_full_b4` | 8.51 | **1.02×** | **3.12×** | 0.14 |
| QJL | `qjl_default` | 359 | 43× | 1.85× | 0.58 |
| RocketKV | `rocketkv_r256` | 8.77 | **1.05×** | **1.99×** | 14.76 |

</details>

**Historical takeaway (pre-audit, superseded):** these runs suggested that offline fidelity did not predict online quality and that rankings could flip between GQA and MHA. The first claim is now treated as conditional (published work reports both outcomes); the second motivated the cross-architecture study above. Historical tables: [docs/results/archive/qwen3_1.7b/PHASE5_EVAL_RESULTS.md](docs/results/archive/qwen3_1.7b/PHASE5_EVAL_RESULTS.md), [docs/results/archive/olmo2_1b/RESULTS_COMPLETE.md](docs/results/archive/olmo2_1b/RESULTS_COMPLETE.md).

## Compressors (plug-ins)

| Name | Status | Role |
|---|---|---|
| `identity` | ready | Shared uncompressed baseline |
| `turboquant` | ready | Vector quantization (WHT + Lloyd-Max ± residual) |
| `qjl` | ready | Sketch / 1-bit key signs |
| `rocketkv` | ready | Token eviction + sparse HSA |
| `snapkv` | ready | Prefill-only observation-window voting eviction |
| `palu` | ready | G-LRD low-rank latent KV cache |
| `kivi` | stub | Planned — see [ROADMAP.md](ROADMAP.md) |

## Prerequisites

- Python 3.11+, Hugging Face token, disk for model weights  
- Local: macOS MPS or Linux/CPU for smoke tests  
- Full CUDA sweeps: [Modal](https://modal.com) account (recommended)

## Quick start

```bash
git clone https://github.com/faheemgurkani/kv-cache-compression-benchmark-.git
cd kv-cache-compression-benchmark-

python3.11 -m venv .venv && source .venv/bin/activate
pip install torch torchvision torchaudio
pip install -r requirements.txt

cp .env.example .env   # set HF_TOKEN
python scripts/download_model.py
python scripts/verify_kv_cache.py
pytest tests/ -q

python scripts/run_eval.py --compressor identity --context-length 512
```

> `fast-hadamard-transform` may fail on macOS — skip it; Modal uses a scipy WHT fallback.

## Usage

**Local**

```bash
python scripts/run_eval.py --compressor turboquant --stage full --context-length 512
python scripts/run_eval.py --compressor qjl --context-length 512
python scripts/run_eval.py --compressor rocketkv --context-length 512
python scripts/run_eval.py --compressor snapkv --max-capacity-prompt 1024 --window-size 16
python scripts/run_eval.py --compressor palu --compression-rate 0.5 --group-size 4

# Opt-in BEHAVIOR / SYSTEM sub-metrics (each adds its own generate() pass)
python scripts/run_eval.py --compressor turboquant --reasoning
python scripts/run_eval.py --compressor turboquant --skip-retrieval --skip-instruction-following  # PPL-only BEHAVIOR
python scripts/run_eval.py --compressor turboquant --peak-memory --memory-bandwidth --kernel-cost
```

FIDELITY always runs; BEHAVIOR (perplexity + retrieval + instruction following) and SYSTEM/latency_throughput run by default. Reasoning, peak VRAM, memory bandwidth, kernel cost, and GPU utilization are opt-in; use `--skip-retrieval` / `--skip-instruction-following` for faster runs — see `python scripts/run_eval.py --help`.

**Modal sweeps** — see [docs/reproducibility/REPRODUCIBILITY.md §11](docs/reproducibility/REPRODUCIBILITY.md)

```bash
pip install modal
bash scripts/modal_setup_model.sh
bash scripts/modal_run_sweep_baseline.sh
bash scripts/modal_run_sweep.sh
bash scripts/modal_run_sweep_qjl.sh
bash scripts/modal_run_sweep_rocketkv.sh
bash scripts/modal_fetch_results.sh
```

Configs: `configs/model.yaml`, `configs/eval.yaml`, `configs/modal.yaml`, `configs/modal_sweeps.yaml`

## Reproducibility

Step-by-step: **[docs/reproducibility/REPRODUCIBILITY.md](docs/reproducibility/REPRODUCIBILITY.md)**

| Step | Command |
|---|---|
| Verify install | `pytest tests/ -q` |
| Local smoke | `python scripts/run_eval.py --compressor identity --context-length 512` |
| Modal smoke | `bash scripts/modal_smoke_eval.sh qjl` |
| Fetch + bundle (Qwen3) | `bash scripts/modal_fetch_results.sh && python scripts/restructure_modal_results.py` |
| Fetch + bundle (OLMo 2) | `bash scripts/modal_fetch_results.sh && python scripts/restructure_olmo2_modal_results.py` |

Record `git rev-parse HEAD` when citing results. Use `--no-resume` on Modal after code changes that affect metrics.

## Documentation

| Doc | Contents |
|---|---|
| [RESEARCH_REFRAME_AND_PRIOR_ART.md](docs/RESEARCH_REFRAME_AND_PRIOR_ART.md) | **Adopted research framing**, hypotheses, prior-art survey, publication verdict |
| [RESEARCH_REDESIGN_PLAN.md → Part 0](docs/RESEARCH_REDESIGN_PLAN.md#part-0--reframe-adoption-and-master-status-2026-11-24) | **Master status**: work packages and what is done / not done |
| [GEMMA3_POST_OVERHAUL_AUDIT.md](docs/audits/GEMMA3_POST_OVERHAUL_AUDIT.md) | Oct-2026 evaluation audit: bugs, fixes, which results are invalid |
| [SYSTEM_DESIGN.md](docs/architecture/SYSTEM_DESIGN.md) | Architecture (high-level) |
| [ENGINE_INTERNALS.md](docs/architecture/ENGINE_INTERNALS.md) | Complete implementation walkthrough + generalizing to other model architectures |
| [MODEL_ARCHITECTURE_MATRIX.md](docs/architecture/MODEL_ARCHITECTURE_MATRIX.md) | Current six-model architecture set (MHA/GQA/MQA/MLA/two hybrids), engine-support status |
| [SLM_COMPATIBILITY.md](docs/architecture/SLM_COMPATIBILITY.md) | Historical: original 6-candidate SLM compatibility probe |
| [METHODOLOGY.md](docs/methodology/METHODOLOGY.md) | Experimental methodology |
| [MATHEMATICS_AND_ALGORITHMS.md](docs/methodology/MATHEMATICS_AND_ALGORITHMS.md) | Equations and pseudocode |
| [R13_LOCAL_ANALYSIS_LOG.md](docs/results/r13/R13_LOCAL_ANALYSIS_LOG.md) | **Current study results (R13 clean grid):** every analysis, check and finding |
| [PHASE5_EVAL_RESULTS.md](docs/results/archive/qwen3_1.7b/PHASE5_EVAL_RESULTS.md) | Qwen3-1.7B Phase-5 summary (historical; invalidated by audit) |
| [RESULTS_COMPLETE.md](docs/results/archive/qwen3_1.7b/RESULTS_COMPLETE.md) | Qwen3-1.7B full metrics (historical; invalidated by audit) |
| [OLMo2 RESULTS_COMPLETE.md](docs/results/archive/olmo2_1b/RESULTS_COMPLETE.md) | OLMo 2 full metrics + logs (historical; invalidated by audit) |
| [shortlist_5model_eval/](docs/results/shortlist_5model_eval/) | Engine-compatibility runs against the original 5-model shortlist (plumbing checks, not study results) |
| [REPRODUCIBILITY.md](docs/reproducibility/REPRODUCIBILITY.md) | Reproduction guide (local + Modal) |
| [ROADMAP.md](ROADMAP.md) | Planned work |
| research paper write-up (`docs/research_paper_writeup/main.tex`, local) | R16 manuscript on the R13 clean grid (draft 2026-12-02; the pre-reframe draft is archived beside it) |

## Citation

If you use this engine or the KVBench evaluation study in research, please cite the repository (see [CITATION.cff](CITATION.cff)):

```bibtex
@software{kvbench2026,
  author = {Faheem, Muhammad},
  title  = {{KVBench}: Bridging Offline Fidelity and Online Inference Evaluation for {KV} Cache Compression in Small Language Models},
  year   = {2026},
  url    = {https://github.com/faheemgurkani/kv-cache-compression-benchmark-},
  note   = {Implementation: KV Cache Interception and Transformation Engine. Research manuscript in preparation.}
}
```

## Contributing

See **[CONTRIBUTING.md](CONTRIBUTING.md)**. We especially welcome:

- Additional SLMs  
- Additional KV-compression algorithms  
- Additional evaluation datasets  
- Additional inference backends / providers  
- Reproducibility improvements  
- Documentation improvements  

Significant research contributions may be considered for co-authorship in accordance with academic authorship standards. Authorship is **not** guaranteed by opening a pull request alone.

## License

Licensed under the [Apache License 2.0](LICENSE). Copyright © 2026 Muhammad Faheem. Upstream model and dataset licenses still apply when you download those assets.
