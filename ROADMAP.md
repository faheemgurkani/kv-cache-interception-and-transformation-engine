# Roadmap — KV Cache Interception and Transformation Engine

Research manuscript (**KVBench**) in preparation. Since 2026-11-24 the study follows the adopted research framing: **do KV-cache compression results transfer across attention architectures, and what does a compression ratio buy once the full inference state and offline cost are counted?** ([docs/RESEARCH_REFRAME_AND_PRIOR_ART.md](docs/RESEARCH_REFRAME_AND_PRIOR_ART.md)).

This page is a public summary. Detailed work packages and their status (R0–R17, E1–E8) live in [docs/RESEARCH_REDESIGN_PLAN.md → Part 0](docs/RESEARCH_REDESIGN_PLAN.md#part-0--reframe-adoption-and-master-status-2026-11-24).

## Done: re-validation and the cross-architecture study

- [x] Fix the evaluation bugs found in the Oct-2026 audit (committed #201–#204; [audit](docs/audits/GEMMA3_POST_OVERHAUL_AUDIT.md)); the pre-audit Phase-5 results are invalid and kept for learning only
- [x] Verify the fixes on GPU (Modal `audit_verify` preset, 2026-11-27)
- [x] Freeze hypotheses H1–H6 before any grid run (2026-11-25; dated amendments (a)–(d) in the [reframe doc §5.1–5.2](docs/RESEARCH_REFRAME_AND_PRIOR_ART.md#51-hypotheses-frozen-2026-11-25))
- [x] 2K context on all six models
- [x] Gated-DeltaNet hybrid (Qwen3.5-0.8B-Base) alongside Falcon-H1 (Mamba-2 hybrid)
- [x] Native MLA latent interception (TinyDeepSeek Gate C)
- [x] Two compression budgets (2×, 4×) × 8 seeds per compressor
- [x] Rank statistics (Spearman / Kendall τ, bootstrap CIs, held-out prediction)
- [x] Claimed-vs-realized savings table (nominal KV ratio vs total inference state)
- [x] Calibration-cost break-even analysis
- [x] RULER-style long-context retrieval task (medium scale)
- [x] Pilot (3 architectures × 4 compressors × 3 seeds at 2K), then the full clean-commit grid (R13, 2026-12-01; verdicts in the [reframe doc §5.3](docs/RESEARCH_REFRAME_AND_PRIOR_ART.md#53-r13-results-frozen-rules-applied-first-pass-2026-12-01))

## Next

- [ ] 4,096-token context and the 8× budget (deferred grid points)
- [ ] H4 redesign: more configurations per mechanism family and a rule that can fire (planned, deferred; [reframe doc §5.4](docs/RESEARCH_REFRAME_AND_PRIOR_ART.md#54-h4-redesign-planned-deferred-not-run-2026-12-02))
- [ ] A second checkpoint per attention class, to separate architecture from model family
- [ ] Fused kernels, so SYSTEM numbers reflect serving rather than unfused plug-ins

## Engine and compressors

- [x] SnapKV plug-in
- [x] Compression taxonomy (Phase 4, `compressors/taxonomy.py`)
- [x] Palu plug-in (G-LRD latent cache)
- [x] Per-architecture adapters: OLMo2 (MHA), Qwen3 (GQA), Gemma3 (MQA + sliding/global), DeepSeek-V3/TinyDeepSeek (MLA, expanded and native latent cache), Falcon-H1 (Mamba-2 hybrid), Qwen3.5 (Gated-DeltaNet hybrid)
- [ ] KIVI plug-in (replace current stub)
- [ ] AdaKV plug-in
- [ ] CI smoke tests (identity @ ctx=128 on CPU/MPS where feasible)

## Systems / infrastructure

- [ ] Multi-provider support (local CUDA, Modal, and optional additional cloud runners)
- [ ] Clearer dynamic model/volume parameterization for multi-model sweeps
- [ ] Optional fused-attention paths only where KV tensors remain observable
- [ ] Packaged install (`pip install` / pyproject extras for modal)

## Documentation & community

- [x] Paper rewrite to the adopted framing (R16 draft, 2026-12-02)
- [ ] Public summary tables regenerated from the clean-commit bundles (R13 summary in the root README; full tables still local)
- [ ] Contributor tutorials for new compressors and SLM adapters
- [ ] Published arXiv manuscript + updated `CITATION.cff`
- [ ] Example notebooks for inspecting FIDELITY/BEHAVIOR/SYSTEM artifacts

## Explicitly out of scope (for now)

- Claiming novelty for TurboQuant / QJL / RocketKV / SnapKV / Palu algorithms themselves
- Exhaustive 7B–70B factorial sweeps (the study is deliberately small-model, where all six attention classes exist as open checkpoints)
- Serving-engine integration (vLLM / SGLang)
- **Phase 5:** heterogeneous/adaptive per-layer/head/token plugin API
- A broad workload matrix (summarization, code, agents); only a long-context retrieval task is planned
