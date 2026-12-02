# Reproducibility Guide

How to reproduce **KV Cache Interception and Transformation Engine** evaluations from scratch — locally (smoke / dev) or on Modal.

> **Which sections apply.** The study results are the **R13 clean grid** (2026-12-01/02). To reproduce them, use §11: the R13 runbook (preset `c2_grid` plus `h2_memory` and `h6_speed`, commit `f78ffaa`), the H4 rerun (preset `h4_fidelity`, commit `de515c8`) and the analysis commands; every local analysis is logged with its command in [R13_LOCAL_ANALYSIS_LOG.md](../results/r13/R13_LOCAL_ANALYSIS_LOG.md). Sections 1–9 describe the engine's general mechanics and, where marked, the **legacy Phase-5 sweeps** (Qwen3-1.7B, contexts 128–512, A10G), whose results are invalid per the Oct-2026 audit and kept for learning only.

Related: [SYSTEM_DESIGN.md](../architecture/SYSTEM_DESIGN.md) · [R13 log](../results/r13/R13_LOCAL_ANALYSIS_LOG.md) (current) · legacy, invalid: [Qwen3-1.7B PHASE5_EVAL_RESULTS.md](../results/archive/qwen3_1.7b/PHASE5_EVAL_RESULTS.md) · [OLMo2-1B PHASE5_EVAL_RESULTS.md](../results/archive/olmo2_1b/PHASE5_EVAL_RESULTS.md)

---

## 1. What is fixed vs. variable

| Fixed (same for every method) | Variable (per compressor) |
|---|---|
| Model (per architecture run; R13: six models, bf16, eager attention; legacy: Qwen3-1.7B) | `compressors/*` plug-in |
| Dataset: WikiText-2 test (`wikitext-2-raw-v1`, pinned revision) | Preset in `configs/modal_sweeps.yaml` |
| Eval code: `eval/runner.py`, FIDELITY + BEHAVIOR + SYSTEM | Bitwidth, stage, token budget, seed |
| Context length: 2,048 for R13 (512 in addition for H2/H6); legacy: 128, 256, 512 | |
| PPL stride: 512; FIDELITY attention window: trailing `min(512, L, 128)` positions | |
| Throughput: 64 generated tokens per run | Opt-in BEHAVIOR/SYSTEM sub-metrics (`--reasoning`, `--kernel-cost`, etc.); retrieval + instruction-following on by default |

Every method job runs **the same** `EvaluationRunner` path. Only the compressor and its kwargs change.

---

## 2. Environment

### Requirements

| Item | Value |
|---|---|
| Python | **3.11** (tested) |
| OS (local dev) | macOS (MPS) or Linux |
| GPU (full sweeps) | CUDA via [Modal](https://modal.com): NVIDIA A10 for R13 (pinned); A10G for the legacy sweeps |
| Disk | ~6 GB (model + deps) |
| Secrets | Hugging Face read token (`HF_TOKEN`) |

### Setup

```bash
git clone https://github.com/faheemgurkani/kv-cache-interception-and-transformation-engine.git
cd kv-cache-interception-and-transformation-engine

python3.11 -m venv .venv && source .venv/bin/activate
pip install torch torchvision torchaudio
pip install -r requirements.txt

cp .env.example .env   # set HF_TOKEN=...
python scripts/download_model.py
python scripts/verify_kv_cache.py
pytest tests/ -q
```

**Record the git commit** when publishing numbers:

```bash
git rev-parse HEAD
```

Pin that SHA in papers / issue reports so others can check out the same code.

### Platform notes

| Platform | Limitation |
|---|---|
| macOS | `fast-hadamard-transform` often fails to build — skip it; TurboQuant uses scipy WHT fallback |
| Local CPU/MPS | Good for smoke tests; PPL/throughput differ from Modal CUDA |
| Modal | Required for study numbers (R13: §11); the legacy Phase-5 numbers also came from Modal |

---

## 3. Configuration (source of truth)

All sweep parameters live in version-controlled YAML — not CLI flags scattered across scripts.

| File | Controls |
|---|---|
| `configs/model.yaml` | Model path, `context_lengths`, TurboQuant defaults |
| `configs/eval.yaml` | Dataset, `perplexity_stride: 512`, `attention_fidelity_tokens: 512`, `generated_tokens: 64` |
| `configs/modal_sweeps.yaml` | Preset grid: labels, bitwidths, RocketKV budgets, QJL `seed: 42` |
| `configs/modal.yaml` | Legacy default: GPU type (A10G), volumes, timeout. R13 uses `configs/modal_<model>.yaml` (A10 pinned, per-model volumes) |

Edit these files to change the experimental grid; re-run sweeps with `--no-resume` (Modal) to avoid stale volume cache.

---

## 4. Determinism and seeds

| Component | Seed / determinism |
|---|---|
| QJL projection matrix | `seed=42` (+ `head_dim` offset) in `quantizers/qjl.py` |
| TurboQuant Lloyd-Max centroids | `seed=42` in `quantizers/lloyd_max.py` |
| WikiText-2 sample | Deterministic concatenation in `data/loader.py` (fixed split, fixed target length) |
| Perplexity | Sequential sliding-window — **not** batched (batching would change the metric) |
| Attention | `attn_implementation="eager"` required |

**Expect small run-to-run variance** on GPU (floating-point order, CUDA kernels). PPL and throughput may differ slightly between machines; trends and order-of-magnitude should match.

Modal uses **scipy WHT** (no `fast-hadamard-transform` in the image). Local CUDA with FHT may differ slightly from Modal TurboQuant numbers.

---

## 5. Evaluation protocol

Three branches instead of an offline/online split — FIDELITY always runs; BEHAVIOR defaults to perplexity + retrieval + instruction following; SYSTEM defaults to latency/throughput. Reasoning and extra SYSTEM metrics are opt-in (`--reasoning`, `--peak-memory`, `--memory-bandwidth`, `--kernel-cost`, `--gpu-utilization`). Disable default BEHAVIOR tasks with `--skip-retrieval` / `--skip-instruction-following`.

### FIDELITY — did the transformation preserve the KV representation and attention behavior?

Single forward pass on a fixed WikiText-2 window:

- Key / value tensor RMSE, relative reconstruction error, cosine similarity (after compress → decompress)
- Attention score MSE/RMSE/cosine/max-error (method-specific: QJL uses estimator; RocketKV uses post-selection kept tokens), plus attention-output RMSE and attention-distribution KL divergence where the compressor exposes raw quantized scores
- Memory: uncompressed vs compressed bytes, compression ratio, effective bits/KV, metadata overhead

Window capped at `attention_fidelity_tokens` (512) for long contexts to avoid OOM.

### BEHAVIOR — does the model still behave correctly after KV transformation?

Autoregressive loop through `KVCacheEngine`:

1. Baseline PPL runs **first** (before RocketKV / QJL attention patches)
2. Compressed KV updated incrementally each decode step
3. Sliding-window perplexity (`perplexity_stride: 512`) — on by default
4. Retrieval (needle-in-haystack) and instruction-following (format compliance) — **on by default**; reasoning (synthetic arithmetic) — opt-in (`--reasoning`)

Modal jobs set `include_baselines=True` so each JSON carries `perplexity_baseline` for that context length. Phase 5 tables use the **shared identity baseline** from preset `baseline` (run once); per-job baselines should match within noise.

### SYSTEM — does the compression actually make inference better?

Also through `KVCacheEngine`:

1. TTFT, inter-token latency (mean/p50/p99), decode/end-to-end latency, tokens/sec — on by default (64 new tokens through compressed path)
2. Peak VRAM, memory bandwidth (analytical GB/s), kernel cost (compress/decompress vs. rest of forward pass), GPU utilization (CUDA + `pynvml` only) — opt-in

A higher FIDELITY compression ratio can still lose on SYSTEM if it adds enough per-step compute — this is why SYSTEM is a separate branch rather than folded into FIDELITY.

---

## 6. Local reproduction (single job)

Run from repo root with venv active.

```bash
# Identity baseline @ ctx=512
python scripts/run_eval.py --compressor identity --context-length 512

# TurboQuant 4-bit full pipeline
python scripts/run_eval.py --compressor turboquant --stage full --bitwidth 4 --context-length 512

# QJL (seed 42 via compressor default)
python scripts/run_eval.py --compressor qjl --context-length 512

# RocketKV (defaults: token_budget=512; match modal_sweeps.yaml for full grid)
python scripts/run_eval.py --compressor rocketkv --context-length 512

# Opt-in BEHAVIOR/SYSTEM sub-metrics (each adds its own generate() pass)
python scripts/run_eval.py --compressor turboquant --reasoning
python scripts/run_eval.py --compressor turboquant --skip-retrieval --skip-instruction-following
python scripts/run_eval.py --compressor turboquant --peak-memory --memory-bandwidth --kernel-cost --gpu-utilization
```

For non-default RocketKV budgets (`r256`, `r1024`), kwargs are not exposed on `run_eval.py` CLI — use the Modal preset or Python:

```python
from compressors.registry import get_compressor
from eval.runner import EvaluationRunner

compressor = get_compressor("rocketkv", token_budget=256, hsa_budget=256, window_size=32)
runner = EvaluationRunner(compressor=compressor)
result = runner.run(context_length=512)
print(result.perplexity)
```

Outputs: `results/eval_results.json` and `results/eval_results.csv` (stem from `--output`).

### Sanity-check baselines (Modal reference)

| ctx | identity PPL | tok/s (ref) |
|---:|---:|---:|
| 128 | ~14.21 | ~23.7 |
| 256 | ~17.66 | ~17.7 |
| 512 | ~14.11 | ~13.9 |

If local identity PPL is orders of magnitude off, check model download, eager attention, and that you run from repo root.

---

## 7. Modal reproduction (legacy Phase-5 sweeps; for R13 see §11)

### One-time setup

```bash
pip install modal
modal token new                    # authenticate
cp .env.example .env && # set HF_TOKEN
bash scripts/modal_setup_model.sh  # Qwen3-1.7B → Modal volume kv-engine-qwen3
```

Create Modal secret `huggingface-secret` with key `HF_TOKEN` (see the Modal summary table in §11 below).

### Full sweep order

Run **baseline once**, then method presets. Use `--no-resume` for a clean re-sweep.

```bash
# 1. Shared identity baseline (3 jobs)
bash scripts/modal_run_sweep_baseline.sh

# 2. Method sweeps (27 jobs total)
bash scripts/modal_run_sweep.sh              # turboquant: 12
bash scripts/modal_run_sweep_qjl.sh          # qjl: 3
bash scripts/modal_run_sweep_rocketkv.sh     # rocketkv: 9
```

Equivalent explicit commands:

```bash
NO_RESUME=1 bash scripts/modal_run_sweep_qjl.sh
NO_RESUME=1 bash scripts/modal_run_sweep_rocketkv.sh
```

Detached launches return immediately; workers run on Modal GPUs (~15–90 min per preset, longest job dominates).

### Smoke test before a full sweep

```bash
bash scripts/modal_smoke_eval.sh qjl          # 1 job @ ctx=128
bash scripts/modal_smoke_eval.sh rocketkv     # rocketkv_r512 @ ctx=128
bash scripts/modal_smoke_eval.sh turboquant   # tq_full_b4 @ ctx=128
```

### Fetch and merge results

```bash
bash scripts/modal_fetch_results.sh           # → results/modal_volume/

# Merge into versioned bundles (recommended)
python scripts/restructure_modal_results.py
```

Or merge a single preset manually:

```bash
modal run modal_app/sweep.py::merge_local \
  --input-dir results/modal_volume \
  --output phase5_modal_qjl \
  --label-prefixes qjl_default
```

### Result file naming

| Preset | JSON stem pattern |
|---|---|
| baseline / turboquant / qjl | `{label}_ctx{len}_b{bw}_{stage}` |
| rocketkv | `{label}_ctx{len}_b{budget}_hsa{hsa}_ws{window}` |

Example: `rocketkv_r256_ctx512_b256_hsa256_ws32.json`

### Resume vs fresh run

| Flag | Behavior |
|---|---|
| default (`--resume`) | Skips jobs whose `.json` already exists on Modal volume |
| `--no-resume` | Submits all grid jobs again (overwrites on completion) |

After implementation fixes, always use `--no-resume` so stale volume entries are replaced.

### Sync mode (wait + local merge)

```bash
modal run modal_app/sweep.py::main \
  --preset qjl \
  --context-lengths 128,256,512 \
  --no-resume \
  --sync \
  --output phase5_modal_qjl
```

Blocks until all jobs finish; writes merged CSV/JSON under `results/`.

---

## 8. Result artifacts

```
results/
  phase5_modal_baseline/          # shared identity (3 jobs)
  phase5_modal_sweep_128_256_512/ # turboquant (12 jobs)
  phase5_modal_qjl/               # qjl (3 jobs)
  phase5_modal_rocketkv/          # rocketkv (9 jobs)
    jobs/                         # per-job JSON payloads
    manifest.json                 # sweep metadata
    phase5_modal_*_{timestamp}.csv
```

Each job JSON includes:

- `fidelity` — representation (RMSE/relative-error/cosine), attention (score + output RMSE, KL divergence), memory
- `behavior` — `task_quality.perplexity`, `task_quality.perplexity_baseline`, and (if enabled) `retrieval`/`instruction_following`/`reasoning`
- `system` — `latency_throughput` (TTFT, ITL, tok/s, end-to-end latency), and (if enabled) `peak_memory`/`memory_bandwidth`/`kernel_cost`/`gpu_utilization`
- `job` — full compressor kwargs (bitwidth, budgets, seed)
- `started_at` / `finished_at` — UTC timestamps

Older bundles (before the FIDELITY/BEHAVIOR/SYSTEM redesign) instead use `section_a_fidelity` / `section_b_inference` keys; `modal_app/merge.py` and `scripts/export_results_documentation.py` read both shapes so historical archives still merge and regenerate docs correctly.

Published tables: [Qwen3-1.7B PHASE5_EVAL_RESULTS.md](../results/archive/qwen3_1.7b/PHASE5_EVAL_RESULTS.md) · [OLMo2-1B PHASE5_EVAL_RESULTS.md](../results/archive/olmo2_1b/PHASE5_EVAL_RESULTS.md). Raw bundles are gitignored; regenerate via Modal steps above.

---

## 9. Verification checklist

Before trusting new numbers:

```bash
# Unit tests (compressor + online paths)
pytest tests/test_qjl.py tests/test_qjl_online.py -q
pytest tests/test_rocketkv.py tests/test_rocketkv_online.py -q

# Modal smoke (1 GPU job)
bash scripts/modal_smoke_eval.sh qjl
bash scripts/modal_smoke_eval.sh rocketkv

# Full sweep + merge
NO_RESUME=1 bash scripts/modal_run_sweep_qjl.sh
bash scripts/modal_fetch_results.sh
python scripts/restructure_modal_results.py
```

Compare merged CSV to the relevant `PHASE5_EVAL_RESULTS.md`. Identity baseline PPL at each context length should match within ~1%.

---

## 10. Known non-reproducibility sources

Documented in [CURRENT_STATE.md](../methodology/CURRENT_STATE.md):

- Single dataset family; R13 runs at 2,048 tokens (4,096 is future work). All legacy published sweeps are invalidated by the Oct-2026 audit ([GEMMA3_POST_OVERHAUL_AUDIT.md](../audits/GEMMA3_POST_OVERHAUL_AUDIT.md)); reproduce only on a commit at or after #204
- TurboQuant and QJL decode at 0.3–0.6× identity speed in R13 (unfused plug-ins; legacy: ~0.08 tok/s @ ctx=512, pre-audit)
- Legacy QJL / RocketKV catastrophic PPL predates audit fixes B2/B3/B6/B8 and should not be reproduced as a reference value
- Whether FIDELITY predicts BEHAVIOR is an open, conditional question (hypothesis H4), not a design premise

---

## 11. Modal GPU evaluation (infrastructure reference)

CUDA sweeps on [Modal](https://modal.com). Same eval code as local; only device and orchestration differ. This section was previously its own `MODAL_GPU_EVAL_DESIGN.md` file — merged here since its runbook was pure duplication of §7 above; only the infra-specific reference material is kept.

### Summary

| Item | Value |
|---|---|
| GPU | R13: NVIDIA A10 (24 GB) per job, pinned (`require_reference_gpu`; a job on any other device fails and is retried). Legacy `configs/modal.yaml`: A10G with fallbacks L4, any |
| Parallelism | One job = one GPU via `eval_worker.spawn_map()` (up to ~30) |
| Within-job PPL | Sequential (by design) |
| Model volume | Per model, from `configs/modal_<model>.yaml` (e.g. `kv-engine-qwen3-0.6b`); legacy: `kv-engine-qwen3` → `/models/qwen3_1.7b/` |
| Results volume | `kv-engine-results` → `/results/{stem}.json` |
| Secret | `huggingface-secret` (`HF_TOKEN`) |
| Timeout | Per Modal config (`timeout_hours`; 6 h in the R13 configs, 4 h in the legacy one) |

```text
Local: modal run --detach modal_app/sweep.py::main
         │
         ▼
   spawn_map → N × eval_worker @ A10 (R13; A10G legacy)
         │
         ▼
   eval/runner.py (same as local) → JSON on volume
```

**Not in image:** `fast-hadamard-transform` — scipy WHT fallback on CUDA.

### Layout

```text
modal_app/
  image.py, settings.py, worker.py, sweep.py, job_spec.py, merge.py
scripts/
  modal_setup_model.sh, modal_run_sweep*.sh, modal_smoke_eval.sh, modal_fetch_results.sh
configs/modal.yaml, configs/modal_sweeps.yaml
```

Workers mount repo at `/root/kv-cache-engine`; configs resolved via `KV_PROJECT_ROOT` in `modal_app/settings.py`.

### Config highlights

`configs/modal.yaml` — GPU, volumes, secrets, timeout.

`configs/eval.yaml` — `perplexity_stride: 512`, `attention_fidelity_tokens: 512` (FIDELITY attention window for long ctx).

### Limits

- Online PPL must stay sequential — batched forwards would change the metric.
- FIDELITY uses windowed QK fidelity (trailing 128 positions at 2,048 tokens) to avoid OOM at long context.
- Eager attention required (same as local).

### Moving to a new Modal account (lessons from `i220485`, 2026-11-29)

The `i220485` results volumes were backed up to `results/archive/2026-11-29_modal_i220485_volume_backup/` (per-file verdicts in its `MANIFEST.md`) before that account was retired. Check each item on the new account before any 2K job:

| # | Check | Why (what went wrong before) |
|---|---|---|
| 1 | Pass the profile per command: `MODAL_PROFILE=<p> KV_MODAL_PROFILE=<p>`. Never `modal profile activate` | Another terminal runs a different account; the guard (`modal_assert_profile.py`, `REQUIRED_MODAL_PROFILE`) must see the intended one, inside the container too (M1) |
| 2 | Call Modal as `.venv/bin/python -m modal` | The `.venv/bin/*` launchers still point at the repo's old folder name and fail; `resolve_modal` in the shell scripts can then fall back to a system Python |
| 3 | Create `huggingface-secret` (`HF_TOKEN`) | Gemma3 is gated |
| 4 | Run `ensure_model` per model config, then confirm the HF revision: Qwen3-0.6B `c1899de2…`, Falcon-H1-0.5B `59fb76e8…`, Gemma3-270M `9b0cfec8…`, OLMo-2-0425-1B `a1847dff…`, Qwen3.5-0.8B-Base `dc7cdfe2…`, TinyDeepSeek-0.5B `c4b976c3…`; WikiText `b08601e0…` | Before #219 `ensure_model` downloaded HF `main`; since 2026-11-29 it downloads the exact checkpoint files at the pinned revision (`snapshot_download`), not a `save_pretrained` re-save, which had rewritten the Gemma3 volume |
| 5 | Pin one exact GPU model, or check `hardware.device_name` and keep each model's identity and compressed cells on the same device | `gpu: a10g` was served as both A10 and A10G; fp16 identity baselines differ by up to 0.007 nats between them |
| 6 | Check the spend limit / credit before launching, and launch the longest jobs first | The `i220485` workspace was disabled mid-run on 2026-11-27, killing the remaining jobs |
| 7 | Keep the 2K timeouts (Qwen3 6 h, Falcon-H1 8 h) | At 2K, TurboQuant took 160 min and Palu 173 min on Qwen3; Falcon-H1 TurboQuant exceeded 3 h |
| 8 | Launch from a clean commit; pass `--no-resume` after any metric-affecting change | Results resume by file stem; stale pre-fix files on a volume would otherwise be reused (B10–B13) |
| 9 | Smoke-test identity plus one compressor per model at ctx 128 before 2K | Catches setup errors in minutes rather than hours |
| 10 | Fetch with `volume get <vol> / <existing-dir>/` | If the destination is not an existing directory, every file is written to the same path and only one survives |

### Mirroring the volumes to another account (seecs → `i220485`, 2026-12-01)

R13 moved from `seecs` to `i220485` after seed 2 (credit). Waves stay comparable only if the new account's volumes are **byte-identical** and the container image resolves the same packages. Procedure used (evidence and the scripts in `results/_migration_2026-12-01/`, local):

1. **Fingerprint** every file on all model and results volumes of both accounts: SHA-256 inside a CPU-only Modal function (`hash_probe.py`; pass the volume list into the image env, or the remote container cannot rebuild its mounts).
2. **Relay** only what differs: download from the source with the SDK (`Volume.read_file_into_fileobj`, hash-checked locally), upload with `batch_upload` (8.8 GB). Never delete on the target: stale files are moved to `_stale_<account>_pre_<date>/` on the same volume, where neither the worker nor `list_completed_jobs` (non-recursive glob) reads them. Check first that the stale results are already in a local backup.
3. **Symlinks** (the HF cache under each model volume, incl. WikiText) cannot be copied as files: read their targets on the source (`os.readlink`) and recreate them on the target (`links.py`).
4. **Verify**: re-hash the target; every source file must match and no extra file may sit outside the stale folder. Result: 12 volumes, 571 files, 67 symlinks, 0 mismatches.
5. **Image**: build the same image on both accounts and diff `pip freeze` (`freeze_probe.py`). torch, transformers (pinned 5.12.1), numpy, datasets etc. identical; only `filelock` and `fsspec` differed (file I/O, no numerical role). `torch` and most of `requirements-modal.txt` are not pinned, so do this check on every new account.
6. **End-to-end replicate**: rerun one finished cell (Qwen3.5 identity, seed 0) under a non-preset `--output` so it is not filed, and compare: perplexity and all 64 token NLLs were **bit-identical** to the source run, RULER equal; only host process RSS differed. Put the source copy of that stem back on the target volume afterwards.

Also: `modal app stop` now prompts for confirmation; any automatic hard stop must pass `-y`.

### Launch worktree `../kvbench-launch` (R13 data collection complete; remove only with the user's go-ahead)

All R13 Modal jobs launch from a **separate git worktree** next to the main checkout,
`../kvbench-launch`, checked out (detached) at the frozen grid commit **`f78ffaa`**.

| | |
|---|---|
| **Why** | Paper numbers must come from one clean SHA (`git_state.dirty == false`, same commit for every seed). Development continues in the main checkout; launching from there would record a dirty tree or a newer commit and split the grid. |
| **What lands there** | `modal run ... --sync --output <name>` writes the sweep bundles (`<name>_<UTC>.json/.csv`) to `../kvbench-launch/results/`. They are the source of truth for filing (`scripts/organize_r13_results.py --bundles ../kvbench-launch/results`, run from the main checkout). |
| **Protection** | Locked with `git worktree lock` (`git worktree list --verbose` shows the reason), so `git worktree prune/remove` refuse it. A note, `LAUNCH_WORKTREE_README.md`, sits inside, excluded via the shared `.git/info/exclude`. `rm -rf` is not prevented: do not delete the folder by hand. |
| **Rules** | No edits, new files, `checkout` or `pull` inside it. Even an untracked file sets `dirty = true` on later runs (`eval/reproducibility/manifest.py`). It uses the main checkout's `.venv`. Moving the grid to a new commit is a recorded decision (new clean SHA, all remaining seeds), not a casual update. |
| **Removal** | Only after R13 is complete and every bundle is filed: run the organizer (expect `filed 0`, no conflicts), then `git worktree unlock ../kvbench-launch && git worktree remove ../kvbench-launch`. |

Recreating it on a fresh clone (same commit):

```bash
git worktree add --detach ../kvbench-launch f78ffaa
printf '/LAUNCH_WORKTREE_README.md\n' >> "$(git rev-parse --git-common-dir)/info/exclude"   # only if you add the note
git worktree lock --reason "R13 launch worktree at f78ffaa" ../kvbench-launch
git -C ../kvbench-launch status --porcelain   # must print nothing
```

### Clean grid (R13) runbook (prepared 2026-11-29; completed 2026-12-01, kept as the record of how it ran)

Scope per reframe doc §5.1 amendment (c): `c2_grid` (10 configurations, seeds 0–7, ctx 2048 from the preset) on six architecture runs, plus `h2_memory` (Falcon-H1, Qwen3.5) and `h6_speed` (all). From the launch worktree `../kvbench-launch` at `f78ffaa` (see "Launch worktree" above; never from the main checkout):

```bash
P=i220485  # account used for part of R13 (seeds 0–2 and wave 4 ran on seecs, mirrored byte-identically); the active account is now seecs
run() {  # run <model> <modal-config> <preset> <output> [--seeds ...] [--mla-cache native]
  env MODAL_PROFILE=$P KV_MODAL_PROFILE=$P KV_MODEL_CONFIG=configs/model_$1.yaml KV_MODAL_CONFIG=configs/$2.yaml \
    .venv/bin/python -m modal run --detach modal_app/sweep.py::main --preset $3 --output $4 --no-resume --sync "${@:5}"
}
# Wave 1 (cost calibration): seed 0 everywhere, longest models first.
run falcon_h1_0.5b modal_falcon_h1_0.5b c2_grid c2_grid_falcon_w1 --seeds 0
run olmo2_1b modal_olmo2_1b c2_grid c2_grid_olmo2_w1 --seeds 0
# ... qwen3_0.6b, qwen3_5_0.8b, gemma3_270m (modal_gemma3), tinydeepseek_0.5b, and
run tinydeepseek_0.5b modal_tinydeepseek_0.5b c2_grid c2_grid_tinydeepseek_native_w1 --seeds 0 --mla-cache native
# Waves 2-3: --seeds 1,2,3 then 4,5,6,7. H2 / H6: --preset h2_memory (hybrids) and --preset h6_speed (all).
```

In zsh, pass flags literally (an unquoted `$var` holding `--mla-cache native` arrives as one argument).

**Spend safety (budget cap $80).**
1. The account owner sets a Modal workspace budget limit (dashboard → Usage) slightly above the cap before launch; jobs are stopped, not silently over-run.
2. Wave 1 is ≈ 1/8 of the grid. After it, project the total from measured job durations (`started_at` / `finished_at`, plus ~1 min container start per job, at the A10 rate) and continue only if grid + H2 + H6 stays under the cap. Check the dashboard spend after every wave.
3. Launch the longest jobs first within a wave, so a stop loses the least; every finished job is persisted on the results volume and resumes by stem (drop `--no-resume` only when resuming the same commit).
4. If a projection exceeds the cap, cut in this order and record it as a dated amendment before continuing: TurboQuant 8-bit (2×), then seeds 6–7 (keep ≥ 6).
5. When the remaining credit is short, run a partial wave: price each architecture run from its last seed (`job_minutes` in `results/c2_grid/MANIFEST.csv`, + 1 min per job, at the A10 rate), pick runs that fit with ≥ 15% margin, and leave the rest for the next top-up. Seed 1 per run: Falcon-H1 $2.09, Qwen3 $1.51, TinyDeepSeek expanded $1.13, OLMo2 $1.10, TinyDeepSeek native $0.84, Gemma3 $0.70, Qwen3.5 $0.66. Actual spend: `modal billing report --start <date> -r h --json` (full hours only; it matched the job-time estimate within ~2%). H6 (`h6_speed`) costs about one grid seed per architecture run (Gemma3 $0.87, Qwen3.5 $0.86, OLMo2 $1.07, TinyDeepSeek native $0.70), not a fraction of one.
6. Keep the launching machine awake until every sweep prints `Merged`. `--detach` keeps only the last triggered function alive: when the laptop slept during the Qwen3 H6 sweep (2026-12-01), the 5 still-running jobs were never written. Finished jobs survive on the results volume; rebuild the bundle with `modal_app.merge` (`load_payloads_from_directory` + `write_merged_reports`) from a `volume get` of the `*_<stem_tag>_s<seed>.json` files, then run the organizer on it. After a session, snapshot all results volumes to `results/modal_volume_snapshots/<date>_<account>/` and check that every file also exists in the organized tree.

**Filing results.** After every wave, run `python scripts/organize_r13_results.py --bundles ../kvbench-launch/results --logs <launch log dir> --wave <name>`. It copies the sweep bundles (the source of truth; the flat results volumes reuse pilot file names) into `results/<preset>/_merged_bundles/`, writes one JSON per job to `results/<preset>/<model>/`, archives the launch logs under `_logs/<wave>/`, and regenerates `MANIFEST.csv` (provenance + SHA-256 per job) and `COVERAGE.md` (architecture run × config × seeds). It files only `ok` jobs from a clean tree on an A10 and never overwrites a differing file.

Analysis: `scripts/analyze_rank_transfer.py <model dirs>` (H1, ctx 2048), `scripts/export_realized_savings.py <h2 + grid dirs>` (C1, H2), `scripts/analyze_break_even.py <grid dirs>` (H5), `scripts/analyze_speedup.py <h6 dirs>` (H6), `scripts/analyze_proxy_validity.py <grid dirs> --proxy context_output_rmse --proxy-inputs <h4_fidelity dirs>` (H4). Every command and finding: `docs/results/r13/R13_LOCAL_ANALYSIS_LOG.md`.

### H4 rerun: launch worktree `../kvbench-launch-h4` (2026-12-02)

The H4 proxy rerun (reframe doc §5.1 amendment (d), preset `h4_fidelity`) needed new FIDELITY code, so it cannot run from `../kvbench-launch` (`f78ffaa`). It runs from a second locked, detached worktree at commit **`de515c8`**, with the same rules (never edit it; launch with the main checkout's `.venv`; remove only after its bundles are filed):

```bash
git worktree add --detach ../kvbench-launch-h4 de515c8
git worktree lock --reason "H4 rerun launch worktree at de515c8 (amendment (d))" ../kvbench-launch-h4
L=tq_full_b8,tq_full_b4,qjl_default,snapkv_x2,snapkv_x4,rocketkv_x2,rocketkv_x4,palu_cal_cr50,palu_cal_cr25
env MODAL_PROFILE=seecs KV_MODAL_PROFILE=seecs KV_MODEL_CONFIG=configs/model_qwen3_0.6b.yaml KV_MODAL_CONFIG=configs/modal_qwen3_0.6b.yaml \
  ../kv-cache-interception-and-transformation-engine/.venv/bin/python -m modal run --detach modal_app/sweep.py::main \
  --preset h4_fidelity --output h4_fidelity_qwen3 --labels $L --seeds 0 --no-resume --sync --batch-by-seed
# same for the other six architecture runs (TinyDeepSeek native: add --mla-cache native); then seeds 1-7
python scripts/organize_r13_results.py --bundles ../kvbench-launch-h4/results --logs <log dir> --wave <name>
```

`--batch-by-seed` runs one container per (architecture run, seed) and executes the unchanged per-job worker in-process for each configuration (`eval_worker_batch`); every job still writes its own result file. Use it only for short FIDELITY-only presets: a crash in one job is caught per job, but a wrong-GPU retry re-runs the whole batch. Cost (seed 0, 58 jobs in 7 containers): 45 container-minutes ≈ $0.90. Check before using the data: the rerun's grid FIDELITY fields must equal the grid's (seed 0: 348 fields over 58 jobs, bit-identical).

### References

- [Modal GPU](https://modal.com/docs/guide/gpu) · [spawn_map](https://modal.com/docs/guide/scale) · [Volumes](https://modal.com/docs/guide/volumes)

---

## 12. Documentation index

| Document | Purpose |
|---|---|
| [METHODOLOGY.md](../methodology/METHODOLOGY.md) | System design + compression + eval protocol |
| [MATHEMATICS_AND_ALGORITHMS.md](../methodology/MATHEMATICS_AND_ALGORITHMS.md) | Equations and pseudocode |
| [R13_LOCAL_ANALYSIS_LOG.md](../results/r13/R13_LOCAL_ANALYSIS_LOG.md) | **Current study results:** every R13 analysis with its command |
| [Qwen3-1.7B RESULTS_COMPLETE.md](../results/archive/qwen3_1.7b/RESULTS_COMPLETE.md) | Legacy, invalid: every Phase 5 metric, per-layer stats, logs |
| [Qwen3-1.7B PHASE5_EVAL_RESULTS.md](../results/archive/qwen3_1.7b/PHASE5_EVAL_RESULTS.md) | Legacy, invalid: summary tables |
| [OLMo2-1B RESULTS_COMPLETE.md](../results/archive/olmo2_1b/RESULTS_COMPLETE.md) | Legacy, invalid: every Phase 5 metric for the OLMo2 replication |
| [OLMo2-1B PHASE5_EVAL_RESULTS.md](../results/archive/olmo2_1b/PHASE5_EVAL_RESULTS.md) | Legacy, invalid: OLMo2 summary tables |
| [shortlist_5model_eval/](../results/shortlist_5model_eval/) | Evaluation-framework correspondence for the original 5-model shortlist (engine checks, not study results) |

Regenerate the legacy result pages: `python scripts/export_results_documentation.py` (reads the archived Phase-5 bundles)
