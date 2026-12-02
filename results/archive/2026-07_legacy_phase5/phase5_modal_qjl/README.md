# QJL Modal sweep (128 / 256 / 512)

> ⚠️ **Historical, invalid (Oct-2026 audit; kept for learning).** Pre-audit Phase-5 bundle (Qwen3-1.7B / OLMo2-1B, contexts 128–512, Modal A10G). Do not cite or analyse as a current result; validity per item: [`docs/audits/GEMMA3_POST_OVERHAUL_AUDIT.md`](../../../../docs/audits/GEMMA3_POST_OVERHAUL_AUDIT.md). Current results: the R13 clean grid ([`results/README.md`](../../../README.md)).

| Config | Compressor | Bitwidth |
| --- | --- | --- |
| `qjl_default` | `qjl` | 1 |

**Shared baseline:** `../phase5_modal_baseline/` (identity @ 128/256/512)

**Jobs:** 3/3 ok — `qjl_default` × ctx 128, 256, 512
