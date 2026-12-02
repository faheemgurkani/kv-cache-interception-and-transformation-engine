# OLMo 2 QJL — ProdQJL re-run (Aug 2026)

> ⚠️ **Historical, invalid (Oct-2026 audit; kept for learning).** Pre-audit Phase-5 bundle (Qwen3-1.7B / OLMo2-1B, contexts 128–512, Modal A10G). Do not cite or analyse as a current result; validity per item: [`docs/audits/GEMMA3_POST_OVERHAUL_AUDIT.md`](../../../../docs/audits/GEMMA3_POST_OVERHAUL_AUDIT.md). Current results: the R13 clean grid ([`results/README.md`](../../../README.md)).

Literature ProdQJL estimator re-sweep after fixing query projection (`float S@q`; sign-quantize keys only).

- **Modal profile:** `i220485`
- **App:** [ap-JKKIiWZ5AgH6P6RQ9sEkhy](https://modal.com/apps/i220485/main/ap-JKKIiWZ5AgH6P6RQ9sEkhy)
- **Jobs:** 3/3 ok (`qjl_default` × ctx 128/256/512)
- **Canonical merge:** `olmo2_phase5_qjl_20260810T145158Z.{csv,json}`

Raw job JSON: `jobs/` · orchestration log: `logs/qjl_prodqjl_rerun.log`
