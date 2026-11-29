"""H6: does "higher ratio != faster decode" weaken as context grows? (amendment (c), 2026-11-29)

Speedup = tokens/s(method) / tokens/s(identity) at the same context, from the ``h6_speed``
preset (SYSTEM only, median of 5 throughput repeats). The frozen rule compares 4096 with 512;
with 4096 deferred to future work it compares **2048 with 512**: supported if at least half of
the compressors have speedup(2048) / speedup(512) >= 1.1; counter-evidence if every ratio is
within 1.00 +/- 0.05.
"""

from __future__ import annotations

from collections import defaultdict

from eval.cross_dim.grid_io import BASELINE_LABEL, arch_key, job_context

H6_FROZEN = {"short_context": 512, "long_context": 2048, "min_ratio": 1.1, "flat_band": 0.05, "min_fraction": 0.5}


def _tps(payload: dict) -> float | None:
    return (((payload.get("system") or {}).get("latency_throughput")) or {}).get("tokens_per_second")


def speedup_table(payloads: list[dict]) -> dict[str, dict[str, dict[int, float]]]:
    """arch -> label -> context -> speedup over identity (same arch and context)."""
    tps: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    for p in payloads:
        value = _tps(p)
        if value:
            tps[(arch_key(p), p.get("label"), job_context(p))].append(float(value))
    out: dict[str, dict[str, dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for (arch, label, ctx), values in tps.items():
        base = tps.get((arch, BASELINE_LABEL, ctx))
        if label == BASELINE_LABEL or not base:
            continue
        out[arch][label][ctx] = (sum(values) / len(values)) / (sum(base) / len(base))
    return {a: dict(v) for a, v in out.items()}


def h6_verdict(table: dict, frozen: dict = H6_FROZEN) -> dict:
    short, long = frozen["short_context"], frozen["long_context"]
    ratios = {
        f"{arch}/{label}": by_ctx[long] / by_ctx[short]
        for arch, labels in table.items()
        for label, by_ctx in labels.items()
        if short in by_ctx and long in by_ctx and by_ctx[short] > 0
    }
    if not ratios:
        return {"verdict": "incomplete", "ratios": {}}
    rising = [k for k, r in ratios.items() if r >= frozen["min_ratio"]]
    flat = all(abs(r - 1.0) <= frozen["flat_band"] for r in ratios.values())
    if len(rising) >= frozen["min_fraction"] * len(ratios):
        verdict = "supported"
    elif flat:
        verdict = "no_context_dependence"
    else:
        verdict = "inconclusive"
    return {"verdict": verdict, "ratios": ratios, "rising": rising}
