"""C1 claimed-vs-realized savings (R9 / E6, 2026-11-29) and the frozen H2 check.

One row per (architecture, configuration, context length), averaged over seeds:

* ``nominal_ratio``: the ratio a method's paper would claim (``cost.compression``);
* ``kv_ratio``: measured attention-K/V-only ratio on the cache the job compressed;
* ``total_state_ratio``: measured ratio of *all* inference state (K/V + recurrent/conv);
* ``kv_ratio_vs_native_latent`` (MLA): compressed bytes against a native-latent deployment;
* ``realized_over_nominal`` = total_state_ratio / nominal_ratio;
* quality attached: mean ΔNLL vs the engine identity job (same architecture, context, seed)
  and the RULER mean score when present.

For hybrids the H2 prediction ``R_hat(L) = (S + K L) / (S + K L / r)`` is reported with its
deviation. Amendment (c) (2026-11-29): S and K L are the *uncompressed* recurrent and
attention bytes (the identity job at the same context: architecture facts) and r is the
method's **nominal** ratio. Using the measured KV-only ratio, as first written, made R_hat
equal R by construction. Now the test asks whether a method's claimed ratio plus the
architecture predicts its realized total-state saving; overheads (metadata, layers left
uncompressed) show up as deviation.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass

from eval.cross_dim.grid_io import BASELINE_LABEL, arch_key, job_context, job_seed

H2_FROZEN = {
    "nominal_budget": 4.0,
    "max_ratio_over_nominal_at_512": 0.9,
    "max_prediction_deviation": 0.10,
    "contexts": (512, 2048),  # amendment (c): 4096 is future work
}


@dataclass
class SavingsRow:
    architecture: str
    label: str
    context_length: int
    n_seeds: int
    nominal_ratio: float | None
    kv_ratio: float | None
    total_state_ratio: float | None
    realized_over_nominal: float | None
    kv_ratio_vs_native_latent: float | None
    recurrent_state_bytes: float | None
    attention_kv_bytes: float | None
    h2_predicted_ratio: float | None
    h2_prediction_deviation: float | None
    delta_nll: float | None
    ruler_mean: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def _mean(values) -> float | None:
    vals = [float(v) for v in values if isinstance(v, (int, float)) and not math.isnan(float(v))]
    return sum(vals) / len(vals) if vals else None


def _token_nlls(payload: dict) -> list[float] | None:
    return (((payload.get("behavior") or {}).get("task_quality")) or {}).get("token_nlls")


def h2_prediction(recurrent_bytes: float, attention_bytes: float, kv_ratio: float) -> float:
    """Frozen H2 prediction of the total-state ratio from the KV-only ratio."""
    return (recurrent_bytes + attention_bytes) / (recurrent_bytes + attention_bytes / kv_ratio)


def build_savings_rows(payloads: list[dict]) -> list[SavingsRow]:
    identity: dict[tuple[str, int, int], list[float]] = {}
    identity_mem: dict[tuple[str, int], dict] = {}
    for p in payloads:
        if p.get("label") == BASELINE_LABEL and _token_nlls(p):
            identity.setdefault((arch_key(p), job_context(p), job_seed(p)), _token_nlls(p))
        mem = ((p.get("fidelity") or {}).get("memory")) or {}
        if p.get("label") == BASELINE_LABEL and mem:
            identity_mem.setdefault((arch_key(p), job_context(p)), mem)

    groups: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for p in payloads:
        groups[(arch_key(p), p.get("label") or p.get("compressor"), job_context(p))].append(p)

    rows: list[SavingsRow] = []
    for (arch, label, ctx), items in sorted(groups.items()):
        mems = [((p.get("fidelity") or {}).get("memory")) or {} for p in items]
        comps = [((p.get("cost") or {}).get("compression")) or {} for p in items]
        deltas = []
        for p in items:
            ref = identity.get((arch, ctx, job_seed(p)))
            nlls = _token_nlls(p)
            if ref and nlls and len(ref) == len(nlls):
                deltas.append(sum(c - b for c, b in zip(nlls, ref)) / len(nlls))
        total = _mean(m.get("compression_ratio") for m in mems)
        kv = _mean(m.get("kv_compression_ratio") if m.get("kv_compression_ratio") is not None else m.get("compression_ratio") for m in mems)
        nominal = _mean(c.get("theoretical_compression_ratio") for c in comps)
        recurrent = _mean(m.get("recurrent_state_bytes") for m in mems)
        attention = _mean(m.get("attention_kv_bytes") for m in mems)
        predicted = deviation = None
        ref = identity_mem.get((arch, ctx)) or {}
        s_bytes, kl_bytes = ref.get("recurrent_state_bytes"), ref.get("attention_kv_bytes")
        if s_bytes and kl_bytes and nominal and label != BASELINE_LABEL:
            predicted = h2_prediction(float(s_bytes), float(kl_bytes), float(nominal))
            deviation = (total - predicted) / predicted if total and predicted else None
        rows.append(
            SavingsRow(
                architecture=arch,
                label=label,
                context_length=ctx,
                n_seeds=len(items),
                nominal_ratio=nominal,
                kv_ratio=kv,
                total_state_ratio=total,
                realized_over_nominal=(total / nominal) if total and nominal else None,
                kv_ratio_vs_native_latent=_mean(m.get("kv_ratio_vs_native_latent") for m in mems),
                recurrent_state_bytes=recurrent,
                attention_kv_bytes=attention,
                h2_predicted_ratio=predicted,
                h2_prediction_deviation=deviation,
                delta_nll=_mean(deltas),
                ruler_mean=_mean(((p.get("behavior") or {}).get("ruler") or {}).get("mean_score") for p in items),
            )
        )
    return rows


def h2_verdicts(rows: list[SavingsRow], frozen: dict = H2_FROZEN) -> dict[str, dict]:
    """Apply the H2 rule (amendment (c)) per hybrid architecture at 4x nominal.

    Needs every context in ``frozen["contexts"]`` (512 and 2048); otherwise ``incomplete``.
    Supported if, for every configuration, R / 4 <= 0.9 at 512, R rises with context, and R is
    within 10% of R_hat at every context.
    """
    out: dict[str, dict] = {}
    hybrids = sorted({r.architecture for r in rows if r.recurrent_state_bytes})
    for arch in hybrids:
        cand = [
            r for r in rows
            if r.architecture == arch and r.label != BASELINE_LABEL and r.nominal_ratio
            and abs(r.nominal_ratio - frozen["nominal_budget"]) < 0.25
        ]
        by_label: dict[str, list[SavingsRow]] = defaultdict(list)
        for r in cand:
            by_label[r.label].append(r)
        checks = {}
        for label, rs in sorted(by_label.items()):
            rs = sorted(rs, key=lambda r: r.context_length)
            ctxs = [r.context_length for r in rs]
            at512 = next((r for r in rs if r.context_length == 512), None)
            ratios = [r.total_state_ratio for r in rs]
            checks[label] = {
                "contexts": ctxs,
                "ratio_over_nominal_at_512": at512.realized_over_nominal if at512 else None,
                "rises_with_context": all(b > a for a, b in zip(ratios, ratios[1:])) if len(ratios) > 1 else None,
                "max_abs_prediction_deviation": max(
                    (abs(r.h2_prediction_deviation) for r in rs if r.h2_prediction_deviation is not None), default=None
                ),
            }
        complete = all(set(frozen["contexts"]) <= set(c["contexts"]) for c in checks.values()) and checks
        def ok(value, limit) -> bool:  # 0.0 is a pass (exact prediction), None is a fail
            return value is not None and value <= limit

        passed = all(
            ok(c["ratio_over_nominal_at_512"], frozen["max_ratio_over_nominal_at_512"])
            and c["rises_with_context"]
            and ok(c["max_abs_prediction_deviation"], frozen["max_prediction_deviation"])
            for c in checks.values()
        ) if checks else False
        out[arch] = {
            "verdict": ("supported" if passed else "not_supported") if complete else "incomplete",
            "checks": checks,
        }
    return out
