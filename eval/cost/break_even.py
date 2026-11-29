"""H5 calibration break-even (R10 / E7, 2026-11-29).

Frozen rule (reframe doc §5.1, H5): for a method with an offline setup or calibration step,
``N* = (offline cost of the method - offline cost of TurboQuant) / (per-token online cost of
TurboQuant - per-token online cost of the method)`` at the same nominal budget, from
``cost.offline`` and ``system.kernel_cost``. Only defined where the method's mean ΔNLL is
within 0.05 nats of TurboQuant's. Supported if N* <= 1e6 generated tokens on at least half
of the architectures where it is defined.

Per-token online cost (primary) = ``kernel_cost.total_step_time_ms / generated_tokens``.
The decode inter-token latency (``latency_throughput.itl_ms_mean``) is reported alongside.
TurboQuant's own offline step (its Lloyd-Max codebook) is subtracted, so N* counts only the
*extra* offline work.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass

from eval.cross_dim.grid_io import BASELINE_LABEL, arch_key, job_context, job_seed

H5_FROZEN = {"quality_tolerance_nats": 0.05, "max_tokens": 1e6, "min_fraction_of_architectures": 0.5}
ANCHOR = "turboquant"


@dataclass
class BreakEvenRow:
    architecture: str
    context_length: int
    nominal_budget: int
    method_label: str
    anchor_label: str
    delta_nll_method: float | None
    delta_nll_anchor: float | None
    offline_ms_method: float | None
    offline_ms_anchor: float | None
    per_token_ms_method: float | None
    per_token_ms_anchor: float | None
    itl_ms_method: float | None
    itl_ms_anchor: float | None
    break_even_tokens: float | None
    defined: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def _mean(values) -> float | None:
    vals = [float(v) for v in values if isinstance(v, (int, float)) and not math.isnan(float(v))]
    return sum(vals) / len(vals) if vals else None


def nominal_budget(payload: dict) -> int | None:
    ratio = (((payload.get("cost") or {}).get("compression")) or {}).get("theoretical_compression_ratio")
    if not ratio or ratio <= 1.0:
        return None
    return int(2 ** round(math.log2(float(ratio))))  # QJL's 1.88x joins the 2x budget


def _offline_ms(payload: dict) -> float:
    offline = ((payload.get("cost") or {}).get("offline")) or {}
    return float(offline.get("calibration_time_ms") or 0.0)


def _needs_offline(payload: dict) -> bool:
    offline = ((payload.get("cost") or {}).get("offline")) or {}
    return bool(offline.get("calibration_required") or offline.get("setup_required"))


def _per_token_ms(payload: dict) -> float | None:
    kc = ((payload.get("system") or {}).get("kernel_cost")) or {}
    total, tokens = kc.get("total_step_time_ms"), kc.get("generated_tokens")
    return float(total) / float(tokens) if total and tokens else None


def _itl_ms(payload: dict) -> float | None:
    return (((payload.get("system") or {}).get("latency_throughput")) or {}).get("itl_ms_mean")


def break_even_tokens(offline_method: float, offline_anchor: float, per_tok_method: float, per_tok_anchor: float) -> float | None:
    """N*; ``None`` when the method is never cheaper per token than the anchor."""
    saving = per_tok_anchor - per_tok_method
    if saving <= 0:
        return None
    return max(0.0, offline_method - offline_anchor) / saving


def build_break_even_rows(payloads: list[dict], frozen: dict = H5_FROZEN) -> list[BreakEvenRow]:
    identity: dict[tuple[str, int, int], list[float]] = {}
    for p in payloads:
        nlls = (((p.get("behavior") or {}).get("task_quality")) or {}).get("token_nlls")
        if p.get("label") == BASELINE_LABEL and nlls:
            identity.setdefault((arch_key(p), job_context(p), job_seed(p)), nlls)

    groups: dict[tuple[str, int, int], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for p in payloads:
        budget = nominal_budget(p)
        if budget is None or p.get("label") == BASELINE_LABEL:
            continue
        groups[(arch_key(p), job_context(p), budget)][p.get("label")].append(p)

    def delta(items: list[dict]) -> float | None:
        out = []
        for p in items:
            ref = identity.get((arch_key(p), job_context(p), job_seed(p)))
            nlls = (((p.get("behavior") or {}).get("task_quality")) or {}).get("token_nlls")
            if ref and nlls and len(ref) == len(nlls):
                out.append(sum(c - b for c, b in zip(nlls, ref)) / len(nlls))
        return _mean(out)

    rows: list[BreakEvenRow] = []
    for (arch, ctx, budget), by_label in sorted(groups.items()):
        anchors = [lab for lab, items in by_label.items() if items[0].get("compressor") == ANCHOR]
        if not anchors:
            continue
        anchor = anchors[0]
        a_items = by_label[anchor]
        a_delta, a_off = delta(a_items), _mean(_offline_ms(p) for p in a_items)
        a_tok, a_itl = _mean(_per_token_ms(p) for p in a_items), _mean(_itl_ms(p) for p in a_items)
        for label, items in sorted(by_label.items()):
            if label == anchor or not any(_needs_offline(p) for p in items) or items[0].get("compressor") == ANCHOR:
                continue
            m_delta, m_off = delta(items), _mean(_offline_ms(p) for p in items)
            m_tok, m_itl = _mean(_per_token_ms(p) for p in items), _mean(_itl_ms(p) for p in items)
            n_star, reason = None, ""
            if m_delta is None or a_delta is None:
                reason = "missing ΔNLL (no identity job for a seed)"
            elif abs(m_delta - a_delta) > frozen["quality_tolerance_nats"]:
                reason = f"quality not matched (|ΔNLL gap| {abs(m_delta - a_delta):.3f} > {frozen['quality_tolerance_nats']})"
            elif m_tok is None or a_tok is None:
                reason = "missing kernel_cost (run with run_kernel_cost)"
            else:
                n_star = break_even_tokens(m_off or 0.0, a_off or 0.0, m_tok, a_tok)
                reason = "defined" if n_star is not None else "never cheaper per token than TurboQuant"
            rows.append(
                BreakEvenRow(
                    architecture=arch,
                    context_length=ctx,
                    nominal_budget=budget,
                    method_label=label,
                    anchor_label=anchor,
                    delta_nll_method=m_delta,
                    delta_nll_anchor=a_delta,
                    offline_ms_method=m_off,
                    offline_ms_anchor=a_off,
                    per_token_ms_method=m_tok,
                    per_token_ms_anchor=a_tok,
                    itl_ms_method=m_itl,
                    itl_ms_anchor=a_itl,
                    break_even_tokens=n_star,
                    defined=n_star is not None,
                    reason=reason,
                )
            )
    return rows


def h5_verdict(rows: list[BreakEvenRow], frozen: dict = H5_FROZEN) -> dict:
    """Frozen H5 rule over architectures where N* is defined for any config."""
    by_arch: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r.defined and r.break_even_tokens is not None:
            by_arch[r.architecture].append(r.break_even_tokens)
    defined = {a: min(v) for a, v in by_arch.items()}
    if not defined:
        return {"verdict": "not_supported_never_defined", "architectures": {}}
    ok = [a for a, n in defined.items() if n <= frozen["max_tokens"]]
    supported = len(ok) >= frozen["min_fraction_of_architectures"] * len(defined)
    return {
        "verdict": "supported" if supported else "not_supported",
        "architectures": defined,
        "within_limit": ok,
    }
