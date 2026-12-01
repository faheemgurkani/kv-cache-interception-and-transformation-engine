"""Conditional proxy validity (C3 / H4): does a FIDELITY metric rank configurations like BEHAVIOR?

Per architecture, over configurations (each = mean over seeds of the proxy and of ΔNLL):

* ρ_across = Spearman ρ(proxy, ΔNLL) over every configuration with a defined proxy, with the
  pairs-bootstrap 95% CI of ``rank_correlation_ci`` (as frozen);
* ρ_within = mean Spearman ρ inside each mechanism family with ≥ ``min_family`` configurations;
* Δ = ρ_within − ρ_across, with a 95% CI from a family-stratified pairs bootstrap (configurations
  are resampled inside their family, so every replicate keeps the family sizes and ρ_within stays
  defined).

The thresholds are frozen in ``docs/RESEARCH_REFRAME_AND_PRIOR_ART.md`` §5.1 (H4) and mirrored in
``H4_FROZEN``. Supported if Δ ≥ 0.2 with a CI excluding 0 in at least half of the architectures,
or if two architectures have non-overlapping ρ_across CIs. Universal validity (the refutation):
ρ_across ≥ 0.8 with CI lower bound ≥ 0.6 in every architecture.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

from eval.cross_dim.rank_transfer import rank_correlation_ci

# Frozen 2026-11-25 (R4).
H4_FROZEN = {
    "min_family": 4,
    "min_gap": 0.2,
    "share_of_architectures": 0.5,
    "universal_rho": 0.8,
    "universal_ci_low": 0.6,
    "confidence": 0.95,
    "n_boot": 5000,
}


def _rho(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return math.nan
    return float(spearmanr(x, y).statistic)


def _within(x: np.ndarray, y: np.ndarray, groups: list[np.ndarray]) -> float:
    vals = [_rho(x[g], y[g]) for g in groups]
    vals = [v for v in vals if not math.isnan(v)]
    return float(np.mean(vals)) if vals else math.nan


def architecture_stats(
    points: Mapping[str, tuple[float, float, str]],
    *,
    min_family: int = H4_FROZEN["min_family"],
    n_boot: int = H4_FROZEN["n_boot"],
    confidence: float = H4_FROZEN["confidence"],
    seed: int = 0,
) -> dict:
    """``points[config] = (proxy, delta_nll, family)``; configurations with no proxy are skipped."""
    usable = {k: v for k, v in points.items() if v[0] is not None and not math.isnan(v[0])}
    names = sorted(usable)
    out: dict = {"configs": names, "n": len(names), "skipped_no_proxy": sorted(set(points) - set(usable))}
    if len(names) < 3:
        out.update(rho_across=None, rho_within=None, gap=None, families={})
        return out
    x = np.array([usable[k][0] for k in names], dtype=float)
    y = np.array([usable[k][1] for k in names], dtype=float)
    fam_of = [usable[k][2] for k in names]
    families: dict[str, list[int]] = {}
    for i, f in enumerate(fam_of):
        families.setdefault(f, []).append(i)
    big = {f: np.array(ix) for f, ix in families.items() if len(ix) >= min_family}
    out["families"] = {f: [names[i] for i in ix] for f, ix in families.items()}
    out["within_families"] = sorted(big)
    out["rho_across"] = rank_correlation_ci(x, y, statistic="spearman", n_boot=n_boot, confidence=confidence, seed=seed)
    out["rho_within_by_family"] = {f: _rho(x[g], y[g]) for f, g in big.items()}
    if not big:
        out.update(rho_within=None, gap=None)
        return out
    groups = list(big.values())
    within = _within(x, y, groups)
    rng = np.random.default_rng(seed)
    reps = []
    strata = [np.array(ix) for ix in families.values()]
    # In each replicate the resampled strata are concatenated in order, so family positions are fixed.
    bounds = np.cumsum([0] + [s.size for s in strata])
    rgroups = [np.arange(bounds[i], bounds[i + 1]) for i, s in enumerate(strata) if s.size >= min_family]
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(s, size=s.size, replace=True) for s in strata])
        xb, yb = x[idx], y[idx]
        w, a = _within(xb, yb, rgroups), _rho(xb, yb)
        if not (math.isnan(w) or math.isnan(a)):
            reps.append(w - a)
    alpha = 1 - confidence
    arr = np.asarray(reps)
    out["rho_within"] = within
    out["gap"] = {
        "estimate": within - out["rho_across"]["estimate"],
        "ci_low": float(np.percentile(arr, 100 * alpha / 2)) if arr.size else math.nan,
        "ci_high": float(np.percentile(arr, 100 * (1 - alpha / 2))) if arr.size else math.nan,
        "n_boot": int(arr.size),
    }
    return out


def h4_verdict(stats: Mapping[str, Mapping], frozen: Mapping[str, float] = H4_FROZEN) -> dict:
    """Apply the frozen H4 rule to ``architecture_stats`` output per architecture."""
    archs = sorted(stats)
    gap_ok = [
        a for a in archs
        if stats[a].get("gap") and stats[a]["gap"]["estimate"] >= frozen["min_gap"] and stats[a]["gap"]["ci_low"] > 0
    ]
    with_ci = [a for a in archs if stats[a].get("rho_across")]
    disjoint = [
        (a, b) for a, b in combinations(with_ci, 2)
        if stats[a]["rho_across"]["ci_high"] < stats[b]["rho_across"]["ci_low"]
        or stats[b]["rho_across"]["ci_high"] < stats[a]["rho_across"]["ci_low"]
    ]
    universal = bool(archs) and all(
        stats[a].get("rho_across")
        and stats[a]["rho_across"]["estimate"] >= frozen["universal_rho"]
        and stats[a]["rho_across"]["ci_low"] >= frozen["universal_ci_low"]
        for a in archs
    )
    n_gap_defined = sum(1 for a in archs if stats[a].get("gap"))
    if len(gap_ok) >= frozen["share_of_architectures"] * len(archs) or disjoint:
        verdict = "supported"
    elif universal:
        verdict = "universal_validity"
    elif not with_ci:
        verdict = "not_computable"
    else:
        verdict = "inconclusive"
    return {
        "verdict": verdict,
        "architectures_with_gap": gap_ok,
        "architectures_with_gap_defined": n_gap_defined,
        "architectures_with_rho_across": len(with_ci),
        "non_overlapping_pairs": disjoint,
        "universal_validity": universal,
    }


def loao_prediction(points_by_arch: Mapping[str, Mapping[str, tuple[float, float, str]]]) -> dict:
    """Leave-one-architecture-out (reported, does not decide): fit ΔNLL ~ log10(proxy) on the
    other architectures, predict the held-out one; mean absolute error in nats."""
    def rows(arch_set: Sequence[str]):
        xs, ys = [], []
        for a in arch_set:
            for p, d, _ in points_by_arch[a].values():
                if p is not None and p > 0:
                    xs.append(math.log10(p))
                    ys.append(d)
        return np.array(xs), np.array(ys)

    out = {}
    archs = sorted(points_by_arch)
    for held in archs:
        xtr, ytr = rows([a for a in archs if a != held])
        xte, yte = rows([held])
        if xtr.size < 3 or xte.size < 1:
            out[held] = None
            continue
        slope, intercept = np.polyfit(xtr, ytr, 1)
        pred = slope * xte + intercept
        out[held] = {"mae_nats": float(np.mean(np.abs(pred - yte))), "n": int(xte.size)}
    return out
