"""Rank-transfer statistics (work package R8 / engine item E5).

C2 asks whether compressor rankings agree across attention architectures; C3 asks whether a
cheap FIDELITY metric ranks configurations the same way as BEHAVIOR. Both need rank
statistics with confidence intervals instead of a Pearson r on a handful of points.

Data model (C2). One *cell* = one (architecture, compressor) pair. A cell holds one *unit*
per evaluation seed; a unit is the vector of paired per-token differences

    d_t = NLL_compressed(t) - NLL_uncompressed(t)

over the positions scored by the BEHAVIOR perplexity protocol (same text, same positions,
so the difference is paired). A cell's quality score is the mean over seeds of the mean of
``d_t`` (= the log perplexity ratio, lower is better).

Uncertainty comes from a two-level (hierarchical) bootstrap: resample seeds with
replacement, then resample contiguous token blocks with replacement inside each drawn seed.
Each replicate recomputes every cell score, then Kendall's tau-b between the two
architectures' score vectors (over the same compressor list). Percentile intervals are
Bonferroni-adjusted over the number of architecture pairs.

The thresholds that turn these numbers into a verdict are frozen in
``docs/RESEARCH_REFRAME_AND_PRIOR_ART.md`` §5.1 and mirrored in ``H1_FROZEN`` below.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np
from scipy.stats import kendalltau, spearmanr

# Frozen 2026-11-25 (R4). Changing these requires a dated amendment in reframe doc §5.1.
H1_FROZEN = {
    "family_confidence": 0.95,  # Bonferroni-adjusted over architecture pairs
    "supported_if_any_pair_ci_upper_below": 0.6,
    "transfer_if_all_pairs_ci_lower_at_least": 0.6,
    "n_boot": 5000,
    "block_len": 8,
}

Cells = Mapping[tuple[str, str], Sequence[Sequence[float]]]


@dataclass
class PairAgreement:
    arch_a: str
    arch_b: str
    statistic: str
    estimate: float
    ci_low: float
    ci_high: float
    confidence: float
    n_items: int
    n_boot: int
    prob_below_one: float  # bootstrap share of replicates with statistic < 1 (any discordance)

    def to_dict(self) -> dict:
        return asdict(self)


def unit_mean(unit: Sequence[float]) -> float:
    arr = np.asarray(unit, dtype=float)
    return float(arr.mean()) if arr.size else math.nan


def cell_score(units: Sequence[Sequence[float]]) -> float:
    """Mean over seeds of the per-seed mean paired delta (log PPL ratio)."""
    means = [unit_mean(u) for u in units if len(u)]
    return float(np.mean(means)) if means else math.nan


def _resample_unit_mean(unit: np.ndarray, block_len: int, rng: np.random.Generator) -> float:
    n = unit.size
    if n == 0:
        return math.nan
    b = max(1, min(block_len, n))
    n_blocks = math.ceil(n / b)
    starts = rng.integers(0, n - b + 1, size=n_blocks)
    sample = np.concatenate([unit[s : s + b] for s in starts])[:n]
    return float(sample.mean())


def bootstrap_cell_score(
    units: Sequence[np.ndarray], block_len: int, rng: np.random.Generator
) -> float:
    """One hierarchical replicate: seeds with replacement, then token blocks within seed."""
    k = len(units)
    picks = rng.integers(0, k, size=k)
    return float(np.mean([_resample_unit_mean(units[i], block_len, rng) for i in picks]))


def _rank_stat(x: Sequence[float], y: Sequence[float], statistic: str) -> float:
    if statistic == "kendall":
        value = kendalltau(x, y, variant="b").statistic
    elif statistic == "spearman":
        value = spearmanr(x, y).statistic
    else:
        raise ValueError(f"unknown statistic {statistic!r}")
    return float(value) if value is not None else math.nan


def score_table(cells: Cells, archs: Sequence[str], compressors: Sequence[str]) -> dict[str, dict[str, float]]:
    return {a: {c: cell_score(cells[(a, c)]) for c in compressors} for a in archs}


def rankings(table: Mapping[str, Mapping[str, float]]) -> dict[str, list[str]]:
    """Per architecture, compressors ordered best (lowest delta NLL) first."""
    return {a: sorted(scores, key=lambda c: scores[c]) for a, scores in table.items()}


def pairwise_rank_agreement(
    cells: Cells,
    archs: Sequence[str],
    compressors: Sequence[str],
    *,
    statistic: str = "kendall",
    n_boot: int = H1_FROZEN["n_boot"],
    family_confidence: float = H1_FROZEN["family_confidence"],
    block_len: int = H1_FROZEN["block_len"],
    seed: int = 0,
    extra_comparisons: int = 1,
) -> list[PairAgreement]:
    """Rank agreement for every architecture pair with Bonferroni-adjusted bootstrap CIs.

    ``extra_comparisons`` multiplies the Bonferroni family (H1: pairs x context lengths, when
    each context length is analysed in its own call).
    """
    missing = [(a, c) for a in archs for c in compressors if not cells.get((a, c))]
    if missing:
        raise ValueError(f"cells without data: {missing}")
    if len(compressors) < 3:
        raise ValueError("need at least 3 compressors for a rank statistic")

    pairs = list(combinations(archs, 2))
    alpha = (1.0 - family_confidence) / max(1, len(pairs) * max(1, int(extra_comparisons)))
    lo_q, hi_q = 100 * alpha / 2, 100 * (1 - alpha / 2)

    arrays = {key: [np.asarray(u, dtype=float) for u in cells[key]] for key in cells}
    point = score_table(cells, archs, compressors)

    rng = np.random.default_rng(seed)
    boot = {a: np.empty((n_boot, len(compressors))) for a in archs}
    for r in range(n_boot):
        for a in archs:
            for j, c in enumerate(compressors):
                boot[a][r, j] = bootstrap_cell_score(arrays[(a, c)], block_len, rng)

    out: list[PairAgreement] = []
    for a, b in pairs:
        est = _rank_stat([point[a][c] for c in compressors], [point[b][c] for c in compressors], statistic)
        reps = np.array([_rank_stat(boot[a][r], boot[b][r], statistic) for r in range(n_boot)])
        reps = reps[~np.isnan(reps)]
        ci_low, ci_high = (
            (float(np.percentile(reps, lo_q)), float(np.percentile(reps, hi_q))) if reps.size else (math.nan, math.nan)
        )
        out.append(
            PairAgreement(
                arch_a=a,
                arch_b=b,
                statistic=statistic,
                estimate=est,
                ci_low=ci_low,
                ci_high=ci_high,
                confidence=1 - alpha,
                n_items=len(compressors),
                n_boot=int(reps.size),
                prob_below_one=float(np.mean(reps < 1.0 - 1e-12)) if reps.size else math.nan,
            )
        )
    return out


def h1_verdict(pairs: Sequence[PairAgreement], frozen: Mapping[str, float] = H1_FROZEN) -> str:
    """Apply the frozen H1 rule: 'supported' / 'rankings_transfer' / 'inconclusive'."""
    if any(p.ci_high < frozen["supported_if_any_pair_ci_upper_below"] for p in pairs):
        return "supported"
    if pairs and all(p.ci_low >= frozen["transfer_if_all_pairs_ci_lower_at_least"] for p in pairs):
        return "rankings_transfer"
    return "inconclusive"


def rank_correlation_ci(
    x: Sequence[float],
    y: Sequence[float],
    *,
    statistic: str = "spearman",
    n_boot: int = 5000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Rank correlation between two per-configuration metrics with a pairs bootstrap CI (C3/H4)."""
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if xa.shape != ya.shape or xa.size < 3:
        raise ValueError("need two equal-length vectors with at least 3 points")
    est = _rank_stat(xa, ya, statistic)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        idx = rng.integers(0, xa.size, size=xa.size)
        if np.unique(idx).size < 3:
            continue
        val = _rank_stat(xa[idx], ya[idx], statistic)
        if not math.isnan(val):
            reps.append(val)
    alpha = 1 - confidence
    arr = np.asarray(reps)
    return {
        "statistic": statistic,
        "estimate": est,
        "ci_low": float(np.percentile(arr, 100 * alpha / 2)) if arr.size else math.nan,
        "ci_high": float(np.percentile(arr, 100 * (1 - alpha / 2))) if arr.size else math.nan,
        "confidence": confidence,
        "n": int(xa.size),
        "n_boot": int(arr.size),
    }
