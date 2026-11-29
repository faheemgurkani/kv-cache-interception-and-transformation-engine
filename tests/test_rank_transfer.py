"""R8 / E5: rank-transfer statistics and evaluation-seed plumbing for the C2 pilot."""

from __future__ import annotations

import numpy as np
import pytest

from compressors.registry import COMPRESSOR_SEED_BASE, compressor_accepts_seed, seeded_compressor_kwargs
from data.loader import context_start_index
from eval.cross_dim.rank_transfer import (
    H1_FROZEN,
    PairAgreement,
    cell_score,
    h1_verdict,
    pairwise_rank_agreement,
    rank_correlation_ci,
    rankings,
    score_table,
)
from modal_app.job_spec import EvalJobSpec, build_sweep_jobs

COMPRESSORS = ["a", "b", "c", "d"]


def _cells(arch_means: dict[str, list[float]], noise: float, seeds: int = 3, tokens: int = 64, rng_seed: int = 0):
    rng = np.random.default_rng(rng_seed)
    cells = {}
    for arch, means in arch_means.items():
        for comp, mu in zip(COMPRESSORS, means):
            cells[(arch, comp)] = [list(mu + noise * rng.standard_normal(tokens)) for _ in range(seeds)]
    return cells


def test_cell_score_is_mean_of_seed_means():
    assert cell_score([[0.0, 2.0], [4.0]]) == pytest.approx((1.0 + 4.0) / 2)


def test_identical_rankings_give_tau_one_and_transfer_verdict():
    cells = _cells({"gqa": [0.1, 0.2, 0.3, 0.4], "mqa": [0.15, 0.25, 0.35, 0.45]}, noise=0.001)
    pairs = pairwise_rank_agreement(cells, ["gqa", "mqa"], COMPRESSORS, n_boot=300)
    assert pairs[0].estimate == pytest.approx(1.0)
    assert pairs[0].ci_low == pytest.approx(1.0)
    assert h1_verdict(pairs) == "rankings_transfer"


def test_reversed_rankings_support_h1():
    cells = _cells({"gqa": [0.1, 0.2, 0.3, 0.4], "hybrid": [0.4, 0.3, 0.2, 0.1]}, noise=0.001)
    pairs = pairwise_rank_agreement(cells, ["gqa", "hybrid"], COMPRESSORS, n_boot=300)
    assert pairs[0].estimate == pytest.approx(-1.0)
    assert pairs[0].ci_high < H1_FROZEN["supported_if_any_pair_ci_upper_below"]
    assert h1_verdict(pairs) == "supported"


def test_noisy_cells_widen_the_interval_to_inconclusive():
    cells = _cells({"gqa": [0.10, 0.11, 0.12, 0.13], "mqa": [0.10, 0.11, 0.12, 0.13]}, noise=2.0)
    pairs = pairwise_rank_agreement(cells, ["gqa", "mqa"], COMPRESSORS, n_boot=300)
    assert pairs[0].ci_low < 0.6
    assert h1_verdict(pairs) == "inconclusive"


def test_bonferroni_adjusts_confidence_over_pairs():
    cells = _cells({k: [0.1, 0.2, 0.3, 0.4] for k in ("x", "y", "z")}, noise=0.001)
    pairs = pairwise_rank_agreement(cells, ["x", "y", "z"], COMPRESSORS, n_boot=100)
    assert len(pairs) == 3
    assert pairs[0].confidence == pytest.approx(1 - 0.05 / 3)


def test_missing_cell_is_an_error():
    cells = _cells({"gqa": [0.1, 0.2, 0.3, 0.4]}, noise=0.0)
    with pytest.raises(ValueError, match="without data"):
        pairwise_rank_agreement(cells, ["gqa", "mqa"], COMPRESSORS, n_boot=10)


def test_rankings_order_best_first():
    table = score_table(_cells({"gqa": [0.3, 0.1, 0.4, 0.2]}, noise=0.0), ["gqa"], COMPRESSORS)
    assert rankings(table)["gqa"] == ["b", "d", "a", "c"]


def test_verdict_inconclusive_when_no_pairs_qualify():
    pair = PairAgreement("a", "b", "kendall", 0.5, 0.0, 0.9, 0.95, 4, 100, 0.8)
    assert h1_verdict([pair]) == "inconclusive"


def test_rank_correlation_ci_monotone():
    out = rank_correlation_ci(list(range(10)), [v * 2 for v in range(10)], n_boot=200)
    assert out["estimate"] == pytest.approx(1.0)
    assert out["ci_low"] == pytest.approx(1.0)


# --- evaluation seeds ---------------------------------------------------------------


def test_seed_zero_keeps_historical_context_start():
    assert context_start_index(2000, 0) == 0
    starts = {context_start_index(2000, s) for s in (1, 2, 3)}
    assert all(0 <= s < 1000 for s in starts) and len(starts) == 3
    assert context_start_index(2000, 1) == context_start_index(2000, 1)


def test_seeded_compressor_kwargs_only_for_randomized_methods():
    assert compressor_accepts_seed("turboquant") and compressor_accepts_seed("qjl")
    assert not compressor_accepts_seed("snapkv")
    assert seeded_compressor_kwargs("turboquant", {"bitwidth": 4}, 2)["seed"] == COMPRESSOR_SEED_BASE + 2
    assert "seed" not in seeded_compressor_kwargs("snapkv", {}, 2)
    assert seeded_compressor_kwargs("qjl", {"seed": 7}, 2)["seed"] == 7
    assert "seed" not in seeded_compressor_kwargs("turboquant", {}, None)


def test_job_stem_carries_seed_and_legacy_stem_unchanged():
    legacy = EvalJobSpec(compressor="identity", context_length=128, label="identity_baseline")
    assert legacy.result_stem == "identity_baseline_ctx128_bna_na"
    seeded = EvalJobSpec.from_dict({**legacy.to_dict(), "eval_seed": 2})
    assert seeded.result_stem == "identity_baseline_ctx128_bna_na_s2"


def test_c2_pilot_preset_expands_over_seeds():
    jobs = build_sweep_jobs(context_lengths=[2048], preset="c2_pilot", seeds=[0, 1, 2])
    labels = {job.label for job in jobs}
    assert labels == {"identity_baseline", "tq_full_b4", "snapkv_c512", "rocketkv_b512", "palu_cal_cr25"}
    assert len(jobs) == 15
    assert {job.eval_seed for job in jobs} == {0, 1, 2}
    assert len({job.result_stem for job in jobs}) == 15
    assert all(job.context_length == 2048 for job in jobs)
