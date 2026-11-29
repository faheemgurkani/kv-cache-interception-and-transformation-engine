"""R11 grid presets (2026-11-29): matched nominal budgets, per-context token budgets, 8 seeds."""

from compressors.registry import get_compressor
from modal_app.job_spec import EvalJobSpec, build_sweep_jobs, get_preset_axes, get_preset_options, resolve_per_context


def test_per_context_resolves_fractions_of_the_job_context():
    out = resolve_per_context({"name": "snapkv", "per_context": {"max_capacity_prompt": 0.25}}, 2048)
    assert out == {"name": "snapkv", "max_capacity_prompt": 512}


def test_grid_axes_and_options():
    axes = get_preset_axes("c2_grid")
    assert axes["seeds"] == list(range(8))
    assert axes["context_lengths"] == [2048]  # amendment (c): 512 and 4096 out of the grid
    opts = get_preset_options("c2_grid")
    assert "seeds" not in opts and "context_lengths" not in opts
    assert opts["run_kernel_cost"] and opts["run_ruler"]


def test_grid_budgets_are_matched_nominal_2_and_4x():
    for ctx in (512, 2048):
        jobs = build_sweep_jobs(context_lengths=[ctx], preset="c2_grid", seeds=[0])
        stems = {j.result_stem for j in jobs}
        assert len(stems) == len(jobs) == 10
        for job in jobs:
            ratio = get_compressor(job.compressor, **job.get_compressor_kwargs()).theoretical_compression_ratio(
                context_length=ctx
            )
            if job.label == "identity_baseline":
                assert ratio == 1.0
            elif job.label == "qjl_default":
                assert 1.8 < ratio < 2.0  # fixed, joins the 2x budget
            else:
                assert round(ratio) in (2, 4), (job.label, ratio)
        rocket = next(j for j in jobs if j.label == "rocketkv_x4")
        assert rocket.compressor_kwargs["hsa_budget"] * 2 == rocket.compressor_kwargs["token_budget"] == ctx // 4


def test_native_mla_jobs_skip_undefined_methods_and_get_their_own_stem():
    jobs = build_sweep_jobs(context_lengths=[512], preset="c2_grid", seeds=[0], mla_cache="native")
    assert {j.compressor for j in jobs} == {"identity", "turboquant", "snapkv", "rocketkv"}
    assert all(j.result_stem.endswith("_mlanative_s0") for j in jobs)
    legacy = EvalJobSpec.from_dict({"compressor": "identity", "context_length": 2048, "label": "identity_baseline", "eval_seed": 0})
    assert legacy.result_stem == "identity_baseline_ctx2048_bna_na_s0"  # pilot stems unchanged


def test_mla_models_skip_palu_on_the_expanded_cache_too():
    jobs = build_sweep_jobs(context_lengths=[512], preset="c2_grid", seeds=[0], model_family="mla")
    assert "palu" not in {j.compressor for j in jobs} and "qjl" in {j.compressor for j in jobs}



def test_h2_and_h6_presets_are_cheap_and_never_collide_with_grid_files():
    h2 = build_sweep_jobs(context_lengths=[512, 2048], preset="h2_memory", seeds=[0])
    h6 = build_sweep_jobs(context_lengths=[512, 2048], preset="h6_speed", seeds=[0])
    grid = build_sweep_jobs(context_lengths=[2048], preset="c2_grid", seeds=[0])
    assert all(not j.run_behavior and not j.run_system and j.run_fidelity for j in h2)
    assert all(not j.run_behavior and not j.run_fidelity and j.run_system and j.throughput_repeats == 5 for j in h6)
    assert {j.label for j in h6} == {j.label for j in grid}
    stems = [j.result_stem for j in h2 + h6 + grid]
    assert len(stems) == len(set(stems))
