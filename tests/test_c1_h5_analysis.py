"""R9 savings table and R10 / H5 break-even on synthetic payloads (2026-11-29)."""

import pytest

from eval.cost.break_even import break_even_tokens, build_break_even_rows, h5_verdict
from eval.cost.realized_savings import build_savings_rows, h2_prediction


def _payload(label, comp, nominal, nlls, *, seed=0, ctx=512, model="Qwen/Qwen3-0.6B", offline=None, setup=False,
             per_tok=None, memory=None):
    return {
        "status": "ok",
        "label": label,
        "compressor": comp,
        "model_name": model,
        "job": {"eval_seed": seed, "context_length": ctx},
        "behavior": {"task_quality": {"token_nlls": nlls}},
        "cost": {
            "compression": {"theoretical_compression_ratio": nominal},
            "offline": {"calibration_time_ms": offline, "calibration_required": setup, "setup_required": setup},
        },
        "system": {"kernel_cost": {"total_step_time_ms": per_tok * 10, "generated_tokens": 10} if per_tok else {}},
        "fidelity": {"memory": memory or {"compression_ratio": nominal}},
    }


def test_h2_prediction_formula():
    assert h2_prediction(100.0, 100.0, 4.0) == pytest.approx(200.0 / 125.0)


def test_savings_rows_attach_quality_and_predict_from_nominal_ratio():
    rows = build_savings_rows([
        _payload("identity_baseline", "identity", 1.0, [1.0, 1.0],
                 memory={"compression_ratio": 1.0, "recurrent_state_bytes": 100, "attention_kv_bytes": 100}),
        # Measured KV ratio 3.0 (overheads), nominal 4: R_hat must use the nominal 4, not 3.
        _payload("tq_full_b4", "turboquant", 4.0, [1.5, 1.5],
                 memory={"compression_ratio": 1.5, "kv_compression_ratio": 3.0, "recurrent_state_bytes": 100, "attention_kv_bytes": 100}),
    ])
    tq = next(r for r in rows if r.label == "tq_full_b4")
    assert tq.delta_nll == pytest.approx(0.5)
    assert tq.realized_over_nominal == pytest.approx(0.375)
    assert tq.h2_predicted_ratio == pytest.approx(1.6)  # (100 + 100) / (100 + 100 / 4)
    assert tq.h2_prediction_deviation == pytest.approx(1.5 / 1.6 - 1)


def test_h6_compares_speedup_at_2048_with_512():
    from eval.system.speedup import h6_verdict, speedup_table

    def job(label, ctx, tps):
        p = _payload(label, label, 4.0, [1.0], ctx=ctx)
        p["system"] = {"latency_throughput": {"tokens_per_second": tps}}
        return p

    table = speedup_table([job("identity_baseline", 512, 10.0), job("identity_baseline", 2048, 5.0),
                           job("snapkv_x4", 512, 10.0), job("snapkv_x4", 2048, 6.0)])
    assert table["gqa_qwen3"]["snapkv_x4"] == {512: 1.0, 2048: 1.2}
    assert h6_verdict(table)["verdict"] == "supported"


def test_break_even_defined_only_at_matched_quality():
    assert break_even_tokens(1000.0, 0.0, 1.0, 2.0) == pytest.approx(1000.0)
    assert break_even_tokens(1000.0, 0.0, 2.0, 1.0) is None
    payloads = [
        _payload("identity_baseline", "identity", 1.0, [1.0, 1.0]),
        _payload("tq_full_b4", "turboquant", 4.0, [1.10, 1.10], offline=100.0, setup=True, per_tok=3.0),
        _payload("palu_cal_cr25", "palu", 4.0, [1.12, 1.12], offline=10_100.0, setup=True, per_tok=2.0),
        _payload("palu_bad", "palu", 4.0, [2.0, 2.0], offline=10_100.0, setup=True, per_tok=2.0),
    ]
    rows = {r.method_label: r for r in build_break_even_rows(payloads)}
    assert rows["palu_cal_cr25"].defined and rows["palu_cal_cr25"].break_even_tokens == pytest.approx(10_000.0)
    assert not rows["palu_bad"].defined and "quality" in rows["palu_bad"].reason
    assert h5_verdict(list(rows.values()))["verdict"] == "supported"



def test_h2_exact_prediction_counts_as_a_pass():
    from eval.cost.realized_savings import h2_verdicts

    mem = lambda total: {"compression_ratio": total, "recurrent_state_bytes": 100, "attention_kv_bytes": 100}  # noqa: E731
    ident = lambda ctx: _payload("identity_baseline", "identity", 1.0, [1.0], ctx=ctx, memory={"compression_ratio": 1.0, "recurrent_state_bytes": 100, "attention_kv_bytes": 100 * ctx // 512})  # noqa: E731
    exact512, exact2048 = 200 / 125, 500 / 200  # R_hat at 4x nominal for S=100, KL=100 / 400
    rows = build_savings_rows([
        ident(512), ident(2048),
        _payload("snapkv_x4", "snapkv", 4.0, [1.0], ctx=512, memory=mem(exact512)),
        _payload("snapkv_x4", "snapkv", 4.0, [1.0], ctx=2048, memory=mem(exact2048)),
    ])
    assert h2_verdicts(rows)["gqa_qwen3"]["verdict"] == "supported"
