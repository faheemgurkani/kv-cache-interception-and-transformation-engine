import math

from eval.cross_dim.proxy_validity import architecture_stats, h4_verdict, loao_prediction


def _arch(within_sign: float):
    # Two families of 4: proxy tracks ΔNLL inside each family, but the families are offset so the
    # pooled ranking disagrees.
    pts = {}
    for i in range(4):
        pts[f"q{i}"] = (0.1 + 0.01 * i, 1.0 + within_sign * 0.1 * i, "quantization")
        pts[f"e{i}"] = (1.0 + 0.01 * i, 0.0 + within_sign * 0.1 * i, "eviction")
    return pts


def test_within_beats_across_is_supported():
    stats = {a: architecture_stats(_arch(1.0), n_boot=300) for a in ("a", "b")}
    assert stats["a"]["rho_within"] == 1.0
    assert stats["a"]["gap"]["estimate"] > 0.2 and stats["a"]["gap"]["ci_low"] > 0
    assert h4_verdict(stats)["verdict"] == "supported"


def test_missing_proxy_is_skipped_and_small_sets_not_computable():
    pts = {"a": (0.1, 0.2, "quantization"), "b": (None, 0.3, "eviction"), "c": (0.3, 0.1, "projection")}
    s = architecture_stats(pts, n_boot=100)
    assert s["skipped_no_proxy"] == ["b"] and s["rho_across"] is None
    assert h4_verdict({"x": s})["verdict"] == "not_computable"


def test_universal_validity():
    pts = {f"c{i}": (float(i), float(i), "quantization" if i < 3 else "eviction") for i in range(9)}
    stats = {a: architecture_stats(pts, n_boot=300) for a in ("a", "b")}
    assert stats["a"]["within_families"] == ["eviction"]  # quantization has only 3 configurations
    assert abs(stats["a"]["gap"]["estimate"]) < 1e-9
    assert h4_verdict(stats)["verdict"] == "universal_validity"


def test_loao_reports_error():
    out = loao_prediction({"a": _arch(1.0), "b": _arch(1.0)})
    assert all(not math.isnan(v["mae_nats"]) for v in out.values())
