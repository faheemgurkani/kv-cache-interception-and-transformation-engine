"""C3 / H4 conditional proxy validity: Spearman ρ(FIDELITY proxy, ΔNLL) across and within
mechanism families, per architecture, with the frozen rule (reframe doc §5.1).

ΔNLL per configuration is the H1 quantity (mean over seeds of the paired per-token NLL difference
against the identity job of the same architecture and seed). The proxy is the seed mean of a
FIDELITY field (default: the frozen proxy, ``fidelity.attention.output_rmse``). Configurations
whose proxy is not recorded are listed and dropped. Families come from
``compressors/taxonomy.py`` (primary category); ``--group-eviction`` puts RocketKV (primary
hybrid, secondary eviction) in the eviction family with SnapKV.

Usage:
  .venv/bin/python scripts/analyze_proxy_validity.py results/c2_grid/<model> ... \
      --context-length 2048 --output results/analysis_r13/h4_primary
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compressors.taxonomy import get_method_taxonomy  # noqa: E402
from eval.cross_dim.grid_io import BASELINE_LABEL, arch_key, job_context, job_seed, load_payloads  # noqa: E402
from eval.cross_dim.proxy_validity import H4_FROZEN, architecture_stats, h4_verdict, loao_prediction  # noqa: E402
from scripts.analyze_rank_transfer import collect  # noqa: E402

PROXIES = {
    "output_rmse": ("attention", "output_rmse", 1),  # frozen primary
    "kl": ("attention", "distribution_kl_divergence", 1),  # frozen secondary
    # Amendment (d), 2026-12-02: the frozen proxy measured the same way for every method
    # (h4_fidelity rerun; eval/fidelity/attention.py::context_output_fidelity).
    "context_output_rmse": ("attention", "context_output_rmse", 1),
    "context_kl": ("attention", "context_kl_divergence", 1),
    "key_cosine": ("representation", "key_cosine_similarity", -1),  # frozen secondary (1 - cos)
    "score_rmse": ("attention", "rmse", 1),  # exploratory: QK^T score RMSE, defined for every method
    "score_cosine": ("attention", "cosine_similarity", -1),  # exploratory (1 - cos)
}


def proxy_value(payload: dict, proxy: str) -> float | None:
    section, field, sign = PROXIES[proxy]
    val = ((payload.get("fidelity") or {}).get(section) or {}).get(field)
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    return float(val) if sign > 0 else 1.0 - float(val)


def family(payload: dict, group_eviction: bool) -> str:
    meta = get_method_taxonomy(payload.get("compressor") or "")
    fam = meta.primary.value if meta else "unknown"
    if group_eviction and fam == "hybrid" and meta and any(c.value == "eviction" for c in meta.secondary):
        fam = "eviction"
    return fam


def build_points(
    payloads: list[dict], proxy: str, group_eviction: bool, proxy_payloads: list[dict] | None = None
) -> dict[str, dict]:
    """ΔNLL from ``payloads``; the proxy from ``proxy_payloads`` when given (a FIDELITY-only
    rerun of the same configurations and seeds), else from ``payloads``."""
    cells, _side, problems = collect(payloads)
    if problems:
        raise SystemExit("problems: " + "; ".join(problems))
    prox: dict[tuple[str, str], list] = defaultdict(list)
    fams: dict[tuple[str, str], str] = {}
    seen: set[tuple[str, str, int]] = set()
    for p in proxy_payloads if proxy_payloads is not None else payloads:
        key = (arch_key(p), p.get("label"))
        ident = (*key, job_seed(p))
        if ident in seen:
            raise SystemExit(f"duplicate proxy payload {ident}")
        seen.add(ident)
        prox[key].append(proxy_value(p, proxy))
        fams[key] = family(p, group_eviction)
    points: dict[str, dict] = defaultdict(dict)
    for (arch, label), units in cells.items():
        if label == BASELINE_LABEL:
            continue
        dnll = sum(sum(u) / len(u) for u in units.values()) / len(units)
        vals = prox.get((arch, label), [])
        if proxy_payloads is not None and len(vals) != len(units):
            raise SystemExit(f"{arch}/{label}: {len(vals)} proxy seeds vs {len(units)} ΔNLL seeds")
        pv = None if not vals or any(v is None for v in vals) else sum(vals) / len(vals)
        points[arch][label] = (pv, dnll, fams[(arch, label)])
    return points


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--proxy", choices=sorted(PROXIES), default="output_rmse")
    ap.add_argument("--proxy-inputs", nargs="+", type=Path, help="FIDELITY rerun payloads to read the proxy from")
    ap.add_argument("--group-eviction", action="store_true")
    ap.add_argument("--context-length", type=int, required=True)
    ap.add_argument("--n-boot", type=int, default=H4_FROZEN["n_boot"])
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    payloads = [p for p in load_payloads(args.inputs) if job_context(p) == args.context_length]
    proxy_payloads = None
    if args.proxy_inputs:
        proxy_payloads = [p for p in load_payloads(args.proxy_inputs) if job_context(p) == args.context_length]
    points = build_points(payloads, args.proxy, args.group_eviction, proxy_payloads)
    stats = {a: architecture_stats(pts, n_boot=args.n_boot) for a, pts in sorted(points.items())}
    report = {
        "frozen_rule": H4_FROZEN,
        "proxy": args.proxy,
        "group_eviction": args.group_eviction,
        "context_length": args.context_length,
        "points": {a: {lab: {"proxy": v[0], "delta_nll": v[1], "family": v[2]} for lab, v in sorted(pts.items())} for a, pts in points.items()},
        "architectures": stats,
        "h4_rule_applied": h4_verdict(stats),
        "loao_prediction_reported_not_decisive": loao_prediction(points),
        "proxy_provenance": sorted({((p.get("git_state") or {}).get("sha"), (p.get("git_state") or {}).get("dirty")) for p in (proxy_payloads or [])}, key=str),
        "provenance": sorted({((p.get("git_state") or {}).get("sha"), (p.get("git_state") or {}).get("dirty")) for p in payloads}, key=str),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2, default=str))

    def f(v):
        return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}"

    lines = [
        f"# H4 proxy validity — proxy `{args.proxy}`{' (SnapKV + RocketKV as eviction)' if args.group_eviction else ''}, ctx {args.context_length}",
        "",
        "| Architecture | n | ρ_across [95% CI] | within families (≥4) | ρ_within | Δ [95% CI] | no proxy |",
        "|---|---|---|---|---|---|---|",
    ]
    for a, s in stats.items():
        ra, g = s.get("rho_across"), s.get("gap")
        lines.append(
            f"| {a} | {s['n']} | "
            + (f"{f(ra['estimate'])} [{f(ra['ci_low'])}, {f(ra['ci_high'])}]" if ra else "—")
            + f" | {', '.join(s.get('within_families') or []) or '—'} | {f(s.get('rho_within'))} | "
            + (f"{f(g['estimate'])} [{f(g['ci_low'])}, {f(g['ci_high'])}]" if g else "—")
            + f" | {', '.join(s['skipped_no_proxy']) or '—'} |"
        )
    v = report["h4_rule_applied"]
    lines += ["", f"Frozen H4 rule applied: **{v['verdict']}** ({json.dumps({k: v[k] for k in v if k != 'verdict'}, default=str)})"]
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
