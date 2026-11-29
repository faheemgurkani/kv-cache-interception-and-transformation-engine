"""C2 rank-transfer analysis (R8/R12): per-architecture compressor rankings and pairwise
Kendall tau-b with Bonferroni-adjusted hierarchical-bootstrap CIs.

Inputs are Modal job payloads (per-job JSON or merged ``{"results": [...]}`` reports) from
any number of models. Each payload must carry ``behavior.task_quality.token_nlls`` and
``token_nlls_baseline`` (written since the 2026-11-25 seed/NLL change) and
``job.eval_seed``.

Usage:
  .venv/bin/python scripts/analyze_rank_transfer.py results/c2_pilot/*/ --output results/c2_pilot_analysis
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.cross_dim.grid_io import (  # noqa: E402
    ARCH_BY_MODEL,
    BASELINE_LABEL,
    arch_key,
    job_context,
    load_payloads,
)
from eval.cross_dim.rank_transfer import (  # noqa: E402
    H1_FROZEN,
    h1_verdict,
    pairwise_rank_agreement,
    rankings,
    score_table,
)

__all__ = ["ARCH_BY_MODEL", "collect"]


def _load(paths: list[Path]) -> list[dict]:
    return load_payloads(paths)


def collect(payloads: list[dict], reference: str = "engine_identity") -> tuple[dict, dict, list[str]]:
    """cells[(arch, label)] = per-seed lists of paired per-token NLL deltas; plus a side table.

    ``reference="engine_identity"`` (default, amendment 2026-11-27 to reframe doc §5.1):
    subtract the identity job's NLLs for the same architecture and seed, i.e. the same
    prefill + incremental-decode path, so fp16 path numerics cancel. ``"uncompressed"``
    subtracts the single full-forward baseline stored in each job.
    """
    identity_nlls: dict[tuple[str, int], list[float]] = {}
    for p in payloads:
        if p.get("label") == BASELINE_LABEL:
            arch = arch_key(p)
            seed = int((p.get("job") or {}).get("eval_seed") or 0)
            nlls = (((p.get("behavior") or {}).get("task_quality")) or {}).get("token_nlls")
            if nlls:
                identity_nlls.setdefault((arch, seed), nlls)
    cells: dict[tuple[str, str], dict[int, list[float]]] = defaultdict(dict)
    side: dict[tuple[str, str], dict[int, dict]] = defaultdict(dict)
    problems: list[str] = []
    for p in payloads:
        arch = arch_key(p)
        label = p.get("label")
        seed = int((p.get("job") or {}).get("eval_seed") or 0)
        tq = ((p.get("behavior") or {}).get("task_quality")) or {}
        comp = tq.get("token_nlls")
        base = identity_nlls.get((arch, seed)) if reference == "engine_identity" else tq.get("token_nlls_baseline")
        if reference == "engine_identity" and base is None:
            problems.append(f"{arch}/{label}/s{seed}: no identity job for this seed")
            continue
        if not comp or not base or len(comp) != len(base):
            problems.append(f"{arch}/{label}/s{seed}: missing or unpaired token NLLs")
            continue
        if seed in cells[(arch, label)]:
            problems.append(f"{arch}/{label}/s{seed}: duplicate payload (kept the first)")
            continue
        cells[(arch, label)][seed] = [c - b for c, b in zip(comp, base)]
        fid = (p.get("fidelity") or {}).get("memory") or {}
        cost = ((p.get("cost") or {}).get("compression")) or {}
        retr = (p.get("behavior") or {}).get("retrieval") or {}
        thr = ((p.get("system") or {}).get("latency_throughput")) or {}
        side[(arch, label)][seed] = {
            "ppl": tq.get("perplexity"),
            "delta_nll_vs_full_forward": (
                (sum(comp) - sum(tq["token_nlls_baseline"])) / len(comp)
                if tq.get("token_nlls_baseline") and len(tq["token_nlls_baseline"]) == len(comp)
                else None
            ),
            "ppl_baseline": tq.get("perplexity_baseline"),
            "measured_ratio": fid.get("compression_ratio"),
            "kv_ratio": fid.get("kv_compression_ratio"),
            "nominal_ratio": cost.get("theoretical_compression_ratio"),
            "retrieval_em": retr.get("exact_match_accuracy"),
            "ruler_mean": ((p.get("behavior") or {}).get("ruler") or {}).get("mean_score"),
            "tokens_per_sec": thr.get("tokens_per_second"),
            "git_sha": p.get("git_sha"),
            "git_dirty": (p.get("git_state") or {}).get("dirty"),
        }
    return cells, side, problems


def _mean(values):
    vals = [v for v in values if isinstance(v, (int, float)) and not math.isnan(v)]
    return sum(vals) / len(vals) if vals else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/c2_rank_transfer"))
    parser.add_argument("--n-boot", type=int, default=H1_FROZEN["n_boot"])
    parser.add_argument("--include-identity", action="store_true", help="Rank identity too (sanity only).")
    parser.add_argument(
        "--reference",
        choices=("engine_identity", "uncompressed"),
        default="engine_identity",
        help="NLL reference: identity through the engine (default) or the full-forward baseline.",
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=None,
        help="Analyse one context length (required when the inputs hold several, as in the grid).",
    )
    parser.add_argument(
        "--n-contexts",
        type=int,
        default=None,
        help="Bonferroni multiplier for context lengths (H1: pairs x contexts). Default: number of "
        "distinct context lengths in the inputs.",
    )
    args = parser.parse_args()

    payloads = _load(args.inputs)
    contexts = sorted({job_context(p) for p in payloads})
    if len(contexts) > 1 and args.context_length is None:
        raise SystemExit(f"inputs hold context lengths {contexts}; pass --context-length (one per run)")
    if args.context_length is not None:
        payloads = [p for p in payloads if job_context(p) == args.context_length]
    n_contexts = args.n_contexts or len(contexts)
    cells_by_seed, side, problems = collect(payloads, reference=args.reference)
    archs = sorted({a for a, _ in cells_by_seed})
    labels = sorted({lab for _, lab in cells_by_seed if args.include_identity or lab != BASELINE_LABEL})
    seeds = sorted({s for cell in cells_by_seed.values() for s in cell})
    complete = [lab for lab in labels if all((a, lab) in cells_by_seed for a in archs)]
    dropped = sorted(set(labels) - set(complete))
    cells = {key: [v[s] for s in sorted(v)] for key, v in cells_by_seed.items()}

    report: dict = {
        "frozen_rule": H1_FROZEN,
        "reference": args.reference,
        "architectures": archs,
        "compressors": complete,
        "dropped_incomplete_compressors": dropped,
        "seeds": seeds,
        "context_length": args.context_length or (contexts[0] if contexts else None),
        "bonferroni_contexts": n_contexts,
        "problems": problems,
        "provenance": sorted({(v["git_sha"], v["git_dirty"]) for cell in side.values() for v in cell.values()}, key=str),
    }
    table = score_table(cells, archs, complete) if complete else {}
    report["delta_nll"] = table
    report["rankings"] = rankings(table) if table else {}
    report["cells"] = {
        f"{a}/{lab}": {
            "n_seeds": len(side[(a, lab)]),
            **{k: _mean(v[k] for v in side[(a, lab)].values()) for k in (
                "ppl", "ppl_baseline", "delta_nll_vs_full_forward", "measured_ratio", "kv_ratio", "nominal_ratio", "retrieval_em", "ruler_mean", "tokens_per_sec")},
        }
        for (a, lab) in sorted(side)
    }
    if len(archs) >= 2 and len(complete) >= 3:
        pairs = pairwise_rank_agreement(cells, archs, complete, n_boot=args.n_boot, extra_comparisons=n_contexts)
        report["pairs"] = [p.to_dict() for p in pairs]
        report["h1_rule_applied"] = h1_verdict(pairs)
    else:
        report["pairs"] = []
        report["h1_rule_applied"] = "not_computable"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.output.with_suffix(".json")
    json_path.write_text(json.dumps(report, indent=2, default=str))

    lines = [f"# C2 rank transfer — {', '.join(archs)}", "", f"Seeds: {seeds}; compressors: {complete}", ""]
    lines += ["| Architecture | Ranking (best → worst, by mean ΔNLL) |", "|---|---|"]
    lines += [f"| {a} | {' > '.join(r)} |" for a, r in report["rankings"].items()]
    lines += ["", "| Pair | Kendall τ-b | Adjusted CI | P(τ<1) |", "|---|---|---|---|"]
    lines += [
        f"| {p['arch_a']} vs {p['arch_b']} | {p['estimate']:.2f} | [{p['ci_low']:.2f}, {p['ci_high']:.2f}] "
        f"({p['confidence']:.3f}) | {p['prob_below_one']:.2f} |"
        for p in report["pairs"]
    ]
    lines += ["", f"Frozen H1 rule applied: **{report['h1_rule_applied']}**"]
    if problems or dropped:
        lines += ["", "Problems: " + "; ".join(problems + [f"dropped {d}" for d in dropped])]
    md_path = args.output.with_suffix(".md")
    md_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nJSON: {json_path}\nMarkdown: {md_path}")


if __name__ == "__main__":
    main()
