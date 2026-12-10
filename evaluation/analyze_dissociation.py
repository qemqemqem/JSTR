"""
JSTR Dissociation & Decoding-Regime Analyzer.

Analyzes lm-evaluation-harness JSONL sample logs across models and decoding
regimes (autoregressive_direct, autoregressive_cot, rl_reasoning,
diffusion_parallel) to test JSTR's core falsifiable predictions:

1. Interaction-order scaling: performance vs. k (Match-k) and d (Hypergraph),
   plus frustration sensitivity (planted near-sets and greedy gap Delta_greedy).
2. Joint-vs-Depth Dissociation Index (JDI):
       JDI(model, regime) = Score_joint - Score_depth
   and selective decoding advantage Delta_JDI comparing parallel/diffusion or
   RL-reasoning decoders against autoregressive direct baselines.
3. Token-budget scaling laws: log-token slope on high-order joint tasks vs.
   sequential-depth controls.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

VALID_REGIMES = (
    "autoregressive_direct",
    "autoregressive_cot",
    "rl_reasoning",
    "diffusion_parallel",
)


@dataclass
class RunSpec:
    model: str
    regime: str
    path: Path

    @property
    def label(self) -> str:
        return f"{self.model} [{self.regime}]"


def load_jsonl(path: Path) -> List[Dict]:
    with open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def _extract_guide(row: Dict) -> Dict:
    if "doc" in row and isinstance(row["doc"], dict) and "scoring_guide" in row["doc"]:
        return row["doc"]["scoring_guide"]
    if "scoring_guide" in row:
        return row["scoring_guide"]
    return {}


def _detect_task_family(row: Dict, guide: Dict) -> str:
    if "task_family" in guide:
        return str(guide["task_family"])
    if "k" in guide and "board" in guide:
        return "match_k"
    if "degree" in guide and "exact_stats" in guide:
        return "hypergraph_selection"
    if "depth" in guide and "group" in guide:
        return "sequential_depth"
    return "unknown"


def _fit_log_token_slope(lengths: List[float], scores: List[float]) -> Dict[str, Optional[float]]:
    if len(lengths) < 3 or len(set(lengths)) < 2:
        return {"slope_per_log10_chars": None, "r_squared": None, "p_value": None, "n": len(lengths)}
    x = np.log10(1.0 + np.array(lengths, dtype=float))
    y = np.array(scores, dtype=float)
    res = stats.linregress(x, y)
    return {
        "slope_per_log10_chars": float(res.slope),
        "r_squared": float(res.rvalue ** 2),
        "p_value": float(res.pvalue),
        "n": len(lengths),
    }


def _safe_mean(vals: List[float]) -> Optional[float]:
    return float(np.mean(vals)) if vals else None


def analyze_run(rows: List[Dict], model: str, regime: str) -> Dict[str, object]:
    """Compute stratified metrics, JDI, and token-budget scaling for one run."""
    match_k_by_k: Dict[int, List[float]] = defaultdict(list)
    match_k_near_trap_by_decoys: Dict[int, List[float]] = defaultdict(list)
    hyper_rho_greedy_by_d: Dict[int, List[float]] = defaultdict(list)
    hyper_exact_by_d: Dict[int, List[float]] = defaultdict(list)
    hyper_beats_greedy_by_d: Dict[int, List[float]] = defaultdict(list)
    depth_by_L_s5: Dict[int, List[float]] = defaultdict(list)
    depth_by_L_cyclic: Dict[int, List[float]] = defaultdict(list)

    joint_high_order_scores: List[float] = []
    joint_high_order_lens: List[float] = []
    depth_s5_scores: List[float] = []
    depth_s5_lens: List[float] = []

    for row in rows:
        guide = _extract_guide(row)
        family = _detect_task_family(row, guide)
        resp_len = float(row.get("len_response", 0.0))

        if family == "match_k":
            k = int(guide["k"])
            em = float(row["exact_match"])
            match_k_by_k[k].append(em)
            decoys = int(guide.get("num_near_sets_planted", 0))
            if "fell_for_near_set" in row:
                match_k_near_trap_by_decoys[decoys].append(float(row["fell_for_near_set"]))
            if k >= 3:
                joint_high_order_scores.append(em)
                joint_high_order_lens.append(resp_len)

        elif family == "hypergraph_selection":
            d = int(guide["degree"])
            exact_opt = float(row["exact_optimal"])
            hyper_exact_by_d[d].append(exact_opt)
            gap = float(guide.get("exact_stats", {}).get("greedy_gap", row.get("greedy_gap", 0.0)))
            if gap > 0:
                hyper_rho_greedy_by_d[d].append(float(row["rho_greedy"]))
                hyper_beats_greedy_by_d[d].append(float(row["beats_greedy"]))
                if d >= 2:
                    joint_high_order_scores.append(exact_opt)
                    joint_high_order_lens.append(resp_len)

        elif family == "sequential_depth":
            L = int(guide["depth"])
            grp = str(guide["group"])
            em = float(row["exact_match"])
            if grp == "s5":
                depth_by_L_s5[L].append(em)
                depth_s5_scores.append(em)
                depth_s5_lens.append(resp_len)
            else:
                depth_by_L_cyclic[L].append(em)

    score_joint = _safe_mean(joint_high_order_scores)
    score_depth = _safe_mean(depth_s5_scores)
    jdi = (score_joint - score_depth) if (score_joint is not None and score_depth is not None) else None

    return {
        "model": model,
        "regime": regime,
        "label": f"{model} [{regime}]",
        "summary": {
            "score_joint_high_order": score_joint,
            "score_depth_s5": score_depth,
            "jdi": jdi,
            "n_joint_high_order": len(joint_high_order_scores),
            "n_depth_s5": len(depth_s5_scores),
        },
        "match_k_by_k": {str(k): _safe_mean(v) for k, v in sorted(match_k_by_k.items())},
        "match_k_near_trap_by_decoys": {
            str(d): _safe_mean(v) for d, v in sorted(match_k_near_trap_by_decoys.items())
        },
        "hypergraph_rho_greedy_by_degree": {
            str(d): _safe_mean(v) for d, v in sorted(hyper_rho_greedy_by_d.items())
        },
        "hypergraph_exact_by_degree": {
            str(d): _safe_mean(v) for d, v in sorted(hyper_exact_by_d.items())
        },
        "hypergraph_beats_greedy_by_degree": {
            str(d): _safe_mean(v) for d, v in sorted(hyper_beats_greedy_by_d.items())
        },
        "sequential_depth_s5_by_L": {str(L): _safe_mean(v) for L, v in sorted(depth_by_L_s5.items())},
        "sequential_depth_cyclic_by_L": {
            str(L): _safe_mean(v) for L, v in sorted(depth_by_L_cyclic.items())
        },
        "token_scaling": {
            "joint_high_order": _fit_log_token_slope(joint_high_order_lens, joint_high_order_scores),
            "depth_s5": _fit_log_token_slope(depth_s5_lens, depth_s5_scores),
        },
    }


def compute_regime_contrasts(run_reports: List[Dict[str, object]]) -> Dict[str, Optional[float]]:
    """Compute Delta-JDI contrasts comparing parallel/RL regimes vs. AR direct."""
    by_regime: Dict[str, List[float]] = defaultdict(list)
    for rep in run_reports:
        jdi = rep["summary"]["jdi"]
        if jdi is not None:
            by_regime[str(rep["regime"])].append(float(jdi))

    def _mean(r: str) -> Optional[float]:
        return float(np.mean(by_regime[r])) if by_regime[r] else None

    ar_direct = _mean("autoregressive_direct")
    ar_cot = _mean("autoregressive_cot")
    rl_reason = _mean("rl_reasoning")
    diff_par = _mean("diffusion_parallel")

    def _diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
        return (a - b) if (a is not None and b is not None) else None

    return {
        "mean_jdi_autoregressive_direct": ar_direct,
        "mean_jdi_autoregressive_cot": ar_cot,
        "mean_jdi_rl_reasoning": rl_reason,
        "mean_jdi_diffusion_parallel": diff_par,
        "delta_jdi_diffusion_vs_ar_direct": _diff(diff_par, ar_direct),
        "delta_jdi_rl_vs_ar_direct": _diff(rl_reason, ar_direct),
        "delta_jdi_cot_vs_ar_direct": _diff(ar_cot, ar_direct),
    }


def render_markdown_report(
    run_reports: List[Dict[str, object]], contrasts: Dict[str, Optional[float]]
) -> str:
    lines = [
        "# JSTR Dissociation Report",
        "",
        "| Model | Regime | Joint High-Order | Seq Depth ($S_5$) | JDI (Joint - Depth) | Joint Token Slope | Depth Token Slope |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def fmt(val: Optional[float]) -> str:
        return f"{val:.3f}" if val is not None else "n/a"

    for rep in run_reports:
        s = rep["summary"]
        ts = rep["token_scaling"]
        lines.append(
            f"| {rep['model']} | `{rep['regime']}` | {fmt(s['score_joint_high_order'])} "
            f"| {fmt(s['score_depth_s5'])} | {fmt(s['jdi'])} "
            f"| {fmt(ts['joint_high_order']['slope_per_log10_chars'])} "
            f"| {fmt(ts['depth_s5']['slope_per_log10_chars'])} |"
        )

    lines.extend(["", "## Decoding-Regime Contrasts ($\\Delta\\text{JDI}$)", ""])
    for key, val in contrasts.items():
        lines.append(f"- **{key}**: {fmt(val)}")
    lines.append("")
    return "\n".join(lines)


def plot_dissociation_curves(run_reports: List[Dict[str, object]], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))

    # Panel 1: Match-k vs interaction order k
    ax = axes[0]
    for rep in run_reports:
        data = rep["match_k_by_k"]
        if data:
            xs = [int(k) for k in data.keys()]
            ys = [data[str(k)] for k in xs]
            ax.plot(xs, ys, marker="o", label=rep["label"])
    ax.set_title("Match-k vs Interaction Order k")
    ax.set_xlabel("Interaction Order k")
    ax.set_ylabel("Exact Match")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)

    # Panel 2: Hypergraph rho_greedy vs degree d
    ax = axes[1]
    for rep in run_reports:
        data = rep["hypergraph_rho_greedy_by_degree"]
        if data:
            xs = [int(d) for d in data.keys()]
            ys = [data[str(d)] for d in xs]
            ax.plot(xs, ys, marker="s", label=rep["label"])
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=1, label="Greedy baseline")
    ax.axhline(1.0, color="green", linestyle=":", linewidth=1, label="Exact optimum")
    ax.set_title("Hypergraph Jointness Capture (rho_greedy)")
    ax.set_xlabel("Hypergraph Degree d (Delta_greedy > 0)")
    ax.set_ylabel("rho_greedy")
    ax.grid(alpha=0.3)

    # Panel 3: Sequential Depth S_5 vs depth L
    ax = axes[2]
    for rep in run_reports:
        data = rep["sequential_depth_s5_by_L"]
        if data:
            xs = [int(L) for L in data.keys()]
            ys = [data[str(L)] for L in xs]
            ax.plot(xs, ys, marker="^", label=rep["label"])
    ax.set_title("Sequential-Depth Control (S_5, k=1)")
    ax.set_xlabel("Sequential Depth L")
    ax.set_ylabel("Exact Match")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)

    # Panel 4: JDI bar chart
    ax = axes[3]
    labels = [rep["label"] for rep in run_reports]
    jdis = [rep["summary"]["jdi"] if rep["summary"]["jdi"] is not None else 0.0 for rep in run_reports]
    colors = ["#1E88E5" if v >= 0 else "#D81B60" for v in jdis]
    ax.bar(range(len(labels)), jdis, color=colors, alpha=0.8)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_title("Joint-vs-Depth Dissociation Index (JDI)")
    ax.set_ylabel("Score_joint - Score_depth")
    ax.grid(axis="y", alpha=0.3)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, leg_labels, loc="upper center", ncol=min(len(handles), 4), bbox_to_anchor=(0.5, 1.06))

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_run_arg(spec: str) -> RunSpec:
    """Parse 'model:regime:path/to/results.jsonl'."""
    parts = spec.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"Expected 'model:regime:path', got {spec!r}")
    model, regime, path_str = parts
    if regime not in VALID_REGIMES:
        raise ValueError(f"regime must be one of {VALID_REGIMES}, got {regime!r}")
    return RunSpec(model=model, regime=regime, path=Path(path_str))


def run_analysis(runs: Iterable[RunSpec], output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_reports = [analyze_run(load_jsonl(r.path), r.model, r.regime) for r in runs]
    contrasts = compute_regime_contrasts(run_reports)

    full_report = {"runs": run_reports, "contrasts": contrasts}
    (output_dir / "dissociation_report.json").write_text(json.dumps(full_report, indent=2) + "\n")
    (output_dir / "dissociation_report.md").write_text(render_markdown_report(run_reports, contrasts))
    plot_dissociation_curves(run_reports, output_dir / "dissociation_curves.png")
    return full_report


def main():
    parser = argparse.ArgumentParser(description="Analyze JSTR joint-width vs sequential-depth dissociation")
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Repeatable 'model:regime:path.jsonl' (regime in autoregressive_direct, autoregressive_cot, rl_reasoning, diffusion_parallel)",
    )
    parser.add_argument("-o", "--output_dir", type=str, default="evaluation/reports/latest")
    args = parser.parse_args()

    specs = [parse_run_arg(s) for s in args.run]
    report = run_analysis(specs, Path(args.output_dir))
    print(render_markdown_report(report["runs"], report["contrasts"]))


if __name__ == "__main__":
    main()
