"""
Unified analysis and figure generator for JSTR pilot & full sweeps (H1-H6).

Ingests one or more runner output JSONL files and computes:
- H1: 2D (N_eff x c_depth) surface + Multiplicative vs Additive R^2 & BIC fit
- H2: Endogenous Within-Trace Optimizer's Curse (recall@trace, MAE vs T/M, post-decision surprise)
- H3: Iso-Grid Zebra Split (backtracks == 0 vs backtracks >= 1 at fixed 4x4)
- H4: Structured Error Collapse Concentration across models
- H5/Match-k/S_5: Interaction order k curves, near-set trap rate, S_5 vs Z_5 depth, JDI
- H6: Tool-Offload (c -> 1) lift & Python vs Chemistry skin invariance
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def _safe_mean(vals: List[float]) -> Optional[float]:
    return float(np.mean(vals)) if vals else None


def _fit_linear_bic(x: np.ndarray, y: np.ndarray) -> Dict[str, Optional[float]]:
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return {"r2": None, "bic": None, "slope": None, "p_value": None}
    res = stats.linregress(x, y)
    y_hat = res.slope * x + res.intercept
    rss = float(np.sum((y - y_hat) ** 2))
    n = len(x)
    bic = n * math.log(max(rss / n, 1e-12)) + 2 * math.log(n)
    return {
        "r2": float(res.rvalue ** 2),
        "bic": float(bic),
        "slope": float(res.slope),
        "p_value": float(res.pvalue),
    }


def analyze_model_rows(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    valid_rows = [r for r in rows if not r.get("error")]
    total_spend = sum(float((r.get("usage") or {}).get("cost_usd") or 0.0) for r in rows)

    # H1: Transform Portfolio 2D (frust x c_depth)
    tp_grid_opt: Dict[str, List[float]] = defaultdict(list)
    tp_grid_rho: Dict[str, List[float]] = defaultdict(list)
    tp_grid_toks: Dict[str, List[float]] = defaultdict(list)
    h1_neff: List[float] = []
    h1_c: List[float] = []
    h1_y: List[float] = []

    # H2: Within-trace Optimizer's Curse
    h2_recalls: List[float] = []
    h2_exact: List[float] = []
    h2_surprises: List[float] = []
    h2_maes: List[float] = []
    h2_tau: List[float] = []
    h2_M: List[float] = []

    # H1/ETR worlds
    tp_worlds_opt: Dict[int, List[float]] = defaultdict(list)
    tp_worlds_focal: Dict[int, List[float]] = defaultdict(list)

    # H6: Strictly paired Tool-Offload & Chemistry Transfer maps (keyed by base instance suffix)
    base_py_by_suffix: Dict[str, Tuple[float, float]] = {}
    tool_by_suffix: Dict[str, Tuple[float, float]] = {}
    chem_by_suffix: Dict[str, Tuple[float, float]] = {}

    # H1 token-cost multiplicative fit arrays
    h1_toks: List[float] = []

    # H3: Iso-grid Zebra
    zebra_bt0_em: List[float] = []
    zebra_bt0_cell: List[float] = []
    zebra_bt0_toks: List[float] = []
    zebra_bt1_em: List[float] = []
    zebra_bt1_cell: List[float] = []
    zebra_bt1_toks: List[float] = []

    # Match-k & S_5
    matchk_by_k: Dict[int, List[float]] = defaultdict(list)
    matchk_near_by_k: Dict[int, List[float]] = defaultdict(list)
    s5_by_L: Dict[int, List[float]] = defaultdict(list)
    cyc_by_L: Dict[int, List[float]] = defaultdict(list)

    # H4: Error taxonomy
    error_counts: Counter = Counter()
    total_errors = 0

    for r in valid_rows:
        fam = r["task_family"]
        sl = r.get("slice", fam)
        m = r["metrics"]
        g = r.get("scoring_guide_summary") or {}
        ta = r.get("trace_audit") or {}
        usage = r.get("usage") or {}
        ctoks = float(usage.get("completion_tokens") or 0)

        emode = str(m.get("error_mode", "unknown"))
        if emode != "correct":
            error_counts[emode] += 1
            total_errors += 1

        if fam == "transform_portfolio":
            c_depth = int(g.get("c_depth", 1))
            c_worlds = int(g.get("c_worlds", 1))
            frust = float(g.get("frustration", 0.0))
            skin = str(g.get("skin", "python"))
            is_tool = bool(r.get("tool_offload", False))
            exact = float(m["exact_optimal"])
            rho = float(m["rho_greedy"])

            if sl == "transform_2d_grid" and skin == "python" and not is_tool:
                key = f"{'frust' if frust > 0 else 'mod'}_d{c_depth}"
                tp_grid_opt[key].append(exact)
                tp_grid_rho[key].append(rho)
                tp_grid_toks[key].append(ctoks)
                n_it = int(g.get("num_items", 8))
                k_sz = int(g.get("set_size", 3))
                neff_proxy = 1.0 if frust == 0.0 else float(math.log2(max(2, math.comb(n_it, k_sz))))
                h1_neff.append(neff_proxy)
                h1_c.append(float(c_depth))
                h1_y.append(exact)
                h1_toks.append(ctoks)

                rid = str(r.get("id", ""))
                if rid.startswith("tp_py_"):
                    base_py_by_suffix[rid[len("tp_py_") :]] = (exact, rho)

            elif sl == "tool_offload_h6" or is_tool:
                rid = str(r.get("id", ""))
                sfx = rid[len("tp_py_tool_") :] if rid.startswith("tp_py_tool_") else rid
                tool_by_suffix[sfx] = (exact, rho)

            elif sl == "chemistry_transfer" or skin == "chemistry":
                rid = str(r.get("id", ""))
                sfx = rid[len("tp_chem_") :] if rid.startswith("tp_chem_") else rid
                chem_by_suffix[sfx] = (exact, rho)

            elif sl == "transform_worlds" or c_worlds > 1:
                tp_worlds_opt[c_worlds].append(exact)
                tp_worlds_focal[c_worlds].append(float(emode == "focal_world_collapse"))

            if not is_tool and frust > 0 and ta:
                h2_recalls.append(float(ta.get("recall_at_trace", 0.0)))
                h2_exact.append(exact)
                if ta.get("post_decision_surprise") is not None:
                    h2_surprises.append(float(ta["post_decision_surprise"]))
                if ta.get("self_score_mae") is not None:
                    h2_maes.append(float(ta["self_score_mae"]))
                    h2_tau.append(float(ta.get("per_candidate_tokens", 0.0)))
                h2_M.append(float(ta.get("num_candidates_in_trace", 0)))

        elif fam == "zebra":
            bt = int(m.get("backtracks", 0))
            if bt == 0:
                zebra_bt0_em.append(float(m["exact_match"]))
                zebra_bt0_cell.append(float(m["cell_accuracy"]))
                zebra_bt0_toks.append(ctoks)
            else:
                zebra_bt1_em.append(float(m["exact_match"]))
                zebra_bt1_cell.append(float(m["cell_accuracy"]))
                zebra_bt1_toks.append(ctoks)

        elif fam == "match_k":
            k = int(g.get("k", 3))
            matchk_by_k[k].append(float(m["exact_match"]))
            matchk_near_by_k[k].append(float(m["fell_for_near_set"]))

        elif fam == "sequential_depth":
            L = int(g.get("depth", 4))
            grp = str(g.get("group", "s5"))
            if grp == "s5":
                s5_by_L[L].append(float(m["exact_match"]))
            else:
                cyc_by_L[L].append(float(m["exact_match"]))

    # Strictly paired H6 Tool-Offload & Chemistry Transfer lists
    paired_tool_keys = sorted(set(tool_by_suffix) & set(base_py_by_suffix))
    tool_on_opt = [tool_by_suffix[k][0] for k in paired_tool_keys] or [v[0] for v in tool_by_suffix.values()]
    tool_on_rho = [tool_by_suffix[k][1] for k in paired_tool_keys] or [v[1] for v in tool_by_suffix.values()]
    tool_off_opt = [base_py_by_suffix[k][0] for k in paired_tool_keys]
    tool_off_rho = [base_py_by_suffix[k][1] for k in paired_tool_keys]

    paired_chem_keys = sorted(set(chem_by_suffix) & set(base_py_by_suffix))
    chem_opt = [chem_by_suffix[k][0] for k in paired_chem_keys] or [v[0] for v in chem_by_suffix.values()]
    chem_rho = [chem_by_suffix[k][1] for k in paired_chem_keys] or [v[1] for v in chem_by_suffix.values()]
    py_matched_opt = [base_py_by_suffix[k][0] for k in paired_chem_keys]
    py_matched_rho = [base_py_by_suffix[k][1] for k in paired_chem_keys]

    # Fit Multiplicative vs Additive on H1 grid (both accuracy and token cost)
    neff_arr = np.array(h1_neff, dtype=float)
    c_arr = np.array(h1_c, dtype=float)
    y_arr = np.array(h1_y, dtype=float)
    tok_arr = np.array(h1_toks, dtype=float)
    fit_mult = _fit_linear_bic(neff_arr * c_arr, y_arr)
    fit_add = _fit_linear_bic(neff_arr + c_arr, y_arr)
    fit_tok_mult = _fit_linear_bic(neff_arr * c_arr, tok_arr)
    fit_tok_add = _fit_linear_bic(neff_arr + c_arr, tok_arr)

    # Correlation of MAE vs per-candidate tokens tau (H2)
    mae_tau_corr = (
        _fit_linear_bic(np.log10(1.0 + np.array(h2_tau)), np.array(h2_maes))
        if len(h2_maes) >= 4
        else {"r2": None, "slope": None, "p_value": None}
    )

    structured_modes = {
        "greedy_collapse",
        "near_set_trap",
        "focal_world_collapse",
        "optimizers_curse",
        "depth_tracking_error",
        "propagation_error",
    }
    structured_err_share = (
        sum(v for k, v in error_counts.items() if k in structured_modes) / total_errors
        if total_errors > 0
        else None
    )

    joint_scores = [v for k, vals in matchk_by_k.items() if k >= 3 for v in vals] + [
        v for k, vals in tp_grid_opt.items() if k.startswith("frust_") for v in vals
    ]
    depth_scores = [v for vals in s5_by_L.values() for v in vals]
    j_mean = _safe_mean(joint_scores)
    d_mean = _safe_mean(depth_scores)
    jdi = (j_mean - d_mean) if (j_mean is not None and d_mean is not None) else None

    return {
        "label": label,
        "n_valid": len(valid_rows),
        "n_errors": len(rows) - len(valid_rows),
        "spend_usd": round(total_spend, 4),
        "h1_transform_2d": {
            "exact_opt_by_cell": {k: _safe_mean(v) for k, v in sorted(tp_grid_opt.items())},
            "rho_greedy_by_cell": {k: _safe_mean(v) for k, v in sorted(tp_grid_rho.items())},
            "mean_tokens_by_cell": {k: _safe_mean(v) for k, v in sorted(tp_grid_toks.items())},
            "fit_multiplicative": fit_mult,
            "fit_additive": fit_add,
            "delta_bic_add_minus_mult": (
                fit_add["bic"] - fit_mult["bic"]
                if (fit_add["bic"] is not None and fit_mult["bic"] is not None)
                else None
            ),
            "fit_tokens_multiplicative": fit_tok_mult,
            "fit_tokens_additive": fit_tok_add,
            "delta_bic_tokens_add_minus_mult": (
                fit_tok_add["bic"] - fit_tok_mult["bic"]
                if (fit_tok_add["bic"] is not None and fit_tok_mult["bic"] is not None)
                else None
            ),
            "worlds_exact_opt": {str(w): _safe_mean(v) for w, v in sorted(tp_worlds_opt.items())},
            "worlds_focal_collapse": {str(w): _safe_mean(v) for w, v in sorted(tp_worlds_focal.items())},
        },
        "h2_optimizers_curse": {
            "recall_at_trace": _safe_mean(h2_recalls),
            "exact_optimal": _safe_mean(h2_exact),
            "mean_candidates_M": _safe_mean(h2_M),
            "mean_self_score_mae": _safe_mean(h2_maes),
            "mean_post_decision_surprise": _safe_mean(h2_surprises),
            "n_surprises": len(h2_surprises),
            "mae_vs_log_tau": mae_tau_corr,
        },
        "h3_zebra_isogrid": {
            "bt0_exact_match": _safe_mean(zebra_bt0_em),
            "bt0_cell_acc": _safe_mean(zebra_bt0_cell),
            "bt0_mean_tokens": _safe_mean(zebra_bt0_toks),
            "bt1plus_exact_match": _safe_mean(zebra_bt1_em),
            "bt1plus_cell_acc": _safe_mean(zebra_bt1_cell),
            "bt1plus_mean_tokens": _safe_mean(zebra_bt1_toks),
            "n_bt0": len(zebra_bt0_em),
            "n_bt1plus": len(zebra_bt1_em),
        },
        "h4_error_taxonomy": {
            "counts": dict(error_counts),
            "total_errors": total_errors,
            "structured_error_share": structured_err_share,
        },
        "match_k": {
            "exact_by_k": {str(k): _safe_mean(v) for k, v in sorted(matchk_by_k.items())},
            "near_trap_by_k": {str(k): _safe_mean(v) for k, v in sorted(matchk_near_by_k.items())},
        },
        "sequential_depth": {
            "s5_by_L": {str(L): _safe_mean(v) for L, v in sorted(s5_by_L.items())},
            "cyclic_by_L": {str(L): _safe_mean(v) for L, v in sorted(cyc_by_L.items())},
        },
        "h6_tool_and_transfer": {
            "n_tool_paired": len(paired_tool_keys),
            "no_tool_hard_exact": _safe_mean(tool_off_opt),
            "no_tool_hard_rho": _safe_mean(tool_off_rho),
            "tool_offload_exact": _safe_mean(tool_on_opt),
            "tool_offload_rho": _safe_mean(tool_on_rho),
            "n_chem_paired": len(paired_chem_keys),
            "python_matched_exact": _safe_mean(py_matched_opt),
            "python_matched_rho": _safe_mean(py_matched_rho),
            "chemistry_transfer_exact": _safe_mean(chem_opt),
            "chemistry_transfer_rho": _safe_mean(chem_rho),
        },
        "jdi": {"score_joint": j_mean, "score_depth": d_mean, "jdi": jdi},
    }


def render_markdown(reports: List[Dict[str, Any]]) -> str:
    def f(x: Optional[float], nd: int = 3) -> str:
        return f"{x:.{nd}f}" if x is not None else "n/a"

    lines = ["# JSTR Pilot Sweep Analysis (H1–H6)", ""]
    lines.append(
        "| Model / Regime | Spend ($) | Match-k (k=2/3/4) | S5 (L=4/12/24) | Zebra 4x4 (B=0 vs B>=1) | TP Frust (d=1/2/4/8) | Tool Offload (No->Yes) | Chem Transfer | Recall@Trace -> Exact | Surprise |"
    )
    lines.append("| --- | ---: | --- | --- | --- | --- | --- | --- | --- | ---: |")

    for rep in reports:
        mk = rep["match_k"]["exact_by_k"]
        mk_str = "/".join(f(mk.get(k), 2) for k in ("2", "3", "4"))
        s5 = rep["sequential_depth"]["s5_by_L"]
        s5_str = "/".join(f(s5.get(L), 2) for L in ("4", "12", "24"))
        z = rep["h3_zebra_isogrid"]
        z_str = f"{f(z['bt0_exact_match'], 2)} vs {f(z['bt1plus_exact_match'], 2)}"
        tp = rep["h1_transform_2d"]["exact_opt_by_cell"]
        tp_str = "/".join(f(tp.get(f"frust_d{d}"), 2) for d in (1, 2, 4, 8))
        h6 = rep["h6_tool_and_transfer"]
        t_str = f"{f(h6['no_tool_hard_exact'], 2)} -> {f(h6['tool_offload_exact'], 2)}"
        c_str = f"{f(h6['python_matched_exact'], 2)} vs {f(h6['chemistry_transfer_exact'], 2)}"
        h2 = rep["h2_optimizers_curse"]
        r_str = f"{f(h2['recall_at_trace'], 2)} -> {f(h2['exact_optimal'], 2)}"
        lines.append(
            f"| {rep['label']} | ${rep['spend_usd']:.2f} | {mk_str} | {s5_str} | {z_str} | {tp_str} | {t_str} | {c_str} | {r_str} | {f(h2['mean_post_decision_surprise'], 2)} |"
        )

    lines.extend(["", "## Detailed Hypothesis Diagnostics", ""])
    for rep in reports:
        h1 = rep["h1_transform_2d"]
        h2 = rep["h2_optimizers_curse"]
        h4 = rep["h4_error_taxonomy"]
        lines.append(f"### {rep['label']} (n={rep['n_valid']}, errors={rep['n_errors']}, spend=${rep['spend_usd']:.2f})")
        lines.append(
            f"- **H1 Multiplicative vs Additive:** R²_mult={f(h1['fit_multiplicative']['r2'])}, "
            f"R²_add={f(h1['fit_additive']['r2'])}, ΔBIC(add-mult)={f(h1['delta_bic_add_minus_mult'], 2)}"
        )
        lines.append(
            f"- **H1 Worlds (c_worlds=2,4):** exact={h1['worlds_exact_opt']}, focal_collapse={h1['worlds_focal_collapse']}"
        )
        lines.append(
            f"- **H2 Trace Audit:** mean M={f(h2['mean_candidates_M'], 2)}, MAE={f(h2['mean_self_score_mae'], 2)}, "
            f"surprise={f(h2['mean_post_decision_surprise'], 2)} (n={h2['n_surprises']}), "
            f"MAE vs log(τ) slope={f(h2['mae_vs_log_tau']['slope'])}"
        )
        lines.append(
            f"- **H4 Error Breakdown:** structured_share={f(h4['structured_error_share'])}, counts={h4['counts']}"
        )
        lines.append("")
    return "\n".join(lines)


def plot_summary(reports: List[Dict[str, Any]], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Panel 1: Transform Portfolio exact_opt vs c_depth (Mod vs Frust)
    ax = axes[0, 0]
    depths = [1, 2, 4, 8]
    for rep in reports:
        cells = rep["h1_transform_2d"]["exact_opt_by_cell"]
        ys_f = [cells.get(f"frust_d{d}") for d in depths]
        ys_m = [cells.get(f"mod_d{d}") for d in depths]
        if any(y is not None for y in ys_f):
            ax.plot(depths, [y if y is not None else np.nan for y in ys_f], marker="o", label=f"{rep['label']} (Frust)")
        if any(y is not None for y in ys_m):
            ax.plot(depths, [y if y is not None else np.nan for y in ys_m], marker="s", linestyle="--", alpha=0.6, label=f"{rep['label']} (Mod d=1)")
    ax.set_title("H1: Python Transform Portfolio (Frustrated vs Modular)")
    ax.set_xlabel("Evaluation Depth c_depth")
    ax.set_ylabel("Exact Optimal Rate")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    # Panel 2: Iso-Grid 4x4 Zebra (B=0 vs B>=1)
    ax = axes[0, 1]
    x = np.arange(len(reports))
    w = 0.35
    bt0 = [r["h3_zebra_isogrid"]["bt0_exact_match"] or 0.0 for r in reports]
    bt1 = [r["h3_zebra_isogrid"]["bt1plus_exact_match"] or 0.0 for r in reports]
    ax.bar(x - w / 2, bt0, w, label="Backtracks = 0 (AC-3)", color="#10b981")
    ax.bar(x + w / 2, bt1, w, label="Backtracks >= 1 (Branching)", color="#ef4444")
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in reports], rotation=18, ha="right", fontsize=8)
    ax.set_title("H3: Iso-Grid 4x4 Zebra Split (Fixed Size & Clues)")
    ax.set_ylabel("Exact Match")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Match-k vs k & S_5 vs L
    ax = axes[1, 0]
    ks = [2, 3, 4]
    for rep in reports:
        mk = rep["match_k"]["exact_by_k"]
        ys = [mk.get(str(k)) for k in ks]
        if any(y is not None for y in ys):
            ax.plot(ks, [y if y is not None else np.nan for y in ys], marker="o", label=rep["label"])
    ax.set_title("Organism 1: Match-k Accuracy vs Interaction Order k")
    ax.set_xlabel("Interaction Order k")
    ax.set_ylabel("Exact Match")
    ax.set_xticks(ks)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: H6 Tool-Offload (c->1) & H2 Recall@Trace Gap
    ax = axes[1, 1]
    no_tool = [r["h6_tool_and_transfer"]["no_tool_hard_exact"] or 0.0 for r in reports]
    yes_tool = [r["h6_tool_and_transfer"]["tool_offload_exact"] or 0.0 for r in reports]
    rec_tr = [r["h2_optimizers_curse"]["recall_at_trace"] or 0.0 for r in reports]
    w3 = 0.25
    ax.bar(x - w3, no_tool, w3, label="Hard CoT (No Tool)", color="#ef4444")
    ax.bar(x, rec_tr, w3, label="Recall@Trace (No Tool)", color="#f59e0b")
    ax.bar(x + w3, yes_tool, w3, label="Tool-Offload (c -> 1)", color="#3b82f6")
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in reports], rotation=18, ha="right", fontsize=8)
    ax.set_title("H2 & H6: Recall@Trace vs Tool-Offload (c -> 1)")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_full_report(input_files: List[Path], output_dir: Path) -> Dict[str, Any]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for fp in input_files:
        for line in fp.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            b = row.get("reasoning_budget")
            b_tag = f"B={b}" if b is not None else row.get("regime", "cot")
            label = f"{row['model'].split('/')[-1]} ({b_tag})"
            grouped[label].append(row)

    reports = [analyze_model_rows(rows, label) for label, rows in sorted(grouped.items())]
    output_dir.mkdir(parents=True, exist_ok=True)
    md = render_markdown(reports)
    (output_dir / "summary.md").write_text(md)
    (output_dir / "summary.json").write_text(json.dumps(reports, indent=2) + "\n")
    if reports:
        plot_summary(reports, output_dir / "pilot_results.png")
    return {"reports": reports, "markdown": md}


def main():
    parser = argparse.ArgumentParser(description="Analyze JSTR pilot/full JSONL outputs")
    parser.add_argument("inputs", nargs="+", help="One or more runner output JSONL files")
    parser.add_argument("-o", "--output_dir", default="results/report")
    args = parser.parse_args()

    out = generate_full_report([Path(p) for p in args.inputs], Path(args.output_dir))
    print(out["markdown"])


if __name__ == "__main__":
    main()
