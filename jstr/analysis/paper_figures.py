"""
Generate publication-quality 300-DPI main paper figures (Figures 1-4) from
evaluation JSONL files (defaults to results/pilot_v2/).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jstr.analysis.report import analyze_model_rows
from jstr.analysis.trace_audit import audit_transform_trace


def _style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.dpi": 300,
    })


def load_reports_with_reaudit(pilot_dir: Path, suite_path: Path) -> Dict[str, Dict[str, Any]]:
    suite_by_id = {
        json.loads(l)["id"]: json.loads(l)
        for l in suite_path.read_text().splitlines()
        if l.strip()
    }
    reports: Dict[str, Dict[str, Any]] = {}
    for fp in sorted(pilot_dir.glob("*.jsonl")):
        rows = [json.loads(l) for l in fp.read_text().splitlines() if l.strip()]
        # Re-run upgraded trace_audit (LaTeX-aware + strict final-score regex)
        for r in rows:
            if r.get("task_family") == "transform_portfolio" and not r.get("error") and r["id"] in suite_by_id:
                ta = audit_transform_trace(
                    suite_by_id[r["id"]],
                    r.get("response_text", ""),
                    r.get("reasoning_text", ""),
                    r["metrics"],
                    (r.get("usage") or {}).get("reasoning_tokens"),
                )
                r["trace_audit"] = ta
                r["metrics"]["error_mode"] = ta["refined_error_mode"]
        tag = fp.stem
        reports[tag] = analyze_model_rows(rows, tag)
    return reports


def make_fig1_zebra(reports: Dict[str, Dict[str, Any]], out_dir: Path) -> None:
    keys = [
        ("gemini_flash_lite_b2048", "Gemini 2.5\nFlash-Lite"),
        ("qwen37_flash_b2048", "Qwen 3.7\nFlash"),
        ("claude_haiku_55_b2048", "Claude Haiku\n5.5"),
        ("claude_sonnet_55_b2048", "Claude Sonnet\n5.5"),
    ]
    present = [(k, lbl) for k, lbl in keys if k in reports]
    x = np.arange(len(present))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    bt0_acc = [reports[k]["h3_zebra_isogrid"]["bt0_exact_match"] or 0.0 for k, _ in present]
    bt1_acc = [reports[k]["h3_zebra_isogrid"]["bt1plus_exact_match"] or 0.0 for k, _ in present]
    ax1.bar(x - w / 2, bt0_acc, w, label="Backtracks = 0 (AC-3)", color="#10b981")
    ax1.bar(x + w / 2, bt1_acc, w, label="Backtracks ≥ 1 (Branching)", color="#ef4444")
    for xi, (a0, a1) in enumerate(zip(bt0_acc, bt1_acc)):
        ax1.text(xi - w / 2, a0 + 0.02, f"{int(round(a0*100))}%", ha="center", va="bottom", fontsize=8.5)
        ax1.text(xi + w / 2, a1 + 0.02, f"{int(round(a1*100))}%", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in present])
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Exact Grid Match")
    ax1.set_title("(a) Iso-Grid 4×4 Accuracy (11–12 Clues)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5)

    bt0_tok = [reports[k]["h3_zebra_isogrid"]["bt0_mean_tokens"] or 0.0 for k, _ in present]
    bt1_tok = [reports[k]["h3_zebra_isogrid"]["bt1plus_mean_tokens"] or 0.0 for k, _ in present]
    ax2.bar(x - w / 2, bt0_tok, w, label="Backtracks = 0", color="#10b981")
    ax2.bar(x + w / 2, bt1_tok, w, label="Backtracks ≥ 1", color="#ef4444")
    for xi, (t0, t1) in enumerate(zip(bt0_tok, bt1_tok)):
        ratio = (t1 / t0) if t0 > 0 else 0.0
        ax2.text(xi, max(t0, t1) + 180, f"{ratio:.2f}×", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in present])
    ax2.set_ylabel("Mean Completion Tokens")
    ax2.set_title("(b) CoT Token Cost Jump (Even at 100% Ceiling)")
    ax2.set_ylim(0, max(bt0_tok + bt1_tok) * 1.18)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Figure 1: Fixed-Grid 4×4 Zebra Propagation vs. Branching Split (B=2048)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_iso_grid_zebra.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_matchk_and_s5(reports: Dict[str, Dict[str, Any]], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    ks = [2, 3, 4]
    mk_specs = [
        ("claude_haiku_55_direct", "Haiku 5.5 (direct)", "#64748b", "--", "s"),
        ("qwen37_flash_direct", "Qwen3.7-F (direct)", "#94a3b8", ":", "^"),
        ("gemini_flash_lite_b2048", "Flash-Lite (CoT)", "#f59e0b", "-", "o"),
        ("qwen37_flash_b2048", "Qwen3.7-F (CoT)", "#3b82f6", "-", "o"),
        ("claude_sonnet_55_b2048", "Sonnet 5.5 (CoT)", "#10b981", "-", "D"),
    ]
    for key, lbl, col, ls, mk in mk_specs:
        if key not in reports:
            continue
        d = reports[key]["match_k"]["exact_by_k"]
        ys = [d.get(str(k), np.nan) for k in ks]
        ax1.plot(ks, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0)
    ax1.set_xticks(ks)
    ax1.set_xticklabels(["k=2\n(Pairwise)", "k=3\n(Set)", "k=4\n(4-SUM)"])
    ax1.set_ylim(-0.05, 1.08)
    ax1.set_ylabel("Exact Match")
    ax1.set_title("(a) Match-k Width Wall: T=0 (k=2→3) & CoT (k=3→4)")
    ax1.grid(alpha=0.25)

    Ls = [4, 12, 24]
    s5_specs = [
        ("claude_haiku_55_direct", "Haiku 5.5 (direct)", "#64748b", "--", "s"),
        ("qwen37_flash_direct", "Qwen3.7-F (direct)", "#94a3b8", ":", "^"),
        ("gemini_flash_lite_b2048", "Flash-Lite (CoT)", "#f59e0b", "-", "o"),
        ("qwen37_flash_b2048", "Qwen3.7-F (CoT)", "#3b82f6", "-", "o"),
        ("claude_sonnet_55_b2048", "Sonnet 5.5 (CoT)", "#10b981", "-", "D"),
    ]
    for key, lbl, col, ls, mk in s5_specs:
        if key not in reports:
            continue
        d = reports[key]["sequential_depth"]["s5_by_L"]
        ys = [d.get(str(L), np.nan) for L in Ls]
        ax2.plot(Ls, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0)
    ax2.axhline(0.2, color="#cbd5e1", linestyle="-.", linewidth=1.0, label="Chance (1/5)")
    ax2.set_xticks(Ls)
    ax2.set_xlabel("Sequential Depth L (S5 Permutations)")
    ax2.set_ylim(-0.05, 1.08)
    ax2.set_ylabel("Exact Match")
    ax2.set_title("(b) S5 Sequential-Depth Control (k=1 Output)")
    ax2.grid(alpha=0.25)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.96), fontsize=8.5)
    fig.suptitle("Figure 2: Two Walls Dissociation — Interaction Width (Match-k) vs. Serial Depth (S5)", fontweight="bold", y=1.04)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(out_dir / "fig2_match_k_and_s5.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_transform_portfolio(reports: Dict[str, Dict[str, Any]], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    depths = [1, 2, 4, 8]

    for key, lbl, col in [
        ("gemini_flash_lite_b2048", "Flash-Lite (Frust)", "#f59e0b"),
        ("qwen37_flash_b2048", "Qwen3.7-F (Frust)", "#3b82f6"),
        ("claude_haiku_55_b2048", "Haiku 5.5 (Frust)", "#8b5cf6"),
        ("claude_sonnet_55_b2048", "Sonnet 5.5 (Frust)", "#10b981"),
    ]:
        if key not in reports:
            continue
        rhos = reports[key]["h1_transform_2d"]["rho_greedy_by_cell"]
        ys = [rhos.get(f"frust_d{d}", np.nan) for d in depths]
        ax1.plot(depths, ys, marker="o", linewidth=2.0, color=col, label=lbl)
    ax1.axhline(0.0, color="#64748b", linestyle="--", linewidth=1.0, label="Greedy baseline (ρ=0)")
    ax1.axhline(1.0, color="#10b981", linestyle=":", linewidth=1.0, label="Exact opt (ρ=1)")
    ax1.set_xticks(depths)
    ax1.set_xlabel("Evaluation Depth c_depth")
    ax1.set_ylabel("Jointness Capture Ratio (ρ_greedy)")
    ax1.set_title("(a) Frustrated ρ_greedy Collapse Across c_depth")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.5, loc="lower left")

    # Right panel: Token multiplication on frontier models (Mod vs Frust across c_depth)
    for key, lbl, col in [
        ("claude_sonnet_55_b2048", "Sonnet 5.5", "#10b981"),
        ("claude_haiku_55_b2048", "Haiku 5.5", "#8b5cf6"),
    ]:
        if key not in reports:
            continue
        toks = reports[key]["h1_transform_2d"]["mean_tokens_by_cell"]
        yf = [toks.get(f"frust_d{d}", np.nan) for d in depths]
        ym = [toks.get(f"mod_d{d}", np.nan) for d in depths]
        ax2.plot(depths, yf, marker="o", linewidth=2.2, color=col, label=f"{lbl} (Frustrated)")
        ax2.plot(depths, ym, marker="s", linewidth=1.6, linestyle="--", alpha=0.65, color=col, label=f"{lbl} (Modular)")
    ax2.set_xticks(depths)
    ax2.set_xlabel("Evaluation Depth c_depth")
    ax2.set_ylabel("Mean CoT Completion Tokens")
    ax2.set_title("(b) 6–8× Token Surge Under Frustration (100% Ceiling)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8, loc="upper left")

    fig.suptitle("Figure 3: Python Transform Portfolio — Frustration × Evaluation Depth Scaling", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_transform_portfolio.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_proposal_vs_verification(reports: Dict[str, Dict[str, Any]], out_dir: Path) -> None:
    keys = [
        ("claude_haiku_55_direct", "Haiku 5.5\n(direct)"),
        ("gemini_flash_lite_b2048", "Flash-Lite\n(B=2048)"),
        ("qwen37_flash_b2048", "Qwen3.7-F\n(B=2048)"),
        ("claude_haiku_55_b2048", "Haiku 5.5\n(B=2048)"),
        ("claude_sonnet_55_b2048", "Sonnet 5.5\n(B=2048)"),
    ]
    present = [(k, lbl) for k, lbl in keys if k in reports]
    x = np.arange(len(present))
    w = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    no_tool = [reports[k]["h6_tool_and_transfer"]["no_tool_hard_exact"] or 0.0 for k, _ in present]
    rec_tr = [reports[k]["h2_optimizers_curse"]["recall_at_trace"] or 0.0 for k, _ in present]
    yes_tool = [reports[k]["h6_tool_and_transfer"]["tool_offload_exact"] or 0.0 for k, _ in present]

    ax.bar(x - w, no_tool, w, label="Paired Hard CoT (No Tool)", color="#ef4444")
    ax.bar(x, rec_tr, w, label="Recall@Trace (Frustrated CoT)", color="#f59e0b")
    ax.bar(x + w, yes_tool, w, label="Tool-Offload (c → 1, ≤12 calls)", color="#3b82f6")

    for xi, (v1, v2, v3) in enumerate(zip(no_tool, rec_tr, yes_tool)):
        ax.text(xi - w, v1 + 0.02, f"{int(round(v1*100))}%", ha="center", va="bottom", fontsize=8)
        ax.text(xi, v2 + 0.02, f"{int(round(v2*100))}%", ha="center", va="bottom", fontsize=8)
        ax.text(xi + w, v3 + 0.02, f"{int(round(v3*100))}%", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in present])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Rate")
    ax.set_title("Figure 4: Proposal vs. Verification Diagnostic — Strictly Paired Tool-Offload & Recall@Trace")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_proposal_vs_verification.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate main paper figures 1-4")
    parser.add_argument("--pilot_dir", default="results/pilot_v2")
    parser.add_argument("--suite", default="results/pilot_suite.jsonl")
    parser.add_argument("-o", "--out_dir", default="paper/figures")
    args = parser.parse_args()

    _style()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = load_reports_with_reaudit(Path(args.pilot_dir), Path(args.suite))
    make_fig1_zebra(reports, out_dir)
    make_fig2_matchk_and_s5(reports, out_dir)
    make_fig3_transform_portfolio(reports, out_dir)
    make_fig4_proposal_vs_verification(reports, out_dir)
    print(f"Generated Figures 1-4 in {out_dir}")


if __name__ == "__main__":
    main()
