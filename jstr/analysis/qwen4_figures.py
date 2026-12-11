"""Generate 4 publication-quality 300-DPI figures from the 616-eval qwen/qwen4-35b-a3b deep study."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _style() -> None:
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


def load_study(base_dir: Path) -> Dict[str, Any]:
    suite = {json.loads(l)["id"]: json.loads(l) for l in (base_dir / "suite.jsonl").read_text().splitlines() if l.strip()}
    b1 = {json.loads(l)["id"]: json.loads(l) for l in (base_dir / "block1_core_grid.jsonl").read_text().splitlines() if l.strip()}
    b2 = [json.loads(l) for l in (base_dir / "block2_silent_prefix.jsonl").read_text().splitlines() if l.strip()]
    b3 = [json.loads(l) for l in (base_dir / "block3_informed_budget.jsonl").read_text().splitlines() if l.strip()]
    b4 = {json.loads(l)["id"]: json.loads(l) for l in (base_dir / "block4_tool_ablation.jsonl").read_text().splitlines() if l.strip()}
    b5 = [json.loads(l) for l in (base_dir / "block5_greedy_diag.jsonl").read_text().splitlines() if l.strip()]
    return {"suite": suite, "b1": b1, "b2": b2, "b3": b3, "b4": b4, "b5": b5}


def make_fig1_3knob(data: Dict[str, Any], out_dir: Path) -> None:
    suite, b1 = data["suite"], data["b1"]
    sizes = [(8, 3, "n=8, k=3\n(C=56)"), (10, 4, "n=10, k=4\n(C=210)"), (12, 4, "n=12, k=4\n(C=495)"), (14, 5, "n=14, k=5\n(C=2,002)")]
    steps_list = [1, 2, 4]
    colors = {1: "#10b981", 2: "#3b82f6", 4: "#ef4444"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    x = np.arange(len(sizes))
    w = 0.25

    for idx_s, s in enumerate(steps_list):
        accs = []
        for n, k, _ in sizes:
            rs = [r for rid, r in b1.items()
                  if suite[rid]["scoring_guide"]["num_items"] == n
                  and suite[rid]["scoring_guide"]["subset_size"] == k
                  and suite[rid]["scoring_guide"]["steps_per_func"] == s]
            accs.append(sum(r["metrics"]["exact_optimal"] for r in rs) / len(rs))
        offset = (idx_s - 1) * w
        bars = ax1.bar(x + offset, accs, w, label=f"steps_per_func = {s}", color=colors[s])
        for xi, a in zip(x + offset, accs):
            ax1.text(xi, a + 0.025, f"{int(round(a * 100))}%", ha="center", va="bottom", fontsize=8)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, _, lbl in sizes], fontsize=8.8)
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("Exact Optimal Accuracy")
    ax1.set_title("(a) Exact Accuracy Across C(n, k) & steps_per_func")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.5, facecolor="white", framealpha=0.88, frameon=True)

    # Panel (b): Mean tokens_used vs mean_executed_ops per cell (log-log)
    size_colors = {(8, 3): "#64748b", (10, 4): "#3b82f6", (12, 4): "#8b5cf6", (14, 5): "#f59e0b"}
    size_markers = {(8, 3): "o", (10, 4): "s", (12, 4): "^", (14, 5): "D"}
    for n, k, _ in sizes:
        ops_pts, tok_pts = [], []
        for s in steps_list:
            rs = [r for rid, r in b1.items()
                  if suite[rid]["scoring_guide"]["num_items"] == n
                  and suite[rid]["scoring_guide"]["subset_size"] == k
                  and suite[rid]["scoring_guide"]["steps_per_func"] == s]
            ops_pts.append(sum(suite[r["id"]]["scoring_guide"]["exact_stats"]["mean_executed_ops"] for r in rs) / len(rs))
            tok_pts.append(sum((r.get("usage") or {}).get("completion_tokens", 0) for r in rs) / len(rs))
        ax2.plot(
            ops_pts, tok_pts,
            marker=size_markers[(n, k)], linewidth=2.0, markersize=6.5,
            color=size_colors[(n, k)], label=f"n={n}, k={k} (C={math.comb(n, k):,})",
        )

    ax2.axhline(20000, color="#ef4444", linestyle=":", linewidth=1.2, alpha=0.8)
    ax2.text(59, 20800, "20k token cap", color="#b91c1c", fontsize=8.5, ha="right", va="bottom")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Mean Runtime executed_ops per Subset (log scale)")
    ax2.set_ylabel("Mean tokens_used (log scale)")
    ax2.set_title("(b) Token Spend Scales ~Linearly With eval_steps (ops^0.96)")
    ax2.set_ylim(1800, 29000)
    ax2.grid(True, which="both", alpha=0.2)
    ax2.legend(loc="lower right", fontsize=8.2, facecolor="white", framealpha=0.9, frameon=True)
    ax2.text(
        0.04, 0.72,
        "Parsed fit (N=118, R²=0.65):\ntokens ∝ C(n,k)^0.11 × ops^0.96",
        transform=ax2.transAxes, fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    fig.suptitle("Figure 1: Core 3-Knob Grid on qwen/qwen4-35b-a3b (N = 144, max_tokens = 20,000)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "q4_fig1_3knob_surface.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_anytime(data: Dict[str, Any], out_dir: Path) -> None:
    b1, b2, b3 = data["b1"], data["b2"], data["b3"]
    b2_by_T = defaultdict(list)
    for r in b2:
        b2_by_T[r["target_tokens"]].append(r)
    b3_by_T = defaultdict(list)
    for r in b3:
        b3_by_T[r["target_tokens"]].append(r)

    paired_ids = sorted(set(r["base_id"] for r in b2))
    full_ex = sum(b1[rid]["metrics"]["exact_optimal"] for rid in paired_ids) / len(paired_ids)
    full_pct = sum(b1[rid]["metrics"]["percentile_rank"] for rid in paired_ids) / len(paired_ids)

    ts_s = [0, 500, 1000, 2000, 4000, 8000]
    ts_i = [500, 1000, 2000, 4000]

    s_pct = [sum(r["metrics"]["percentile_rank"] for r in b2_by_T[t]) / len(b2_by_T[t]) for t in ts_s]
    s_ex = [sum(r["metrics"]["exact_optimal"] for r in b2_by_T[t]) / len(b2_by_T[t]) for t in ts_s]
    i_pct = [sum(r["metrics"]["percentile_rank"] for r in b3_by_T[t]) / len(b3_by_T[t]) for t in ts_i]
    i_ex = [sum(r["metrics"]["exact_optimal"] for r in b3_by_T[t]) / len(b3_by_T[t]) for t in ts_i]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))

    ax1.plot(ts_s, s_pct, marker="o", linewidth=2.3, color="#2563eb", label="Silent Prefix Cutoff (own trace)")
    ax1.plot(ts_i, i_pct, marker="s", linewidth=2.3, linestyle="--", color="#f59e0b", label="Informed Budget (warned upfront)")
    ax1.axhline(0.50, color="#94a3b8", linestyle=":", linewidth=1.2, label="Random guess (0.50)")
    ax1.axhline(full_pct, color="#10b981", linestyle="-.", linewidth=1.2, alpha=0.8, label=f"Uncapped 20k mean ({full_pct:.2f})")
    for t, v in zip(ts_s, s_pct):
        ax1.annotate(f"{v:.2f}", (t, v), textcoords="offset points", xytext=(0, -14 if t == 500 else 7), ha="center", fontsize=8, color="#1d4ed8")
    for t, v in zip(ts_i, i_pct):
        ax1.annotate(f"{v:.2f}", (t, v), textcoords="offset points", xytext=(0, 7 if t in (500, 2000) else -14), ha="center", fontsize=8, color="#b45309")
    ax1.set_xlabel("Thinking Token Budget T")
    ax1.set_ylabel("Mean percentile_rank")
    ax1.set_ylim(0.42, 1.06)
    ax1.set_title("(a) Anytime Percentile Rank vs. Thinking Budget")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.0, facecolor="white", framealpha=0.9, frameon=True)

    ax2.plot(ts_s, s_ex, marker="o", linewidth=2.3, color="#2563eb", label="Silent Prefix Cutoff")
    ax2.plot(ts_i, i_ex, marker="s", linewidth=2.3, linestyle="--", color="#f59e0b", label="Informed Budget")
    ax2.axhline(full_ex, color="#10b981", linestyle="-.", linewidth=1.2, alpha=0.8, label=f"Uncapped 20k ({full_ex:.0%})")
    for t, v in zip(ts_s, s_ex):
        dy = -14 if t in (500, 2000) else 7
        ax2.annotate(f"{int(round(v*100))}%", (t, v), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8, color="#1d4ed8")
    for t, v in zip(ts_i, i_ex):
        dy = 8 if t in (500, 2000) else -14
        ax2.annotate(f"{int(round(v*100))}%", (t, v), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8, color="#b45309")
    ax2.set_xlabel("Thinking Token Budget T")
    ax2.set_ylabel("Exact Optimal Accuracy")
    ax2.set_ylim(-0.07, 1.02)
    ax2.set_title("(b) Exact Optimal Accuracy vs. Thinking Budget")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.2, facecolor="white", framealpha=0.9, frameon=True)
    ax2.text(
        0.04, 0.57,
        "Informed self-finished:\n0% at T≤2000 · 14% at T=4000",
        transform=ax2.transAxes, fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffbeb", edgecolor="#fcd34d"),
    )

    fig.suptitle("Figure 2: Own-Trace Silent Prefix Cutoff vs. Informed Budget (36 Paired Tasks, qwen/qwen4-35b-a3b)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "q4_fig2_anytime_silent_vs_informed.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_tool(data: Dict[str, Any], out_dir: Path) -> None:
    suite, b1, b4 = data["suite"], data["b1"], data["b4"]
    groups = [
        ("n=10, k=4\n(C=210)", "q4_n10_k4_s2_"),
        ("n=12, k=4\n(C=495)", "q4_n12_k4_s2_"),
        ("n=14, k=5\n(C=2,002)", "q4_n14_k5_s2_"),
    ]
    paired_ids = sorted(rid.replace("_tool_cap12", "") for rid in b4 if rid.endswith("_tool_cap12"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1))
    x = np.arange(len(groups))
    w = 0.25

    nt_ex, c12_ex, unb_ex = [], [], []
    nt_tok, c12_tok, unb_tok = [], [], []
    c12_calls, unb_calls = [], []

    for _, pref in groups:
        ids = [i for i in paired_ids if i.startswith(pref)]
        r_nt = [b1[i] for i in ids]
        r_c12 = [b4[i + "_tool_cap12"] for i in ids]
        r_unb = [b4[i + "_tool_unbounded"] for i in ids]

        nt_ex.append(sum(r["metrics"]["exact_optimal"] for r in r_nt) / len(r_nt))
        c12_ex.append(sum(r["metrics"]["exact_optimal"] for r in r_c12) / len(r_c12))
        unb_ex.append(sum(r["metrics"]["exact_optimal"] for r in r_unb) / len(r_unb))

        nt_tok.append(sum((r.get("usage") or {}).get("completion_tokens", 0) for r in r_nt) / len(r_nt))
        c12_tok.append(sum((r.get("usage") or {}).get("completion_tokens", 0) for r in r_c12) / len(r_c12))
        unb_tok.append(sum((r.get("usage") or {}).get("completion_tokens", 0) for r in r_unb) / len(r_unb))

        c12_calls.append(sum(len(r.get("tool_calls") or []) for r in r_c12) / len(r_c12))
        unb_calls.append(sum(len(r.get("tool_calls") or []) for r in r_unb) / len(r_unb))

    ax1.bar(x - w, nt_ex, w, label="No-Tool (CoT only)", color="#10b981")
    ax1.bar(x, c12_ex, w, label="Exact Tool (cap = 12)", color="#f59e0b")
    ax1.bar(x + w, unb_ex, w, label="Exact Tool (unbounded)", color="#3b82f6")
    for xi, (a, b, c) in enumerate(zip(nt_ex, c12_ex, unb_ex)):
        ax1.text(xi - w, a + 0.025, f"{int(round(a*100))}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax1.text(xi, b + 0.025, f"{int(round(b*100))}%", ha="center", va="bottom", fontsize=8.5)
        ax1.text(xi + w, c + 0.025, f"{int(round(c*100))}%", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups])
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("Exact Optimal Accuracy")
    ax1.set_title("(a) Exact Accuracy: Tool Access Hurts on Larger C(n, k)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.3, facecolor="white", framealpha=0.9, frameon=True)

    # Panel (b): Mean tool calls used & pruning fraction alpha
    ax2.bar(x - w / 2, c12_calls, w, label="Tool cap=12 (mean calls)", color="#f59e0b")
    ax2.bar(x + w / 2, unb_calls, w, label="Tool unbounded (mean calls)", color="#3b82f6")
    Cs = [210, 495, 2002]
    for xi, (cc, uc, C) in enumerate(zip(c12_calls, unb_calls, Cs)):
        ax2.text(xi - w / 2, cc + 0.5, f"{cc:.1f}\n(α={cc/C:.3f})", ha="center", va="bottom", fontsize=7.8)
        ax2.text(xi + w / 2, uc + 0.5, f"{uc:.1f}\n(α={uc/C:.3f})", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([g[0] for g in groups])
    ax2.set_ylim(0, max(unb_calls) * 1.32)
    ax2.set_ylabel("Mean Tool Calls Used")
    ax2.set_title("(b) Tool Calls Used & Empirical Pruning Fraction α")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.3)

    fig.suptitle("Figure 3: Paired Tool Ablation on Exact Same 36 Tasks (steps_per_func = 2, qwen/qwen4-35b-a3b)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "q4_fig3_tool_ablation.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_greedy_diag(data: Dict[str, Any], out_dir: Path) -> None:
    suite, b5 = data["suite"], data["b5"]
    bins = [("0\n(greedy=opt)", [0]), ("1", [1]), ("2", [2]), ("3–4", [3, 4])]
    ex_vals, pct_vals, counts = [], [], []
    for _, ovs in bins:
        rs = [r for r in b5 if suite[r["id"]]["scoring_guide"]["exact_stats"]["num_greedy_overrides"] in ovs]
        counts.append(len(rs))
        ex_vals.append(sum(r["metrics"]["exact_optimal"] for r in rs) / len(rs))
        pct_vals.append(sum(r["metrics"]["percentile_rank"] for r in rs) / len(rs))

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    x = np.arange(len(bins))
    w = 0.34
    ax.bar(x - w / 2, ex_vals, w, label="Exact Optimal", color="#10b981")
    ax.bar(x + w / 2, pct_vals, w, label="Mean percentile_rank", color="#3b82f6")
    for xi, (e, p, n) in enumerate(zip(ex_vals, pct_vals, counts)):
        ax.text(xi - w / 2, e + 0.025, f"{int(round(e*100))}%", ha="center", va="bottom", fontsize=8.5)
        ax.text(xi + w / 2, p + 0.025, f"{p:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl}\n(n={n})" for (lbl, _), n in zip(bins, counts)], fontsize=9)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Score (0 to 1)")
    ax.set_title("Figure 4 (Appendix A): Unfiltered Random (n=10, k=4, s=2) vs. num_greedy_overrides")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5, facecolor="white", framealpha=0.9, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "q4_fig4_greedy_diagnostic.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _style()
    base = Path("/home/keenan/Dev/JSTR/results/qwen4_deep")
    out = Path("/home/keenan/Dev/JSTR/paper/figures")
    out.mkdir(parents=True, exist_ok=True)
    data = load_study(base)
    make_fig1_3knob(data, out)
    make_fig2_anytime(data, out)
    make_fig3_tool(data, out)
    make_fig4_greedy_diag(data, out)
    print("Generated 4 figures in", out)


if __name__ == "__main__":
    main()
