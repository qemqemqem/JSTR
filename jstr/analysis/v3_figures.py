"""Generate publication-ready Clean v3 Binary 2^n figures for deepseek/deepseek-v4.1-flash (DeepInfra fp8)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE = Path("results/v3_binary_v41_flash")
OUT = Path("paper/figures")


def make_v3_fig1(summary: Dict[str, Any], out: Path) -> None:
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel A: Block 1 Manual-Eval Cost Curve vs API Tool Call Costs
    b1 = summary["block1_manual_eval"]["by_s"]
    s_vals = [1, 2, 4, 6]
    ops = [b1[str(s)]["mean_ops"] for s in s_vals]
    meds = [b1[str(s)]["med_toks"] for s in s_vals]
    q25 = [b1[str(s)]["iqr"][0] for s in s_vals]
    q75 = [b1[str(s)]["iqr"][1] for s in s_vals]

    ax1.errorbar(
        ops,
        meds,
        yerr=[[m - l for m, l in zip(meds, q25)], [h - m for m, h in zip(meds, q75)]],
        fmt="o-",
        color="#1d4ed8",
        ecolor="#60a5fa",
        lw=2.3,
        ms=7,
        capsize=4,
        label="Manual LLM eval (median & IQR, 80/80 = 100% exact)",
        zorder=4,
    )
    offsets = {1: (-4, 14), 2: (-26, 8), 4: (-26, 8), 6: (-28, 6)}
    for x, y, s in zip(ops, meds, s_vals):
        ax1.annotate(
            f"s={s}\n({int(round(y))}t)",
            (x, y),
            xytext=offsets[s],
            textcoords="offset points",
            fontsize=8.0,
            color="#1e3a8a",
            fontweight="bold",
            ha="center",
        )

    # Overlay measured API tool call costs from Block 3 s=4
    b3s4 = summary["block3_budgeted_verbosity"]["s4"]["arms"]
    t_terse = b3s4["tool_terse"]["api_prompt_delta_per_call_med"]
    t_med = b3s4["tool_medium"]["api_prompt_delta_per_call_med"]
    t_verb = b3s4["tool_verbose"]["api_prompt_delta_per_call_med"]
    for val, lbl, col in [
        (t_terse, f"Terse tool (~{int(round(t_terse))} tok/call)", "#059669"),
        (t_med, f"Medium tool (~{int(round(t_med))} tok/call)", "#d97706"),
        (t_verb, f"Verbose tool (~{int(round(t_verb))} tok/call)", "#dc2626"),
    ]:
        ax1.axhline(val, ls="--", lw=1.4, color=col, alpha=0.85)
        ax1.text(97, val + 22, lbl, fontsize=7.6, color=col, ha="right", fontweight="bold")

    ax1.set_xlim(5, 101)
    ax1.set_ylim(0, 1950)
    ax1.set_xlabel("Mean executed AST ops per subset (eval_steps_per_input)", fontsize=9.3)
    ax1.set_ylabel("Tokens per single candidate evaluation", fontsize=9.3)
    ax1.set_title("A. Atomic Evaluation Cost: Manual LLM vs. Tool Verbosity", fontsize=10.2, fontweight="bold", pad=8)
    ax1.grid(alpha=0.25, ls=":")
    ax1.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white")

    # Panel B: Equivalent Manual Evals = med_toks / tokens_per_manual_eval(s) across 128x search space
    cells = summary["block2_grid"]["cells"]
    n_vals = [7, 8, 10, 12, 14]
    c_vals = [1 << n for n in n_vals]
    styles = [
        (1, "s = 1 (10–21 ops)", "#0f766e", "o"),
        (2, "s = 2 (20–40 ops)", "#2563eb", "s"),
        (4, "s = 4 (42–85 ops)", "#d97706", "^"),
        (6, "s = 6 (65–129 ops)", "#dc2626", "D"),
    ]
    for s, lbl, col, mk in styles:
        ys = [cells[f"n{n}_s{s}"]["equiv_manual_evals"] for n in n_vals]
        ax2.plot(c_vals, ys, marker=mk, color=col, lw=2.0, ms=6.2, label=lbl, alpha=0.9)

    # Reference line: 3.4 * n = 3.4 * log2(C)
    ref_x = np.array(c_vals, dtype=float)
    ref_y = 3.4 * np.log2(ref_x)
    ax2.plot(ref_x, ref_y, ls=":", lw=2.0, color="#111827", label="Linear-in-n guide: 3.4 · log₂(2ⁿ) = 3.4n")

    el = summary["block2_grid"]["elasticities_uncapped"]
    box_txt = (
        f"Uncapped Log-Log Fit (n={el['n']}/200, R²={el['r2']:.3f}):\n"
        f"• 2× Search Space (2ⁿ) → {el['mult_2x_C']:.2f}× tokens (b_C = {el['b_C']:+.3f})\n"
        f"• 2× Eval Depth (ops)  → {el['mult_2x_ops']:.2f}× tokens (b_ops = {el['b_ops']:+.3f})"
    )
    ax2.text(
        0.03,
        0.96,
        box_txt,
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(c_vals)
    ax2.set_xticklabels([f"2^{n}\n({1<<n:,})" for n in n_vals], fontsize=8.3)
    ax2.set_ylim(0, 82)
    ax2.set_xlabel("Binary search-space size 2ⁿ (128× range)", fontsize=9.3)
    ax2.set_ylabel("Implied manual evals (med_tokens / tokens_per_manual_eval)", fontsize=9.1)
    ax2.set_title("B. Search Effort Collapses Across Depth & Scales ~Linearly in n", fontsize=10.2, fontweight="bold", pad=8)
    ax2.grid(alpha=0.25, ls=":")
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", ncol=1)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out / "v3_fig1_manual_eval_and_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_v3_fig2(summary: Dict[str, Any], out: Path) -> None:
    plt.rcParams.update({"font.size": 9.2})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6))

    cells = summary["block2_grid"]["cells"]
    n_vals = [7, 8, 10, 12, 14]
    s_vals = [1, 2, 4, 6]

    tok_mat = np.zeros((len(n_vals), len(s_vals)))
    ex_mat = np.zeros((len(n_vals), len(s_vals)))
    eq_mat = np.zeros((len(n_vals), len(s_vals)))
    for i, n in enumerate(n_vals):
        for j, s in enumerate(s_vals):
            c = cells[f"n{n}_s{s}"]
            tok_mat[i, j] = c["med_toks"] / 1000.0
            ex_mat[i, j] = c["exact"] * 100.0
            eq_mat[i, j] = c["equiv_manual_evals"]

    # Panel A: Median thinking tokens (k) + exact accuracy
    im1 = ax1.imshow(tok_mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=62)
    for i in range(len(n_vals)):
        for j in range(len(s_vals)):
            col = "white" if tok_mat[i, j] > 36 else "#111827"
            ax1.text(
                j,
                i,
                f"{tok_mat[i, j]:.1f}k\n({ex_mat[i, j]:.0f}% ex)",
                ha="center",
                va="center",
                fontsize=8.3,
                fontweight="bold",
                color=col,
            )
    ax1.set_xticks(range(len(s_vals)))
    ax1.set_xticklabels([f"s = {s}" for s in s_vals], fontsize=9.0)
    ax1.set_yticks(range(len(n_vals)))
    ax1.set_yticklabels([f"n={n} (2^{n}={1<<n:,})" for n in n_vals], fontsize=8.6)
    ax1.set_xlabel("Function depth (steps_per_func)", fontsize=9.3)
    ax1.set_title("A. Median Thinking Tokens & Exact Accuracy (192/200 = 96%)", fontsize=10.0, fontweight="bold", pad=8)
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label("Median tokens (thousands)", fontsize=8.4)

    # Panel B: Equivalent Manual Evals (med_toks / tokens_per_manual_eval(s))
    im2 = ax2.imshow(eq_mat, cmap="Blues", aspect="auto", vmin=10, vmax=70)
    for i in range(len(n_vals)):
        for j in range(len(s_vals)):
            col = "white" if eq_mat[i, j] > 46 else "#111827"
            ax2.text(
                j,
                i,
                f"{eq_mat[i, j]:.1f}×\n(α={eq_mat[i, j]/(1<<n_vals[i])*100:.2f}%)",
                ha="center",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color=col,
            )
    ax2.set_xticks(range(len(s_vals)))
    ax2.set_xticklabels([f"s = {s}" for s in s_vals], fontsize=9.0)
    ax2.set_yticks(range(len(n_vals)))
    ax2.set_yticklabels([f"n={n} (2^{n}={1<<n:,})" for n in n_vals], fontsize=8.6)
    ax2.set_xlabel("Function depth (steps_per_func)", fontsize=9.3)
    ax2.set_title("B. Equivalent Manual Evals & Implied Pruning Fraction α", fontsize=10.0, fontweight="bold", pad=8)
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label("Equivalent manual evals", fontsize=8.4)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out / "v3_fig2_20cell_grid.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_v3_fig3(summary: Dict[str, Any], out: Path) -> None:
    plt.rcParams.update({"font.size": 8.9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.8), gridspec_kw={"width_ratios": [1.05, 1.15, 0.95]})

    arms = ["notool", "tool_terse", "tool_medium", "tool_verbose"]
    x_labels = ["No-Tool\n(0 calls)", "Tool\nTerse", "Tool\nMedium", "Tool\nVerbose"]
    colors = ["#475569", "#10b981", "#f59e0b", "#ef4444"]
    x = np.arange(len(arms))

    # Panel A: s=2, B=8,000 (n=80 paired tasks)
    b3s2 = summary["block3_budgeted_verbosity"]["s2"]["arms"]
    p_s2 = summary["block3_budgeted_verbosity"]["s2"]["paired"]
    vals_s2 = [b3s2[a]["exact_rate"] * 100 for a in arms]
    bars1 = ax1.bar(x, vals_s2, color=colors, width=0.62, edgecolor="#1e293b", lw=0.7)
    for xi, a, v in zip(x, arms, vals_s2):
        mc = b3s2[a]["mean_calls"]
        z = b3s2[a]["zero_calls"]
        sub = f"\n({mc:.1f}c)" if a != "notool" else ""
        ax1.text(xi, v + 2.0, f"{v:.1f}%{sub}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.annotate(
        f"Tool-template boost:\n+15 to +17.5 pp\n(p={p_s2['notool_vs_tool_verbose']['p_mcnemar']:.4f}, 91% zero-call)",
        xy=(3, vals_s2[3] + 10),
        xytext=(1.65, 84),
        fontsize=7.6,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=8.3)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Exact-optimal accuracy (%)", fontsize=9.2)
    ax1.set_title("A. Shallow Depth (s=2, B=8k, n=80 pairs)", fontsize=10.0, fontweight="bold", pad=8)
    ax1.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: s=4, B=12,000 (n=40 paired tasks) — stacked active wins vs tool-declined wins!
    b3s4 = summary["block3_budgeted_verbosity"]["s4"]["arms"]
    p_s4 = summary["block3_budgeted_verbosity"]["s4"]["paired"]
    n4 = 40
    active_wins_pct = []
    declined_wins_pct = []
    for a in arms:
        d = b3s4[a]
        if a == "notool":
            active_wins_pct.append(0.0)
            declined_wins_pct.append(d["exact_rate"] * 100)
        else:
            act_w = (d["active_exact"] or 0.0) * d["active_n"] / n4 * 100
            dec_w = (d["zero_exact"] or 0.0) * d["zero_calls"] / n4 * 100
            active_wins_pct.append(act_w)
            declined_wins_pct.append(dec_w)

    ax2.bar(x, active_wins_pct, color="#2563eb", width=0.62, edgecolor="#1e293b", lw=0.7, label="Solved while calling tool (calls ≥ 1)")
    ax2.bar(
        x,
        declined_wins_pct,
        bottom=active_wins_pct,
        color="#94a3b8",
        width=0.62,
        edgecolor="#1e293b",
        lw=0.7,
        label="Solved without calling tool (calls = 0)",
    )
    totals4 = [a + d for a, d in zip(active_wins_pct, declined_wins_pct)]
    for xi, a, tot in zip(x, arms, totals4):
        d = b3s4[a]
        note = ""
        if a == "tool_medium":
            note = "\n(0/24 active!)"
        elif a == "tool_verbose":
            note = "\n(0/9 active!)"
        elif a == "tool_terse":
            note = f"\n({d['mean_calls']:.0f}c avg)"
        ax2.text(
            xi,
            tot + 1.3,
            f"{tot:.1f}%{note}",
            ha="center",
            va="bottom",
            fontsize=7.9,
            fontweight="bold",
            color="#b91c1c" if a == "tool_medium" else "#111827",
        )
    # Significance bracket between No-Tool and Medium
    ax2.plot([0, 0, 2, 2], [39.5, 42.0, 42.0, 23.0], color="#b91c1c", lw=1.2)
    ax2.text(1.0, 42.8, f"Mid-Price Tool Trap: −20.0 pp (p={p_s4['notool_vs_tool_medium']['p_mcnemar']:.3f})", ha="center", va="bottom", fontsize=7.6, color="#b91c1c", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=8.3)
    ax2.set_ylim(0, 52)
    ax2.set_ylabel("Exact-optimal accuracy (%)", fontsize=9.2)
    ax2.set_title("B. Deep Depth (s=4, B=12k, n=40): U-Shaped Tool Trap", fontsize=10.0, fontweight="bold", pad=8)
    ax2.grid(axis="y", alpha=0.25, ls=":")
    ax2.legend(loc="upper right", fontsize=7.3, frameon=True, facecolor="white")

    # Panel C: Rational Demand Decay — Mean calls vs API tokens/call
    cost_s4 = [
        b3s4["tool_terse"]["api_prompt_delta_per_call_med"],
        b3s4["tool_medium"]["api_prompt_delta_per_call_med"],
        b3s4["tool_verbose"]["api_prompt_delta_per_call_med"],
    ]
    calls_s4 = [b3s4[a]["mean_calls"] for a in arms[1:]]
    cost_s2 = [
        b3s2["tool_terse"]["api_prompt_delta_per_call_med"],
        b3s2["tool_medium"]["api_prompt_delta_per_call_med"],
        b3s2["tool_verbose"]["api_prompt_delta_per_call_med"],
    ]
    calls_s2 = [b3s2[a]["mean_calls"] for a in arms[1:]]

    ax3.plot(cost_s4, calls_s4, "o-", color="#dc2626", lw=2.3, ms=7, label="s = 4 (B = 12k)")
    ax3.plot(cost_s2, calls_s2, "s--", color="#2563eb", lw=2.0, ms=6.5, label="s = 2 (B = 8k)")
    for cx, cy, tag in zip(cost_s4, calls_s4, ["Terse", "Medium", "Verbose"]):
        ax3.annotate(f"{tag}\n({cy:.1f}c)", (cx, cy), xytext=(6, 5), textcoords="offset points", fontsize=7.8, color="#991b1b", fontweight="bold")

    ax3.set_xlim(0, 1520)
    ax3.set_ylim(-4, 86)
    ax3.set_xlabel("Measured API tokens per tool call", fontsize=9.1)
    ax3.set_ylabel("Mean tool calls made per task", fontsize=9.1)
    ax3.set_title("C. Price Elasticity of Tool Demand", fontsize=10.0, fontweight="bold", pad=8)
    ax3.grid(alpha=0.25, ls=":")
    ax3.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=2.1)
    fig.savefig(out / "v3_fig3_tool_verbosity_valley.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_v3_fig4(summary: Dict[str, Any], out: Path) -> None:
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4))

    # Panel A: Block 4 Feasible (n=7) vs Infeasible (n=12)
    b4 = summary["block4_feasible_vs_infeasible"]
    x = np.arange(2)
    w = 0.34
    nt = [b4["n7"]["notool"]["exact_rate"] * 100, b4["n12"]["notool"]["exact_rate"] * 100]
    tl = [b4["n7"]["tool_terse"]["exact_rate"] * 100, b4["n12"]["tool_terse"]["exact_rate"] * 100]
    ax1.bar(x - w / 2, nt, width=w, color="#475569", edgecolor="#1e293b", lw=0.7, label="No-Tool (B = 8,000)")
    ax1.bar(x + w / 2, tl, width=w, color="#10b981", edgecolor="#1e293b", lw=0.7, label="Tool Terse (B = 8,000)")
    for xi, v in zip(x - w / 2, nt):
        ax1.text(xi, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    tl_notes = [
        f"{tl[0]:.1f}%\n(α=9.5%, 12.1c)",
        f"{tl[1]:.1f}%\n(α=0.22%, 9.1c)",
    ]
    for xi, v, txt in zip(x + w / 2, tl, tl_notes):
        ax1.text(xi, v + 2.0, txt, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#065f46")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Feasible: n = 7\n(2⁷ = 128 ≤ ~177 calls)", "Infeasible: n = 12\n(2¹² = 4,096 ≫ ~177 calls)"], fontsize=8.8)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Exact-optimal accuracy (%)", fontsize=9.3)
    ax1.set_title("A. Explicit Feasibility Control (n=30 pairs/regime)", fontsize=10.1, fontweight="bold", pad=8)
    ax1.grid(axis="y", alpha=0.25, ls=":")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    # Panel B: Block 5 Unfiltered Binary Greedy Diagnostic (n=80)
    b5 = summary["block5_greedy"]["by_override"]
    keys = sorted(b5.keys(), key=int)
    lbls = [f"ov = {k}{'+' if k=='3' else ''}\n(n={b5[k]['n']})" for k in keys]
    exs = [b5[k]["exact"] * 100 for k in keys]
    xb = np.arange(len(keys))
    ax2.bar(xb, exs, width=0.52, color="#2563eb", edgecolor="#1e293b", lw=0.7)
    for xi, v in zip(xb, exs):
        ax2.text(xi, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1e3a8a")
    ax2.text(
        0.5,
        0.18,
        "79/80 exact (98.8%)\n0.0% greedy match on errors",
        transform=ax2.transAxes,
        ha="center",
        va="center",
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#eff6ff", edgecolor="#93c5fd"),
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(lbls, fontsize=8.8)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Exact-optimal accuracy (%)", fontsize=9.3)
    ax2.set_title("B. Unfiltered Binary Greedy Diagnostic (n=10, s=2, N=80)", fontsize=10.1, fontweight="bold", pad=8)
    ax2.grid(axis="y", alpha=0.25, ls=":")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out / "v3_fig4_feasible_and_greedy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((BASE / "v3_analysis_summary.json").read_text())
    make_v3_fig1(summary, OUT)
    make_v3_fig2(summary, OUT)
    make_v3_fig3(summary, OUT)
    make_v3_fig4(summary, OUT)
    for fn in [
        "v3_fig1_manual_eval_and_scaling.png",
        "v3_fig2_20cell_grid.png",
        "v3_fig3_tool_verbosity_valley.png",
        "v3_fig4_feasible_and_greedy.png",
    ]:
        print("Wrote", OUT / fn)


if __name__ == "__main__":
    main()
