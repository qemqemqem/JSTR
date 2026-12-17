"""Generate redesigned, jargon-free v3 Binary 2^n paper figures for deepseek/deepseek-v4.1-flash (DeepInfra fp8).

Figures produced in paper/figures/:
  - v3_fig1_task_and_protocol.png         (Section 2: Task schematic & budgeted-tool token split)
  - v3_fig2_raw_scaling_slopes.png        (Section 3: Raw log-log slopes: Eval Depth vs Search Space)
  - v3_fig3_single_eval_and_efficiency.png(Section 3: Single-eval token cost, equivalent evals, & random-search speedup)
  - v3_fig4_20cell_heatmaps.png           (Section 3: 20-cell raw tokens vs equivalent manual evals)
  - v3_fig5_mid_price_tool_trap.png       (Section 4: s=4 U-shaped accuracy, demand curve, & budget anatomy)
  - v3_fig6_budget_checks.png             (Section 4: s=2 tool-schema mode shift & n=7 vs n=12 feasibility)
  - v3_figA1_greedy.png                   (Appendix A: Unfiltered binary greedy-override check)
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

BASE = Path("results/v3_binary_v41_flash")
OUT = Path("paper/figures")


def _load_jsonl(fn: str) -> List[Dict[str, Any]]:
    rows = [json.loads(l) for l in (BASE / fn).read_text().splitlines() if l.strip()]
    by_id: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        if not r.get("error"):
            by_id[r["id"]] = r
    return list(by_id.values())


def make_fig1_task_and_protocol(out: Path) -> None:
    """Section 2 visual: n=6 Python functions with ON/OFF toggles, greyed OFF cards, and zero-crossing top-to-bottom (x, state) flow."""
    plt.rcParams.update({"font.size": 9.0})
    fig, ax = plt.subplots(figsize=(11.8, 7.8))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(-0.45, 9.75)
    ax.axis("off")

    ax.text(
        6.1, 9.52,
        "Binary 2ⁿ Subset Selection (n = 6 example, 2⁶ = 64 subsets): Pick S = {f1, f3, f5}",
        ha="center", va="center", fontsize=11.4, fontweight="bold", color="#0f172a",
    )

    # Column headers
    ax.text(0.85, 8.88, "Toggle", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#475569")
    ax.text(9.75, 8.88, "Live (x, state) Flow", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#475569")

    # Initial state pill directly above f1
    card_x, card_w = 1.60, 5.55
    card_cx = card_x + card_w / 2
    flow_x = 9.75
    init_pill = patches.FancyBboxPatch(
        (card_cx - 2.35, 8.55), 4.70, 0.56, boxstyle="round,pad=0.06,rounding_size=0.18",
        facecolor="#e0f2fe", edgecolor="#0284c7", lw=1.6,
    )
    ax.add_patch(init_pill)
    ax.text(
        card_cx, 8.83,
        "Start:  x = 1,  state = {'a': 1, 'p': False}",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color="#0c4a6e", family="monospace",
    )

    # Real verified seed=104 n=6 functions
    items = [
        ("f1", True,  'def f1(x, state):\n    state["a"] = state["a"] + 4\n    return (x, state)'),
        ("f2", False, 'def f2(x, state):\n    if state["p"]: x = x + 6\n    return (x, state)'),
        ("f3", True,  'def f3(x, state):\n    if state["a"] >= 5: x = x + state["a"] * 2\n    else: state["p"] = True\n    return (x, state)'),
        ("f4", False, 'def f4(x, state):\n    state["a"] = state["a"] + 2\n    return (x, state)'),
        ("f5", True,  'def f5(x, state):\n    if x % 2 == 1: x = x + state["a"]\n    return (x, state)'),
        ("f6", False, 'def f6(x, state):\n    if x % 3 == 2: x = x + 7\n    return (x, state)'),
    ]

    ys = [7.46, 6.20, 4.86, 3.52, 2.26, 1.00]
    heights = [0.96, 0.88, 1.12, 0.88, 0.96, 0.88]

    def draw_toggle(ax, cx, cy, is_on):
        tw, th = 0.88, 0.40
        pill = patches.FancyBboxPatch(
            (cx - tw / 2, cy - th / 2), tw, th,
            boxstyle="round,pad=0.02,rounding_size=0.20",
            facecolor="#10b981" if is_on else "#cbd5e1",
            edgecolor="#047857" if is_on else "#94a3b8",
            lw=1.3,
        )
        ax.add_patch(pill)
        knob_x = (cx + tw / 2 - 0.20) if is_on else (cx - tw / 2 + 0.20)
        ax.add_patch(patches.Circle((knob_x, cy), 0.155, facecolor="white", edgecolor="#475569", lw=0.8, zorder=5))
        lbl = "ON" if is_on else "OFF"
        lbl_x = (cx - 0.14) if is_on else (cx + 0.14)
        ax.text(lbl_x, cy, lbl, ha="center", va="center", fontsize=7.0, fontweight="bold",
                color="white" if is_on else "#475569", zorder=6)

    for (fname, is_on, code), yc, h in zip(items, ys, heights):
        draw_toggle(ax, 0.85, yc, is_on)
        card = patches.FancyBboxPatch(
            (card_x, yc - h / 2), card_w, h,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor="#f0fdf4" if is_on else "#f1f5f9",
            edgecolor="#10b981" if is_on else "#cbd5e1",
            lw=1.7 if is_on else 1.0,
            alpha=1.0 if is_on else 0.72,
        )
        ax.add_patch(card)
        ax.text(
            card_x + 0.18, yc, code,
            ha="left", va="center", fontsize=7.5, family="monospace",
            color="#0f172a" if is_on else "#94a3b8",
            linespacing=1.30,
        )
        if not is_on:
            ax.text(
                card_x + card_w - 0.14, yc + h / 2 - 0.16, "SKIPPED",
                ha="right", va="top", fontsize=6.8, fontweight="bold", color="#94a3b8",
            )

    # State-transition pills placed cleanly in the right lane AT THE SKIPPED ROWS (zero overlap!)
    state_pills = [
        (ys[1], "After f1:  x = 1, a = 5, p = False", "primes a >= 5"),
        (ys[3], "After f3:  x = 11, a = 5, p = False", "a >= 5 fires (+10)"),
        (ys[5], "After f5:  x = 16, a = 5, p = False", "x = 11 is odd (+5)"),
    ]
    pill_w, pill_h = 4.20, 0.76
    for py, main_txt, sub_txt in state_pills:
        st_box = patches.FancyBboxPatch(
            (flow_x - pill_w / 2, py - pill_h / 2), pill_w, pill_h,
            boxstyle="round,pad=0.05,rounding_size=0.15",
            facecolor="#ffffff", edgecolor="#059669", lw=1.5,
        )
        ax.add_patch(st_box)
        ax.text(flow_x, py + 0.13, main_txt, ha="center", va="center",
                fontsize=7.6, fontweight="bold", color="#065f46", family="monospace")
        ax.text(flow_x, py - 0.16, sub_txt, ha="center", va="center",
                fontsize=7.4, style="italic", color="#475569")

    card_right = card_x + card_w + 0.06
    # 1. Start pill straight down into top of f1
    ax.annotate(
        "", xy=(card_cx, ys[0] + heights[0] / 2 + 0.06), xytext=(card_cx, 8.51),
        arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#0284c7"),
    )
    # 2. f1 right -> down into State1 (bypassing f2) -> left into f3 right
    ax.annotate(
        "", xy=(flow_x, ys[1] + pill_h / 2 + 0.05), xytext=(card_right, ys[0]),
        arrowprops=dict(arrowstyle="-|>", lw=2.1, color="#059669", connectionstyle="angle,angleA=0,angleB=90,rad=10"),
    )
    ax.annotate(
        "", xy=(card_right, ys[2] + 0.15), xytext=(flow_x, ys[1] - pill_h / 2 - 0.05),
        arrowprops=dict(arrowstyle="-|>", lw=2.1, color="#059669", connectionstyle="angle,angleA=-90,angleB=0,rad=10"),
    )
    # 3. f3 right -> down into State2 (bypassing f4) -> left into f5 right
    ax.annotate(
        "", xy=(flow_x, ys[3] + pill_h / 2 + 0.05), xytext=(card_right, ys[2] - 0.15),
        arrowprops=dict(arrowstyle="-|>", lw=2.1, color="#059669", connectionstyle="angle,angleA=0,angleB=90,rad=10"),
    )
    ax.annotate(
        "", xy=(card_right, ys[4] + 0.15), xytext=(flow_x, ys[3] - pill_h / 2 - 0.05),
        arrowprops=dict(arrowstyle="-|>", lw=2.1, color="#059669", connectionstyle="angle,angleA=-90,angleB=0,rad=10"),
    )
    # 4. f5 right -> down into State3 (bypassing f6) -> straight down into Final Score pill
    ax.annotate(
        "", xy=(flow_x, ys[5] + pill_h / 2 + 0.05), xytext=(card_right, ys[4] - 0.15),
        arrowprops=dict(arrowstyle="-|>", lw=2.1, color="#059669", connectionstyle="angle,angleA=0,angleB=90,rad=10"),
    )

    final_pill = patches.FancyBboxPatch(
        (flow_x - pill_w / 2, -0.32), pill_w, 0.68, boxstyle="round,pad=0.06,rounding_size=0.18",
        facecolor="#dcfce7", edgecolor="#15803d", lw=1.8,
    )
    ax.add_patch(final_pill)
    ax.text(
        flow_x, 0.02,
        "Final score = x − len(S) = 16 − 3 = 13",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color="#14532d", family="monospace",
    )
    ax.annotate(
        "", xy=(flow_x, 0.42), xytext=(flow_x, ys[5] - pill_h / 2 - 0.05),
        arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#15803d"),
    )

    ax.text(
        card_x, 0.02,
        "Two orthogonal knobs:  pool size n (2ⁿ subsets)  &  function depth s (statements per function).",
        ha="left", va="center", fontsize=8.0, color="#475569", style="italic",
    )

    fig.tight_layout()
    fig.savefig(out / "v3_fig1_task_and_protocol.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_raw_scaling_slopes(summary: Dict[str, Any], out: Path) -> None:
    """2-panel raw log-log scatter on the two orthogonal manipulated knobs: steps_per_func (s) vs search space (2^n)."""
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))

    b2 = _load_jsonl("block2_unconstrained_grid.jsonl")
    unc = [r for r in b2 if not r["hit_token_cap"] and r["usage"]["completion_tokens"] > 0]

    # Direct orthogonal OLS fit: log(tokens) = b0 + b_C * log(2^n) + b_s * log(steps_per_func)
    lc = np.array([np.log(r["scoring_guide_summary"]["exact_stats"]["num_subsets"]) for r in unc])
    ls = np.array([np.log(r["scoring_guide_summary"]["steps_per_func"]) for r in unc])
    lt = np.array([np.log(r["usage"]["completion_tokens"]) for r in unc])
    X = np.column_stack([np.ones(len(lt)), lc, ls])
    beta, *_ = np.linalg.lstsq(X, lt, rcond=None)
    b0, b_c, b_s = float(beta[0]), float(beta[1]), float(beta[2])
    m_c, m_s = 2.0 ** b_c, 2.0 ** b_s

    n_colors = {7: "#0f766e", 8: "#2563eb", 10: "#7c3aed", 12: "#d97706", 14: "#dc2626"}
    s_colors = {1: "#0f766e", 2: "#2563eb", 4: "#d97706", 6: "#dc2626"}
    rng = np.random.default_rng(42)

    # Panel A: Thinking tokens vs Function Depth (steps_per_func = 1, 2, 4, 6), colored by n
    for n_val, col in n_colors.items():
        rs = [r for r in unc if r["scoring_guide_summary"]["num_items"] == n_val]
        xs = np.array([r["scoring_guide_summary"]["steps_per_func"] for r in rs], dtype=float)
        xs_jit = xs * (1.0 + rng.uniform(-0.07, 0.07, size=len(xs)))
        ys = [r["usage"]["completion_tokens"] for r in rs]
        ax1.scatter(xs_jit, ys, color=col, alpha=0.65, s=30, label=f"n={n_val} (2^{n_val}={1<<n_val:,})", edgecolors="none")

    gmean_c = np.exp(np.mean(lc))
    s_grid = np.geomspace(0.88, 6.8, 80)
    y_fit_s = np.exp(b0 + b_c * np.log(gmean_c) + b_s * np.log(s_grid))
    ax1.plot(s_grid, y_fit_s, color="#111827", lw=2.5, ls="-", label=f"Fitted slope b_s = {b_s:+.3f} (2× depth → {m_s:.2f}×)")

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks([1, 2, 4, 6])
    ax1.set_xticklabels(["1", "2", "4", "6"], fontsize=9.0)
    ax1.set_yticks([2000, 5000, 10000, 20000, 40000, 65000])
    ax1.set_yticklabels(["2k", "5k", "10k", "20k", "40k", "65k"])
    ax1.set_ylim(1800, 80000)
    ax1.set_xlabel("Function depth (statements per function, s)", fontsize=9.3)
    ax1.set_ylabel("Thinking tokens spent (log scale)", fontsize=9.3)
    ax1.set_title(f"A. Tokens Scale ~Linearly with Depth ({m_s:.2f}× per 2× depth)", fontsize=10.0, fontweight="bold", pad=8)
    ax1.grid(alpha=0.25, ls=":")
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white")

    # Panel B: Thinking tokens vs Search-Space Size 2^n, colored by s
    for s_val, col in s_colors.items():
        rs = [r for r in unc if r["scoring_guide_summary"]["steps_per_func"] == s_val]
        xs = np.array([r["scoring_guide_summary"]["exact_stats"]["num_subsets"] for r in rs], dtype=float)
        xs_jit = xs * (1.0 + rng.uniform(-0.08, 0.08, size=len(xs)))
        ys = [r["usage"]["completion_tokens"] for r in rs]
        ax2.scatter(xs_jit, ys, color=col, alpha=0.65, s=30, label=f"depth s = {s_val}", edgecolors="none")

    gmean_s = np.exp(np.mean(ls))
    c_grid = np.geomspace(110, 19000, 80)
    y_fit_c = np.exp(b0 + b_c * np.log(c_grid) + b_s * np.log(gmean_s))
    ax2.plot(c_grid, y_fit_c, color="#111827", lw=2.5, ls="-", label=f"Fitted slope b_C = {b_c:+.3f} (2× space → {m_c:.2f}×)")

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    c_ticks = [128, 256, 1024, 4096, 16384]
    ax2.set_xticks(c_ticks)
    ax2.set_xticklabels([f"2^{int(np.log2(c))}\n({c:,})" for c in c_ticks], fontsize=8.3)
    ax2.set_yticks([2000, 5000, 10000, 20000, 40000, 65000])
    ax2.set_yticklabels(["2k", "5k", "10k", "20k", "40k", "65k"])
    ax2.set_ylim(1800, 80000)
    ax2.set_xlabel("Binary search-space size 2ⁿ (128× range)", fontsize=9.3)
    ax2.set_ylabel("Thinking tokens spent (log scale)", fontsize=9.3)
    ax2.set_title(f"B. Tokens Grow Gently Across 128× Search Space ({m_c:.2f}× per 2× C)", fontsize=10.0, fontweight="bold", pad=8)
    ax2.grid(alpha=0.25, ls=":")
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out / "v3_fig2_raw_scaling_slopes.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_single_eval_and_efficiency(summary: Dict[str, Any], out: Path) -> None:
    """2-panel figure: (A) single-eval manual cost vs depth s + (B) equivalent evals & speedup over random search."""
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8), gridspec_kw={"width_ratios": [0.95, 1.15]})

    # Panel A: Block 1 Manual-Eval Cost vs Function Depth s (statements per function)
    b1 = summary["block1_manual_eval"]["by_s"]
    s_vals = [1, 2, 4, 6]
    meds = [b1[str(s)]["med_toks"] for s in s_vals]
    q25 = [b1[str(s)]["iqr"][0] for s in s_vals]
    q75 = [b1[str(s)]["iqr"][1] for s in s_vals]

    ax1.errorbar(
        s_vals,
        meds,
        yerr=[[m - l for m, l in zip(meds, q25)], [h - m for m, h in zip(meds, q75)]],
        fmt="o-",
        color="#1d4ed8",
        ecolor="#60a5fa",
        lw=2.4,
        ms=7.2,
        capsize=4,
        label="Single manual eval (median & IQR; 80/80 right)",
    )
    x_line = np.linspace(0.7, 6.3, 50)
    ax1.plot(x_line, 224.0 * x_line, ls="--", lw=1.6, color="#64748b", label="Linear fit: ~224 tokens per unit of s (one subset)")

    offsets = {1: (10, -24), 2: (-28, 12), 4: (-32, 12), 6: (-36, 8)}
    for x, y, s in zip(s_vals, meds, s_vals):
        ax1.annotate(
            f"s={s}\n({int(round(y))} toks)",
            (x, y),
            xytext=offsets[s],
            textcoords="offset points",
            fontsize=8.0,
            color="#1e3a8a",
            fontweight="bold",
            ha="center",
        )
    ax1.set_xlim(0.4, 6.6)
    ax1.set_xticks(s_vals)
    ax1.set_xticklabels(["1", "2", "4", "6"], fontsize=9.0)
    ax1.set_ylim(0, 1950)
    ax1.set_xlabel("Function depth (statements per function, s)", fontsize=9.3)
    ax1.set_ylabel("Tokens for 1 manual subset evaluation", fontsize=9.3)
    ax1.set_title("A. Cost of 1 Manual Evaluation (No Search, 80/80 Correct)", fontsize=10.1, fontweight="bold", pad=8)
    ax1.grid(alpha=0.25, ls=":")
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")

    # Panel B: Equivalent manual evaluations vs 2^n + Speedup over random-order search
    cells = summary["block2_grid"]["cells"]
    b2 = _load_jsonl("block2_unconstrained_grid.jsonl")
    b1_med = {int(k): v["med_toks"] for k, v in b1.items()}
    n_vals = [7, 8, 10, 12, 14]
    c_vals = [1 << n for n in n_vals]

    styles = [
        (1, "s = 1", "#0f766e", "o"),
        (2, "s = 2", "#2563eb", "s"),
        (4, "s = 4", "#d97706", "^"),
        (6, "s = 6", "#dc2626", "D"),
    ]
    for s, lbl, col, mk in styles:
        ys = [cells[f"n{n}_s{s}"]["equiv_manual_evals"] for n in n_vals]
        ax2.plot(c_vals, ys, marker=mk, color=col, lw=2.0, ms=6.0, label=lbl, alpha=0.9)

    ref_x = np.array(c_vals, dtype=float)
    ax2.plot(ref_x, 3.4 * np.log2(ref_x), ls=":", lw=2.0, color="#111827", label="Linear-in-n guide (3.4 · n)")

    # Compute exact median speedup over random-order search at each n
    speedups = {}
    for n in n_vals:
        N = 1 << n
        sps = []
        for r in b2:
            if r["scoring_guide_summary"]["num_items"] != n:
                continue
            s = int(r["scoring_guide_summary"]["steps_per_func"])
            pct = float(r["metrics"]["percentile_rank"])
            rank = max(1, int(round(N * (1.0 - pct))) + 1)
            rand_eq = (N + 1.0) / (rank + 1.0)
            man_eq = r["usage"]["completion_tokens"] / b1_med[s]
            sps.append(rand_eq / max(1e-6, man_eq))
        speedups[n] = statistics.median(sps)

    # Annotate speedup over random-order search cleanly along top
    ax2.text(
        0.03,
        0.96,
        f"Speedup vs. random-order search (expected draws to hit same rank):\n"
        f"  n=7: {speedups[7]:.1f}×  ·  n=10: {speedups[10]:.0f}×  ·  n=12: {speedups[12]:.0f}×  ·  n=14: {speedups[14]:.0f}× faster",
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(c_vals)
    ax2.set_xticklabels([f"2^{n}\n({1<<n:,})" for n in n_vals], fontsize=8.3)
    ax2.set_ylim(0, 82)
    ax2.set_xlabel("Binary search-space size 2ⁿ (128× range)", fontsize=9.3)
    ax2.set_ylabel("Search tokens ÷ 1-eval cost (equivalent manual evals)", fontsize=9.0)
    ax2.set_title("B. Search Cost in Equivalent Manual Evaluations (Speedup vs. Random)", fontsize=10.1, fontweight="bold", pad=8)
    ax2.grid(alpha=0.25, ls=":")
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", ncol=2)

    fig.tight_layout(w_pad=2.3)
    fig.savefig(out / "v3_fig3_single_eval_and_efficiency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_20cell_heatmaps(summary: Dict[str, Any], out: Path) -> None:
    """20-cell heatmaps showing raw tokens (horizontal gradient) vs equivalent manual evals (vertical gradient)."""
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

    im1 = ax1.imshow(tok_mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=62)
    for i in range(len(n_vals)):
        for j in range(len(s_vals)):
            col = "white" if tok_mat[i, j] > 36 else "#111827"
            ax1.text(
                j, i, f"{tok_mat[i, j]:.1f}k\n({ex_mat[i, j]:.0f}% best)",
                ha="center", va="center", fontsize=8.2, fontweight="bold", color=col,
            )
    ax1.set_xticks(range(len(s_vals)))
    ax1.set_xticklabels([f"s = {s}" for s in s_vals], fontsize=9.0)
    ax1.set_yticks(range(len(n_vals)))
    ax1.set_yticklabels([f"n={n} (2^{n}={1<<n:,})" for n in n_vals], fontsize=8.6)
    ax1.set_xlabel("Function depth (steps_per_func)", fontsize=9.3)
    ax1.set_title("A. Raw Median Tokens & Optimal-Subset Rate (192/200 = 96%)", fontsize=9.8, fontweight="bold", pad=8)
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label("Median thinking tokens (thousands)", fontsize=8.4)

    im2 = ax2.imshow(eq_mat, cmap="Blues", aspect="auto", vmin=10, vmax=70)
    for i in range(len(n_vals)):
        for j in range(len(s_vals)):
            col = "white" if eq_mat[i, j] > 46 else "#111827"
            ax2.text(
                j, i, f"{eq_mat[i, j]:.1f} evals\n({eq_mat[i, j]/(1<<n_vals[i])*100:.2f}% of 2ⁿ)",
                ha="center", va="center", fontsize=7.6, fontweight="bold", color=col,
            )
    ax2.set_xticks(range(len(s_vals)))
    ax2.set_xticklabels([f"s = {s}" for s in s_vals], fontsize=9.0)
    ax2.set_yticks(range(len(n_vals)))
    ax2.set_yticklabels([f"n={n} (2^{n}={1<<n:,})" for n in n_vals], fontsize=8.6)
    ax2.set_xlabel("Function depth (steps_per_func)", fontsize=9.3)
    ax2.set_title("B. Equivalent Manual Evals (Color Rotates 90°: Flat Across Depth!)", fontsize=9.8, fontweight="bold", pad=8)
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label("Equivalent manual evaluations", fontsize=8.4)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(out / "v3_fig4_20cell_heatmaps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig5_mid_price_tool_trap(summary: Dict[str, Any], out: Path) -> None:
    """Focused 3-panel figure on Block 3 s=4, B=12,000: (A) U-shaped valley, (B) demand curve vs manual cost, (C) budget anatomy."""
    plt.rcParams.update({"font.size": 8.9, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 4.8), gridspec_kw={"width_ratios": [1.15, 1.0, 1.05]})

    arms = ["notool", "tool_terse", "tool_medium", "tool_verbose"]
    x_labels = ["No-Tool\n(0 calls)", "Tool\nTerse", "Tool\nMedium", "Tool\nVerbose"]
    x = np.arange(len(arms))

    b3s4 = summary["block3_budgeted_verbosity"]["s4"]["arms"]
    p_s4 = summary["block3_budgeted_verbosity"]["s4"]["paired"]
    man_s4 = summary["block1_manual_eval"]["by_s"]["4"]["med_toks"]
    n4 = 40

    # Panel A: U-shaped accuracy split by called tool vs declined tool
    act_wins, dec_wins = [], []
    for a in arms:
        d = b3s4[a]
        if a == "notool":
            act_wins.append(0.0)
            dec_wins.append(d["exact_rate"] * 100)
        else:
            act_wins.append((d["active_exact"] or 0.0) * d["active_n"] / n4 * 100)
            dec_wins.append((d["zero_exact"] or 0.0) * d["zero_calls"] / n4 * 100)

    ax1.bar(x, act_wins, color="#2563eb", width=0.60, edgecolor="#1e293b", lw=0.7, label="Found best while calling tool (calls ≥ 1)")
    ax1.bar(x, dec_wins, bottom=act_wins, color="#94a3b8", width=0.60, edgecolor="#1e293b", lw=0.7, label="Found best without calling tool (calls = 0)")

    totals = [a + d for a, d in zip(act_wins, dec_wins)]
    for xi, a, tot in zip(x, arms, totals):
        d = b3s4[a]
        note = ""
        if a == "tool_medium":
            note = "\n(0/24 active!)"
        elif a == "tool_verbose":
            note = "\n(0/9 active!)"
        elif a == "tool_terse":
            note = f"\n({d['mean_calls']:.0f}c avg)"
        ax1.text(
            xi, tot + 1.3, f"{tot:.1f}%{note}", ha="center", va="bottom",
            fontsize=7.9, fontweight="bold", color="#b91c1c" if a == "tool_medium" else "#111827",
        )
    ax1.plot([0, 0, 2, 2], [38.5, 41.0, 41.0, 22.5], color="#b91c1c", lw=1.2)
    ax1.text(1.0, 41.8, f"Mid-Price Tool Trap: −20.0 pp (p={p_s4['notool_vs_tool_medium']['p_mcnemar']:.3f})", ha="center", va="bottom", fontsize=7.6, color="#b91c1c", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=8.3)
    ax1.set_ylim(0, 52)
    ax1.set_ylabel("Found unique best subset (%)", fontsize=9.2)
    ax1.set_title("A. U-Shaped Mid-Price Tool Trap (s=4, B=12k, n=40)", fontsize=9.9, fontweight="bold", pad=8)
    ax1.grid(axis="y", alpha=0.25, ls=":")
    ax1.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white")

    # Panel B: Demand curve with vertical reference line at 1 manual eval cost (894 tokens)
    costs = [b3s4[a]["api_prompt_delta_per_call_med"] for a in arms[1:]]
    calls = [b3s4[a]["mean_calls"] for a in arms[1:]]
    ax2.plot(costs, calls, "o-", color="#dc2626", lw=2.5, ms=7.5, zorder=4)
    ax2.axvline(man_s4, ls="--", lw=1.7, color="#1d4ed8", alpha=0.9)
    ax2.text(man_s4 - 22, 62, f"1 manual eval\n({int(round(man_s4))} toks)", ha="right", va="center", fontsize=8.0, color="#1e3a8a", fontweight="bold")

    tag_offsets = [(8, -4), (8, 8), (8, 8)]
    for (cx, cy, tag, off) in zip(costs, calls, ["Terse\n(72.4c)", "Medium\n(12.8c)", "Verbose\n(1.9c)"], tag_offsets):
        ax2.annotate(tag, (cx, cy), xytext=off, textcoords="offset points", fontsize=8.0, color="#991b1b", fontweight="bold")

    ax2.set_xlim(0, 1160)
    ax2.set_ylim(-5, 86)
    ax2.set_xlabel("Measured API tokens per tool call", fontsize=9.1)
    ax2.set_ylabel("Mean tool calls made per task", fontsize=9.1)
    ax2.set_title("B. Tool Demand Plunges Near Manual-Eval Cost", fontsize=9.9, fontweight="bold", pad=8)
    ax2.grid(alpha=0.25, ls=":")

    # Panel C: Stacked Token-Budget Anatomy (Thinking+Call vs Tool-Output)
    b3_rows = _load_jsonl("block3_budgeted_verbosity.jsonl")
    think_k, tout_k = [], []
    for a in arms:
        rs = [r for r in b3_rows if r["scoring_guide_summary"]["steps_per_func"] == 4 and r["id"].endswith("__" + a)]
        think_k.append(float(np.mean([r["usage"]["completion_tokens"] for r in rs])) / 1000.0)
        tout_k.append(float(np.mean([r["usage"]["tool_resp_tokens_est"] for r in rs])) / 1000.0)

    ax3.bar(x, think_k, color="#3b82f6", width=0.58, edgecolor="#1e293b", lw=0.7, label="Thinking + call tokens")
    ax3.bar(x, tout_k, bottom=think_k, color="#f59e0b", width=0.58, edgecolor="#1e293b", lw=0.7, hatch="///", label="Tool-output tokens (junk)")
    ax3.axhline(12.0, ls=":", lw=1.4, color="#334155")
    ax3.text(-0.35, 12.35, "12k budget", ha="left", fontsize=7.6, color="#334155", fontweight="bold")

    for xi, tk, ok in zip(x, think_k, tout_k):
        ax3.text(xi, tk / 2, f"{tk:.1f}k", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
        if ok >= 1.2:
            ax3.text(xi, tk + ok / 2, f"{ok:.1f}k", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#111827")
        elif ok > 0.05:
            ax3.text(xi, tk + ok + 0.35, f"+{ok:.1f}k", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#92400e")

    ax3.set_xticks(x)
    ax3.set_xticklabels(x_labels, fontsize=8.3)
    ax3.set_ylim(0, 14.8)
    ax3.set_ylabel("Mean tokens per problem (thousands)", fontsize=9.1)
    ax3.set_title("C. Budget Anatomy: Why Medium Starves Thinking", fontsize=9.9, fontweight="bold", pad=8)
    ax3.grid(axis="y", alpha=0.25, ls=":")
    ax3.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=2.1)
    fig.savefig(out / "v3_fig5_mid_price_tool_trap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig6_budget_checks(summary: Dict[str, Any], out: Path) -> None:
    """2-panel figure for Section 4.3: (A) s=2 tool-schema mode shift + (B) Block 4 feasible vs infeasible."""
    plt.rcParams.update({"font.size": 9.0, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.4))

    # Panel A: s=2, B=8k tool-schema reasoning-mode shift
    arms = ["notool", "tool_terse", "tool_medium", "tool_verbose"]
    lbls = ["No-Tool\n(telegraphic)", "Tool Terse\n(6.7c avg)", "Tool Medium\n(0.7c avg)", "Tool Verbose\n(0.3c avg)"]
    cols = ["#475569", "#10b981", "#f59e0b", "#ef4444"]
    b3s2 = summary["block3_budgeted_verbosity"]["s2"]["arms"]
    p_s2 = summary["block3_budgeted_verbosity"]["s2"]["paired"]
    vals = [b3s2[a]["exact_rate"] * 100 for a in arms]
    x = np.arange(len(arms))
    ax1.bar(x, vals, color=cols, width=0.58, edgecolor="#1e293b", lw=0.7)
    for xi, v in zip(x, vals):
        ax1.text(xi, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax1.text(
        0.52, 0.87,
        f"Schema mode shift: +15 to +17.5 pp (p={p_s2['notool_vs_tool_verbose']['p_mcnemar']:.4f})\neven when 91% of Verbose runs make 0 calls",
        transform=ax1.transAxes, ha="center", va="center", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=8.2)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Found unique best subset (%)", fontsize=9.2)
    ax1.set_title("A. Shallow Depth (s=2, B=8k, n=80): Tool-Schema Mode Shift", fontsize=9.9, fontweight="bold", pad=8)
    ax1.grid(axis="y", alpha=0.25, ls=":")

    # Panel B: Block 4 Feasible (n=7) vs Infeasible (n=12)
    b4 = summary["block4_feasible_vs_infeasible"]
    xb = np.arange(2)
    w = 0.34
    nt = [b4["n7"]["notool"]["exact_rate"] * 100, b4["n12"]["notool"]["exact_rate"] * 100]
    tl = [b4["n7"]["tool_terse"]["exact_rate"] * 100, b4["n12"]["tool_terse"]["exact_rate"] * 100]
    ax2.bar(xb - w / 2, nt, width=w, color="#475569", edgecolor="#1e293b", lw=0.7, label="No-Tool (B = 8,000)")
    ax2.bar(xb + w / 2, tl, width=w, color="#10b981", edgecolor="#1e293b", lw=0.7, label="Tool Terse (B = 8,000)")
    for xi, v in zip(xb - w / 2, nt):
        ax2.text(xi, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    for xi, v, txt in zip(
        xb + w / 2, tl, [f"{tl[0]:.1f}%\n(12.1c, 9.5% of 2⁷)", f"{tl[1]:.1f}%\n(9.1c, 0.22% of 2¹²)"]
    ):
        ax2.text(xi, v + 2.0, txt, ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#065f46")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(["Feasible: n = 7\n(2⁷ = 128 ≤ ~177 calls)", "Infeasible: n = 12\n(2¹² = 4,096 ≫ ~177 calls)"], fontsize=8.6)
    ax2.set_ylim(0, 120)
    ax2.set_ylabel("Found unique best subset (%)", fontsize=9.2)
    ax2.set_title("B. Explicit Feasibility Check (n=30 pairs/regime, s=2, B=8k)", fontsize=9.9, fontweight="bold", pad=8)
    ax2.grid(axis="y", alpha=0.25, ls=":")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out / "v3_fig6_budget_checks.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figA1_greedy(summary: Dict[str, Any], out: Path) -> None:
    """Clean standalone Appendix A figure for the unfiltered binary greedy diagnostic."""
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.8, 4.0))

    b5 = summary["block5_greedy"]["by_override"]
    keys = sorted(b5.keys(), key=int)
    lbls = [f"{k}{'+' if k=='3' else ''} overrides\n(n={b5[k]['n']})" for k in keys]
    exs = [b5[k]["exact"] * 100 for k in keys]
    xb = np.arange(len(keys))
    ax.bar(xb, exs, width=0.50, color="#2563eb", edgecolor="#1e293b", lw=0.7)
    for xi, v in zip(xb, exs):
        ax.text(xi, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#1e3a8a")
    ax.text(
        0.5, 0.22,
        "79/80 found the unique best subset (98.8%)\n0.0% matched the greedy pick on errors",
        transform=ax.transAxes, ha="center", va="center", fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#eff6ff", edgecolor="#93c5fd"),
    )
    ax.set_xticks(xb)
    ax.set_xticklabels(lbls, fontsize=8.9)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Found unique best subset (%)", fontsize=9.3)
    ax.set_title("Unfiltered Binary Greedy-Override Check (n=10, s=2, N=80)", fontsize=10.1, fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.25, ls=":")

    fig.tight_layout()
    fig.savefig(out / "v3_figA1_greedy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((BASE / "v3_analysis_summary.json").read_text())
    make_fig1_task_and_protocol(OUT)
    make_fig2_raw_scaling_slopes(summary, OUT)
    make_fig3_single_eval_and_efficiency(summary, OUT)
    make_fig4_20cell_heatmaps(summary, OUT)
    make_fig5_mid_price_tool_trap(summary, OUT)
    make_fig6_budget_checks(summary, OUT)
    make_figA1_greedy(summary, OUT)
    for fn in [
        "v3_fig1_task_and_protocol.png",
        "v3_fig2_raw_scaling_slopes.png",
        "v3_fig3_single_eval_and_efficiency.png",
        "v3_fig4_20cell_heatmaps.png",
        "v3_fig5_mid_price_tool_trap.png",
        "v3_fig6_budget_checks.png",
        "v3_figA1_greedy.png",
    ]:
        print("Wrote", OUT / fn)


if __name__ == "__main__":
    main()
