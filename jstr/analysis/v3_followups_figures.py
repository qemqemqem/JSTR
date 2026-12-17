"""Figures for the December 2026 follow-ups (paper Sections 3-5).

    python3 -m jstr.analysis.v3_followups          # writes paper/data/v3_followups_summary.json
    python3 -m jstr.analysis.v3_followups_figures  # reads it plus the raw runs, writes paper/figures/fu_*.png

Chart rules (dataviz skill): one y-scale per panel, fixed categorical order
(blue, orange, aqua, yellow), at most three series on any scatter, 2px lines,
thin marks, a legend plus direct labels, text in text inks only.
"""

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

from jstr.analysis.v3_followups import MODELS, R1, RF, _scaling_rows, code_lines, instance_landscapes, load_jsonl, ols

FIG = Path("paper/figures")
SUMMARY = Path("paper/data/v3_followups_summary.json")

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.edgecolor": NEUTRAL,
            "axes.labelcolor": INK,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "legend.frameon": False,
            "legend.fontsize": 8.0,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def _thousands(ax: plt.Axes, axis: str = "y") -> None:
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


# ----------------------------------------------------------------------------- Fig 1: code length
def fig_code_length(summary: Dict[str, Any], land: Dict[str, Any]) -> Path:
    old = _scaling_rows(load_jsonl(R1 / "block2_unconstrained_grid.jsonl"), land)
    new = _scaling_rows(load_jsonl(RF / "deepseek_v41_flash" / "largen.jsonl"), land)
    fit = summary["scaling"]["draft1_fits"]["code_lines"]
    b0, b1 = fit["intercept"], fit["coefs"]["b_lines"]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})

    for rows, color, label in ((old, BLUE, "Grid, n = 7–14 (fitted)"), (new, ORANGE, "Large n, 16–24 (held out)")):
        if not rows:
            continue
        x = np.array([r["lines"] for r in rows])
        y = np.array([r["tokens"] for r in rows])
        cap = np.array([r["capped"] for r in rows])
        ax.scatter(x[~cap], y[~cap], s=12, color=color, alpha=0.55, lw=0, label=label)
        if cap.any():
            ax.scatter(x[cap], y[cap], s=16, facecolors="none", edgecolors=color, lw=0.9)
    xs = np.array([10, 400])
    ax.plot(xs, np.exp(b0) * xs**b1, color=INK, lw=1.4, ls="--")
    ax.text(300, np.exp(b0) * 300**b1 * 1.25, f"fit on grid: slope {b1:.2f}", ha="right", va="bottom", color=INK, fontsize=8)
    ax.axhline(65_536, color=NEUTRAL, lw=0.8, ls=":")
    ax.text(11, 65_536 * 1.06, "65,536-token cap (hollow = hit it)", color=INK2, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Lines of code in the instance")
    ax.set_ylabel("Thinking tokens (log scale)")
    ax.set_title("a  Tokens track the amount of code")
    _thousands(ax)
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.legend(loc="lower right", handletextpad=0.3)

    cells = summary["scaling"]["cells"]
    ends = []
    for s, color in zip((1, 2, 4, 6), (BLUE, ORANGE, AQUA, YELLOW)):
        cs = sorted((c for c in cells if c["s"] == s), key=lambda c: c["n"])
        if not cs:
            continue
        xn = [c["n"] for c in cs]
        yr = [c["median_read_throughs"] for c in cs]
        bx.plot(xn, yr, color=color, lw=2, marker="o", ms=4.5, mec="white", mew=1.0, label=f"s = {s}")
        ends.append([yr[-1], xn[-1], s])
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels at least 1.1 read-throughs apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 1.1)
    for y_lab, x_end, s in ends:
        bx.text(x_end + 0.35, y_lab, f"s = {s}", color=INK, fontsize=8, va="center")
    bx.set_ylim(0, None)
    nticks = sorted({c["n"] for c in cells})
    bx.set_xticks(nticks)
    bx.set_xticklabels([f"{n}" for n in nticks])
    bx.set_xlabel("Functions n (the search space has 2ⁿ subsets)")
    bx.set_ylabel("Read-throughs (median per cell)")
    bx.set_title("b  Read-throughs rise slowly with n, not with s")
    bx.legend(loc="lower left", ncol=4, columnspacing=1.0, handlelength=1.4)
    bx.set_xlim(min(nticks) - 0.5, max(nticks) + 2.0)

    out = FIG / "fu_fig1_code_length.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- Fig 2: large n
def fig_large_n(summary: Dict[str, Any], land: Dict[str, Any]) -> Path:
    old = _scaling_rows(load_jsonl(R1 / "block2_unconstrained_grid.jsonl"), land)
    new = _scaling_rows(load_jsonl(RF / "deepseek_v41_flash" / "largen.jsonl"), land)
    fits = summary["scaling"]["draft1_fits"]
    P, E = fits["power"], fits["exponential"]
    svals = sorted({r["s"] for r in new}) or [1]

    fig, axes = plt.subplots(1, len(svals), figsize=(5.4 * len(svals), 3.9), squeeze=False)
    fig.subplots_adjust(wspace=0.32)
    for ax, s in zip(axes[0], svals):
        rows = [r for r in old + new if r["s"] == s]
        by = defaultdict(list)
        for r in rows:
            by[r["n"]].append(r)
        ns = sorted(by)
        med = [np.median([r["tokens"] for r in by[n]]) for n in ns]
        lo = [np.percentile([r["tokens"] for r in by[n]], 25) for n in ns]
        hi = [np.percentile([r["tokens"] for r in by[n]], 75) for n in ns]
        grid = np.linspace(7, max(ns), 100)
        pP = np.exp(P["intercept"] + P["coefs"]["b_n"] * np.log(grid) + P["coefs"]["b_s"] * math.log(s))
        pE = np.exp(E["intercept"] + E["coefs"]["c_n (per +1 n)"] * grid + E["coefs"]["b_s"] * math.log(s))
        ax.axvspan(14.5, max(ns) + 1, color="#f4f4f4", lw=0, zorder=0)
        ax.text(14.8, 50_000, "held out", color=INK2, fontsize=8)
        ax.plot(grid, pE, color=ORANGE, lw=2, label="Exponential in n (fitted on n ≤ 14)")
        ax.plot(grid, pP, color=AQUA, lw=2, label="Power law in n (fitted on n ≤ 14)")
        ax.vlines(ns, lo, hi, color=BLUE, lw=1.4)
        ax.plot(ns, med, "o", color=BLUE, ms=5.5, mec="white", mew=1.0, label="Observed median (bar: IQR)")
        ax.axhline(65_536, color=NEUTRAL, lw=0.8, ls=":")
        ax.text(max(ns) + 2.4, 65_536 * 1.07, "65,536-token cap", color=INK2, fontsize=7.5, ha="right")
        for n in ns:
            capped = sum(r["capped"] for r in by[n])
            if capped:
                ax.text(n, hi[ns.index(n)] * 1.12, f"{capped}/{len(by[n])} capped", ha="center", fontsize=7, color=INK2)
        ax.text(grid[-1] + 0.3, pE[-1], "exponential", color=INK, fontsize=8, va="center")
        ax.text(grid[-1] + 0.3, pP[-1], "power", color=INK, fontsize=8, va="center")
        ax.set_yscale("log")
        _thousands(ax)
        ax.set_xticks(ns)
        ax.set_xlim(6.5, max(ns) + 2.6)
        ax.set_ylim(1000, 150_000)
        ax.set_xlabel("Functions n")
        ax.set_ylabel("Thinking tokens (log scale)")
        ax.set_title(f"{'ab'[svals.index(s)]}  s = {s}: predictions vs held-out large n")
        ax.legend(loc="lower right", fontsize=7.5)
    out = FIG / "fu_fig2_large_n.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- Fig 3: tool price
def fig_tool_price(summary: Dict[str, Any]) -> Path:
    arms = summary["tool_price"]["arms"]
    price_arms = [("tool_terse", 3), ("tool_junk180", 180), ("tool_junk360", 360), ("tool_junk600", 600), ("tool_junk1000", 1000)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1.35, 1]})

    nt = arms["notool"]
    ax.axhspan(nt["accuracy_ci95"][0], nt["accuracy_ci95"][1], color="#eeeeee", lw=0, zorder=0)
    ax.axhline(nt["accuracy"], color=INK2, lw=1.0, ls="--", zorder=1)
    ax.text(1170, nt["accuracy"] + 0.015, "No tool (band: 95% CI)", ha="right", va="bottom", color=INK, fontsize=7.5)

    xs = [p for a, p in price_arms if a in arms]
    acc = [arms[a]["accuracy"] for a, _ in price_arms if a in arms]
    lo = [arms[a]["accuracy"] - arms[a]["accuracy_ci95"][0] for a, _ in price_arms if a in arms]
    hi = [arms[a]["accuracy_ci95"][1] - arms[a]["accuracy"] for a, _ in price_arms if a in arms]
    ax.errorbar(xs, acc, yerr=[lo, hi], color=BLUE, lw=2, marker="o", ms=5.5, mec="white", mew=1.0, capsize=0, elinewidth=1.2, label="Tool, priced by uninformative padding")
    ax.text(xs[-1] - 20, acc[-1] - 0.09, "priced tool", color=INK, fontsize=8, ha="right")
    if "tool_trace360" in arms:
        a = arms["tool_trace360"]
        ax.errorbar([395], [a["accuracy"]], yerr=[[a["accuracy"] - a["accuracy_ci95"][0]], [a["accuracy_ci95"][1] - a["accuracy"]]], color=ORANGE, marker="D", ms=5, mec="white", mew=1.0, lw=0, elinewidth=1.2, label="Tool at 360 with a useful trace")
        ax.text(410, a["accuracy_ci95"][0] - 0.03, "useful trace", color=INK, fontsize=8, va="center")
    for key, xpos, mk, lab in (("dummy_tool", -75, "s", "dummy tool"), ("notool_B5000", -75, "v", "no tool, B = 5k")):
        if key in arms:
            a = arms[key]
            ax.errorbar([xpos], [a["accuracy"]], yerr=[[a["accuracy"] - a["accuracy_ci95"][0]], [a["accuracy_ci95"][1] - a["accuracy"]]], color=AQUA, marker=mk, ms=5, mec="white", mew=1.0, lw=0, elinewidth=1.2)
            ax.text(xpos + 25, a["accuracy"], lab, color=INK, fontsize=7.5, va="center")
    ax.set_xlim(-120, 1180)
    ax.set_ylim(0, 0.85)
    ax.set_xticks([3, 180, 360, 600, 1000])
    ax.set_xticklabels(["3\n(terse)", "180", "360", "600", "1000"])
    ax.set_xlabel("Tokens charged to the budget per tool call")
    ax.set_ylabel("Share of runs finding the optimum")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title(f"a  Accuracy by tool price ({nt['n']} paired instances per arm)")
    ax.legend(loc="upper right", fontsize=7.5)

    share = [arms[a]["active_runs"] / arms[a]["n"] for a, _ in price_arms if a in arms]
    bx.bar(range(len(xs)), share, color=BLUE, width=0.62)
    for i, (sh, a) in enumerate(zip(share, [a for a, _ in price_arms if a in arms])):
        bx.text(i, sh + 0.02, f"{sh:.0%}\n{arms[a]['mean_calls']:.1f} calls", ha="center", va="bottom", fontsize=7.5, color=INK)
    bx.set_xticks(range(len(xs)))
    bx.set_xticklabels(["3\n(terse)"] + [str(x) for x in xs[1:]])
    bx.set_ylim(0, 1.18)
    bx.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    bx.set_xlabel("Tokens charged per call")
    bx.set_ylabel("Share of runs that called the tool")
    bx.set_title("b  Demand falls with price")
    bx.grid(axis="x", visible=False)
    out = FIG / "fu_fig3_tool_price.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- Fig 4: interaction order
def fig_interaction(summary: Dict[str, Any], land: Dict[str, Any]) -> Path:
    old = _scaling_rows(load_jsonl(R1 / "block2_unconstrained_grid.jsonl"), land)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1.2, 1]})

    # a: mean Walsh variance share by order, per s (averaged over the 50 instances at each s)
    svals = [1, 2, 4, 6]
    orders = [(1, "1 (additive)"), (2, "2 (pairwise)"), (3, "3"), (4, "4 or more")]
    shares = {o: [] for o, _ in orders}
    for s in svals:
        specs = [v for k, v in land.items() if k.startswith("b2_") and v["s"] == s]
        mat = np.array([v["variance_share_by_order"][1:] + [0] * (15 - len(v["variance_share_by_order"])) for v in specs])
        shares[1].append(mat[:, 0].mean())
        shares[2].append(mat[:, 1].mean())
        shares[3].append(mat[:, 2].mean())
        shares[4].append(mat[:, 3:].sum(axis=1).mean())
    bottom = np.zeros(len(svals))
    for (o, lab), color in zip(orders, (BLUE, ORANGE, AQUA, YELLOW)):
        vals = np.array(shares[o])
        ax.bar(range(len(svals)), vals, bottom=bottom, color=color, width=0.62, edgecolor="white", linewidth=1.5, label=f"order {lab}")
        for i, v in enumerate(vals):
            if v > 0.07:
                ax.text(i, bottom[i] + v / 2, f"{v:.0%}", ha="center", va="center", fontsize=7.5, color="white" if color in (BLUE,) else INK)
        bottom += vals
    ax.set_xticks(range(len(svals)))
    ax.set_xticklabels([f"s = {s}" for s in svals])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Share of score variance (Walsh order)")
    ax.set_title("a  Deeper functions make the problem more joint")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=7.5, handlelength=1.0, columnspacing=1.0)
    ax.grid(axis="x", visible=False)

    # b: within-cell comparison (same n and s), the only one neither knob can confound
    u = [r for r in old if not r["capped"] and r["beyond_pairwise"] is not None]
    cells = defaultdict(list)
    for r in u:
        cells[(r["n"], r["s"])].append(r)
    dx, dy = [], []
    for v in cells.values():
        my = np.mean([math.log(r["tokens"]) for r in v])
        mb = np.mean([r["beyond_pairwise"] for r in v])
        for r in v:
            dx.append(r["beyond_pairwise"] - mb)
            dy.append(math.log(r["tokens"]) - my)
    dx, dy = np.array(dx), np.array(dy)
    bx.scatter(dx, np.exp(dy), s=12, color=BLUE, alpha=0.55, lw=0)
    bfit, _ = ols(dy, [dx])
    xs = np.array([dx.min(), dx.max()])
    bx.plot(xs, np.exp(bfit[0] + bfit[1] * xs), color=INK, lw=1.4)
    bx.axhline(1.0, color=INK2, lw=0.8, ls=":")
    bx.axvline(0.0, color=INK2, lw=0.8, ls=":")
    wc = summary["scaling"]["tokens_vs_interaction"]["within_cell"]
    bx.text(
        0.02, 0.96,
        f"r = {wc['corr_tokens_beyond_pairwise']:.2f}; line: least-squares fit\n"
        f"+1 within-cell SD ({wc['sd_beyond_pairwise_within_cell'] * 100:.0f} points) ≈ {wc['simple_fit_ratio_per_sd']:.2f}× tokens",
        transform=bx.transAxes, ha="left", va="top", fontsize=7.8, color=INK,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )
    bx.set_yscale("log")
    bx.set_yticks([0.4, 0.5, 0.7, 1, 1.5, 2, 3])
    bx.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    bx.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    bx.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:+.0f}"))
    bx.set_xlabel("Variance beyond pairwise, minus the cell mean (points)")
    bx.set_ylabel("Tokens ÷ cell geometric mean")
    bx.set_title("b  Within a cell, more joint instances cost more tokens")
    out = FIG / "fu_fig4_interaction.png"
    fig.savefig(out)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- Fig 5: cross-model
def fig_cross_model(summary: Dict[str, Any]) -> Path:
    xgrid_ids = {r["id"] for r in json.loads((RF / "suites" / "xgrid.json").read_text())}
    ds = [r for r in load_jsonl(R1 / "block2_unconstrained_grid.jsonl") if r["id"] in xgrid_ids]
    # Same order as Table B1: the two code-length followers first, then the two outliers.
    data = {"deepseek_v41_flash": ds}
    for slug in ("qwen38_flash", "qwen4_35b_a3b", "gpt_oss_120b"):
        data[slug] = load_jsonl(RF / slug / "xgrid.jsonl")
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.4), sharex=True, sharey=True)
    ref = summary["cross_model"]["deepseek_reference_fit_on_xgrid_instances"]["code_lines"]
    # Fit lines span only the observed range of program lengths (no extrapolation).
    all_lines = [code_lines(r["scoring_guide_summary"]) for r in ds]
    xs = np.array([min(all_lines), max(all_lines)], float)
    dsx = np.log([code_lines(r["scoring_guide_summary"]) for r in ds if not r["hit_token_cap"]])
    dsy = np.log([r["usage"]["completion_tokens"] for r in ds if not r["hit_token_cap"]])
    bref, _ = ols(dsy, [dsx])
    for ax, (slug, recs) in zip(axes, data.items()):
        x = np.array([code_lines(r["scoring_guide_summary"]) for r in recs])
        y = np.array([r["usage"]["completion_tokens"] for r in recs])
        cap = np.array([bool(r["hit_token_cap"]) for r in recs])
        opt = np.array([int(r["metrics"]["exact_optimal"]) for r in recs])
        ax.scatter(x[~cap], y[~cap], s=11, color=BLUE, alpha=0.6, lw=0)
        if cap.any():
            ax.scatter(x[cap], y[cap], s=14, facecolors="none", edgecolors=BLUE, lw=0.9)
        if slug != "deepseek_v41_flash":
            ax.plot(xs, np.exp(bref[0]) * xs ** bref[1], color=NEUTRAL, lw=1.2, ls="--")
        u = ~cap
        lines_txt = []
        if u.sum() >= 10:
            b, _ = ols(np.log(y[u]), [np.log(x[u])])
            ax.plot(xs, np.exp(b[0]) * xs ** b[1], color=INK, lw=1.4)
            lines_txt.append(f"slope {b[1]:.2f}")
        lines_txt.append(f"optimal {opt.sum()}/{len(recs)}")
        if slug != "deepseek_v41_flash":
            lines_txt.append("dashed: DeepSeek")
        ax.text(0.96, 0.05, "\n".join(lines_txt), transform=ax.transAxes, fontsize=7.5, color=INK, ha="right", va="bottom", linespacing=1.4, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2})
        ax.set_title(MODELS[slug].split("/")[-1], fontsize=8.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Lines of code")
    axes[0].set_ylabel("Thinking tokens (log scale)")
    _thousands(axes[0])
    axes[0].xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    out = FIG / "fu_fig5_cross_model.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    _style()
    summary = json.loads(SUMMARY.read_text())
    land = instance_landscapes()
    outs = [fig_code_length(summary, land), fig_interaction(summary, land)]
    if (RF / "deepseek_v41_flash" / "largen.jsonl").exists():
        outs.append(fig_large_n(summary, land))
    if summary.get("tool_price"):
        outs.append(fig_tool_price(summary))
    if (RF / "suites" / "xgrid.json").exists():
        outs.append(fig_cross_model(summary))
    for o in outs:
        print(o)


if __name__ == "__main__":
    main()
