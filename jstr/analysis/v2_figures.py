"""
Generate 4 publication-grade 300-DPI figures from the Clean v2 64k dataset (results/v2_64k/).

Outputs written to paper/figures/:
  1. v2_fig1_elasticities_and_grid.png   (Unit-exact 2x token multipliers + 143x C vs 6x depth accuracy curves)
  2. v2_fig2_tool_crossover.png          (Stage 2 Std Random + Stage 3 Trap 1 crossover + 0-call paralysis / token shift)
  3. v2_fig3_token_scaling_surface.png   (5-model small-multiples: median tokens vs. executed_ops across C=56..8,008)
  4. v2_fig4_greedy_diagnostics.png      (Stage 4 unfiltered override curves + universal closer_to_greedy error rate)
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest


MODELS_META = [
    ("qwen4_35b_a3b", "Qwen4-35B-A3B", "#1d4ed8", True),
    ("deepseek_v41_flash", "DeepSeek-v4.1-Flash", "#7c3aed", True),
    ("qwen38_flash", "Qwen3.8-Flash", "#0f766e", True),
    ("gpt_oss_120b_high", "GPT-OSS-120B (high)", "#d97706", True),
    ("gpt_oss_20b_high", "GPT-OSS-20B (high)", "#dc2626", False),
]


def _load(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip() and not json.loads(l).get("error")]


def _dedup(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(r["id"]): r for r in rows}


def _fmt_p(p: float) -> str:
    if p < 0.001:
        return f"p={p:.1e}"
    if p < 0.01:
        return f"p={p:.4f}"
    return f"p={p:.3f}"


def _boot_mults(rows: Sequence[Dict[str, Any]], suite: Dict[str, Any], n_boot: int = 4000, seed: int = 42) -> Dict[str, Any]:
    xc, xops, yt = [], [], []
    for r in rows:
        if r.get("hit_token_cap"):
            continue
        toks = int((r.get("usage") or {}).get("completion_tokens") or 0)
        if toks <= 0:
            continue
        es = suite[r["id"]]["scoring_guide"]["exact_stats"]
        xc.append(math.log(float(es["num_subsets"])))
        xops.append(math.log(float(es["mean_executed_ops"])))
        yt.append(math.log(float(toks)))
    X = np.column_stack([np.ones(len(yt)), np.array(xc), np.array(xops)])
    y = np.array(yt)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    rng = np.random.default_rng(seed)
    mc_s, mo_s = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(yt), size=len(yt))
        b, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        mc_s.append(2.0 ** b[1])
        mo_s.append(2.0 ** b[2])
    return {
        "n": len(yt),
        "m_C": 2.0 ** float(beta[1]),
        "m_C_ci": (float(np.percentile(mc_s, 2.5)), float(np.percentile(mc_s, 97.5))),
        "m_ops": 2.0 ** float(beta[2]),
        "m_ops_ci": (float(np.percentile(mo_s, 2.5)), float(np.percentile(mo_s, 97.5))),
        "b_C": float(beta[1]),
        "b_ops": float(beta[2]),
    }


def make_v2_fig1(base: Path, out: Path, suite: Dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 9.3, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.12, 1.0]})

    # Panel A: Unit-exact 2x multipliers (2^b_ops vs 2^b_C) across all 5 models
    y_pos = np.arange(len(MODELS_META))[::-1]
    ax1.axvline(1.0, color="#64748b", ls="--", lw=1.1, zorder=1)
    ax1.axhspan(-0.5, 0.5, color="#fef2f2", alpha=0.6, zorder=0)
    ax1.axhspan(0.5, len(MODELS_META) - 0.5, color="#eff6ff", alpha=0.45, zorder=0)

    labels = []
    for i, (tag, lbl, _col, _is_strong) in enumerate(MODELS_META):
        rows = _load(base / tag / "stage1_grid_notool.jsonl")
        e = _boot_mults(rows, suite)
        y = y_pos[i]
        labels.append(lbl)
        ax1.errorbar(
            e["m_ops"], y + 0.14,
            xerr=[[e["m_ops"] - e["m_ops_ci"][0]], [e["m_ops_ci"][1] - e["m_ops"]]],
            fmt="o", color="#1d4ed8", ecolor="#1d4ed8", capsize=3.5, lw=2.0, ms=6.8,
            label="2× eval_steps_per_input → token multiplier" if i == 0 else None,
        )
        ax1.errorbar(
            e["m_C"], y - 0.14,
            xerr=[[e["m_C"] - e["m_C_ci"][0]], [e["m_C_ci"][1] - e["m_C"]]],
            fmt="s", color="#ea580c", ecolor="#ea580c", capsize=3.5, lw=2.0, ms=6.0,
            label="2× search space C(n, k) → token multiplier" if i == 0 else None,
        )
        ax1.text(e["m_ops_ci"][1] + 0.04, y + 0.14, f"{e['m_ops']:.2f}×", fontsize=8.3, fontweight="bold", color="#1e3a8a", va="center")
        ax1.text(e["m_C_ci"][1] + 0.04, y - 0.14, f"{e['m_C']:.2f}×", fontsize=8.0, color="#c2410c", va="center")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.set_xlim(0.78, 2.68)
    ax1.set_ylim(-0.55, len(MODELS_META) - 0.45)
    ax1.set_xlabel("Token multiplier per 2× increase in knob (95% bootstrap CI)", fontsize=9.3)
    ax1.set_title("A. Unit-Exact Token Elasticities (Clean v2, 64k Ceiling)", fontsize=10.3, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)

    # Panel B: Mean exact accuracy across the 4 strong models vs mean_executed_ops for C=56, 210, 2002, 8008
    by_cell = defaultdict(list)
    for tag, _lbl, _col, is_strong in MODELS_META:
        if not is_strong:
            continue
        for r in _load(base / tag / "stage1_grid_notool.jsonl"):
            g = suite[r["id"]]["scoring_guide"]
            by_cell[(g["exact_stats"]["num_subsets"], g["steps_per_func"])].append(r)

    c_styles = [
        (56, "C = 56 (n=8, k=3)", "#0f766e", "o"),
        (210, "C = 210 (n=10, k=4)", "#2563eb", "s"),
        (2002, "C = 2,002 (n=14, k=5)", "#d97706", "^"),
        (8008, "C = 8,008 (n=16, k=6)", "#dc2626", "D"),
    ]
    for c_val, lbl, col, mk in c_styles:
        pts = []
        for (cv, sv), rs in sorted(by_cell.items()):
            if cv != c_val:
                continue
            ops = float(np.mean([suite[r["id"]]["scoring_guide"]["exact_stats"]["mean_executed_ops"] for r in rs]))
            ex = float(np.mean([r["metrics"]["exact_optimal"] for r in rs])) * 100.0
            pts.append((ops, ex, sv))
        pts.sort()
        ax2.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, color=col, lw=2.2, ms=6.5, label=lbl)
        for ops, ex, sv in pts:
            if (c_val == 8008 and sv in (1, 4)) or (c_val == 2002 and sv == 6):
                if c_val == 8008 and sv == 1:
                    xyoff, ha_val = (14, 1), "left"
                elif ex > 92:
                    xyoff, ha_val = (0, -13), "center"
                else:
                    xyoff, ha_val = (0, 6), "center"
                ax2.annotate(f"s={sv}", (ops, ex), xytext=xyoff, textcoords="offset points", ha=ha_val, va="center", fontsize=7.8, color=col, fontweight="bold")

    ax2.set_xlabel("Mean executed AST ops per subset (eval_steps_per_input)", fontsize=9.3)
    ax2.set_ylabel("Mean exact-optimal accuracy (%, 4 strong models)", fontsize=9.3)
    ax2.set_ylim(38, 106)
    ax2.set_xlim(4, 100)
    ax2.grid(alpha=0.25, ls=":")
    ax2.set_title("B. 4-Model Mean Accuracy Across 143× Breadth & 6× Depth", fontsize=10.3, fontweight="bold", pad=8)
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out / "v2_fig1_elasticities_and_grid.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_v2_fig2(base: Path, out: Path) -> None:
    plt.rcParams.update({"font.size": 9.0, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.7), gridspec_kw={"width_ratios": [1.12, 1.05, 1.05]})

    strong = [m for m in MODELS_META if m[3]]
    short_names = ["Qwen4\n35B-A3B", "DeepSeek\nv4.1-Flash", "Qwen3.8\nFlash", "GPT-OSS\n120B"]

    def _get_stage_bars(nt_fn: str, tl_fn: str):
        nt_vals, tl_vals, pvals, ns = [], [], [], []
        tot_nt = tot_tl = tot_n = tot_nw = tot_tw = 0
        for tag, _lbl, _col, _ in strong:
            nt = _dedup(_load(base / tag / nt_fn))
            tl = {k.replace("__unlimited_tool", ""): v for k, v in _dedup(_load(base / tag / tl_fn)).items()}
            pids = sorted(k for k in nt if k in tl)
            n = len(pids)
            n_ok = sum(1 for p in pids if nt[p]["metrics"]["exact_optimal"])
            t_ok = sum(1 for p in pids if tl[p]["metrics"]["exact_optimal"])
            nw = sum(1 for p in pids if nt[p]["metrics"]["exact_optimal"] and not tl[p]["metrics"]["exact_optimal"])
            tw = sum(1 for p in pids if tl[p]["metrics"]["exact_optimal"] and not nt[p]["metrics"]["exact_optimal"])
            pv = float(binomtest(nw, nw + tw, 0.5).pvalue) if (nw + tw) else 1.0
            nt_vals.append(n_ok / n * 100)
            tl_vals.append(t_ok / n * 100)
            pvals.append(pv)
            ns.append(n)
            tot_nt += n_ok
            tot_tl += t_ok
            tot_n += n
            tot_nw += nw
            tot_tw += tw
        p_pool = float(binomtest(tot_nw, tot_nw + tot_tw, 0.5).pvalue) if (tot_nw + tot_tw) else 1.0
        return nt_vals, tl_vals, pvals, (tot_nt / tot_n * 100, tot_tl / tot_n * 100, p_pool, tot_n)

    # Panel A: Stage 2 Standard Random (C=2,002 & C=8,008)
    nt2, tl2, pv2, pool2 = _get_stage_bars("stage2_std_tool_notool.jsonl", "stage2_std_tool_unlimited_tool.jsonl")
    x1 = np.arange(len(strong) + 1)
    w = 0.35
    b1a = ax1.bar(x1 - w / 2, nt2 + [pool2[0]], w, color="#1d4ed8", label="No-Tool (64k)")
    b1b = ax1.bar(x1 + w / 2, tl2 + [pool2[1]], w, color="#0f766e", label="Unlimited-Tool (64k)")
    ax1.axvline(3.5, color="#94a3b8", ls="--", lw=1.0)
    for bar in list(b1a) + list(b1b):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.4)
    for xi, pv in enumerate(pv2 + [pool2[2]]):
        if pv < 0.05:
            top = max((nt2 + [pool2[0]])[xi], (tl2 + [pool2[1]])[xi])
            ax1.text(xi, top + 7.5, _fmt_p(pv), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#b91c1c")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(short_names + [f"Pooled\n(n={pool2[3]})"], fontsize=7.6)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("All-tasks exact accuracy (%)", fontsize=9.0)
    ax1.set_title("A. Stage 2: Standard Random (C=2,002 & 8,008)", fontsize=9.6, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white")

    # Panel B: Stage 3 Trap 1 (Natural Isolated Peak, s=2 & s=4)
    nt3, tl3, pv3, _pool3 = _get_stage_bars("stage3_trap1_notool.jsonl", "stage3_trap1_unlimited_tool.jsonl")
    x2 = np.arange(len(strong))
    b2a = ax2.bar(x2 - w / 2, nt3, w, color="#1d4ed8", label="No-Tool")
    b2b = ax2.bar(x2 + w / 2, tl3, w, color="#0f766e", label="Unlimited-Tool")
    for bar in list(b2a) + list(b2b):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)
    for xi, pv in enumerate(pv3):
        if pv < 0.05:
            top = max(nt3[xi], tl3[xi])
            col = "#b91c1c" if tl3[xi] < nt3[xi] else "#0f766e"
            sgn = "Tool −20pp" if tl3[xi] < nt3[xi] else "Tool +22pp"
            ax2.text(xi, top + 7.5, f"{sgn}\n({_fmt_p(pv)})", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(short_names, fontsize=7.8)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("All-tasks exact accuracy (%)", fontsize=9.0)
    ax2.set_title("B. Stage 3: Trap 1 Crossover (Natural Isolated Peak)", fontsize=9.6, fontweight="bold", pad=8)

    # Panel C: Failure mechanism decomposition (Stage 2+3 combined): 0-call paralysis rate vs Active-tool thinking-token ratio
    z0_rates, tok_ratios = [], []
    for tag, _lbl, _col, _ in strong:
        nt = _dedup(_load(base / tag / "stage2_std_tool_notool.jsonl") + _load(base / tag / "stage3_trap1_notool.jsonl"))
        tl = {
            k.replace("__unlimited_tool", ""): v
            for k, v in _dedup(
                _load(base / tag / "stage2_std_tool_unlimited_tool.jsonl")
                + _load(base / tag / "stage3_trap1_unlimited_tool.jsonl")
            ).items()
        }
        pids = sorted(k for k in nt if k in tl)
        z0 = sum(1 for p in pids if (tl[p].get("num_tool_calls") or 0) == 0) / len(pids) * 100
        act = [p for p in pids if (tl[p].get("num_tool_calls") or 0) >= 1]
        nt_mt = float(np.median([nt[p]["usage"]["completion_tokens"] for p in act]))
        tl_mt = float(np.median([tl[p]["usage"]["completion_tokens"] for p in act]))
        z0_rates.append(z0)
        tok_ratios.append(tl_mt / nt_mt * 100)

    x3 = np.arange(len(strong))
    b3a = ax3.bar(x3 - w / 2, z0_rates, w, color="#dc2626", alpha=0.88, label="0-call Turn-1 paralysis (%)")
    b3b = ax3.bar(x3 + w / 2, tok_ratios, w, color="#64748b", alpha=0.78, label="Active-tool tokens / NT (%)")
    ax3.axhline(100.0, color="#475569", ls=":", lw=1.0)
    for bar in list(b3a) + list(b3b):
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.4)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(short_names, fontsize=7.8)
    ax3.set_ylim(0, 118)
    ax3.set_ylabel("Percentage (%)", fontsize=9.0)
    ax3.set_title("C. Mechanism: 0-Call Paralysis & Token Drop (S2+S3)", fontsize=9.6, fontweight="bold", pad=8)
    ax3.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(out / "v2_fig2_tool_crossover.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_v2_fig3(base: Path, out: Path, suite: Dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 8.6, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 5, figsize=(15.8, 3.6), sharey=True)
    c_styles = [
        (56, "C=56", "#0f766e", "o"),
        (210, "C=210", "#2563eb", "s"),
        (2002, "C=2,002", "#d97706", "^"),
        (8008, "C=8,008", "#dc2626", "D"),
    ]
    for idx, (ax, (tag, lbl, col, _)) in enumerate(zip(axes, MODELS_META)):
        rows = _load(base / tag / "stage1_grid_notool.jsonl")
        by_cell = defaultdict(list)
        for r in rows:
            g = suite[r["id"]]["scoring_guide"]
            by_cell[(g["exact_stats"]["num_subsets"], g["steps_per_func"])].append(r)
        for c_val, clbl, ccol, mk in c_styles:
            pts = []
            for (cv, sv), rs in sorted(by_cell.items()):
                if cv != c_val:
                    continue
                ops = float(np.mean([suite[r["id"]]["scoring_guide"]["exact_stats"]["mean_executed_ops"] for r in rs]))
                mt = float(np.median([r["usage"]["completion_tokens"] for r in rs]))
                pts.append((ops, mt))
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, color=ccol, lw=1.7, ms=4.5, label=clbl)
        ax.set_yscale("log")
        ax.axhline(65536, color="#64748b", ls=":", lw=1.0)
        ax.set_ylim(1800, 95000)
        ax.set_xlim(4, 102)
        ax.grid(alpha=0.25, ls=":")
        ax.set_title(lbl, fontsize=9.0, fontweight="bold", color=col)
        ax.set_xlabel("Mean executed ops", fontsize=8.4)
        if idx == 0:
            ax.set_ylabel("Median completion tokens (log)", fontsize=8.8)
            ax.text(8, 72000, "65,536 cap", fontsize=7.2, color="#475569")
            ax.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white")

    fig.suptitle("Stage 1 Token Scaling Across All 5 Models (143× Search-Space Span Collapse Onto Eval Depth)", fontsize=10.6, fontweight="bold", y=1.03)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(out / "v2_fig3_token_scaling_surface.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_v2_fig4(base: Path, out: Path, suite: Dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Panel A: Stage 4 Unfiltered Greedy Overrides (N=80/model)
    ovs = [0, 1, 2, 3]
    for tag, lbl, col, _ in MODELS_META:
        rows = _load(base / tag / "stage4_greedy_notool.jsonl")
        by_ov = defaultdict(list)
        for r in rows:
            ov = min(int(suite[r["id"]]["scoring_guide"]["exact_stats"]["num_greedy_overrides"]), 3)
            by_ov[ov].append(float(r["metrics"]["exact_optimal"]) * 100.0)
        ax1.plot(ovs, [float(np.mean(by_ov[o])) for o in ovs], "-o", color=col, lw=2.1, ms=6.2, label=lbl)
    ax1.set_xticks(ovs)
    ax1.set_xticklabels(["0\n(n=27)", "1\n(n=20)", "2\n(n=25)", "3–4\n(n=8)"])
    ax1.set_xlabel("Sequential-greedy overrides required (num_greedy_overrides)", fontsize=9.2)
    ax1.set_ylabel("Exact-optimal accuracy (%)", fontsize=9.2)
    ax1.set_ylim(-4, 108)
    ax1.grid(alpha=0.25, ls=":")
    ax1.set_title("A. Stage 4 Unfiltered Random Tasks (N=80/Model)", fontsize=10.2, fontweight="bold", pad=8)
    ax1.legend(loc="center right", fontsize=7.8, frameon=True, facecolor="white")

    # Panel B: Universal Error Analysis — % of wrong answers closer to greedy than opt (Stage 1 + Stage 4 combined)
    m_lbls, close_rates, exact_g_rates, err_ns = [], [], [], []
    for tag, lbl, _col, _ in MODELS_META:
        rows = _load(base / tag / "stage1_grid_notool.jsonl") + _load(base / tag / "stage4_greedy_notool.jsonl")
        wrong = [
            r for r in rows
            if r["metrics"]["parse_ok"]
            and not r["metrics"]["exact_optimal"]
            and int(r["metrics"].get("num_greedy_overrides") or 0) >= 1
        ]
        m_lbls.append(lbl.replace(" ", "\n", 1))
        err_ns.append(len(wrong))
        close_rates.append(float(np.mean([r["metrics"]["closer_to_greedy_than_opt"] for r in wrong])) * 100 if wrong else 0.0)
        exact_g_rates.append(float(np.mean([r["metrics"]["matches_seq_greedy"] for r in wrong])) * 100 if wrong else 0.0)

    x = np.arange(len(m_lbls))
    w = 0.36
    b1 = ax2.bar(x - w / 2, close_rates, w, color="#ea580c", label="Closer to greedy than opt (%)")
    b2 = ax2.bar(x + w / 2, exact_g_rates, w, color="#7f1d1d", label="Exact match to seq-greedy (%)")
    for i, bar in enumerate(b1):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%\n(n={err_ns[i]})", ha="center", va="bottom", fontsize=7.4)
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(m_lbls, fontsize=7.8)
    ax2.set_ylim(0, 56)
    ax2.set_ylabel("% of wrong answers (ov ≥ 1)", fontsize=9.2)
    ax2.set_title("B. Universal Greedy-Alignment on Errors (Stages 1 & 4)", fontsize=10.2, fontweight="bold", pad=8)
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out / "v2_fig4_greedy_diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_v2_figures(
    base_dir: str | Path = "results/v2_64k",
    out_dir: str | Path = "paper/figures",
) -> List[Path]:
    base = Path(base_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    suite = {r["id"]: r for r in [json.loads(l) for l in (base / "suite.jsonl").read_text().splitlines() if l.strip()]}
    make_v2_fig1(base, out, suite)
    make_v2_fig2(base, out)
    make_v2_fig3(base, out, suite)
    make_v2_fig4(base, out, suite)
    return [
        out / "v2_fig1_elasticities_and_grid.png",
        out / "v2_fig2_tool_crossover.png",
        out / "v2_fig3_token_scaling_surface.png",
        out / "v2_fig4_greedy_diagnostics.png",
    ]


if __name__ == "__main__":
    for p in generate_all_v2_figures():
        print("Wrote", p)
