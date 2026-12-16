"""
Generate 300-DPI multi-model & high-power publication figures for JSTR.

Reads saved JSONL outputs from:
  - results/qwen4_deep/
  - results/qwen4_highpower/
  - results/replication/{qwen38_flash,deepseek_v41_flash,gpt_oss_120b,gpt_oss_20b}/

Writes 4 crisp figures to paper/figures/:
  1. mm_fig1_exponents_multimodel.png   (5-model b_ops vs b_C forest + Qwen4 extended steps=1..6)
  2. mm_fig2_tool_paradox_highpower.png (N~600 Qwen4 sign-reversal paradox + call-aversion + 5-model tool grid)
  3. mm_fig3_budget_curves_multimodel.png (5-model Silent Prefix vs Informed Budget small multiples)
  4. mm_fig4_effort_collapse_and_greedy.png (5-model Effort Collapse tokens vs steps + Appendix A greedy overrides)
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest


MODELS_META = [
    ("qwen4_35b_a3b", "Qwen4-35B-A3B", Path("results/qwen4_deep"), "#1d4ed8"),
    ("qwen38_flash", "Qwen3.8-Flash", Path("results/replication/qwen38_flash"), "#0f766e"),
    ("deepseek_v41_flash", "DeepSeek-v4.1-Flash", Path("results/replication/deepseek_v41_flash"), "#7c3aed"),
    ("gpt_oss_120b", "GPT-OSS-120B", Path("results/replication/gpt_oss_120b"), "#d97706"),
    ("gpt_oss_20b", "GPT-OSS-20B", Path("results/replication/gpt_oss_20b"), "#dc2626"),
]


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for l in path.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if not r.get("error"):
                out.append(r)
    return out


def _dedup(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(r["id"]): r for r in rows}


def _bootstrap_exponents(
    rows: Sequence[Dict[str, Any]],
    suite_map: Dict[str, Dict[str, Any]],
    n_boot: int = 3000,
    seed: int = 42,
) -> Dict[str, Any]:
    xs_c, xs_ops, ys = [], [], []
    for r in rows:
        if not r["metrics"]["parse_ok"]:
            continue
        toks = int((r.get("usage") or {}).get("completion_tokens") or 0)
        if toks <= 0:
            continue
        rec = suite_map.get(str(r["id"]))
        if not rec:
            continue
        es = rec["scoring_guide"]["exact_stats"]
        xs_c.append(math.log(float(es["num_subsets"])))
        xs_ops.append(math.log(float(es["mean_executed_ops"])))
        ys.append(math.log(toks))

    X = np.column_stack([np.ones(len(ys)), np.array(xs_c), np.array(xs_ops)])
    y = np.array(ys)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    rng = np.random.default_rng(seed)
    bc_s, bops_s = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(ys), size=len(ys))
        b, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        bc_s.append(b[1])
        bops_s.append(b[2])
    return {
        "n": len(ys),
        "b_C": float(beta[1]),
        "b_C_ci": (float(np.percentile(bc_s, 2.5)), float(np.percentile(bc_s, 97.5))),
        "b_ops": float(beta[2]),
        "b_ops_ci": (float(np.percentile(bops_s, 2.5)), float(np.percentile(bops_s, 97.5))),
    }


def _pair_metrics(nt_map: Dict[str, Dict[str, Any]], tl_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    pids = sorted(k for k in tl_map if k in nt_map)
    nt_all = tl_all = nt_w = tl_w = 0
    bp_nt = bp_tl = bp_nt_w = bp_tl_w = bp_n = 0
    for p in pids:
        a, b = bool(nt_map[p]["metrics"]["exact_optimal"]), bool(tl_map[p]["metrics"]["exact_optimal"])
        pa, pb = bool(nt_map[p]["metrics"]["parse_ok"]), bool(tl_map[p]["metrics"]["parse_ok"])
        nt_all += int(a)
        tl_all += int(b)
        if a and not b:
            nt_w += 1
        elif b and not a:
            tl_w += 1
        if pa and pb:
            bp_n += 1
            bp_nt += int(a)
            bp_tl += int(b)
            if a and not b:
                bp_nt_w += 1
            elif b and not a:
                bp_tl_w += 1
    n_all = len(pids)
    p_all = float(binomtest(nt_w, nt_w + tl_w, 0.5).pvalue) if (nt_w + tl_w) else 1.0
    p_bp = float(binomtest(bp_nt_w, bp_nt_w + bp_tl_w, 0.5).pvalue) if (bp_nt_w + bp_tl_w) else 1.0
    return {
        "n_all": n_all,
        "nt_all": nt_all / n_all if n_all else 0.0,
        "tl_all": tl_all / n_all if n_all else 0.0,
        "p_all": p_all,
        "disc_all": (nt_w, tl_w),
        "n_bp": bp_n,
        "nt_bp": bp_nt / bp_n if bp_n else 0.0,
        "tl_bp": bp_tl / bp_n if bp_n else 0.0,
        "p_bp": p_bp,
        "disc_bp": (bp_nt_w, bp_tl_w),
    }


def _fmt_p(p: float) -> str:
    if p < 0.001:
        return f"p={p:.1e}"
    if p < 0.01:
        return f"p={p:.4f}"
    return f"p={p:.3f}"


def make_fig1(out_dir: Path, deep_suite: Dict[str, Any], all_suite: Dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: 5-model + extended Qwen4 forest plot of b_ops vs b_C
    entries = []
    q4_ext = _load_jsonl(Path("results/qwen4_deep/block1_core_grid.jsonl")) + _load_jsonl(
        Path("results/qwen4_highpower/trend_steps.jsonl")
    )
    entries.append(("Qwen4-35B-A3B\n(steps 1,2,3,4,6)", _bootstrap_exponents(q4_ext, all_suite), "#1e3a8a"))
    for tag, label, mdir, col in MODELS_META:
        b1 = _load_jsonl(mdir / "block1_core_grid.jsonl")
        entries.append((f"{label}\n(steps 1,2,4)", _bootstrap_exponents(b1, deep_suite), col))

    y_pos = np.arange(len(entries))[::-1]
    ax1.axvline(0.0, color="#64748b", ls="--", lw=1.0, zorder=1)
    ax1.axhspan(-0.5, 1.5, color="#fef2f2", alpha=0.65, zorder=0)
    ax1.axhspan(1.5, len(entries) - 0.5, color="#eff6ff", alpha=0.45, zorder=0)

    for i, (lbl, e, _col) in enumerate(entries):
        y = y_pos[i]
        # b_ops
        ax1.errorbar(
            e["b_ops"], y + 0.14,
            xerr=[[e["b_ops"] - e["b_ops_ci"][0]], [e["b_ops_ci"][1] - e["b_ops"]]],
            fmt="o", color="#1d4ed8", ecolor="#1d4ed8", capsize=3, lw=1.8, ms=6.5,
            label="b_ops (eval_steps_per_input)" if i == 0 else None,
        )
        # b_C
        ax1.errorbar(
            e["b_C"], y - 0.14,
            xerr=[[e["b_C"] - e["b_C_ci"][0]], [e["b_C_ci"][1] - e["b_C"]]],
            fmt="s", color="#ea580c", ecolor="#ea580c", capsize=3, lw=1.8, ms=6.0,
            label="b_C (search space C(n,k))" if i == 0 else None,
        )
        if e["b_ops"] > 0 and e["b_C"] > 0.02:
            ratio = e["b_ops"] / e["b_C"]
            ax1.text(e["b_ops_ci"][1] + 0.05, y + 0.06, f"{ratio:.1f}x", fontsize=8.5, fontweight="bold", color="#1e3a8a", va="center")
        elif e["b_ops"] < -0.5:
            ax1.text(e["b_ops_ci"][0] - 0.04, y + 0.14, "effort\ncollapse", fontsize=7.5, color="#b91c1c", ha="right", va="center", style="italic")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[0] for x in entries], fontsize=8.5)
    ax1.set_xlim(-1.48, 1.38)
    ax1.set_ylim(-0.55, len(entries) - 0.35)
    ax1.set_xlabel("Log-log token scaling exponent (95% bootstrap CI)", fontsize=9.5)
    ax1.set_title("A. Scaling Exponents Across 5 Open-Weights Models", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)
    ax1.text(-1.40, 5.28, "Strong Reasoning:\nb_ops ≈ 6.4–8.5× b_C", fontsize=8.0, color="#1e3a8a", ha="left", va="top", fontweight="bold")
    ax1.text(1.33, 1.35, "Under-Thinking:\nnegative b_ops", fontsize=8.0, color="#991b1b", ha="right", va="top", fontweight="bold")

    # Panel B: Qwen4 extended steps=1,2,3,4,6 smooth accuracy vs mean_executed_ops
    by_c = defaultdict(list)
    by_cell = defaultdict(list)
    for r in q4_ext:
        g = all_suite[r["id"]]["scoring_guide"]
        by_cell[(g["exact_stats"]["num_subsets"], g["steps_per_func"])].append(r)
    for (c, s), rs in sorted(by_cell.items()):
        ops = float(np.mean([all_suite[r["id"]]["scoring_guide"]["exact_stats"]["mean_executed_ops"] for r in rs]))
        ex = float(np.mean([r["metrics"]["exact_optimal"] for r in rs])) * 100.0
        by_c[c].append((ops, ex, s))

    c_styles = [
        (56, "C = 56 (n=8, k=3)", "#0f766e", "o"),
        (210, "C = 210 (n=10, k=4)", "#2563eb", "s"),
        (495, "C = 495 (n=12, k=4)", "#d97706", "^"),
        (2002, "C = 2,002 (n=14, k=5)", "#dc2626", "D"),
    ]
    for c_val, lbl, col, mk in c_styles:
        pts = sorted(by_c[c_val])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax2.plot(xs, ys, marker=mk, color=col, lw=2.0, ms=6.2, label=lbl)
        for ops, ex, s in pts:
            if (c_val == 56 and s in (1, 6)) or (c_val == 2002 and s in (1, 4)):
                dy = 5 if ex < 85 else -11
                ax2.annotate(f"s={s}", (ops, ex), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7.5, color=col)

    ax2.set_xlabel("Mean executed AST ops per subset (eval_steps_per_input)", fontsize=9.5)
    ax2.set_ylabel("Exact-optimal accuracy (%)", fontsize=9.5)
    ax2.set_ylim(-3, 108)
    ax2.set_xlim(4, 78)
    ax2.grid(alpha=0.25, ls=":")
    ax2.set_title("B. Qwen4-35B-A3B Smooth Accuracy vs. Eval Depth (s ∈ {1,2,3,4,6})", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_dir / "mm_fig1_exponents_multimodel.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(out_dir: Path) -> None:
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.6), gridspec_kw={"width_ratios": [1.25, 0.95, 1.15]})

    hp_dir = Path("results/qwen4_highpower")
    nt = _dedup(_load_jsonl(hp_dir / "hp_notool.jsonl"))
    c12 = {k.replace("_tool_cap12", ""): v for k, v in _dedup(_load_jsonl(hp_dir / "hp_tool_cap12.jsonl")).items()}
    unb = {k.replace("_tool_unbounded", ""): v for k, v in _dedup(_load_jsonl(hp_dir / "hp_tool_unbounded.jsonl")).items()}

    # Panel A: Sign-reversal paradox on N~600 Qwen4 high-power (All vs Both-Parsed)
    nt_2k = {k: v for k, v in nt.items() if k.startswith("hp_n14_k5_s2_")}
    c12_2k = {k: v for k, v in c12.items() if k.startswith("hp_n14_k5_s2_")}
    unb_2k = {k: v for k, v in unb.items() if k.startswith("hp_n14_k5_s2_")}

    m_all_c12 = _pair_metrics(nt, c12)
    m_all_unb = _pair_metrics(nt, unb)
    m_2k_c12 = _pair_metrics(nt_2k, c12_2k)
    m_2k_unb = _pair_metrics(nt_2k, unb_2k)

    groups = [
        f"Pooled\nAll (n={m_all_c12['n_all']})",
        f"C=2,002\nAll (n={m_2k_c12['n_all']})",
        f"Pooled\nParsed (n={m_all_c12['n_bp']})",
        f"C=2,002\nParsed (n={m_2k_c12['n_bp']})",
    ]
    vals_nt = [m_all_c12["nt_all"] * 100, m_2k_c12["nt_all"] * 100, m_all_c12["nt_bp"] * 100, m_2k_c12["nt_bp"] * 100]
    vals_c12 = [m_all_c12["tl_all"] * 100, m_2k_c12["tl_all"] * 100, m_all_c12["tl_bp"] * 100, m_2k_c12["tl_bp"] * 100]
    vals_unb = [m_all_unb["tl_all"] * 100, m_2k_unb["tl_all"] * 100, m_all_unb["tl_bp"] * 100, m_2k_unb["tl_bp"] * 100]

    x = np.arange(len(groups))
    w = 0.25
    b1 = ax1.bar(x - w, vals_nt, w, color="#1d4ed8", label="No-Tool")
    b2 = ax1.bar(x, vals_c12, w, color="#dc2626", label="Tool (cap 12)")
    b3 = ax1.bar(x + w, vals_unb, w, color="#0f766e", label="Tool (unbounded)")
    ax1.axvline(1.5, color="#94a3b8", ls="--", lw=1.0)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0)

    p_labels = [
        (0, _fmt_p(m_all_c12["p_all"]), "#0f766e", "Tool +4.6pp"),
        (1, _fmt_p(m_2k_c12["p_all"]), "#0f766e", "Tool +6.5pp"),
        (2, _fmt_p(m_all_c12["p_bp"]), "#b91c1c", "cap12 −8.6pp"),
        (3, _fmt_p(m_2k_c12["p_bp"]), "#b91c1c", "cap12 −10.7pp"),
    ]
    for xi, ptxt, col, tag in p_labels:
        ax1.text(xi, 111.0, f"{tag}\n({ptxt})", ha="center", va="top", fontsize=7.2, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=7.8)
    ax1.set_ylabel("Exact-optimal accuracy (%)", fontsize=9.2)
    ax1.set_ylim(0, 115)
    ax1.set_title("A. High-Power Sign Reversal (Qwen4, N=597)", fontsize=10.0, fontweight="bold", pad=8)
    ax1.legend(loc="lower center", ncol=3, fontsize=7.1, frameon=True, facecolor="white", framealpha=0.95)

    # Panel B: Calls-used histogram under cap12 vs unbounded (Budget-Induced Call Aversion)
    calls_c12 = [int(v.get("num_tool_calls") or 0) for v in c12.values() if v["metrics"]["parse_ok"]]
    calls_unb = [min(int(v.get("num_tool_calls") or 0), 30) for v in unb.values() if v["metrics"]["parse_ok"]]
    bins = np.arange(0, 32, 2) - 0.5
    ax2.hist(calls_c12, bins=bins, density=True, alpha=0.72, color="#dc2626", label=f"cap 12 (mean {np.mean(calls_c12):.1f})")
    ax2.hist(calls_unb, bins=bins, density=True, alpha=0.52, color="#0f766e", label=f"unbounded (mean {np.mean([int(v.get('num_tool_calls') or 0) for v in unb.values() if v['metrics']['parse_ok']]):.1f})")
    ax2.axvline(12.0, color="#7f1d1d", ls="--", lw=1.4, label="cap = 12 limit")
    ax2.set_xlabel("Tool calls used (parsed runs; ≥30 clipped)", fontsize=9.0)
    ax2.set_ylabel("Density", fontsize=9.0)
    ax2.set_xlim(-0.5, 31)
    ax2.set_title("B. Budget-Induced Call Aversion", fontsize=10.0, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")

    # Panel C: 5-model replication tool effect on shared N=36 suite (All-tasks exact + percentile)
    m_labels = []
    nt_ex, c12_ex, unb_ex = [], [], []
    for _tag, lbl, mdir, _col in MODELS_META:
        b1m = _dedup(_load_jsonl(mdir / "block1_core_grid.jsonl"))
        b4 = _load_jsonl(mdir / "block4_tool_ablation.jsonl")
        mc = _pair_metrics(b1m, {r["id"].replace("_tool_cap12", ""): r for r in b4 if r["id"].endswith("_tool_cap12")})
        mu = _pair_metrics(b1m, {r["id"].replace("_tool_unbounded", ""): r for r in b4 if r["id"].endswith("_tool_unbounded")})
        m_labels.append(lbl.replace("-", "-\n", 1))
        nt_ex.append(mc["nt_all"] * 100)
        c12_ex.append(mc["tl_all"] * 100)
        unb_ex.append(mu["tl_all"] * 100)

    xm = np.arange(len(m_labels))
    wm = 0.26
    ax3.bar(xm - wm, nt_ex, wm, color="#1d4ed8", label="No-Tool")
    ax3.bar(xm, c12_ex, wm, color="#dc2626", label="Tool (cap 12)")
    ax3.bar(xm + wm, unb_ex, wm, color="#0f766e", label="Tool (unbounded)")
    ax3.set_xticks(xm)
    ax3.set_xticklabels(m_labels, fontsize=7.5)
    ax3.set_ylabel("All-tasks exact accuracy (%)", fontsize=9.0)
    ax3.set_ylim(0, 108)
    ax3.set_title("C. 5-Model Tool Ablation (Shared N=36)", fontsize=10.0, fontweight="bold", pad=8)
    ax3.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(out_dir / "mm_fig2_tool_paradox_highpower.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(out_dir: Path) -> None:
    plt.rcParams.update({"font.size": 8.8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.6), sharey=True)
    ts_sil = [0, 500, 1000, 2000, 4000, 8000]
    ts_inf = [500, 1000, 2000, 4000]

    for ax, (_tag, lbl, mdir, col) in zip(axes, MODELS_META):
        b2 = _load_jsonl(mdir / "block2_silent_prefix.jsonl")
        b3 = _load_jsonl(mdir / "block3_informed_budget.jsonl")
        s_map = defaultdict(list)
        for r in b2:
            s_map[int(r["target_tokens"])].append(r)
        i_map = defaultdict(list)
        for r in b3:
            i_map[int(r["target_tokens"])].append(r)

        s_ex = [np.mean([r["metrics"]["exact_optimal"] for r in s_map[t]]) * 100 for t in ts_sil]
        s_pct = [np.mean([r["metrics"]["percentile_rank"] for r in s_map[t]]) * 100 for t in ts_sil]
        i_ex = [np.mean([r["metrics"]["exact_optimal"] for r in i_map[t]]) * 100 for t in ts_inf]
        i_pct = [np.mean([r["metrics"]["percentile_rank"] for r in i_map[t]]) * 100 for t in ts_inf]
        sf_4k = np.mean([bool(r.get("self_finished")) for r in i_map[4000]]) * 100

        xs_s = [t / 1000.0 for t in ts_sil]
        xs_i = [t / 1000.0 for t in ts_inf]
        ax.plot(xs_s, s_ex, "-o", color="#1d4ed8", lw=1.8, ms=4.5, label="Silent exact%")
        ax.plot(xs_i, i_ex, "-s", color="#ea580c", lw=1.8, ms=4.5, label="Informed exact%")
        ax.plot(xs_s, s_pct, "--o", color="#60a5fa", lw=1.2, ms=3.2, alpha=0.85, label="Silent pct×100")
        ax.plot(xs_i, i_pct, "--s", color="#fb923c", lw=1.2, ms=3.2, alpha=0.85, label="Informed pct×100")
        ax.set_title(f"{lbl}\n(self-fin@4k: {sf_4k:.0f}%)", fontsize=9.0, fontweight="bold", color=col)
        ax.set_xlabel("Token budget T (k)", fontsize=8.5)
        ax.set_xticks([0, 2, 4, 8])
        ax.set_ylim(-3, 105)
        ax.grid(alpha=0.25, ls=":")

    axes[0].set_ylabel("Exact % / Percentile × 100", fontsize=9.0)
    axes[0].legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white")
    fig.suptitle("Silent Own-Trace Prefix Cutoff vs. Informed Token Budget Across 5 Models (N=36 Paired Tasks)", fontsize=10.8, fontweight="bold", y=1.03)
    fig.tight_layout(w_pad=0.9)
    fig.savefig(out_dir / "mm_fig3_budget_curves_multimodel.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4(out_dir: Path, deep_suite: Dict[str, Any]) -> None:
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Panel A: Effort collapse (median completion tokens vs steps_per_func = 1, 2, 4)
    steps_vals = [1, 2, 4]
    for _tag, lbl, mdir, col in MODELS_META:
        b1 = _load_jsonl(mdir / "block1_core_grid.jsonl")
        by_s = defaultdict(list)
        for r in b1:
            s = deep_suite[r["id"]]["scoring_guide"]["steps_per_func"]
            by_s[s].append(int((r.get("usage") or {}).get("completion_tokens") or 0))
        meds = [float(np.median(by_s[s])) for s in steps_vals]
        ax1.plot(steps_vals, meds, "-o", color=col, lw=2.2, ms=6.5, label=lbl)

    ax1.set_yscale("log")
    ax1.set_xticks(steps_vals)
    ax1.set_xticklabels(["steps = 1\n(~11 ops)", "steps = 2\n(~23 ops)", "steps = 4\n(~47 ops)"])
    ax1.set_ylabel("Median completion tokens (log scale)", fontsize=9.5)
    ax1.set_ylim(60, 34000)
    ax1.axhline(20000, color="#64748b", ls=":", lw=1.1)
    ax1.text(1.05, 22500, "20k hard cap", fontsize=7.8, color="#475569")
    ax1.annotate("Effort collapse\n(799 → 117 toks)", xy=(3.96, 117), xytext=(2.25, 76),
                 arrowprops={"arrowstyle": "->", "color": "#d97706", "lw": 1.4},
                 fontsize=8.2, color="#b45309", fontweight="bold")
    ax1.grid(alpha=0.25, ls=":")
    ax1.set_title("A. Token Effort vs. Evaluation Depth (All 5 Models)", fontsize=10.3, fontweight="bold", pad=8)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)

    # Panel B: Appendix A unfiltered greedy overrides across all 5 models
    ovs = [0, 1, 2, 3]
    for _tag, lbl, mdir, col in MODELS_META:
        b5 = _load_jsonl(mdir / "block5_greedy_diag.jsonl")
        by_ov = defaultdict(list)
        for r in b5:
            ov = min(int(deep_suite[r["id"]]["scoring_guide"]["exact_stats"]["num_greedy_overrides"]), 3)
            by_ov[ov].append(float(r["metrics"]["exact_optimal"]) * 100.0)
        ys = [float(np.mean(by_ov[o])) for o in ovs]
        ax2.plot(ovs, ys, "-o", color=col, lw=2.1, ms=6.2, label=lbl)

    ax2.set_xticks(ovs)
    ax2.set_xticklabels(["0\n(n=11)", "1\n(n=9)", "2\n(n=15)", "3–4\n(n=5)"])
    ax2.set_xlabel("Sequential-greedy overrides required (num_greedy_overrides)", fontsize=9.3)
    ax2.set_ylabel("Exact-optimal accuracy (%)", fontsize=9.3)
    ax2.set_ylim(-4, 108)
    ax2.grid(alpha=0.25, ls=":")
    ax2.set_title("B. Appendix A Greedy Diagnostic (Unfiltered N=40)", fontsize=10.3, fontweight="bold", pad=8)
    ax2.legend(loc="center right", fontsize=7.8, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_dir / "mm_fig4_effort_collapse_and_greedy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig5_cap_x_explore(out_dir: Path) -> Path | None:
    d2x2 = Path("results/qwen4_tool_2x2")
    if not (d2x2 / "silent_cap12_neutral.jsonl").exists():
        return None

    def load_map(path: Path, strip_suffix: str = "") -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for l in path.read_text().splitlines():
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get("error"):
                continue
            rid = str(r["id"])
            if strip_suffix and rid.endswith(strip_suffix):
                rid = rid[: -len(strip_suffix)]
            out[rid] = r
        return out

    pids = [f"hp_n14_k5_s2_{i:03d}" for i in range(150)]
    nt = load_map(Path("results/qwen4_highpower/hp_notool.jsonl"))
    specs = [
        ("No-Tool\n(0 calls)", nt, "#1d4ed8"),
        ("Stated 12\nNormal", load_map(Path("results/qwen4_highpower/hp_tool_cap12.jsonl"), "_tool_cap12"), "#dc2626"),
        ("Hidden 12\nNormal", load_map(d2x2 / "silent_cap12_neutral.jsonl", "__silent_cap12_neutral"), "#ea580c"),
        ("Stated 12\nExplore", load_map(d2x2 / "stated_cap12_explore.jsonl", "__stated_cap12_explore"), "#d97706"),
        ("Hidden 12\nExplore", load_map(d2x2 / "silent_cap12_explore.jsonl", "__silent_cap12_explore"), "#b91c1c"),
        ("Unlimited\nNormal", load_map(Path("results/qwen4_highpower/hp_tool_unbounded.jsonl"), "_tool_unbounded"), "#0f766e"),
    ]

    labels, bp_acc, p_vals, mean_calls, med_toks, colors = [], [], [], [], [], []
    for lbl, cmap, col in specs:
        sub = [p for p in pids if p in cmap and p in nt]
        bp_sub = [p for p in sub if nt[p]["metrics"]["parse_ok"] and cmap[p]["metrics"]["parse_ok"]]
        acc = float(np.mean([cmap[p]["metrics"]["exact_optimal"] for p in bp_sub])) * 100.0
        nt_w = sum(1 for p in bp_sub if nt[p]["metrics"]["exact_optimal"] and not cmap[p]["metrics"]["exact_optimal"])
        tl_w = sum(1 for p in bp_sub if cmap[p]["metrics"]["exact_optimal"] and not nt[p]["metrics"]["exact_optimal"])
        pval = float(binomtest(nt_w, nt_w + tl_w, 0.5).pvalue) if (nt_w + tl_w) else 1.0
        mc = float(np.mean([int(cmap[p].get("num_tool_calls") or 0) for p in sub]))
        mt = float(np.median([int((cmap[p].get("usage") or {}).get("completion_tokens") or 0) for p in sub if cmap[p]["metrics"]["parse_ok"]])) / 1000.0
        labels.append(lbl)
        bp_acc.append(acc)
        p_vals.append(pval)
        mean_calls.append(mc)
        med_toks.append(mt)
        colors.append(col)

    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0]})

    x = np.arange(len(labels))
    bars = ax1.bar(x, bp_acc, width=0.62, color=colors, alpha=0.92)
    ax1.axhline(bp_acc[0], color="#1d4ed8", ls="--", lw=1.2, alpha=0.7)
    ax1.axvspan(0.5, 4.5, color="#fef2f2", alpha=0.55, zorder=0)
    for i, bar in enumerate(bars):
        h = bar.get_height()
        txt = f"{h:.1f}%"
        if 1 <= i <= 5:
            txt += f"\n({_fmt_p(p_vals[i])})"
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, txt, ha="center", va="bottom", fontsize=7.6,
                 fontweight="bold" if 1 <= i <= 4 else "normal",
                 color="#991b1b" if 1 <= i <= 4 else "#1e293b")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Finished-run exact accuracy (%)", fontsize=9.3)
    ax1.set_title("A. Cap Disclosure × Exploration Instruction (C=2,002, N=150)", fontsize=9.8, fontweight="bold", pad=8)
    ax1.text(2.5, 106.0, "Cap Disclosure × Exploration Instruction\n(all 4 cap-12 conditions p < 0.036 vs. No-Tool)", ha="center", va="top", fontsize=7.8, color="#991b1b", fontweight="bold")

    # Panel B: Dual-axis Mean Tool Calls (bars) vs Median Thinking Tokens (line)
    w2 = 0.55
    b_calls = ax2.bar(x, mean_calls, width=w2, color="#94a3b8", alpha=0.75, label="Mean tool calls")
    for bar, mc in zip(b_calls, mean_calls):
        ax2.text(bar.get_x() + bar.get_width() / 2, mc + 0.25, f"{mc:.1f}", ha="center", va="bottom", fontsize=7.8, color="#334155")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Mean tool calls used", fontsize=9.3, color="#334155")
    ax2.set_ylim(0, 14.5)
    ax2.axhline(12.0, color="#991b1b", ls=":", lw=1.1)
    ax2.text(0.05, 12.25, "12-call cap", fontsize=7.5, color="#991b1b")

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.plot(x, med_toks, "-o", color="#1d4ed8", lw=2.2, ms=6.5, label="Median thinking tokens (k)")
    for xi, mt in zip(x, med_toks):
        dy = 8 if xi == 0 else -15
        ax2b.annotate(f"{mt:.1f}k", (xi, mt), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=7.8, color="#1e3a8a", fontweight="bold")
    ax2b.set_ylabel("Median completion tokens (k, finished runs)", fontsize=9.3, color="#1e3a8a")
    ax2b.set_ylim(5.5, 15.2)
    ax2.set_title("B. More Calls (2.8 → 9.4) Did Not Restore Thinking Depth", fontsize=9.8, fontweight="bold", pad=8)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=7.8, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=2.2)
    out_path = out_dir / "mm_fig5_cap_disclosure_x_exploration.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_multimodel_figures(out_dir: str | Path = "paper/figures") -> List[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    deep_suite = {r["id"]: r for r in _load_jsonl(Path("results/qwen4_deep/suite.jsonl"))}
    hp_suite = {r["id"]: r for r in _load_jsonl(Path("results/qwen4_highpower/suite.jsonl"))}
    all_suite = {**deep_suite, **hp_suite}

    make_fig1(out, deep_suite, all_suite)
    make_fig2(out)
    make_fig3(out)
    make_fig4(out, deep_suite)
    paths = [
        out / "mm_fig1_exponents_multimodel.png",
        out / "mm_fig2_tool_paradox_highpower.png",
        out / "mm_fig3_budget_curves_multimodel.png",
        out / "mm_fig4_effort_collapse_and_greedy.png",
    ]
    p5 = make_fig5_cap_x_explore(out)
    if p5 is not None:
        paths.append(p5)
    return paths


if __name__ == "__main__":
    paths = generate_all_multimodel_figures()
    for p in paths:
        print("Wrote", p)
