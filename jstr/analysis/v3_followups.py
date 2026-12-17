"""
Analysis for the December 2026 v3 follow-ups (see paper/PREREG_v3_followups.md).

  python3 -m jstr.analysis.v3_followups            # everything available so far
Writes paper/data/v3_followups_summary.json (committed: every number the paper quotes from
these runs comes from this file) and paper/data/v3_instance_landscapes.json.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from jstr.analysis.landscape import interaction_spectrum
from jstr.tasks.binary_fast import eval_all_binary_numpy

R1 = Path("results/v3_binary_v41_flash")
RF = Path("results/v3_followups")
OUT = Path("paper/data")
MODELS = {
    "deepseek_v41_flash": "deepseek/deepseek-v4.1-flash",
    "qwen4_35b_a3b": "qwen/qwen4-35b-a3b",
    "gpt_oss_120b": "openai/gpt-oss-120b (high)",
    "qwen38_flash": "qwen/qwen3.8-flash",
}
CAP = 65_536


# ----------------------------------------------------------------------------- helpers
def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Valid records only, last record per id wins."""
    if not path.exists():
        return []
    by_id: Dict[str, Dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("error"):
                by_id[r["id"]] = r
    return list(by_id.values())


def code_lines(guide: Dict[str, Any]) -> int:
    """Lines of function body (excluding `def` and `return`) across f1..fn."""
    return sum(d["source"].count("\n") - 1 for d in guide["funcs_source"])


def ols(y: np.ndarray, cols: Sequence[np.ndarray]) -> Tuple[np.ndarray, float]:
    X = np.column_stack([np.ones(len(y))] + list(cols))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    return beta, float(1 - res.var() / y.var())


def boot_ci(y: np.ndarray, cols: Sequence[np.ndarray], idx: int, reps: int = 4000, seed: int = 0) -> List[float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(reps):
        s = rng.integers(0, n, n)
        b, _ = ols(y[s], [c[s] for c in cols])
        vals.append(b[idx])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def wilson(k: int, n: int, z: float = 1.96) -> List[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def mcnemar(a: Sequence[int], b: Sequence[int]) -> Dict[str, Any]:
    """Exact two-sided McNemar. Returns discordant counts (a-only wins, b-only wins) and p."""
    b10 = sum(1 for x, y in zip(a, b) if x and not y)
    b01 = sum(1 for x, y in zip(a, b) if y and not x)
    n, m = b10 + b01, min(b10, b01)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(m + 1)) / 2**n) if n else 1.0
    return {"a_only": b10, "b_only": b01, "p": p}


def wilcoxon_p(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return None
    d = np.asarray(a) - np.asarray(b)
    if np.all(d == 0):
        return 1.0
    return float(wilcoxon(a, b, zero_method="wilcox").pvalue)


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    order = sorted(pvals, key=pvals.get)
    m, out, running = len(order), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


# ----------------------------------------------------------------------------- landscapes
def instance_landscapes() -> Dict[str, Dict[str, Any]]:
    """Walsh interaction spectrum for every distinct instance we evaluated (cached)."""
    cache_path = OUT / "v3_instance_landscapes.json"
    cache: Dict[str, Dict[str, Any]] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    sources: List[Tuple[str, Dict[str, Any]]] = []
    for r in load_jsonl(R1 / "block2_unconstrained_grid.jsonl"):
        sources.append((r["id"], r["scoring_guide_summary"]))
    for name in ("largen", "trap"):
        p = RF / "suites" / f"{name}.json"
        if p.exists():
            for rec in json.loads(p.read_text()):
                key = rec["id"].split("__")[0]
                sources.append((key, rec["scoring_guide"]))
    changed = False
    for key, guide in sources:
        if key in cache:
            continue
        scores = eval_all_binary_numpy([d["source"] for d in guide["funcs_source"]], guide["init_state"])
        spec = interaction_spectrum(scores)
        spec.update({"n": guide["num_items"], "s": guide["steps_per_func"], "lines": code_lines(guide)})
        cache[key] = spec
        changed = True
    if changed:
        OUT.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=0))
    return cache


# ----------------------------------------------------------------------------- scaling
def _per_function_statement_cost() -> float:
    """Median thinking tokens per executed function-statement in draft-1 Block 1 (|S| x s)."""
    rs = load_jsonl(R1 / "block1_manual_eval_cal.jsonl")
    vals = [
        r["usage"]["completion_tokens"]
        / (len(r["scoring_guide_summary"]["target_indices"]) * r["scoring_guide_summary"]["steps_per_func"])
        for r in rs
    ]
    return float(np.median(vals))


def _scaling_rows(records: Iterable[Dict[str, Any]], land: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for r in records:
        g = r["scoring_guide_summary"]
        spec = land.get(r["id"].split("__")[0], {})
        rows.append(
            {
                "id": r["id"],
                "n": g["num_items"],
                "s": g["steps_per_func"],
                "lines": code_lines(g),
                "tokens": r["usage"]["completion_tokens"],
                "capped": bool(r["hit_token_cap"]),
                "optimal": int(r["metrics"]["exact_optimal"]),
                "pct": float(r["metrics"]["percentile_rank"]),
                "additive_r2": spec.get("additive_r2"),
                "pairwise_r2": spec.get("pairwise_r2"),
                "beyond_pairwise": spec.get("beyond_pairwise"),
                "mean_order": spec.get("mean_order"),
            }
        )
    return rows


def scaling_analysis(land: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    old = _scaling_rows(load_jsonl(R1 / "block2_unconstrained_grid.jsonl"), land)
    new = _scaling_rows(load_jsonl(RF / "deepseek_v41_flash" / "largen.jsonl"), land)
    stmt_cost = _per_function_statement_cost()
    out: Dict[str, Any] = {"per_function_statement_tokens": stmt_cost}

    u = [r for r in old if not r["capped"]]
    t = np.log([r["tokens"] for r in u])
    n = np.array([r["n"] for r in u], float)
    s = np.array([r["s"] for r in u], float)
    L = np.array([r["lines"] for r in u], float)
    fits = {
        "two_knob_2n": ([n * math.log(2), np.log(s)], ["b_C (per log 2^n)", "b_s"]),
        "power": ([np.log(n), np.log(s)], ["b_n", "b_s"]),
        "exponential": ([n, np.log(s)], ["c_n (per +1 n)", "b_s"]),
        "code_size_ns": ([np.log(n * s)], ["b_ns"]),
        "code_lines": ([np.log(L)], ["b_lines"]),
    }
    fit_out, betas = {}, {}
    for name, (cols, labels) in fits.items():
        b, r2 = ols(t, cols)
        betas[name] = b
        fit_out[name] = {
            "R2": r2,
            "intercept": float(b[0]),
            "coefs": {lab: float(v) for lab, v in zip(labels, b[1:])},
            "ci95": {lab: boot_ci(t, cols, i + 1) for i, lab in enumerate(labels)},
        }
    out["draft1_fits"] = fit_out
    out["draft1_n_uncapped"] = len(u)

    # Read-throughs: thinking tokens / (per-statement cost x n x s)
    cells = defaultdict(list)
    for r in old + new:
        cells[(r["n"], r["s"])].append(r)
    cell_rows = []
    for (cn, cs), rs in sorted(cells.items()):
        toks = [r["tokens"] for r in rs]
        cell_rows.append(
            {
                "n": cn,
                "s": cs,
                "count": len(rs),
                "median_tokens": float(np.median(toks)),
                "optimal": sum(r["optimal"] for r in rs),
                "capped": sum(r["capped"] for r in rs),
                "median_read_throughs": float(np.median([r["tokens"] / (stmt_cost * r["n"] * r["s"]) for r in rs])),
                "median_additive_r2": _med(r["additive_r2"] for r in rs),
                "median_pairwise_r2": _med(r["pairwise_r2"] for r in rs),
                "median_beyond_pairwise": _med(r["beyond_pairwise"] for r in rs),
                "source": "large_n" if cn > 14 else "draft1_block2",
            }
        )
    out["cells"] = cell_rows
    allrt = [r["tokens"] / (stmt_cost * r["n"] * r["s"]) for r in old]
    out["read_throughs_draft1"] = {"median": float(np.median(allrt)), "iqr": np.percentile(allrt, [25, 75]).tolist()}
    # Do read-throughs trend with the knobs inside the grid? (uncapped runs)
    rt = np.log([r["tokens"] / (stmt_cost * r["n"] * r["s"]) for r in u])
    brt, _ = ols(rt, [np.log(n), np.log(s)])
    out["read_throughs_trend_grid"] = {
        "slope_log_n": float(brt[1]),
        "slope_log_n_ci95": boot_ci(rt, [np.log(n), np.log(s)], 1),
        "slope_log_s": float(brt[2]),
        "slope_log_s_ci95": boot_ci(rt, [np.log(n), np.log(s)], 2),
        "range_single_runs": [float(np.exp(rt.min())), float(np.exp(rt.max()))],
    }

    # Large-n out-of-sample test
    if new:
        nu = [r for r in new if not r["capped"]]
        y = np.log([r["tokens"] for r in nu])
        nn = np.array([r["n"] for r in nu], float)
        ss = np.array([r["s"] for r in nu], float)
        LL = np.array([r["lines"] for r in nu], float)
        bP, bE, bL = betas["power"], betas["exponential"], betas["code_lines"]
        preds = {
            "power": bP[0] + bP[1] * np.log(nn) + bP[2] * np.log(ss),
            "exponential": bE[0] + bE[1] * nn + bE[2] * np.log(ss),
            "code_lines": bL[0] + bL[1] * np.log(LL),
        }
        out["large_n"] = {
            "evaluated": len(new),
            "uncapped": len(nu),
            "capped": len(new) - len(nu),
            "optimal": sum(r["optimal"] for r in new),
            "oos_mse_log": {k: float(np.mean((y - v) ** 2)) for k, v in preds.items()},
            "oos_mean_log_bias": {k: float(np.mean(y - v)) for k, v in preds.items()},
        }
        # How robust is the verdict? Per held-out cell, without n = 24, and a bootstrap over runs.
        per_cell = []
        for key in sorted({(r["n"], r["s"]) for r in nu}):
            m = (nn == key[0]) & (ss == key[1])
            obs = float(np.median(np.exp(y[m])))
            pc = {k: float(np.exp(np.median(v[m]))) for k, v in preds.items()}
            per_cell.append(
                {
                    "n": key[0],
                    "s": key[1],
                    "count": int(m.sum()),
                    "observed_median": obs,
                    "predicted": pc,
                    "closer": min(("power", "exponential"), key=lambda k: abs(math.log(obs / pc[k]))),
                }
            )
        out["large_n"]["per_cell"] = per_cell
        keep = nn < 24
        out["large_n"]["oos_mse_log_without_n24"] = {k: float(np.mean((y[keep] - v[keep]) ** 2)) for k, v in preds.items()}
        rng = np.random.default_rng(0)
        se_p, se_e = (y - preds["power"]) ** 2, (y - preds["exponential"]) ** 2
        diffs = []
        for _ in range(4000):
            i = rng.integers(0, len(y), len(y))
            diffs.append(float(np.mean(se_e[i]) - np.mean(se_p[i])))
        out["large_n"]["mse_exp_minus_power"] = {
            "estimate": float(np.mean(se_e) - np.mean(se_p)),
            "ci95": np.percentile(diffs, [2.5, 97.5]).tolist(),
            "share_exponential_wins": float(np.mean(np.array(diffs) < 0)),
        }
        # Refit exponents at s = 1 over n = 7..24
        s1 = [r for r in old + new if r["s"] == 1 and not r["capped"]]
        y1 = np.log([r["tokens"] for r in s1])
        n1 = np.array([r["n"] for r in s1], float)
        bp, r2p = ols(y1, [np.log(n1)])
        be, r2e = ols(y1, [n1])
        local = {}
        for label, lo, hi in (("n7_14", 7, 14), ("n16_24", 16, 24)):
            m = (n1 >= lo) & (n1 <= hi)
            local[label] = float(ols(y1[m], [np.log(n1[m])])[0][1])
        out["large_n"]["s1_refit"] = {
            "local_power_exponents": local,
            "count": len(s1),
            "power_exponent": float(bp[1]),
            "power_exponent_ci95": boot_ci(y1, [np.log(n1)], 1),
            "power_R2": r2p,
            "exponential_rate_per_n": float(be[1]),
            "exponential_R2": r2e,
        }
        # Exploratory (not pre-registered): at s = 1 jointness rises with n; does it explain tokens
        # beyond n itself?
        b1j = np.array([r["beyond_pairwise"] for r in s1])
        bj, r2j = ols(y1, [np.log(n1), b1j])
        g1 = [r for r in s1 if r["n"] <= 14]
        yg, ng, bg = np.log([r["tokens"] for r in g1]), np.log([r["n"] for r in g1]), np.array([r["beyond_pairwise"] for r in g1])
        bgj, r2gj = ols(yg, [ng, bg])
        out["large_n"]["s1_tokens_vs_interaction"] = {
            "count": len(s1),
            "R2_log_n": ols(y1, [np.log(n1)])[1],
            "R2_log_n_plus_beyond_pairwise": r2j,
            "coef_beyond_pairwise": float(bj[2]),
            "coef_ci95": boot_ci(y1, [np.log(n1), b1j], 2),
            "corr_n_beyond_pairwise": float(np.corrcoef(n1, b1j)[0, 1]),
            "grid_only": {"count": len(g1), "coef_beyond_pairwise": float(bgj[2]), "coef_ci95": boot_ci(yg, [ng, bg], 2)},
        }
        y_all = np.log([r["tokens"] for r in old + new if not r["capped"]])
        L_all = np.array([r["lines"] for r in old + new if not r["capped"]], float)
        b_all, r2_all = ols(y_all, [np.log(L_all)])
        out["code_lines_fit_all"] = {
            "count": len(y_all),
            "slope": float(b_all[1]),
            "slope_ci95": boot_ci(y_all, [np.log(L_all)], 1),
            "R2": r2_all,
        }

    # Does interaction structure explain tokens or accuracy beyond code size?
    lu = [r for r in old if not r["capped"] and r["beyond_pairwise"] is not None]
    if lu:
        y = np.log([r["tokens"] for r in lu])
        Lc = np.log([r["lines"] for r in lu])
        bp = np.array([r["beyond_pairwise"] for r in lu])
        b0, r20 = ols(y, [Lc])
        b1, r21 = ols(y, [Lc, bp])
        out["tokens_vs_interaction"] = {
            "R2_code_lines": r20,
            "R2_code_lines_plus_beyond_pairwise": r21,
            "coef_beyond_pairwise": float(b1[2]),
            "coef_ci95": boot_ci(y, [Lc, bp], 2),
            "corr_residual_beyond_pairwise": float(np.corrcoef(y - (b0[0] + b0[1] * Lc), bp)[0, 1]),
        }
        # Within-cell comparison: instances with identical n and s, so neither knob can confound it.
        # (The pooled fit above mixes cells; the code-length law over-predicts at high s, where
        # jointness is highest, which hides a positive within-cell relation.)
        wc = defaultdict(list)
        for r in lu:
            wc[(r["n"], r["s"])].append(r)
        dy, dl, db = [], [], []
        for v in wc.values():
            my = np.mean([math.log(r["tokens"]) for r in v])
            ml = np.mean([math.log(r["lines"]) for r in v])
            mb = np.mean([r["beyond_pairwise"] for r in v])
            for r in v:
                dy.append(math.log(r["tokens"]) - my)
                dl.append(math.log(r["lines"]) - ml)
                db.append(r["beyond_pairwise"] - mb)
        dy, dl, db = np.array(dy), np.array(dl), np.array(db)
        bw, r2w = ols(dy, [dl, db])
        out["tokens_vs_interaction"]["within_cell"] = {
            "count": len(dy),
            "corr_tokens_beyond_pairwise": float(np.corrcoef(dy, db)[0, 1]),
            "corr_lines_beyond_pairwise": float(np.corrcoef(dl, db)[0, 1]),
            "coef_lines": float(bw[1]),
            "coef_beyond_pairwise": float(bw[2]),
            "coef_ci95": boot_ci(dy, [dl, db], 2),
            "R2": r2w,
            "token_ratio_20_to_50pct": float(math.exp(0.3 * bw[2])),
            # Scale: the within-cell SD of the share beyond pairwise, and the ratio per SD (partial fit,
            # line count held fixed) and for the simple fit drawn in Figure 5b.
            "sd_beyond_pairwise_within_cell": float(db.std(ddof=1)),
            "token_ratio_per_sd": float(math.exp(db.std(ddof=1) * bw[2])),
            "simple_fit_slope": float(ols(dy, [db])[0][1]),
            "simple_fit_ratio_per_sd": float(math.exp(db.std(ddof=1) * ols(dy, [db])[0][1])),
        }
        corr_s = np.corrcoef([r["s"] for r in old], [r["beyond_pairwise"] for r in old])[0, 1]
        corr_n = np.corrcoef([r["n"] for r in old], [r["beyond_pairwise"] for r in old])[0, 1]
        out["interaction_vs_knobs"] = {"corr_s": float(corr_s), "corr_n": float(corr_n)}
        errs = [r for r in old if not r["optimal"]]
        oks = [r for r in old if r["optimal"]]
        # Errors cluster at s = 6, where every instance is more joint; compare each error with the
        # other instances in its own (n, s) cell instead. 0.5 = no relation to jointness.
        within = []
        for r in errs:
            others = [x["beyond_pairwise"] for x in cells[(r["n"], r["s"])] if x["id"] != r["id"]]
            within.append(float(np.mean([o < r["beyond_pairwise"] for o in others])))
        out["interaction_errors_vs_successes"] = {
            "errors": len(errs),
            "median_beyond_pairwise_errors": _med(r["beyond_pairwise"] for r in errs),
            "median_beyond_pairwise_successes": _med(r["beyond_pairwise"] for r in oks),
            "error_within_cell_percentiles": within,
            "mean_error_within_cell_percentile": float(np.mean(within)) if within else None,
        }
    return out


def _med(vals: Iterable[Optional[float]]) -> Optional[float]:
    v = [x for x in vals if x is not None]
    return float(np.median(v)) if v else None


# ----------------------------------------------------------------------------- tool price
TRAP_ARMS = [
    "notool", "notool_B5000", "notool_junkctx", "dummy_tool", "tool_terse",
    "tool_junk180", "tool_junk360", "tool_junk600", "tool_junk1000", "tool_trace360",
]


def _arm_summary(rs: List[Dict[str, Any]]) -> Dict[str, Any]:
    k = sum(int(r["metrics"]["exact_optimal"]) for r in rs)
    calls = [r["num_tool_calls"] for r in rs]
    active = [r for r in rs if r["num_tool_calls"] > 0]
    declined = [r for r in rs if r["num_tool_calls"] == 0]
    resp_tokens = [r["usage"]["tool_resp_tokens_est"] for r in rs]
    per_call = [r["usage"]["tool_resp_tokens_est"] / r["num_tool_calls"] for r in active]
    return {
        "n": len(rs),
        "optimal": k,
        "accuracy": k / len(rs) if rs else None,
        "accuracy_ci95": wilson(k, len(rs)),
        "mean_pct": float(np.mean([r["metrics"]["percentile_rank"] for r in rs])),
        "mean_calls": float(np.mean(calls)),
        "median_calls": float(np.median(calls)),
        "active_runs": len(active),
        "active_optimal": sum(int(r["metrics"]["exact_optimal"]) for r in active),
        "declined_optimal": sum(int(r["metrics"]["exact_optimal"]) for r in declined),
        "mean_thinking_tokens": float(np.mean([r["usage"]["completion_tokens"] for r in rs])),
        "mean_tool_output_tokens": float(np.mean(resp_tokens)),
        "mean_active_thinking_tokens": float(np.mean([r["usage"]["completion_tokens"] for r in active])) if active else None,
        "mean_active_tool_output_tokens": float(np.mean([r["usage"]["tool_resp_tokens_est"] for r in active])) if active else None,
        "charged_tokens_per_call": float(np.median(per_call)) if per_call else None,
        "forced_fallback_rate": float(np.mean([r["used_forced_fallback"] for r in rs])),
        "parse_fail": sum(1 for r in rs if not r["metrics"]["parse_ok"]),
        "providers": sorted({str(r.get("provider")) for r in rs}),
    }


def tool_price_analysis(model_dir: str = "deepseek_v41_flash") -> Dict[str, Any]:
    recs = load_jsonl(RF / model_dir / "trap.jsonl") + load_jsonl(RF / model_dir / "trap_junkctx.jsonl")
    if not recs:
        return {}
    by_arm: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for r in recs:
        arm = r["scoring_guide_summary"]["arm"]
        by_arm[arm][r["scoring_guide_summary"]["task_index"]] = r
    out: Dict[str, Any] = {"arms": {a: _arm_summary(list(v.values())) for a, v in by_arm.items()}}

    def paired(a: str, b: str) -> Dict[str, Any]:
        common = sorted(set(by_arm.get(a, {})) & set(by_arm.get(b, {})))
        xa = [int(by_arm[a][i]["metrics"]["exact_optimal"]) for i in common]
        xb = [int(by_arm[b][i]["metrics"]["exact_optimal"]) for i in common]
        pa = [by_arm[a][i]["metrics"]["percentile_rank"] for i in common]
        pb = [by_arm[b][i]["metrics"]["percentile_rank"] for i in common]
        res = mcnemar(xa, xb)
        res.update({"pairs": len(common), "acc_a": float(np.mean(xa)) if xa else None, "acc_b": float(np.mean(xb)) if xb else None,
                    "wilcoxon_pct_p": wilcoxon_p(pa, pb) if common else None})
        if common:
            d = np.array(xa) - np.array(xb)
            rng = np.random.default_rng(0)
            boots = [float(np.mean(d[rng.integers(0, len(d), len(d))])) for _ in range(4000)]
            res["diff_a_minus_b_ci95"] = np.percentile(boots, [2.5, 97.5]).tolist()
        return res

    tests = {
        "H1_junk360_vs_notool": paired("notool", "tool_junk360"),
        "H2_junk1000_vs_junk360": paired("tool_junk1000", "tool_junk360"),
        "S1_dummy_vs_notool": paired("dummy_tool", "notool"),
        "S2_trace360_vs_junk360": paired("tool_trace360", "tool_junk360"),
        "S3_B5000_vs_notool": paired("notool_B5000", "notool"),
        "S4_terse_vs_notool": paired("tool_terse", "notool"),
        "A1_junkctx_vs_notool": paired("notool_junkctx", "notool"),
        "x_junk180_vs_notool": paired("tool_junk180", "notool"),
        "x_junk600_vs_notool": paired("tool_junk600", "notool"),
        "x_junk1000_vs_notool": paired("tool_junk1000", "notool"),
        # Exploratory contrasts suggested by the audit: price over and above tool presence (vs the
        # dummy tool), and price alone with the same tool prompt (terse vs 360).
        "x_junk360_vs_dummy": paired("tool_junk360", "dummy_tool"),
        "x_junk1000_vs_dummy": paired("tool_junk1000", "dummy_tool"),
        "x_terse_vs_junk360": paired("tool_terse", "tool_junk360"),
    }
    sec = {k: v["p"] for k, v in tests.items() if k[:2] in ("S1", "S2", "S3", "S4") and v["pairs"]}
    for k, p in holm(sec).items():
        tests[k]["p_holm"] = p
    out["tests"] = tests

    # Exploratory selection check: are the instances on which the model chose to call a priced tool
    # harder to begin with? Compare the no-tool arm's accuracy on those same instances.
    sel = {}
    nt = by_arm.get("notool", {})
    for arm in ("tool_terse", "tool_junk180", "tool_junk360", "tool_junk600", "tool_junk1000", "tool_trace360"):
        if arm not in by_arm:
            continue
        act = [i for i, r in by_arm[arm].items() if r["num_tool_calls"] > 0 and i in nt]
        dec = [i for i, r in by_arm[arm].items() if r["num_tool_calls"] == 0 and i in nt]

        def acc(arm_name: str, idx: List[int]) -> Optional[float]:
            return float(np.mean([int(by_arm[arm_name][i]["metrics"]["exact_optimal"]) for i in idx])) if idx else None

        sel[arm] = {
            "calling": {"count": len(act), "arm_accuracy": acc(arm, act), "notool_accuracy_same_instances": acc("notool", act)},
            "declining": {"count": len(dec), "arm_accuracy": acc(arm, dec), "notool_accuracy_same_instances": acc("notool", dec),
                          "dummy_accuracy_same_instances": acc("dummy_tool", [i for i in dec if i in by_arm.get("dummy_tool", {})])},
        }
    out["selection_check"] = sel
    return out


# ----------------------------------------------------------------------------- cross-model
def _calib_medians(model_dir: str) -> Dict[int, float]:
    rs = load_jsonl(RF / model_dir / "calib.jsonl")
    by = defaultdict(list)
    for r in rs:
        by[r["scoring_guide_summary"]["steps_per_func"]].append(r["usage"]["completion_tokens"])
    return {s: float(np.median(v)) for s, v in sorted(by.items())}


def _grid_fit(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    u = [r for r in records if not r["hit_token_cap"]]
    if len(u) < 10:
        return {}
    t = np.log([r["usage"]["completion_tokens"] for r in u])
    n = np.array([r["scoring_guide_summary"]["num_items"] for r in u], float)
    s = np.array([r["scoring_guide_summary"]["steps_per_func"] for r in u], float)
    L = np.array([code_lines(r["scoring_guide_summary"]) for r in u], float)
    bp, r2p = ols(t, [np.log(n), np.log(s)])
    bl, r2l = ols(t, [np.log(L)])
    b2, r22 = ols(t, [n * math.log(2), np.log(s)])
    return {
        "uncapped": len(u),
        "power": {"b_n": float(bp[1]), "b_s": float(bp[2]), "R2": r2p, "b_n_ci95": boot_ci(t, [np.log(n), np.log(s)], 1)},
        "two_knob_2n": {"b_C": float(b2[1]), "b_s": float(b2[2]), "R2": r22, "b_C_ci95": boot_ci(t, [n * math.log(2), np.log(s)], 1)},
        "code_lines": {"slope": float(bl[1]), "R2": r2l, "slope_ci95": boot_ci(t, [np.log(L)], 1)},
        "fitted_tokens_n12_s4": float(np.exp(bp[0] + bp[1] * math.log(12) + bp[2] * math.log(4))),
    }


def _xtrap_tests(by_arm: Dict[str, Dict[int, Dict[str, Any]]]) -> Dict[str, Any]:
    """Each priced arm against no tool: exact McNemar, a paired bootstrap 95% CI on the accuracy
    difference (arm minus no tool), and the same McNemar on pairs where both runs gave an answer."""
    out: Dict[str, Any] = {}
    nt = by_arm.get("notool", {})
    for arm in ("tool_terse", "tool_mid", "tool_high"):
        common = sorted(set(nt) & set(by_arm.get(arm, {})))
        if not common:
            continue
        a = np.array([int(nt[i]["metrics"]["exact_optimal"]) for i in common])
        b = np.array([int(by_arm[arm][i]["metrics"]["exact_optimal"]) for i in common])
        res = mcnemar(list(a), list(b))
        rng = np.random.default_rng(0)
        d = b - a
        boots = [float(np.mean(d[rng.integers(0, len(d), len(d))])) for _ in range(4000)]
        res["diff_arm_minus_notool"] = float(np.mean(d))
        res["diff_ci95"] = np.percentile(boots, [2.5, 97.5]).tolist()
        both = [i for i in common if nt[i]["metrics"]["parse_ok"] and by_arm[arm][i]["metrics"]["parse_ok"]]
        bt = mcnemar(
            [int(nt[i]["metrics"]["exact_optimal"]) for i in both],
            [int(by_arm[arm][i]["metrics"]["exact_optimal"]) for i in both],
        ) if both else {}
        bt["pairs"] = len(both)
        res["both_answered"] = bt
        key = {"tool_terse": "terse", "tool_mid": "mid", "tool_high": "high"}[arm]
        out[f"{key}_vs_notool"] = res
    return out


def cross_model_analysis() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    ds_calib = _calib_medians("deepseek_v41_flash")
    xgrid_ids = {r["id"] for r in json.loads((RF / "suites" / "xgrid.json").read_text())} if (RF / "suites" / "xgrid.json").exists() else set()
    ds_grid = [r for r in load_jsonl(R1 / "block2_unconstrained_grid.jsonl") if r["id"] in xgrid_ids]
    ds_fit = _grid_fit(ds_grid)
    for slug, name in MODELS.items():
        grid = ds_grid if slug == "deepseek_v41_flash" else load_jsonl(RF / slug / "xgrid.jsonl")
        calib = load_jsonl(RF / slug / "calib.jsonl")
        entry: Dict[str, Any] = {"model": name}
        if calib:
            entry["calib"] = {
                "n": len(calib),
                "correct": sum(int(r["metrics"]["exact_correct"]) for r in calib),
                "median_tokens_by_s": _calib_medians(slug),
                "providers": sorted({str(r.get("provider")) for r in calib}),
            }
        if grid:
            entry["grid"] = {
                "n": len(grid),
                "optimal": sum(int(r["metrics"]["exact_optimal"]) for r in grid),
                "capped": sum(int(r["hit_token_cap"]) for r in grid),
                "fits": _grid_fit(grid),
                "providers": sorted({str(r.get("provider")) for r in grid}),
            }
        if calib and grid:
            # Read-throughs in the model's own unit: its median tokens per executed function-statement
            # in its own calibration trials (|S| x s), times n x s for the whole program.
            unit = float(np.median([
                r["usage"]["completion_tokens"]
                / (len(r["scoring_guide_summary"]["target_indices"]) * r["scoring_guide_summary"]["steps_per_func"])
                for r in calib
            ]))
            rt = [
                r["usage"]["completion_tokens"] / (unit * r["scoring_guide_summary"]["num_items"] * r["scoring_guide_summary"]["steps_per_func"])
                for r in grid if not r["hit_token_cap"]
            ]
            entry["read_throughs"] = {
                "tokens_per_function_statement": unit,
                "median_uncapped": float(np.median(rt)),
                "iqr_uncapped": np.percentile(rt, [25, 75]).tolist(),
            }
        cm = entry.get("calib", {}).get("median_tokens_by_s", {}).get(4)
        fm = entry.get("grid", {}).get("fits", {}).get("fitted_tokens_n12_s4")
        if cm and fm and ds_calib.get(4) and ds_fit.get("fitted_tokens_n12_s4"):
            c_m = 894 * cm / ds_calib[4]
            entry["xtrap_calibration"] = {
                "c_m": c_m,
                "manual_eval_tokens": int(round(c_m)),
                # As run: build_suites rounds c_m first, then applies 0.405 and 1.10.
                "price_mid": int(round(0.405 * int(round(c_m)))),
                "price_high": int(round(1.10 * int(round(c_m)))),
                "budget": int(round(12_000 * fm / ds_fit["fitted_tokens_n12_s4"])),
            }
        xt = load_jsonl(RF / slug / "xtrap.jsonl")
        if xt:
            by_arm: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
            for r in xt:
                by_arm[r["scoring_guide_summary"]["arm"]][r["scoring_guide_summary"]["task_index"]] = r
            entry["xtrap"] = {"arms": {a: _arm_summary(list(v.values())) for a, v in by_arm.items()}}
            entry["xtrap"].update(_xtrap_tests(by_arm))
        out[slug] = entry
    out["deepseek_reference_fit_on_xgrid_instances"] = ds_fit
    # DeepSeek's own arms on the same first 60 trap instances, mapped to the xtrap arm names
    # (mid = 360 = 0.40 c, high = 1,000 = 1.12 c), as the reference for the other models' slices.
    ds = defaultdict(dict)
    for r in load_jsonl(RF / "deepseek_v41_flash" / "trap.jsonl"):
        i = r["scoring_guide_summary"]["task_index"]
        arm = {"notool": "notool", "tool_terse": "tool_terse", "tool_junk360": "tool_mid", "tool_junk1000": "tool_high"}.get(
            r["scoring_guide_summary"]["arm"]
        )
        if arm and i < 60:
            ds[arm][i] = r
    if ds:
        ref: Dict[str, Any] = {"arms": {a: _arm_summary(list(v.values())) for a, v in ds.items()}}
        ref.update(_xtrap_tests(ds))
        out["deepseek_xtrap_reference_first60"] = ref
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    land = instance_landscapes()
    summary = {
        "scaling": scaling_analysis(land),
        "tool_price": tool_price_analysis(),
        "cross_model": cross_model_analysis(),
    }
    (OUT / "v3_followups_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: (list(v.keys()) if isinstance(v, dict) else v) for k, v in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
