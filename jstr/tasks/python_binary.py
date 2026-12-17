"""
v3 Flagship Task: Full Binary 2^n Python Function-Subset Selection (`python_binary`).

Choose ANY subset S of {f1, ..., fn} (2^n possible configurations) applied once in
ascending index order starting from `x = 1` and `state` initialized with only the keys
referenced by f1..fn. Unambiguously NP-hard with two orthogonal complexity knobs:
  1. `num_items` (`n`) -> search-space size `2^n` (e.g., n in {6, 8, 10, 12, 14}).
  2. `steps_per_func` -> per-candidate sequential evaluation cost (`mean_executed_ops`).

Supports:
  - Fast O(2^n) prefix-DFS exact evaluation over all 2^n subsets.
  - Neutral median-percentile example subset `S_ex` shown as a matched worked trace
    (No-Tool) or example tool call (Tool).
  - Protocol A (`prompt_mode="unconstrained"`): natural scaling sweeps for fitting
    `tokens ~ (2^n)^{b_C} * eval_steps^{b_ops}` without artificial budget pressure.
  - Protocol B (`prompt_mode="budgeted"`): explicit total token budget `B` with
    explicit `2^n > max_evals` impossibility math and 1 final forced-answer turn.
  - Manipulable pure-overhead `tool_verbosity` (`"terse" | "medium" | "verbose"`)
    holding oracle information strictly constant (only final `x`).
  - Single-subset calibration probe (`python_binary_eval`) directly measuring
    `tokens_per_manual_eval(model, steps)` and single-trace accuracy.
"""

from __future__ import annotations

import ast
import json
import math
import random
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from jstr.tasks.binary_fast import eval_all_binary_numpy, eval_subset_python
from jstr.tasks.python_subset import (
    DEFAULT_BOOL_KEYS,
    DEFAULT_NUM_KEYS,
    GeneratedFunc,
    build_init_state,
    compile_func_source,
    generate_random_function,
    run_func_ast_with_ops,
)


@dataclass
class BinaryExactStats:
    opt_score: int
    opt_indices: List[int]
    second_best_score: int
    min_score: int
    mean_score: float
    std_score: float
    num_subsets: int
    num_opt_ties: int
    seq_greedy_indices: List[int]
    seq_greedy_score: int
    seq_greedy_pct: float
    num_greedy_overrides: int  # symmetric-difference (Hamming) distance |S_greedy ^ S*|
    mean_executed_ops: float
    expected_ops_half: float
    live_branch_rate: float
    example_indices: List[int]
    example_score: int
    example_pct: float


def _mask_to_indices(mask: int, n: int) -> List[int]:
    return [i + 1 for i in range(n) if (mask >> i) & 1]


def _indices_to_mask(indices: Sequence[int]) -> int:
    m = 0
    for idx in indices:
        m |= 1 << (idx - 1)
    return m


def eval_all_binary_dfs(
    compiled: Sequence[Callable[[int, Dict[str, Any]], Tuple[int, Dict[str, Any]]]],
    init_state: Dict[str, Any],
    cost_per_fn: int = 1,
) -> List[int]:
    """
    Exact evaluation of all 2^n binary subsets in O(2^n) single-function calls via
    prefix DFS over ascending function indices f1..fn.
    Score of subset S is `x - cost_per_fn * len(S)` (default `cost_per_fn = 1`,
    giving each included function a unit cost so trailing no-ops cannot create free ties).
    Returns `scores[mask]` where bit i (0-based) indicates f_{i+1} is included.
    """
    n = len(compiled)
    scores = [0] * (1 << n)

    def dfs(i: int, mask: int, x: int, st: Dict[str, Any], cnt: int) -> None:
        if i == n:
            scores[mask] = x - cost_per_fn * cnt
            return
        # Branch 0: omit f_{i+1}
        dfs(i + 1, mask, x, st, cnt)
        # Branch 1: include f_{i+1}
        nx, nst = compiled[i](x, dict(st))
        dfs(i + 1, mask | (1 << i), nx, nst, cnt + 1)

    dfs(0, 0, 1, dict(init_state), 0)
    return scores


def eval_binary_subset_with_trace(
    funcs: Sequence[GeneratedFunc],
    init_state: Dict[str, Any],
    indices: Sequence[int],
    cost_per_fn: int = 1,
) -> Tuple[int, int, Dict[str, Any], List[Tuple[int, int, Dict[str, Any]]]]:
    """Evaluate a specific subset S and record `(final_score, raw_x, state_after, steps)`."""
    compiled = {f.idx: compile_func_source(f.idx, f.source) for f in funcs}
    x = 1
    st = dict(init_state)
    clean = sorted(set(indices))
    steps: List[Tuple[int, int, Dict[str, Any]]] = []
    for idx in clean:
        x, st = compiled[idx](x, dict(st))
        steps.append((idx, int(x), dict(st)))
    final_score = int(x) - cost_per_fn * len(clean)
    return final_score, int(x), st, steps


def format_worked_example(
    funcs: Sequence[GeneratedFunc],
    init_state: Dict[str, Any],
    indices: Sequence[int],
    cost_per_fn: int = 1,
) -> str:
    """Format a concise, exact step-by-step manual evaluation trace of `indices`."""
    final_score, raw_x, _final_st, steps = eval_binary_subset_with_trace(
        funcs, init_state, indices, cost_per_fn=cost_per_fn
    )
    clean = sorted(set(indices))
    names = ", ".join(f"f{i}" for i in clean) if clean else "none"
    lines = [
        f"Example subset S = [{names}] (|S| = {len(clean)}):",
        f"  Start: x = 1, state = {init_state}",
    ]
    for idx, x_after, st_after in steps:
        lines.append(f"  After f{idx}: x = {x_after}, state = {st_after}")
    lines.append(f"  Final score = x - len(S) = {raw_x} - {len(clean)} = {final_score}")
    return "\n".join(lines)


# Filler for the priced arms (`junk:<T>`, `trace:<T>`). It is neutral about what else the
# response contains, so the same line pads both the score-only and the trace responses.
_JUNK_LINE = (
    "record_{i:02d}: deterministic oracle execution completed cleanly for the submitted "
    "subset with zero runtime errors and verified integer return semantics; this line "
    "carries no further information."
)


def _pad_to_target(resp: Dict[str, Any], key: str, target_tokens: int) -> Dict[str, Any]:
    """Append uninformative envelope lines under `key` until the response's charged size
    (estimate_text_tokens of its JSON) reaches `target_tokens`; the last line is cut so the
    total lands within a token of the target. Responses already at or above it are unchanged."""
    lines: List[str] = []
    resp[key] = lines
    i = 1
    while estimate_text_tokens(json.dumps(resp)) < target_tokens:
        lines.append(_JUNK_LINE.format(i=i))
        i += 1
    if lines:
        last = lines.pop()
        lo, hi = 0, len(last)
        while lo < hi:  # longest prefix of the last line that stays within the target
            mid = (lo + hi + 1) // 2
            lines.append(last[:mid])
            fits = estimate_text_tokens(json.dumps(resp)) <= target_tokens
            lines.pop()
            if fits:
                lo = mid
            else:
                hi = mid - 1
        if lo:
            lines.append(last[:lo])
    if not lines:
        del resp[key]
    return resp


def _parse_priced_verbosity(verbosity: str) -> Optional[Tuple[str, int]]:
    """`junk:360` -> ("junk", 360); `trace:360` -> ("trace", 360); otherwise None."""
    m = re.fullmatch(r"(junk|trace):(\d+)", verbosity or "")
    return (m.group(1), int(m.group(2))) if m else None


def format_tool_response(
    selected_names: Sequence[str],
    score: int,
    verbosity: str = "terse",
    trace_lines: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Build the exact black-box tool response dict at controlled token verbosity.

    Verbosity levels:
      - `terse`: minimal JSON `{"score": x}` (~3 charged tokens)
      - `medium` / `verbose`: legacy padding with 6 / 18 uninformative lines (~362 / ~986)
      - `junk:<T>`: score plus uninformative padding to T charged tokens (information = score only)
      - `trace:<T>`: score plus the (x, state) after each selected function, padded to T
      - `disabled`: the tool is attached but unusable; returns an error and no score
    The charged size is `estimate_text_tokens(json.dumps(response))`, which is what the
    runner deducts from the shared token budget.
    """
    if verbosity == "terse":
        return {"score": int(score)}
    if verbosity == "disabled":
        return {"error": "eval_candidate is disabled in this condition"}

    priced = _parse_priced_verbosity(verbosity)
    if priced is not None:
        kind, target = priced
        resp: Dict[str, Any] = {"score": int(score)}
        if kind == "trace":
            if trace_lines is None:
                raise ValueError("trace verbosity needs trace_lines")
            resp["trace"] = list(trace_lines)
        else:
            resp.update(
                {
                    "oracle_status": "ok",
                    "subset_received": list(selected_names),
                    "disclosure_policy": "final_score_only_no_intermediate_state",
                }
            )
        return _pad_to_target(resp, "execution_envelope", target)

    if verbosity not in ("medium", "verbose"):
        raise ValueError(f"Unknown tool_verbosity: {verbosity!r}")

    # Pure token-overhead padding with zero extra problem/state information
    n_notes = 6 if verbosity == "medium" else 18
    audit_lines = [
        (
            f"record_{i:02d}: deterministic black-box oracle execution completed cleanly "
            f"for the submitted subset with zero runtime errors, zero intermediate state "
            f"disclosed, and verified integer return semantics."
        )
        for i in range(1, n_notes + 1)
    ]
    return {
        "score": int(score),
        "oracle_status": "ok",
        "subset_received": list(selected_names),
        "disclosure_policy": "final_score_only_no_intermediate_state",
        "execution_envelope": audit_lines,
    }


def estimate_text_tokens(text: str) -> int:
    """Simple conservative ~4 chars/token estimator for prompt arithmetic when exact tokenizer isn't present."""
    return max(1, int(round(len(text) / 3.8)))


def _fmt_state_compact(x: int, st: Dict[str, Any]) -> str:
    parts = [f"x={x}"] + [f"{k}={'T' if v is True else 'F' if v is False else v}" for k, v in st.items()]
    return " ".join(parts)


def execution_trace_lines(
    funcs_source: Sequence[Dict[str, Any]], init_state: Dict[str, Any], indices: Sequence[int]
) -> List[str]:
    """Compact white-box trace for the `trace:<T>` tool: the state after each selected function."""
    compiled = {int(fd["idx"]): compile_func_source(int(fd["idx"]), str(fd["source"])) for fd in funcs_source}
    x, st = 1, dict(init_state)
    lines = [f"start: {_fmt_state_compact(x, st)}"]
    for idx in sorted(set(indices)):
        x, st = compiled[idx](x, dict(st))
        lines.append(f"after f{idx}: {_fmt_state_compact(int(x), st)}")
    return lines


def _compute_binary_exact_stats(
    funcs: Sequence[GeneratedFunc],
    init_state: Dict[str, Any],
    rng: random.Random,
    op_sample_cap: int = 400,
    compute_ops: bool = True,
) -> Tuple[BinaryExactStats, List[int]]:
    n = len(funcs)
    compiled = [compile_func_source(f.idx, f.source) for f in funcs]
    scores = eval_all_binary_dfs(compiled, init_state)
    num_subsets = 1 << n

    opt_score = max(scores)
    opt_masks = [m for m, s in enumerate(scores) if s == opt_score]
    num_opt_ties = len(opt_masks)
    opt_mask = opt_masks[0]
    opt_indices = _mask_to_indices(opt_mask, n)

    sorted_scores = sorted(scores)
    second_best = sorted_scores[-2] if num_subsets >= 2 else opt_score
    min_score = sorted_scores[0]
    mean_score = sum(scores) / num_subsets
    var = sum((s - mean_score) ** 2 for s in scores) / num_subsets
    std_score = math.sqrt(var)

    # Sequential greedy from empty set: greedily add best improving unused function
    chosen_mask = 0
    cur_score = scores[0]
    while True:
        best_next_mask = -1
        best_next_score = cur_score
        for bit in range(n):
            if (chosen_mask >> bit) & 1:
                continue
            cand_mask = chosen_mask | (1 << bit)
            cand_sc = scores[cand_mask]
            if cand_sc > best_next_score:
                best_next_score = cand_sc
                best_next_mask = cand_mask
        if best_next_mask == -1:
            break
        chosen_mask = best_next_mask
        cur_score = best_next_score

    seq_greedy_indices = _mask_to_indices(chosen_mask, n)
    seq_greedy_score = cur_score
    seq_greedy_pct = sum(1 for s in scores if s <= seq_greedy_score) / num_subsets
    num_greedy_overrides = bin(chosen_mask ^ opt_mask).count("1")

    # Neutral median-percentile example subset S_ex (40th-60th pct, |S_ex|>=2, Hamming>=2 from S*)
    lo_idx = int(0.40 * (num_subsets - 1))
    hi_idx = int(0.60 * (num_subsets - 1))
    lo_val, hi_val = sorted_scores[lo_idx], sorted_scores[hi_idx]
    target_size = max(2, min(n - 2, n // 2))
    med_val = sorted_scores[num_subsets // 2]

    cand_examples: List[Tuple[int, int]] = []
    for m, sc in enumerate(scores):
        sz = bin(m).count("1")
        if sz < 2 or sz > n - 1:
            continue
        if bin(m ^ opt_mask).count("1") < 2:
            continue
        if lo_val <= sc <= hi_val:
            cand_examples.append((abs(sc - med_val) * 10 + abs(sz - target_size), m))
    if cand_examples:
        cand_examples.sort()
        ex_mask = cand_examples[0][1]
    else:
        # Fallback: pick any subset at Hamming >= 2 from opt_mask closest to median
        fallback = [
            (abs(sc - med_val), m)
            for m, sc in enumerate(scores)
            if bin(m ^ opt_mask).count("1") >= 2 and bin(m).count("1") >= 2
        ]
        fallback.sort()
        ex_mask = fallback[0][1] if fallback else (opt_mask ^ 3)

    example_indices = _mask_to_indices(ex_mask, n)
    example_score = scores[ex_mask]
    example_pct = sum(1 for s in scores if s <= example_score) / num_subsets

    # Runtime executed_ops & live-branch rate via AST walker on sample of subsets
    if compute_ops:
        ast_defs = [ast.parse(f.source).body[0] for f in funcs]
        assert all(isinstance(d, ast.FunctionDef) for d in ast_defs)
        if num_subsets <= op_sample_cap:
            sample_masks = list(range(num_subsets))
        else:
            sample_masks = [rng.randrange(num_subsets) for _ in range(op_sample_cap)]

        branch_hits = set()
        total_ops = 0
        for m in sample_masks:
            x = 1
            st = dict(init_state)
            for i in range(n):
                if (m >> i) & 1:
                    x, st, f_ops = run_func_ast_with_ops(ast_defs[i], x, st, branch_hits, funcs[i].idx)
                    total_ops += f_ops

        mean_exec_ops = total_ops / max(1, len(sample_masks))
        total_if_nodes = sum(
            sum(1 for node in ast.walk(d) if isinstance(node, ast.If)) for d in ast_defs
        )
        if total_if_nodes > 0:
            if_keys = {k[0] for k in branch_hits}
            both_sides = sum(1 for k in if_keys if (k, "T") in branch_hits and (k, "F") in branch_hits)
            live_branch_rate = both_sides / total_if_nodes
        else:
            live_branch_rate = 1.0
    else:
        mean_exec_ops = 0.0
        live_branch_rate = 1.0

    # Expected half-branch ops for a typical subset of size n/2
    exp_ops_half = 0.5 * sum(f.expected_ops_half for f in funcs)

    stats = BinaryExactStats(
        opt_score=opt_score,
        opt_indices=opt_indices,
        second_best_score=second_best,
        min_score=min_score,
        mean_score=mean_score,
        std_score=std_score,
        num_subsets=num_subsets,
        num_opt_ties=num_opt_ties,
        seq_greedy_indices=seq_greedy_indices,
        seq_greedy_score=seq_greedy_score,
        seq_greedy_pct=seq_greedy_pct,
        num_greedy_overrides=num_greedy_overrides,
        mean_executed_ops=mean_exec_ops,
        expected_ops_half=exp_ops_half,
        live_branch_rate=live_branch_rate,
        example_indices=example_indices,
        example_score=example_score,
        example_pct=example_pct,
    )
    return stats, scores


FAST_STATS_MIN_N = 15  # n >= this uses the numpy path (n <= 14 keeps the original code path)


def _np_popcount(masks: "np.ndarray", n: int) -> "np.ndarray":
    pc = np.zeros(masks.shape[0], dtype=np.int16)
    for i in range(n):
        pc += ((masks >> i) & 1).astype(np.int16)
    return pc


def _compute_binary_exact_stats_fast(
    funcs: Sequence[GeneratedFunc],
    init_state: Dict[str, Any],
    rng: random.Random,
    op_sample_cap: int = 400,
    compute_ops: bool = True,
) -> Tuple[BinaryExactStats, "np.ndarray"]:
    """numpy twin of `_compute_binary_exact_stats` (same fields, same tie-breaking), for large n."""
    n = len(funcs)
    scores = eval_all_binary_numpy([f.source for f in funcs], init_state)
    num_subsets = 1 << n
    masks = np.arange(num_subsets, dtype=np.int64)

    opt_score = int(scores.max())
    opt_masks = np.flatnonzero(scores == opt_score)
    num_opt_ties = int(opt_masks.shape[0])
    opt_mask = int(opt_masks[0])
    sorted_scores = np.sort(scores)
    second_best = int(sorted_scores[-2])
    min_score = int(sorted_scores[0])
    mean_score = float(scores.mean())
    std_score = float(scores.std())

    chosen_mask, cur_score = 0, int(scores[0])
    while True:
        best_next_mask, best_next_score = -1, cur_score
        for bit in range(n):
            if (chosen_mask >> bit) & 1:
                continue
            cand = chosen_mask | (1 << bit)
            if int(scores[cand]) > best_next_score:
                best_next_score, best_next_mask = int(scores[cand]), cand
        if best_next_mask == -1:
            break
        chosen_mask, cur_score = best_next_mask, best_next_score
    seq_greedy_pct = float((scores <= cur_score).mean())

    pc = _np_popcount(masks, n)
    ham_opt = _np_popcount(masks ^ opt_mask, n)
    lo_val = sorted_scores[int(0.40 * (num_subsets - 1))]
    hi_val = sorted_scores[int(0.60 * (num_subsets - 1))]
    med_val = sorted_scores[num_subsets // 2]
    target_size = max(2, min(n - 2, n // 2))
    ok = (pc >= 2) & (pc <= n - 1) & (ham_opt >= 2) & (scores >= lo_val) & (scores <= hi_val)
    if ok.any():
        keys = np.abs(scores[ok] - med_val) * 10 + np.abs(pc[ok].astype(np.int64) - target_size)
        ex_mask = int(masks[ok][np.argmin(keys)])
    else:
        fb = (ham_opt >= 2) & (pc >= 2)
        ex_mask = int(masks[fb][np.argmin(np.abs(scores[fb] - med_val))]) if fb.any() else (opt_mask ^ 3)
    example_score = int(scores[ex_mask])

    mean_exec_ops, live_branch_rate = 0.0, 1.0
    if compute_ops:
        ast_defs = [ast.parse(f.source).body[0] for f in funcs]
        if num_subsets <= op_sample_cap:
            sample_masks = list(range(num_subsets))
        else:
            sample_masks = [rng.randrange(num_subsets) for _ in range(op_sample_cap)]
        branch_hits: set = set()
        total_ops = 0
        for m in sample_masks:
            x, st = 1, dict(init_state)
            for i in range(n):
                if (m >> i) & 1:
                    x, st, f_ops = run_func_ast_with_ops(ast_defs[i], x, st, branch_hits, funcs[i].idx)
                    total_ops += f_ops
        mean_exec_ops = total_ops / max(1, len(sample_masks))
        total_if_nodes = sum(sum(1 for node in ast.walk(d) if isinstance(node, ast.If)) for d in ast_defs)
        if total_if_nodes > 0:
            if_keys = {k[0] for k in branch_hits}
            both = sum(1 for k in if_keys if (k, "T") in branch_hits and (k, "F") in branch_hits)
            live_branch_rate = both / total_if_nodes

    stats = BinaryExactStats(
        opt_score=opt_score,
        opt_indices=_mask_to_indices(opt_mask, n),
        second_best_score=second_best,
        min_score=min_score,
        mean_score=mean_score,
        std_score=std_score,
        num_subsets=num_subsets,
        num_opt_ties=num_opt_ties,
        seq_greedy_indices=_mask_to_indices(chosen_mask, n),
        seq_greedy_score=cur_score,
        seq_greedy_pct=seq_greedy_pct,
        num_greedy_overrides=bin(chosen_mask ^ opt_mask).count("1"),
        mean_executed_ops=mean_exec_ops,
        expected_ops_half=0.5 * sum(f.expected_ops_half for f in funcs),
        live_branch_rate=live_branch_rate,
        example_indices=_mask_to_indices(ex_mask, n),
        example_score=example_score,
        example_pct=float((scores <= example_score).mean()),
    )
    return stats, scores


def _top_decile_common_bits(scores: Sequence[int], num_items: int) -> int:
    """AND of the masks of the top 10% subsets (ties broken by ascending mask, as before)."""
    arr = np.asarray(scores, dtype=np.int64)
    top_k = max(3, int(math.ceil(0.10 * arr.shape[0])))
    order = np.lexsort((np.arange(arr.shape[0]), -arr))[:top_k]
    return int(np.bitwise_and.reduce(order.astype(np.int64)))


def score_histogram(scores: Sequence[int]) -> Dict[str, List[int]]:
    """Distinct scores and their counts, enough to compute any percentile rank exactly."""
    vals, counts = np.unique(np.asarray(scores, dtype=np.int64), return_counts=True)
    return {"values": vals.tolist(), "counts": counts.tolist()}


def parse_binary_subset_indices(text: str, num_items: int) -> Optional[List[int]]:
    """
    Parse final Answer line for any-size binary subset (e.g., 'Answer: f2, f5, f7'
    or 'Answer: none' / 'Answer: []'). Returns sorted unique 1-based indices, or None
    if no recognizable answer line was found.
    """
    if not text:
        return None
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    search_pool: List[str] = []
    for line in reversed(lines):
        if re.search(r"\banswer\b", line, re.IGNORECASE):
            search_pool.append(line)
            break
    if lines:
        search_pool.append(lines[-1])
    search_pool.append("\n".join(lines[-3:]))

    for chunk in search_pool:
        # Check explicit empty set
        if re.search(
            r"answer\s*:\s*(?:(?:none|empty)\b|\[\s*\]|\{\s*\}|∅)(?:\s|$|[.;,])",
            chunk,
            re.IGNORECASE,
        ):
            return []
        matches = re.findall(r"\bf_?(\d+)\b", chunk, re.IGNORECASE)
        seen: List[int] = []
        for m in matches:
            v = int(m)
            if 1 <= v <= num_items and v not in seen:
                seen.append(v)
        if seen:
            return sorted(seen)
    return None


def parse_int_answer(text: str) -> Optional[int]:
    """Parse final integer answer (e.g., 'Answer: 42' or 'Final x: -7') for single-eval probes."""
    if not text:
        return None
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    for line in reversed(lines):
        m = re.search(r"(?:answer|final\s*x)\s*[:=]\s*([-+]?\d+)", line, re.IGNORECASE)
        if m:
            return int(m.group(1))
    # Fallback: last integer on the last line
    if lines:
        nums = re.findall(r"[-+]?\d+", lines[-1])
        if nums:
            return int(nums[-1])
    return None


class PythonBinaryTask:
    """Full binary 2^n Python function-subset selection task."""

    def __init__(
        self,
        funcs: List[GeneratedFunc],
        steps_per_func: int,
        init_state: Dict[str, Any],
        exact_stats: BinaryExactStats,
        scores_by_mask: Optional[List[int]] = None,
    ):
        self.funcs = funcs
        self.num_items = len(funcs)
        self.steps_per_func = steps_per_func
        self.init_state = init_state
        self.exact_stats = exact_stats
        self.scores_by_mask = scores_by_mask

    @classmethod
    def generate(
        cls,
        num_items: int,
        steps_per_func: int,
        seed: int = 0,
        filter_greedy: bool = True,
        seq_greedy_cap: float = 0.90,
        min_score_span: int = 10,
        max_abs_score: int = 100_000,
        max_attempts: int = 4000,
    ) -> "PythonBinaryTask":
        """
        Overgenerate purely random AST Python functions until minimal binary 2^n
        quality filters pass:
          1. Unique interior optimum S* (`2 <= |S*| <= n - 1`, strictly better than all 1-bit flips).
          2. When `filter_greedy=True`: sequential greedy fails cleanly (`seq_greedy_pct <= cap`).
          3. No single function appears in 100% of top-10% subsets.
          4. Non-flat bounded scores (`span >= min_score_span`, `max(|x|) <= max_abs_score`).
        """
        if num_items < 4:
            raise ValueError("num_items must be >= 4 for non-trivial interior 2^n subsets")
        rng = random.Random(seed)
        min_opt_sz = 2
        max_opt_sz = num_items - 1
        fast = num_items >= FAST_STATS_MIN_N
        stats_fn = _compute_binary_exact_stats_fast if fast else _compute_binary_exact_stats

        for _attempt in range(max_attempts):
            funcs = [
                generate_random_function(
                    idx=i + 1,
                    steps_per_func=steps_per_func,
                    bool_keys=DEFAULT_BOOL_KEYS,
                    num_keys=DEFAULT_NUM_KEYS,
                    rng=rng,
                )
                for i in range(num_items)
            ]
            init_state = build_init_state(funcs)
            try:
                stats, scores = stats_fn(funcs, init_state, rng, compute_ops=False)
            except OverflowError:
                continue

            # 1. Unique interior optimum (adding or dropping any function strictly lowers x)
            if stats.num_opt_ties != 1:
                continue
            opt_sz = len(stats.opt_indices)
            if not (min_opt_sz <= opt_sz <= max_opt_sz):
                continue

            # 2. Non-flat & bounded scores
            if (stats.opt_score - stats.min_score) < min_score_span:
                continue
            if max(abs(stats.opt_score), abs(stats.min_score)) > max_abs_score:
                continue

            # 3. Greedy fails cleanly
            if filter_greedy:
                if stats.seq_greedy_score >= stats.opt_score:
                    continue
                if stats.seq_greedy_pct > seq_greedy_cap:
                    continue

            # 4. No dominating auto-pick in 100% of top-10% subsets
            if fast:
                common_bits = _top_decile_common_bits(scores, num_items)
            else:
                top_k = max(3, int(math.ceil(0.10 * stats.num_subsets)))
                top_masks = sorted(range(stats.num_subsets), key=lambda m: scores[m], reverse=True)[:top_k]
                common_bits = (1 << num_items) - 1
                for m in top_masks:
                    common_bits &= m
            if common_bits != 0:
                continue

            # Compute exact runtime executed_ops only once filters pass!
            stats, scores = stats_fn(funcs, init_state, rng, compute_ops=True)
            return cls(
                funcs=funcs,
                steps_per_func=steps_per_func,
                init_state=init_state,
                exact_stats=stats,
                scores_by_mask=scores,
            )

        raise RuntimeError(
            f"Failed to generate binary 2^n task (n={num_items}, s={steps_per_func}, seed={seed}) "
            f"within {max_attempts} attempts."
        )

    @classmethod
    def from_guide(cls, guide: Dict[str, Any], with_scores: bool = True) -> "PythonBinaryTask":
        """Rebuild a task from a saved record's scoring guide (to re-render it under new arms)."""
        funcs = []
        for fd in sorted(guide["funcs_source"], key=lambda d: int(d["idx"])):
            tree = ast.parse(fd["source"]).body[0]
            funcs.append(
                GeneratedFunc(
                    idx=int(fd["idx"]),
                    source=str(fd["source"]),
                    used_bool_keys=(),
                    used_num_keys=(),
                    expected_ops_half=0.0,
                    static_ops=0,
                )
            )
        es = {k: v for k, v in guide["exact_stats"].items() if k != "score_hist"}
        scores = None
        if with_scores:
            scores = eval_all_binary_numpy([f.source for f in funcs], dict(guide["init_state"]))
        return cls(
            funcs=funcs,
            steps_per_func=int(guide["steps_per_func"]),
            init_state=dict(guide["init_state"]),
            exact_stats=BinaryExactStats(**es),
            scores_by_mask=scores,
        )

    def evaluate_indices(self, indices: Sequence[int]) -> int:
        clean = sorted(set(i for i in indices if 1 <= i <= self.num_items))
        if self.scores_by_mask is not None:
            return int(self.scores_by_mask[_indices_to_mask(clean)])
        compiled = [compile_func_source(f.idx, f.source) for f in self.funcs]
        x = 1
        st = dict(self.init_state)
        for idx in clean:
            x, st = compiled[idx - 1](x, st)
        return int(x) - len(clean)

    def render_prompt(
        self,
        tool_offload: bool = False,
        tool_verbosity: str = "terse",
        prompt_mode: str = "unconstrained",
        total_token_budget: Optional[int] = None,
        example_eval_tokens: Optional[int] = None,
    ) -> str:
        """
        Build the prompt following Andrew's matched-example + explicit-impossibility design:
          - Explain the binary 2^n optimization problem.
          - Show all functions f1..fn.
          - Show one neutral example subset S_ex as either an example tool call (Tool)
            or a matched step-by-step worked trace (No-Tool).
          - In `prompt_mode="budgeted"`, state exact example token cost, total token
            budget B, max feasible evaluations M, explicit 2^n vs. M comparison, and
            the 1-turn final forced-answer guarantee.
        """
        n = self.num_items
        total_subsets = 1 << n
        funcs_block = "\n\n".join(f.source for f in self.funcs)
        ex_names = [f"f{i}" for i in self.exact_stats.example_indices]

        parts: List[str] = [
            f"You are given {n} deterministic Python functions (`f1` through `f{n}`) that update an integer `x` and a dictionary `state`.",
            "",
            "**Rules:**",
            f"- You may choose **ANY subset `S`** of `{n}` functions (any number from 0 to {n} functions; there are `2^{n} = {total_subsets:,}` possible subsets).",
            f"- Initial state: `x = 1`, `state = {self.init_state}`.",
            "- The chosen functions in `S` are applied once in **ascending index order** (`f1` before `f2`, etc.).",
            "- Each included function has an inclusion cost of `1`, so the final score of `S` is `score(S) = x - len(S)`.",
            "- Your goal is to choose the subset `S` that **maximizes `score(S) = x - len(S)`**.",
            "",
            "**Functions:**",
            "```python",
            funcs_block,
            "```",
            "",
        ]

        # A disabled ("dummy") tool attaches the schema at the API level but the prompt is the
        # No-Tool prompt word for word, so the only difference from No-Tool is the schema.
        if tool_offload and tool_verbosity != "disabled":
            trace = None
            if (tool_verbosity or "").startswith("trace:"):
                trace = execution_trace_lines(
                    [{"idx": f.idx, "source": f.source} for f in self.funcs],
                    self.init_state,
                    self.exact_stats.example_indices,
                )
            ex_resp = format_tool_response(
                ex_names, self.exact_stats.example_score, verbosity=tool_verbosity, trace_lines=trace
            )
            ex_call_str = json.dumps({"selected_items": ex_names})
            ex_resp_str = json.dumps(ex_resp)
            auto_toks = estimate_text_tokens(ex_call_str + "\n" + ex_resp_str) + 18
            step_toks = int(example_eval_tokens) if example_eval_tokens is not None else auto_toks

            parts.extend(
                [
                    "**Exact Evaluator Tool & Worked Example:**",
                    "You have access to the exact black-box tool `eval_candidate(selected_items)` which returns the exact final `score(S) = x - len(S)` for any subset `S` (any size from 0 to "
                    f"{n}).",
                    f"For example, one possible subset is `{ex_names}`:",
                    f"  Tool call: `eval_candidate(selected_items={ex_call_str})`",
                    f"  Tool result: `{ex_resp_str}`",
                    f"  (That subset achieves `score(S) = {self.exact_stats.example_score}`.)",
                ]
            )
        else:
            worked = format_worked_example(self.funcs, self.init_state, self.exact_stats.example_indices)
            auto_toks = estimate_text_tokens(worked)
            step_toks = int(example_eval_tokens) if example_eval_tokens is not None else auto_toks

            parts.extend(
                [
                    "**Worked Example (Manual Evaluation):**",
                    f"One possible subset is `{ex_names}`. Stepping through it by hand:",
                    "```text",
                    worked,
                    "```",
                ]
            )

        if prompt_mode == "budgeted" and total_token_budget is not None:
            max_evals = max(1, int(total_token_budget) // max(1, step_toks))
            unit_label = "tool calls" if (tool_offload and tool_verbosity != "disabled") else "full manual evaluations"
            if total_subsets > max_evals:
                feasibility = (
                    f"However, there are `2^{n} = {total_subsets:,}` possible subsets, and "
                    f"`{total_subsets:,} > {max_evals:,}`, so **you cannot exhaustively explore every subset**. "
                    f"You must analyze the structure of the functions and prioritize high-value subsets."
                )
            else:
                feasibility = (
                    f"Since `2^{n} = {total_subsets:,} <= {max_evals:,}`, you have enough budget to inspect "
                    f"the full search space if needed."
                )
            parts.extend(
                [
                    "",
                    "**Token Budget:**",
                    f"- That single example evaluation costs roughly **{step_toks:,} tokens**.",
                    f"- You have a total budget of **{total_token_budget:,} tokens** across this entire problem (including thinking and tool overhead), which fits at most ~**{max_evals:,} {unit_label}**.",
                    f"- {feasibility}",
                    f"- If you run out of your {total_token_budget:,}-token budget before finishing, you will get **one final turn** to output your best guess.",
                ]
            )
        elif prompt_mode != "unconstrained":
            raise ValueError(f"Unknown prompt_mode: {prompt_mode!r}")

        parts.extend(
            [
                "",
                "Find the subset `S` of `{f1..f" + str(n) + "}` that maximizes `score(S) = x - len(S)`.",
                "End your final response with a single line listing the chosen functions in ascending order (or `none` for the empty set):",
                "Answer: f1, f4, f7",
            ]
        )
        return "\n".join(parts)

    def to_record(
        self,
        record_id: str,
        slice_name: str = "python_binary",
        tool_offload: bool = False,
        tool_verbosity: str = "terse",
        prompt_mode: str = "unconstrained",
        total_token_budget: Optional[int] = None,
        example_eval_tokens: Optional[int] = None,
        max_tool_calls: Optional[int] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        prompt = self.render_prompt(
            tool_offload=tool_offload,
            tool_verbosity=tool_verbosity,
            prompt_mode=prompt_mode,
            total_token_budget=total_token_budget,
            example_eval_tokens=example_eval_tokens,
        )
        st = self.exact_stats
        guide: Dict[str, Any] = {
            "num_items": self.num_items,
            "steps_per_func": self.steps_per_func,
            "init_state": dict(self.init_state),
            "funcs_source": [{"idx": f.idx, "source": f.source} for f in self.funcs],
            "tool_offload": bool(tool_offload),
            "tool_verbosity": tool_verbosity,
            "prompt_mode": prompt_mode,
            "total_token_budget": total_token_budget,
            "example_eval_tokens": example_eval_tokens,
            "tool_call_budget": max_tool_calls,
            "exact_stats": {
                "opt_score": st.opt_score,
                "opt_indices": st.opt_indices,
                "second_best_score": st.second_best_score,
                "min_score": st.min_score,
                "mean_score": st.mean_score,
                "std_score": st.std_score,
                "num_subsets": st.num_subsets,
                "num_opt_ties": st.num_opt_ties,
                "seq_greedy_indices": st.seq_greedy_indices,
                "seq_greedy_score": st.seq_greedy_score,
                "seq_greedy_pct": st.seq_greedy_pct,
                "num_greedy_overrides": st.num_greedy_overrides,
                "mean_executed_ops": st.mean_executed_ops,
                "expected_ops_half": st.expected_ops_half,
                "live_branch_rate": st.live_branch_rate,
                "example_indices": st.example_indices,
                "example_score": st.example_score,
                "example_pct": st.example_pct,
            },
        }
        if self.num_items >= FAST_STATS_MIN_N and self.scores_by_mask is not None:
            # Scoring at large n reads percentiles from this instead of re-enumerating 2^n subsets.
            guide["exact_stats"]["score_hist"] = score_histogram(self.scores_by_mask)
        if extra_meta:
            guide.update(extra_meta)
        return {
            "id": record_id,
            "slice": slice_name,
            "task_family": "python_binary",
            "question": prompt,
            "scoring_guide": guide,
        }

    def to_single_eval_record(
        self,
        record_id: str,
        target_indices: Optional[Sequence[int]] = None,
        slice_name: str = "single_eval_calibration",
    ) -> Dict[str, Any]:
        """
        Create a single-subset manual-evaluation calibration probe that directly measures
        how many tokens an LLM spends to mimic a single tool call (`evaluate(S)`).
        """
        chosen = sorted(target_indices) if target_indices is not None else list(self.exact_stats.example_indices)
        true_score = self.evaluate_indices(chosen)
        funcs_block = "\n\n".join(f.source for f in self.funcs)
        names = ", ".join(f"f{i}" for i in chosen) if chosen else "none"

        prompt = "\n".join(
            [
                f"You are given {self.num_items} deterministic Python functions (`f1` through `f{self.num_items}`) that update an integer `x` and a dictionary `state`.",
                f"Initial state: `x = 1`, `state = {self.init_state}`.",
                "",
                "```python",
                funcs_block,
                "```",
                "",
                f"Evaluate the single subset `S = [{names}]` by applying ONLY those functions once in ascending index order starting from `x = 1` and the initial `state` above, then subtracting `len(S) = {len(chosen)}` to get `score(S) = x - len(S)`.",
                "Do not search for other subsets; compute the exact final integer `score(S)` for this subset only.",
                "End your final response with a single line:",
                "Answer: <integer>",
            ]
        )
        return {
            "id": record_id,
            "slice": slice_name,
            "task_family": "python_binary_eval",
            "question": prompt,
            "scoring_guide": {
                "num_items": self.num_items,
                "steps_per_func": self.steps_per_func,
                "target_indices": chosen,
                "true_score": int(true_score),
                "mean_executed_ops": self.exact_stats.mean_executed_ops,
            },
        }


def eval_python_binary_tool(record: Dict[str, Any], selected_items: Sequence[str]) -> Dict[str, Any]:
    """Exact black-box oracle tool for `python_binary` at configured `tool_verbosity`."""
    guide = record["scoring_guide"]
    n = int(guide["num_items"])
    verbosity = str(guide.get("tool_verbosity") or "terse")

    indices: List[int] = []
    for item in selected_items:
        m = re.search(r"(\d+)", str(item))
        if m:
            idx = int(m.group(1))
            if 1 <= idx <= n and idx not in indices:
                indices.append(idx)
    indices.sort()

    if verbosity == "disabled":
        return format_tool_response([], 0, verbosity="disabled")

    compiled = {
        int(fd["idx"]): compile_func_source(int(fd["idx"]), str(fd["source"]))
        for fd in guide["funcs_source"]
    }
    x = 1
    st = dict(guide["init_state"])
    for idx in indices:
        x, st = compiled[idx](x, st)

    trace = None
    if verbosity.startswith("trace:"):
        trace = execution_trace_lines(guide["funcs_source"], guide["init_state"], indices)
    return format_tool_response(
        [f"f{i}" for i in indices], int(x) - len(indices), verbosity=verbosity, trace_lines=trace
    )


def score_python_binary_response(record: Dict[str, Any], response_text: str) -> Dict[str, Any]:
    """Score a `python_binary` response with exact optimality, percentile rank, and greedy alignment."""
    guide = record["scoring_guide"]
    n = int(guide["num_items"])
    st = guide["exact_stats"]
    opt_score = int(st["opt_score"])
    opt_indices = list(st["opt_indices"])
    seq_greedy_indices = list(st["seq_greedy_indices"])
    num_subsets = int(st["num_subsets"])
    num_greedy_overrides = int(st["num_greedy_overrides"])

    parsed = parse_binary_subset_indices(response_text, n)
    if parsed is None:
        return {
            "parse_ok": False,
            "exact_optimal": 0,
            "percentile_rank": 0.0,
            "score": None,
            "opt_score": opt_score,
            "chosen_indices": None,
            "matches_seq_greedy": 0,
            "hamming_to_opt": None,
            "hamming_to_seq_greedy": None,
            "closer_to_greedy_than_opt": 0,
            "num_greedy_overrides": num_greedy_overrides,
        }

    chosen_mask = _indices_to_mask(parsed)
    opt_mask = _indices_to_mask(opt_indices)
    greedy_mask = _indices_to_mask(seq_greedy_indices)

    hist = st.get("score_hist")
    if hist is not None:
        sources = [str(fd["source"]) for fd in sorted(guide["funcs_source"], key=lambda d: int(d["idx"]))]
        score = eval_subset_python(sources, dict(guide["init_state"]), parsed)
        vals = np.asarray(hist["values"])
        counts = np.asarray(hist["counts"])
        pct = float(counts[vals <= score].sum()) / num_subsets
    else:
        compiled = [
            compile_func_source(int(fd["idx"]), str(fd["source"])) for fd in guide["funcs_source"]
        ]
        all_scores = eval_all_binary_dfs(compiled, dict(guide["init_state"]))
        score = int(all_scores[chosen_mask])
        pct = sum(1 for s in all_scores if s <= score) / num_subsets
    exact_opt = 1 if score == opt_score else 0
    h_opt = bin(chosen_mask ^ opt_mask).count("1")
    h_greedy = bin(chosen_mask ^ greedy_mask).count("1")

    return {
        "parse_ok": True,
        "exact_optimal": exact_opt,
        "percentile_rank": float(pct),
        "score": score,
        "opt_score": opt_score,
        "chosen_indices": parsed,
        "matches_seq_greedy": 1 if chosen_mask == greedy_mask else 0,
        "hamming_to_opt": h_opt,
        "hamming_to_seq_greedy": h_greedy,
        "closer_to_greedy_than_opt": 1 if h_greedy < h_opt else 0,
        "num_greedy_overrides": num_greedy_overrides,
    }


def score_python_binary_eval_response(record: Dict[str, Any], response_text: str) -> Dict[str, Any]:
    """Score a `python_binary_eval` single-subset manual-evaluation calibration probe."""
    guide = record["scoring_guide"]
    true_score = int(guide["true_score"])
    parsed = parse_int_answer(response_text)
    if parsed is None:
        return {
            "parse_ok": False,
            "exact_correct": 0,
            "predicted_score": None,
            "true_score": true_score,
            "abs_error": None,
        }
    return {
        "parse_ok": True,
        "exact_correct": 1 if parsed == true_score else 0,
        "predicted_score": parsed,
        "true_score": true_score,
        "abs_error": abs(parsed - true_score),
    }
