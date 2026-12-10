"""
CoT Trace Auditor for Hypothesis H2 (Endogenous Within-Trace Optimizer's Curse).

Parses raw <think> / reasoning traces on TransformPortfolioTask (Python or
Chemistry skins) to measure:
- M: number of distinct candidate subsets S_i considered inside the trace
- recall@trace: whether the exact global optimum S* was generated in the trace
- per_candidate_tokens: reasoning tokens / M
- self_score_mae & self_score_bias: |f_hat(S_i) - f(S_i)| across trace-scored candidates
- post_decision_surprise: f_hat(S_chosen) - f(S_chosen)
- Refined error mode: upgrades 'suboptimal_selection' to 'optimizers_curse' when
  S* appeared in the trace and was rejected under mis-scoring.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

from jstr.tasks.transform_portfolio import TransformPortfolioTask


def audit_transform_trace(
    record: Dict[str, object],
    response_text: str,
    reasoning_text: str,
    score_result: Dict[str, object],
    reasoning_tokens: Optional[int] = None,
) -> Dict[str, object]:
    """Audit raw reasoning + response text for candidate exploration and self-scoring errors."""
    task = TransformPortfolioTask.from_guide(record["scoring_guide"])
    prefix = "f" if task.skin == "python" else "R"
    k = task.set_size
    valid_set = {t.idx for t in task.transforms}

    full_trace = ((reasoning_text or "") + "\n" + (response_text or "")).strip()
    approx_tokens = (
        int(reasoning_tokens)
        if reasoning_tokens is not None and reasoning_tokens > 0
        else max(1, len(full_trace) // 4)
    )

    # Match k-tuples of item names such as {f1, f3, f5}, $f_1, f_3, f_5$, (R1, R3, R5)
    item_tok = rf"{prefix}_?(\d+)"
    sep = r"\s*(?:,|&|\+|and)\s*"
    tuple_pattern = re.compile(
        r"[\{\(\[\$]?\s*" + sep.join([item_tok] * k) + r"\s*[\}\)\]\$]?",
        flags=re.IGNORECASE,
    )
    # Require explicit final-score phrasing to avoid matching intermediate Round 1 / adds N / (x,y) numbers
    final_score_pattern = re.compile(
        r"(?:"
        r"final\s*(?:x|A|value|score|yield)\s*(?:of|is|=|:)?\s*|"
        r"(?:total\s+)?(?:score|yield|result)\s*(?:of|is|=|:)\s*|"
        r"(?:reaches?|comes\s+out\s+to|gives?|yields?|returns?|equals?)\s+(?:a\s+(?:final\s+)?(?:x|A|score|yield|value)\s+of\s+)?|"
        r"(?:->|=>)\s*(?:score|yield|final\s*(?:x|A))\s*(?:=|:)?\s*"
        r")(-?\d+(?:\.\d+)?)\b",
        flags=re.IGNORECASE,
    )
    intermediate_step_pattern = re.compile(
        r"\b(?:round|loop|cycle|step|iteration)\s*[1-" + str(max(1, task.c_depth - 1)) + r"]\b",
        flags=re.IGNORECASE,
    )

    candidates_seen: Dict[Tuple[int, ...], List[float]] = {}
    for m in tuple_pattern.finditer(full_trace):
        idxs = [int(g) for g in m.groups()]
        if len(set(idxs)) != k or not all(i in valid_set for i in idxs):
            continue
        key = tuple(sorted(idxs))
        if key not in candidates_seen:
            candidates_seen[key] = []
        # Inspect the same sentence/clause (up to 110 chars, not crossing newline)
        tail = full_trace[m.end() : m.end() + 110].split("\n")[0]
        # Skip intermediate step lines when c_depth > 1
        line_start = full_trace.rfind("\n", 0, m.start()) + 1
        line_prefix = full_trace[line_start : m.start()]
        if task.c_depth > 1 and (
            intermediate_step_pattern.search(line_prefix)
            or intermediate_step_pattern.search(tail[:40])
        ):
            continue
        sm = final_score_pattern.search(tail)
        if sm:
            try:
                val = float(sm.group(1))
                if -500 <= val <= 500:
                    candidates_seen[key].append(val)
            except ValueError:
                pass

    opt_key = tuple(sorted(task.exact_stats.opt_indices))
    chosen_indices = score_result.get("chosen_indices", [])
    chosen_key = tuple(sorted(int(i) for i in chosen_indices)) if len(chosen_indices) == k else None

    num_candidates = len(candidates_seen)
    recall_at_trace = float(opt_key in candidates_seen)
    per_candidate_tokens = (approx_tokens / num_candidates) if num_candidates > 0 else float(approx_tokens)

    errors: List[float] = []
    abs_errors: List[float] = []
    scored_count = 0
    for key, est_vals in candidates_seen.items():
        if not est_vals:
            continue
        scored_count += 1
        est = est_vals[-1]  # last stated estimate for that candidate
        truth = task.score_indices(key)
        err = est - truth
        errors.append(err)
        abs_errors.append(abs(err))

    mae = (sum(abs_errors) / len(abs_errors)) if abs_errors else None
    bias = (sum(errors) / len(errors)) if errors else None

    chosen_est: Optional[float] = None
    post_decision_surprise: Optional[float] = None
    if chosen_key is not None and chosen_key in candidates_seen and candidates_seen[chosen_key]:
        chosen_est = candidates_seen[chosen_key][-1]
        post_decision_surprise = chosen_est - float(score_result["score"])

    opt_est: Optional[float] = None
    if opt_key in candidates_seen and candidates_seen[opt_key]:
        opt_est = candidates_seen[opt_key][-1]

    # Upgrade error_mode if S* was found in the trace but rejected due to mis-scoring
    refined_error_mode = str(score_result.get("error_mode", "unknown"))
    if float(score_result.get("exact_optimal", 0.0)) == 0.0 and recall_at_trace == 1.0:
        mis_scored_opt = opt_est is not None and opt_est < task.exact_stats.opt_score
        over_scored_chosen = post_decision_surprise is not None and post_decision_surprise > 0
        if mis_scored_opt or over_scored_chosen or refined_error_mode == "suboptimal_selection":
            refined_error_mode = "optimizers_curse"

    return {
        "num_candidates_in_trace": num_candidates,
        "num_scored_candidates": scored_count,
        "recall_at_trace": recall_at_trace,
        "per_candidate_tokens": per_candidate_tokens,
        "self_score_mae": mae,
        "self_score_bias": bias,
        "chosen_self_score": chosen_est,
        "opt_self_score": opt_est,
        "post_decision_surprise": post_decision_surprise,
        "refined_error_mode": refined_error_mode,
    }
