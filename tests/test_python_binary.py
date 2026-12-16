"""Unit tests for v3 full binary 2^n Python function-subset task, prompts, verbosity & cumulative budget."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from jstr.runner.openrouter import BudgetTracker, evaluate_single_record
from jstr.tasks.python_binary import (
    PythonBinaryTask,
    compile_func_source,
    eval_all_binary_dfs,
    eval_python_binary_tool,
    format_tool_response,
    parse_binary_subset_indices,
    parse_int_answer,
    score_python_binary_eval_response,
    score_python_binary_response,
)


def test_dfs_matches_naive_brute_force() -> None:
    task = PythonBinaryTask.generate(num_items=7, steps_per_func=2, seed=42)
    compiled = [compile_func_source(f.idx, f.source) for f in task.funcs]
    dfs_scores = eval_all_binary_dfs(compiled, task.init_state)
    assert len(dfs_scores) == (1 << 7)

    # Naive independent recomputation of every single mask (score = x - len(S))
    for mask in range(1 << 7):
        x = 1
        st = dict(task.init_state)
        cnt = 0
        for i in range(7):
            if (mask >> i) & 1:
                x, st = compiled[i](x, st)
                cnt += 1
        assert dfs_scores[mask] == x - cnt


def test_interior_unique_optimum_and_anti_greedy_filters() -> None:
    for n in (6, 8, 10, 12):
        task = PythonBinaryTask.generate(num_items=n, steps_per_func=2, seed=100 + n)
        st = task.exact_stats
        assert st.num_subsets == (1 << n)
        assert st.num_opt_ties == 1
        assert 2 <= len(st.opt_indices) <= n - 1
        assert st.seq_greedy_score < st.opt_score
        assert st.seq_greedy_pct <= 0.90
        assert (st.opt_score - st.min_score) >= 10
        # Verify every 1-bit flip from S* strictly lowers x
        opt_set = set(st.opt_indices)
        for i in range(1, n + 1):
            flipped = sorted(opt_set ^ {i})
            assert task.evaluate_indices(flipped) < st.opt_score
        # Verify neutral example subset is valid and >= 2 flips from S*
        ex_set = set(st.example_indices)
        assert len(ex_set) >= 2
        assert len(ex_set ^ opt_set) >= 2


def test_prompts_tool_verbosity_and_parsers() -> None:
    task = PythonBinaryTask.generate(num_items=10, steps_per_func=2, seed=7)

    p_uncon_nt = task.render_prompt(tool_offload=False, prompt_mode="unconstrained")
    assert "Worked Example (Manual Evaluation)" in p_uncon_nt
    assert "2^10 = 1,024" in p_uncon_nt
    assert "cannot exhaustively explore" not in p_uncon_nt

    p_budg_tl = task.render_prompt(
        tool_offload=True,
        tool_verbosity="verbose",
        prompt_mode="budgeted",
        total_token_budget=8000,
        example_eval_tokens=600,
    )
    assert "eval_candidate" in p_budg_tl
    assert "8,000 tokens" in p_budg_tl
    assert "cannot exhaustively explore every subset" in p_budg_tl
    assert "one final turn" in p_budg_tl

    # Pure token-overhead verbosity keeps score identical while scaling byte/token length
    r_terse = format_tool_response(["f1", "f3"], 42, "terse")
    r_med = format_tool_response(["f1", "f3"], 42, "medium")
    r_verb = format_tool_response(["f1", "f3"], 42, "verbose")
    assert r_terse["score"] == r_med["score"] == r_verb["score"] == 42
    assert len(json.dumps(r_terse)) < len(json.dumps(r_med)) < len(json.dumps(r_verb))

    # Parsers
    assert parse_binary_subset_indices("Answer: f3, f1, f5", 10) == [1, 3, 5]
    assert parse_binary_subset_indices("Answer: none", 10) == []
    assert parse_binary_subset_indices("Answer: []", 10) == []
    assert parse_int_answer("Final x: -17") == -17
    assert parse_int_answer("Answer: 123") == 123


def test_scoring_and_single_eval_calibration() -> None:
    task = PythonBinaryTask.generate(num_items=8, steps_per_func=2, seed=9)
    rec = task.to_record("bin_test_0", tool_offload=True, tool_verbosity="medium")

    opt_str = ", ".join(f"f{i}" for i in task.exact_stats.opt_indices)
    s_opt = score_python_binary_response(rec, f"Answer: {opt_str}")
    assert s_opt["parse_ok"] is True
    assert s_opt["exact_optimal"] == 1
    assert s_opt["percentile_rank"] == 1.0
    assert s_opt["hamming_to_opt"] == 0

    g_str = ", ".join(f"f{i}" for i in task.exact_stats.seq_greedy_indices) or "none"
    s_gr = score_python_binary_response(rec, f"Answer: {g_str}")
    assert s_gr["exact_optimal"] == 0
    assert s_gr["matches_seq_greedy"] == 1
    assert s_gr["closer_to_greedy_than_opt"] == 1

    tool_out = eval_python_binary_tool(rec, [f"f{i}" for i in task.exact_stats.opt_indices])
    assert tool_out["score"] == task.exact_stats.opt_score
    assert "execution_envelope" in tool_out

    probe = task.to_single_eval_record("probe_0")
    p_ok = score_python_binary_eval_response(probe, f"Answer: {task.exact_stats.example_score}")
    assert p_ok["exact_correct"] == 1 and p_ok["abs_error"] == 0


def test_cumulative_total_token_budget_triggers_forced_fallback() -> None:
    """Verify multi-turn Tool calls respect total_token_budget and trigger 1-turn forced answer."""
    task = PythonBinaryTask.generate(num_items=8, steps_per_func=2, seed=11)
    rec = task.to_record(
        "bin_budget_0",
        tool_offload=True,
        tool_verbosity="verbose",
        prompt_mode="budgeted",
        total_token_budget=1000,
    )
    opt_str = ", ".join(f"f{i}" for i in task.exact_stats.opt_indices)
    call_count = {"n": 0}
    seen_max_tokens: List[int] = []

    def fake_chat(**kwargs: Any) -> Dict[str, Any]:
        call_count["n"] += 1
        seen_max_tokens.append(int(kwargs["max_tokens"]))
        if kwargs.get("disable_reasoning"):
            # Forced-answer fallback turn
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": f"Answer: {opt_str}"}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 12, "cost": 0.0001},
            }
        # First turn spends 600 completion tokens + verbose tool response (~550 est tokens) > 1000 total!
        return {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "",
                        "reasoning": f"Testing candidate, optimal looks like {opt_str}",
                        "tool_calls": [
                            {
                                "id": "tc_1",
                                "type": "function",
                                "function": {
                                    "name": "eval_candidate",
                                    "arguments": json.dumps({"selected_items": ["f1", "f2"]}),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 300, "completion_tokens": 600, "cost": 0.001},
        }

    res = evaluate_single_record(
        record=rec,
        model="deepseek/deepseek-v4-pro",
        api_key="fake",
        budget_tracker=BudgetTracker(1.0),
        chat_fn=fake_chat,
    )
    assert res is not None
    assert res["hit_token_cap"] is True
    assert res["used_forced_fallback"] is True
    assert res["num_tool_calls"] == 1
    assert res["metrics"]["exact_optimal"] == 1
    # First turn capped at total_token_budget=1000, second call was 512-tok forced fallback
    assert seen_max_tokens == [1000, 512]
