"""Unit tests for v2 methodology: 64k defaults, reasoning params, 512-tok fallback, greedy-match metrics, and Tool Traps 1 & 2."""
from __future__ import annotations

from jstr.runner.openrouter import (
    BudgetTracker,
    DEFAULT_FORCED_FALLBACK_TOKENS,
    STANDARD_REASONING_MAX_TOKENS,
    default_reasoning_params,
    evaluate_single_record,
)
from jstr.runner.parallel import ParallelJob
from jstr.tasks.python_subset import PythonSubsetTask, score_python_subset_response


def test_default_reasoning_params_model_aware():
    # OpenAI effort models default to effort="high" with no conflicting max_tokens budget
    b, e, dis = default_reasoning_params("openai/gpt-oss-120b", "reasoning", None, None)
    assert (b, e, dis) == (None, "high", False)
    b2, e2, dis2 = default_reasoning_params("openai/gpt-oss-20b", "reasoning", None, None)
    assert (b2, e2, dis2) == (None, "high", False)

    # Qwen & DeepSeek leave budget=None, effort=None so reasoning runs uncapped up to 65,536
    b3, e3, dis3 = default_reasoning_params("qwen/qwen4-35b-a3b", "reasoning", None, None)
    assert (b3, e3, dis3) == (None, None, False)
    b4, e4, dis4 = default_reasoning_params("deepseek/deepseek-v4.1-flash", "reasoning", None, None)
    assert (b4, e4, dis4) == (None, None, False)

    # Direct mode disables reasoning
    assert default_reasoning_params("openai/gpt-oss-120b", "direct", None, None) == (None, None, True)

    # Explicit caller override is preserved
    assert default_reasoning_params("openai/gpt-oss-120b", "reasoning", None, "medium") == (None, "medium", False)
    assert default_reasoning_params("qwen/qwen4-35b-a3b", "reasoning", 4000, None) == (4000, None, False)


def test_standard_64k_defaults():
    assert STANDARD_REASONING_MAX_TOKENS == 65536
    assert DEFAULT_FORCED_FALLBACK_TOKENS == 512
    from pathlib import Path

    job = ParallelJob(job_id="j1", kind="eval", output_path=Path("/tmp/x.jsonl"), model="qwen/qwen4-35b-a3b", record={})
    assert job.max_tokens == 65536
    assert job.reasoning_budget is None
    assert job.forced_fallback_tokens == 512


def test_forced_answer_fallback_512_tokens_on_length_cap():
    task = PythonSubsetTask.generate(num_items=8, subset_size=3, steps_per_func=1, filter_greedy=False, seed=42)
    rec = task.to_record("fb_test", slice_name="test")
    opt_line = "Answer: " + ", ".join(f"f{i}" for i in task.exact_stats.opt_indices)

    calls = []

    def fake_chat(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            # Simulate hitting 65,536 cap mid-<think> with empty visible content
            return {
                "usage": {"prompt_tokens": 200, "completion_tokens": 65536, "reasoning_tokens": 65536, "cost": 0.005},
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": "", "reasoning": f"Almost done, best seems {opt_line}"},
                    }
                ],
            }
        # Second call: forced-answer fallback must request 512 tokens with reasoning disabled
        assert kwargs["max_tokens"] == 512
        assert kwargs["disable_reasoning"] is True
        return {
            "usage": {"prompt_tokens": 300, "completion_tokens": 12, "cost": 0.0001},
            "choices": [{"finish_reason": "stop", "message": {"content": opt_line}}],
        }

    bt = BudgetTracker(max_budget_usd=1.0)
    res = evaluate_single_record(
        record=rec,
        model="qwen/qwen4-35b-a3b",
        api_key="fake",
        budget_tracker=bt,
        regime="reasoning",
        chat_fn=fake_chat,
    )
    assert res is not None
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 65536
    assert calls[0]["enable_reasoning"] is True
    assert res["hit_token_cap"] is True
    assert res["raw_parse_ok"] is False
    assert res["used_forced_fallback"] is True
    assert res["raw_metrics"]["parse_ok"] is False
    assert res["metrics"]["parse_ok"] is True
    assert res["metrics"]["exact_optimal"] == 1.0


def test_universal_greedy_match_metrics():
    task = PythonSubsetTask.generate(num_items=10, subset_size=4, steps_per_func=2, filter_greedy=True, seed=101)
    rec = task.to_record("gm_test")
    st = task.exact_stats

    # Submitting exact sequential greedy answer
    greedy_line = "Answer: " + ", ".join(f"f{i}" for i in st.seq_greedy_indices)
    m_g = score_python_subset_response(rec, greedy_line)
    assert m_g["parse_ok"] is True
    assert m_g["exact_optimal"] == 0.0
    assert m_g["matches_seq_greedy"] == 1.0
    assert m_g["overlap_with_seq_greedy"] == 4
    assert m_g["overlap_with_opt"] < 4
    assert m_g["closer_to_greedy_than_opt"] == 1.0
    assert m_g["num_greedy_overrides"] == st.num_greedy_overrides

    # Submitting exact optimal answer
    opt_line = "Answer: " + ", ".join(f"f{i}" for i in st.opt_indices)
    m_o = score_python_subset_response(rec, opt_line)
    assert m_o["exact_optimal"] == 1.0
    assert m_o["matches_seq_greedy"] == 0.0
    assert m_o["overlap_with_opt"] == 4
    assert m_o["closer_to_greedy_than_opt"] == 0.0

    # Unparsed response populates safe defaults
    m_u = score_python_subset_response(rec, "no answer here")
    assert m_u["parse_ok"] is False
    assert m_u["matches_seq_greedy"] == 0.0
    assert m_u["overlap_with_opt"] is None


def test_trap1_isolated_peak_generator():
    task = PythonSubsetTask.generate_isolated_peak(
        num_items=12, subset_size=4, steps_per_func=2, min_decoy_pct=0.95, max_decoy_overlap=1, seed=77
    )
    meta = task.trap_meta
    assert meta is not None
    assert meta["trap_type"] == "isolated_peak"
    assert meta["decoy_pct"] >= 0.95
    assert meta["decoy_overlap_with_opt"] <= 1
    assert meta["decoy_hamming_dist"] >= 3
    assert meta["decoy_score"] < task.exact_stats.opt_score

    # Verify decoy is indeed a strict 1-swap local peak
    decoy = set(meta["decoy_indices"])
    decoy_sc = task.evaluate_subset_fast(sorted(decoy))
    assert decoy_sc == meta["decoy_score"]
    for out_i in decoy:
        for in_i in range(1, task.num_items + 1):
            if in_i in decoy:
                continue
            nb = sorted((decoy - {out_i}) | {in_i})
            assert task.evaluate_subset_fast(nb) < decoy_sc

    # Round-trip via record/guide preserves trap_meta
    rec = task.to_record("trap1_test", slice_name="trap1_isolated_peak")
    rebuilt = PythonSubsetTask.from_guide(rec["scoring_guide"])
    assert rebuilt.trap_meta == meta


def test_trap2_flat_plateau_unlock_generator():
    for n, k in [(12, 4), (14, 5)]:
        task = PythonSubsetTask.generate_flat_plateau_unlock(
            num_items=n, subset_size=k, min_flat_rate=0.90, seed=55 + n
        )
        meta = task.trap_meta
        assert meta is not None
        assert meta["trap_type"] == "flat_plateau_unlock"
        assert meta["flat_plateau_rate"] >= 0.90
        assert task.exact_stats.num_opt_ties == 1
        assert task.exact_stats.opt_score >= 90
        assert task.exact_stats.seq_greedy_score < task.exact_stats.opt_score
        # Multiple functions mention 'x =' (true payoff + decoy + unreachable mirage)
        x_writers = sum(1 for f in task.funcs if "x = x +" in f.source)
        assert x_writers == 3
