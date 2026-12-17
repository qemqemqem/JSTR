import json
import random

import numpy as np
import pytest

from jstr.analysis.landscape import interaction_spectrum
from jstr.tasks.binary_fast import eval_all_binary_numpy, eval_subset_python
from jstr.tasks.python_binary import (
    PythonBinaryTask,
    _compute_binary_exact_stats,
    _compute_binary_exact_stats_fast,
    _top_decile_common_bits,
    estimate_text_tokens,
    eval_all_binary_dfs,
    eval_python_binary_tool,
    format_tool_response,
    score_python_binary_response,
)
from jstr.tasks.python_subset import (
    DEFAULT_BOOL_KEYS,
    DEFAULT_NUM_KEYS,
    build_init_state,
    compile_func_source,
    generate_random_function,
)


def _random_instance(n, s, seed):
    rng = random.Random(seed)
    funcs = [
        generate_random_function(i + 1, s, DEFAULT_BOOL_KEYS, DEFAULT_NUM_KEYS, rng=rng) for i in range(n)
    ]
    return funcs, build_init_state(funcs)


@pytest.mark.parametrize("n,s", [(6, 1), (8, 2), (10, 4), (11, 6), (12, 2)])
def test_numpy_enumeration_matches_dfs(n, s):
    for seed in range(8):
        funcs, init = _random_instance(n, s, 1000 * n + seed)
        dfs = eval_all_binary_dfs([compile_func_source(f.idx, f.source) for f in funcs], init)
        fast = eval_all_binary_numpy([f.source for f in funcs], init)
        assert fast.tolist() == dfs


@pytest.mark.parametrize("n,s", [(8, 1), (10, 2), (12, 4)])
def test_fast_stats_match_original(n, s):
    for seed in range(6):
        funcs, init = _random_instance(n, s, 7 * n + seed)
        slow, slow_scores = _compute_binary_exact_stats(funcs, init, random.Random(5), compute_ops=True)
        fast, fast_scores = _compute_binary_exact_stats_fast(funcs, init, random.Random(5), compute_ops=True)
        assert fast_scores.tolist() == slow_scores
        for field, val in vars(slow).items():
            other = getattr(fast, field)
            if isinstance(val, float):
                assert other == pytest.approx(val), field
            else:
                assert other == val, field
        # top-decile filter helper agrees with the original Python sort
        top_k = max(3, int(np.ceil(0.10 * len(slow_scores))))
        top = sorted(range(len(slow_scores)), key=lambda m: slow_scores[m], reverse=True)[:top_k]
        common = (1 << n) - 1
        for m in top:
            common &= m
        assert _top_decile_common_bits(slow_scores, n) == common


def test_walsh_shares_match_least_squares():
    funcs, init = _random_instance(9, 4, 42)
    scores = eval_all_binary_numpy([f.source for f in funcs], init).astype(float)
    n = 9
    masks = np.arange(1 << n)
    B = ((masks[:, None] >> np.arange(n)) & 1).astype(float)

    def r2(X):
        X = np.column_stack([np.ones(len(scores)), X])
        beta, *_ = np.linalg.lstsq(X, scores, rcond=None)
        return 1 - (scores - X @ beta).var() / scores.var()

    pairs = np.column_stack([B[:, i] * B[:, j] for i in range(n) for j in range(i + 1, n)])
    spec = interaction_spectrum(scores)
    assert spec["additive_r2"] == pytest.approx(r2(B), abs=1e-9)
    assert spec["pairwise_r2"] == pytest.approx(r2(np.column_stack([B, pairs])), abs=1e-9)
    assert sum(spec["variance_share_by_order"]) == pytest.approx(1.0)


def test_large_n_generation_and_histogram_scoring():
    task = PythonBinaryTask.generate(num_items=16, steps_per_func=1, seed=3)
    rec = task.to_record("t16")
    hist = rec["scoring_guide"]["exact_stats"]["score_hist"]
    assert sum(hist["counts"]) == 1 << 16
    full = eval_all_binary_numpy([f.source for f in task.funcs], task.init_state)
    for indices in ([], task.exact_stats.opt_indices, task.exact_stats.example_indices, [1, 2, 3]):
        res = score_python_binary_response(rec, "Answer: " + (", ".join(f"f{i}" for i in indices) or "none"))
        mask = sum(1 << (i - 1) for i in indices)
        assert res["score"] == int(full[mask])
        assert res["percentile_rank"] == pytest.approx(float((full <= full[mask]).mean()))
    assert score_python_binary_response(
        rec, "Answer: " + ", ".join(f"f{i}" for i in task.exact_stats.opt_indices)
    )["exact_optimal"] == 1
    sources = [f.source for f in task.funcs]
    assert eval_subset_python(sources, task.init_state, task.exact_stats.opt_indices) == task.exact_stats.opt_score


@pytest.mark.parametrize("target", [120, 180, 360, 600, 1000])
def test_junk_padding_hits_charged_target(target):
    for names in (["f1"], ["f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12"]):
        resp = format_tool_response(names, -17, verbosity=f"junk:{target}")
        assert resp["score"] == -17
        assert abs(estimate_text_tokens(json.dumps(resp)) - target) <= 1


def test_trace_tool_reports_states_at_matched_price():
    task = PythonBinaryTask.generate(num_items=12, steps_per_func=4, seed=11)
    rec = task.to_record("tr", tool_offload=True, tool_verbosity="trace:360", prompt_mode="budgeted", total_token_budget=12000)
    out = eval_python_binary_tool(rec, [f"f{i}" for i in task.exact_stats.opt_indices])
    assert out["score"] == task.exact_stats.opt_score
    assert out["trace"][0].startswith("start: x=1")
    assert len(out["trace"]) == len(task.exact_stats.opt_indices) + 1
    assert abs(estimate_text_tokens(json.dumps(out)) - 360) <= 1
    junk = eval_python_binary_tool(
        task.to_record("j", tool_offload=True, tool_verbosity="junk:360"), [f"f{i}" for i in task.exact_stats.opt_indices]
    )
    assert abs(estimate_text_tokens(json.dumps(junk)) - 360) <= 1


def test_disabled_tool_prompt_is_the_no_tool_prompt():
    task = PythonBinaryTask.generate(num_items=10, steps_per_func=2, seed=5)
    kw = dict(prompt_mode="budgeted", total_token_budget=12000, example_eval_tokens=894)
    no_tool = task.render_prompt(tool_offload=False, **kw)
    dummy = task.render_prompt(tool_offload=True, tool_verbosity="disabled", **kw)
    assert dummy == no_tool
    rec = task.to_record("d", tool_offload=True, tool_verbosity="disabled")
    assert "error" in eval_python_binary_tool(rec, ["f1"])


def test_from_guide_round_trip():
    task = PythonBinaryTask.generate(num_items=9, steps_per_func=2, seed=8)
    rec = task.to_record("rt", prompt_mode="unconstrained")
    again = PythonBinaryTask.from_guide(rec["scoring_guide"])
    assert again.render_prompt() == rec["question"]
    assert again.evaluate_indices(task.exact_stats.opt_indices) == task.exact_stats.opt_score
