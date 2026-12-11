"""Comprehensive unit tests for the redesigned PythonSubsetTask generator, AST op counter, tool, and scorer."""

import ast
import itertools
import json
from pathlib import Path

from jstr.runner.suite import build_python_subset_suite
from jstr.tasks import TASK_SCORERS
from jstr.tasks.python_subset import (
    PythonSubsetTask,
    eval_python_subset_tool,
    generate_random_function,
    score_python_subset_response,
)


def test_ast_interpreter_matches_native_python_exactly():
    task = PythonSubsetTask.generate(num_items=8, subset_size=3, steps_per_func=3, seed=101)
    for sub in itertools.combinations(range(1, task.num_items + 1), task.subset_size):
        fast_val = task.evaluate_subset_fast(sub)
        ast_val, ops = task.evaluate_subset_with_ops(sub)
        assert fast_val == ast_val
        assert ops > 0


def test_all_minimal_filters_hold_and_deterministic_seed():
    t1 = PythonSubsetTask.generate(num_items=8, subset_size=3, steps_per_func=3, seq_greedy_cap=0.85, seed=202)
    t2 = PythonSubsetTask.generate(num_items=8, subset_size=3, steps_per_func=3, seq_greedy_cap=0.85, seed=202)
    assert [f.source for f in t1.funcs] == [f.source for f in t2.funcs]
    assert t1.init_state == t2.init_state

    st = t1.exact_stats
    assert st.num_opt_ties == 1
    assert st.opt_score - st.min_score >= 10
    assert abs(st.opt_score) <= 100_000
    assert st.seq_greedy_pct <= 0.85
    assert st.unary_greedy_score < st.opt_score
    assert st.num_greedy_overrides >= 1

    # Every function in S* strictly contributes
    for drop in st.opt_indices:
        reduced = [i for i in st.opt_indices if i != drop]
        assert t1.evaluate_subset_fast(reduced) < st.opt_score

    # Init state contains ONLY keys used in f1..fn (numeric -> 1, bool -> False)
    used_num = set().union(*(f.used_num_keys for f in t1.funcs))
    used_bool = set().union(*(f.used_bool_keys for f in t1.funcs))
    assert set(t1.init_state.keys()) == (used_num | used_bool)
    for k in used_num:
        assert t1.init_state[k] == 1 and isinstance(t1.init_state[k], int) and not isinstance(t1.init_state[k], bool)
    for k in used_bool:
        assert t1.init_state[k] is False


def test_no_tautological_branch_writes_and_no_duplicate_cond_vars():
    import random

    rng = random.Random(777)
    for i in range(1, 250):
        fn = generate_random_function(idx=1, steps_per_func=4, rng=rng)
        tree = ast.parse(fn.source).body[0]
        assert isinstance(tree, ast.FunctionDef)
        for node in ast.walk(tree):
            # No loops
            assert not isinstance(node, (ast.For, ast.While))
            if isinstance(node, ast.If):
                # Check no same-variable compound condition
                if isinstance(node.test, ast.BoolOp):
                    vars_seen = []
                    for val in node.test.values:
                        txt = ast.unparse(val)
                        if 'state["' in txt or "state['" in txt:
                            key = txt.split("[")[1].split("]")[0].strip("'\"")
                            vars_seen.append(f"state:{key}")
                        else:
                            vars_seen.append("x")
                    assert len(vars_seen) == len(set(vars_seen)), f"Duplicate cond var in: {ast.unparse(node.test)}"

                # Check no tautological `if state["p"]: state["p"] = True` or `if state["p"]: ... else: state["p"] = False`
                test_txt = ast.unparse(node.test)
                if isinstance(node.test, ast.Subscript):
                    k = test_txt
                    then_txts = [ast.unparse(s) for s in node.body]
                    else_txts = [ast.unparse(s) for s in node.orelse]
                    assert f"{k} = True" not in then_txts, f"Tautology in then: {fn.source}"
                    assert f"{k} = False" not in else_txts, f"Tautology in else: {fn.source}"


def test_mean_executed_ops_scales_with_steps():
    t_small = PythonSubsetTask.generate(num_items=8, subset_size=3, steps_per_func=2, seed=301)
    t_large = PythonSubsetTask.generate(num_items=8, subset_size=3, steps_per_func=4, seed=302)
    assert t_large.exact_stats.mean_executed_ops > t_small.exact_stats.mean_executed_ops * 1.4


def test_record_roundtrip_scorer_and_blackbox_tool():
    task = PythonSubsetTask.generate(num_items=8, subset_size=3, steps_per_func=2, seed=404)
    rec = task.to_record("pysub_test_0", tool_offload=True, tool_call_budget=None)
    assert "no hard limit on tool calls" in rec["question"]
    assert "eval_candidate" in rec["question"]

    rec_cap = task.to_record("pysub_test_cap", tool_offload=True, tool_call_budget=12)
    assert "at most 12 tool calls" in rec_cap["question"]

    # Roundtrip
    task2 = PythonSubsetTask.from_guide(rec["scoring_guide"])
    assert task2.exact_stats.opt_score == task.exact_stats.opt_score
    assert task2.exact_stats.opt_indices == task.exact_stats.opt_indices

    # Tool returns ONLY exact score (no leaked state dict)
    opt_names = [f"f{i}" for i in task.exact_stats.opt_indices]
    tool_res = eval_python_subset_tool(rec, opt_names)
    assert tool_res["valid"] is True
    assert tool_res["score"] == task.exact_stats.opt_score
    assert "state" not in tool_res

    bad_tool = eval_python_subset_tool(rec, ["f1", "f1"])
    assert bad_tool["valid"] is False

    # Scorer works via TASK_SCORERS registry (exact optimal, LaTeX subscript, and seq greedy)
    ans_opt = "After tracing carefully...\nAnswer: " + ", ".join(f"f_{i}" for i in task.exact_stats.opt_indices)
    res_opt = TASK_SCORERS["python_subset"](rec, ans_opt)
    assert res_opt["parse_ok"] is True
    assert res_opt["exact_optimal"] == 1.0
    assert res_opt["percentile_rank"] == 1.0
    assert res_opt["beats_seq_greedy"] == 1.0

    ans_g = "Answer: " + ", ".join(f"f{i}" for i in task.exact_stats.seq_greedy_indices)
    res_g = score_python_subset_response(rec, ans_g)
    assert res_g["exact_optimal"] == 0.0
    assert res_g["percentile_rank"] <= 0.85


def test_build_python_subset_suite_smoke(tmp_path: Path):
    out_file = tmp_path / "pysub_suite.jsonl"
    manifest = build_python_subset_suite(
        out_file,
        seed=505,
        n_per_cell=1,
        n_tool_pairs=1,
        n_unfiltered_diag=2,
    )
    assert manifest["counts"]["python_subset_grid"] == 4
    assert manifest["counts"]["python_subset_tool_unbounded"] == 2
    assert manifest["counts"]["python_subset_tool_cap12"] == 2
    assert manifest["counts"]["python_subset_greedy_diag"] == 2
    assert manifest["counts"]["total"] == 10
    rows = [json.loads(l) for l in out_file.read_text().splitlines() if l.strip()]
    assert len(rows) == 10
