import json

import pytest

from jstr.analysis.report import analyze_model_rows
from jstr.analysis.trace_audit import audit_transform_trace
from jstr.runner.openrouter import BudgetTracker, evaluate_single_record
from jstr.runner.suite import build_scaled_suite
from jstr.tasks.match_k import MatchKGame, score_match_k_response
from jstr.tasks.transform_portfolio import (
    TransformPortfolioTask,
    score_transform_portfolio_response,
)
from jstr.tasks.zebra import ZebraTask, solve_zebra


def test_transform_portfolio_nonlinear_zero_frustration_and_latex_parsing():
    t = TransformPortfolioTask.generate(
        num_items=8, set_size=3, c_depth=4, c_worlds=1, frustration=0.0, seed=42
    )
    assert t.exact_stats.greedy_gap == 0.0
    assert all(fn.kind == "osc" for fn in t.transforms)
    prompt = t.to_prompt()
    assert "+ -" not in prompt

    # Verify LaTeX subscript parsing ($f_1, f_2, f_3$)
    rec = t.to_record("tp_latex")
    opt_latex = ", ".join(f"$f_{i}$" for i in t.exact_stats.opt_indices)
    res = score_transform_portfolio_response(rec, f"Answer: {opt_latex}")
    assert res["exact_optimal"] == 1.0

    # Verify Chemistry LaTeX subscript parsing ($R_1, R_2, R_3$)
    t_chem = t.with_skin("chemistry")
    rec_c = t_chem.to_record("tp_chem_latex")
    opt_c = ", ".join(f"R_{i}" for i in t.exact_stats.opt_indices)
    assert score_transform_portfolio_response(rec_c, f"Answer: {opt_c}")["exact_optimal"] == 1.0

    # Verify tool_offload prompt explicitly states the 12-call budget
    assert "12 tool calls" in t.to_prompt(tool_offload=True)


def test_match_k_distinct_prompt_examples_and_tuple_fallback():
    g = MatchKGame.generate(k=4, board_size=12, dim=4, modulus=3, num_near_sets=2, style="vector", seed=17)
    prompt = g.to_prompt()
    ans_line = prompt.splitlines()[-1]
    codes = [c.strip() for c in ans_line.replace("Answer:", "").split(",")]
    assert len(set(codes)) == 4

    # Tuple format fallback: (0, 1, 2, 0), ...
    rec = g.to_record("mk_tup")
    tup_str = ", ".join("(" + ", ".join(str(v) for v in c.coords) + ")" for c in g.valid_match)
    assert score_match_k_response(rec, f"Answer: {tup_str}")["exact_match"] == 1.0


def test_zebra_5x5_and_6x6_fixed_grid_stratification():
    for n, clues in ((5, 19), (6, 28)):
        z0 = ZebraTask.generate(
            num_houses=n, num_attrs=n, require_backtracks=False, target_clues=clues, clue_tolerance=2, seed=500 + n
        )
        z1 = ZebraTask.generate(
            num_houses=n, num_attrs=n, require_backtracks=True, min_backtracks=1, target_clues=clues, clue_tolerance=2, seed=600 + n
        )
        assert z0.solver_trace.num_solutions == 1 and z0.solver_trace.backtracks == 0
        assert z1.solver_trace.num_solutions == 1 and z1.solver_trace.backtracks >= 1
        assert solve_zebra(n, z1.categories, z1.clues).backtracks == z1.solver_trace.backtracks


def test_trace_audit_skips_intermediate_round_numbers_and_parses_latex():
    task = TransformPortfolioTask.generate(
        num_items=8, set_size=3, c_depth=4, c_worlds=1, frustration=0.8, min_greedy_gap=3.0, seed=31
    )
    rec = task.to_record("ta_1")
    opt = task.exact_stats.opt_indices
    opt_true = int(task.exact_stats.opt_score)
    opt_latex = ", ".join(f"f_{i}" for i in opt)

    reasoning = (
        f"Round 1 for {{{opt_latex}}} gives 18.\n"
        f"After all 4 rounds, {{{opt_latex}}} reaches a final x of {opt_true}."
    )
    resp = f"Answer: {opt_latex}"
    sres = score_transform_portfolio_response(rec, resp)
    audit = audit_transform_trace(rec, resp, reasoning, sres, reasoning_tokens=120)
    assert audit["recall_at_trace"] == 1.0
    assert audit["chosen_self_score"] == pytest.approx(float(opt_true))
    assert audit["post_decision_surprise"] == pytest.approx(0.0)


def test_openrouter_final_turn_disables_tools_for_final_answer():
    task = TransformPortfolioTask.generate(num_items=8, set_size=3, c_depth=2, frustration=0.8, seed=9)
    rec = task.to_record("tool_last_turn", tool_offload=True)
    opt_names = [f"f{i}" for i in task.exact_stats.opt_indices]

    seen_tools_flags = []

    def always_tool_until_disabled(api_key, model, messages, tools=None, **kwargs):
        seen_tools_flags.append(tools is not None)
        if tools is not None:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": f"tc_{len(seen_tools_flags)}",
                                    "type": "function",
                                    "function": {
                                        "name": "eval_candidate",
                                        "arguments": json.dumps({"selected_items": opt_names}),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "cost": 0.001},
            }
        return {
            "choices": [{"message": {"role": "assistant", "content": "Answer: " + ", ".join(opt_names)}}],
            "usage": {"prompt_tokens": 60, "completion_tokens": 15, "cost": 0.001},
        }

    out = evaluate_single_record(
        rec,
        model="mock/m",
        api_key="k",
        budget_tracker=BudgetTracker(1.0),
        max_tool_turns=3,
        chat_fn=always_tool_until_disabled,
    )
    assert seen_tools_flags == [True, True, False]
    assert out["metrics"]["exact_optimal"] == 1.0


def test_report_strict_paired_tool_and_chem_matching():
    rows = [
        # Two base python instances: idx 0 (exact=0.0) and idx 1 (exact=1.0)
        {
            "id": "tp_py_frust_d4_w1_0",
            "slice": "transform_2d_grid",
            "task_family": "transform_portfolio",
            "tool_offload": False,
            "scoring_guide_summary": {"c_depth": 4, "c_worlds": 1, "frustration": 0.8, "skin": "python", "num_items": 8, "set_size": 3},
            "metrics": {"exact_optimal": 0.0, "rho_greedy": 0.0, "error_mode": "greedy_collapse"},
            "usage": {"completion_tokens": 100, "cost_usd": 0.01},
        },
        {
            "id": "tp_py_frust_d4_w1_1",
            "slice": "transform_2d_grid",
            "task_family": "transform_portfolio",
            "tool_offload": False,
            "scoring_guide_summary": {"c_depth": 4, "c_worlds": 1, "frustration": 0.8, "skin": "python", "num_items": 8, "set_size": 3},
            "metrics": {"exact_optimal": 1.0, "rho_greedy": 1.0, "error_mode": "correct"},
            "usage": {"completion_tokens": 100, "cost_usd": 0.01},
        },
        # Tool offload ONLY paired with idx 0 (so no_tool_hard_exact MUST be 0.0, not 0.5!)
        {
            "id": "tp_py_tool_frust_d4_w1_0",
            "slice": "tool_offload_h6",
            "task_family": "transform_portfolio",
            "tool_offload": True,
            "scoring_guide_summary": {"c_depth": 4, "c_worlds": 1, "frustration": 0.8, "skin": "python", "num_items": 8, "set_size": 3},
            "metrics": {"exact_optimal": 1.0, "rho_greedy": 1.0, "error_mode": "correct"},
            "usage": {"completion_tokens": 100, "cost_usd": 0.01},
        },
    ]
    rep = analyze_model_rows(rows, "test")
    assert rep["h6_tool_and_transfer"]["n_tool_paired"] == 1
    assert rep["h6_tool_and_transfer"]["no_tool_hard_exact"] == 0.0
    assert rep["h6_tool_and_transfer"]["tool_offload_exact"] == 1.0


def test_build_scaled_suite_smoke(tmp_path):
    out = tmp_path / "scaled.jsonl"
    m = build_scaled_suite(str(out), seed=2026, n_transform=1, n_zebra=1, n_match_k=1, n_depth=1)
    assert m["counts"]["zebra_5x5"] == 2
    assert m["counts"]["zebra_6x6"] == 2
    assert m["counts"]["match_k"] == 4
    assert m["counts"]["sequential_depth"] == 8
