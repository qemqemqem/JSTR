import itertools
import pytest

from jstr.tasks.transform_portfolio import (
    TransformPortfolioTask,
    eval_candidate_tool,
    score_transform_portfolio_response,
)


def test_transform_portfolio_modular_vs_frustrated_and_chemistry_isomorphism():
    # Frustration=0 (linear modular control): greedy_gap == 0
    t_mod = TransformPortfolioTask.generate(
        num_items=8, set_size=3, c_depth=4, c_worlds=1, frustration=0.0, seed=10
    )
    assert t_mod.exact_stats.greedy_gap == 0.0

    # Frustration=0.8: positive greedy_gap across c_depth
    t_py = TransformPortfolioTask.generate(
        num_items=8, set_size=3, c_depth=4, c_worlds=1, frustration=0.8, min_greedy_gap=3.0, seed=20
    )
    assert t_py.exact_stats.greedy_gap >= 3.0
    assert t_py.exact_stats.opt_score > t_py.exact_stats.seq_greedy_score

    # Exact isomorphism between Python skin and Chemical Reaction Network skin
    t_chem = t_py.with_skin("chemistry")
    assert "def f1" in t_py.to_prompt()
    assert "reagent" in t_chem.to_prompt().lower()
    assert "R1" in t_chem.to_prompt()
    for combo in itertools.combinations([t.idx for t in t_py.transforms], t_py.set_size):
        assert t_py.score_indices(combo) == t_chem.score_indices(combo)

    # Scoring optimal, greedy, and tool_offload
    rec_py = t_py.to_record("tp_py_1", tool_offload=True)
    opt_names = [f"f{i}" for i in t_py.exact_stats.opt_indices]
    gr_names = [f"f{i}" for i in t_py.exact_stats.seq_greedy_indices]

    tool_out = eval_candidate_tool(rec_py, opt_names)
    assert tool_out["valid"] is True
    assert tool_out["score"] == t_py.exact_stats.opt_score

    res_opt = score_transform_portfolio_response(rec_py, "Answer: " + ", ".join(opt_names))
    assert res_opt["exact_optimal"] == 1.0
    assert res_opt["rho_greedy"] == pytest.approx(1.0)
    assert res_opt["error_mode"] == "correct"

    res_gr = score_transform_portfolio_response(rec_py, "Answer: " + ", ".join(gr_names))
    assert res_gr["exact_optimal"] == 0.0
    assert res_gr["rho_greedy"] == pytest.approx(0.0)
    assert res_gr["error_mode"] == "greedy_collapse"

    # Chemistry scoring round-trip
    rec_chem = t_chem.to_record("tp_chem_1")
    opt_chem_names = [f"R{i}" for i in t_chem.exact_stats.opt_indices]
    res_chem = score_transform_portfolio_response(rec_chem, "Answer: " + ", ".join(opt_chem_names))
    assert res_chem["exact_optimal"] == 1.0


def test_transform_portfolio_multi_world_focal_collapse_detection():
    t = TransformPortfolioTask.generate(
        num_items=8,
        set_size=3,
        c_depth=2,
        c_worlds=2,
        frustration=0.8,
        min_greedy_gap=2.0,
        min_focal_gap=3.0,
        world_agg="min",
        seed=55,
    )
    assert t.exact_stats.focal_world_gap >= 3.0
    rec = t.to_record("tp_worlds")
    focal_names = [f"f{i}" for i in t.exact_stats.focal_world_opt_indices]
    res = score_transform_portfolio_response(rec, "Answer: " + ", ".join(focal_names))
    assert res["exact_optimal"] == 0.0
    assert res["error_mode"] == "focal_world_collapse"
