import json
from jstr.tasks.zebra import ZebraTask, score_zebra_response, solve_zebra


def test_zebra_fixed_grid_backtracks_zero_vs_positive():
    z0 = ZebraTask.generate(
        num_houses=4,
        num_attrs=4,
        require_backtracks=False,
        target_clues=11,
        clue_tolerance=1,
        seed=101,
    )
    assert z0.solver_trace.num_solutions == 1
    assert z0.solver_trace.backtracks == 0
    assert z0.solver_trace.unresolved_after_ac3 == 0
    assert 10 <= len(z0.clues) <= 12

    z1 = ZebraTask.generate(
        num_houses=4,
        num_attrs=4,
        require_backtracks=True,
        min_backtracks=1,
        target_clues=11,
        clue_tolerance=1,
        seed=202,
    )
    assert z1.solver_trace.num_solutions == 1
    assert z1.solver_trace.backtracks >= 1
    assert z1.solver_trace.unresolved_after_ac3 > 0
    assert z1.solver_trace.first_fork_width >= 2
    assert 10 <= len(z1.clues) <= 12

    # Re-verify deterministically with solver
    recheck = solve_zebra(z1.num_houses, z1.categories, z1.clues)
    assert recheck.num_solutions == 1
    assert recheck.backtracks == z1.solver_trace.backtracks


def test_zebra_scoring_exact_partial_and_error_modes():
    z = ZebraTask.generate(num_houses=4, num_attrs=4, require_backtracks=True, target_clues=11, seed=303)
    rec = z.to_record("z_test")
    truth_json = json.dumps(z.solution_by_house())

    ok = score_zebra_response(rec, f"Step 1...\nAnswer: {truth_json}")
    assert ok["exact_match"] == 1.0
    assert ok["cell_accuracy"] == 1.0
    assert ok["error_mode"] == "correct"

    # Perturb house 1 & 2 Name swap
    wrong_grid = json.loads(truth_json)
    wrong_grid["1"]["Name"], wrong_grid["2"]["Name"] = wrong_grid["2"]["Name"], wrong_grid["1"]["Name"]
    bad = score_zebra_response(rec, f"Answer: {json.dumps(wrong_grid)}")
    assert bad["exact_match"] == 0.0
    assert 0.8 <= bad["cell_accuracy"] < 1.0
    assert bad["error_mode"] == "focal_world_collapse"

    incoh = score_zebra_response(rec, "I could not solve it.")
    assert incoh["parsed_ok"] == 0.0
    assert incoh["error_mode"] == "incoherent"
