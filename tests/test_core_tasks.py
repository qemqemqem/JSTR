import itertools
import pytest

from jstr.tasks.hypergraph_selection import HypergraphSelectionTask, score_hypergraph_response
from jstr.tasks.match_k import MatchKCard, MatchKGame, score_match_k_response
from jstr.tasks.sequential_depth import SequentialDepthTask, score_sequential_depth_response


@pytest.mark.parametrize("k,board_size,num_near", [(2, 10, 2), (3, 12, 3), (4, 12, 2)])
def test_match_k_uniqueness_and_near_sets(k, board_size, num_near):
    g = MatchKGame.generate(k=k, board_size=board_size, dim=4, modulus=3, num_near_sets=num_near, seed=10 + k)
    matches = MatchKGame.find_all_matches(g.board, k=k, modulus=3, dim=4)
    assert len(matches) == 1
    assert set(matches[0]) == set(g.valid_match)
    assert MatchKGame.count_near_sets(g.board, k=k, modulus=3, dim=4) >= num_near

    rec = g.to_record(f"mk_{k}")
    sol_str = ", ".join(c.to_code(g.style) for c in g.valid_match)
    res_ok = score_match_k_response(rec, f"Reasoning...\nAnswer: {sol_str}")
    assert res_ok["exact_match"] == 1.0
    assert res_ok["error_mode"] == "correct"

    near_combo = next(c for c in itertools.combinations(g.board, k) if MatchKGame.is_near_set(c, k=k, modulus=3, dim=4))
    near_str = ", ".join(c.to_code(g.style) for c in near_combo)
    res_trap = score_match_k_response(rec, f"Answer: {near_str}")
    assert res_trap["exact_match"] == 0.0
    assert res_trap["fell_for_near_set"] == 1.0
    assert res_trap["error_mode"] == "near_set_trap"


def test_sequential_depth_s5_and_cyclic():
    for grp in ("s5", "cyclic"):
        t = SequentialDepthTask.generate(depth=12, group=grp, group_size=5, seed=99)
        state = t.initial_state
        for perm in t.steps:
            assert sorted(perm) == [0, 1, 2, 3, 4]
            assert perm != [0, 1, 2, 3, 4]
            state = perm[state]
        assert state == t.final_state

        rec = t.to_record(f"seq_{grp}")
        sym = t.alphabet[t.final_state]
        wrong = t.alphabet[(t.final_state + 1) % 5]
        assert score_sequential_depth_response(rec, f"Step 1...\nAnswer: {sym}")["exact_match"] == 1.0
        r_bad = score_sequential_depth_response(rec, f"Answer: {wrong}")
        assert r_bad["exact_match"] == 0.0
        assert r_bad["error_mode"] == "depth_tracking_error"


def test_hypergraph_selection_modular_vs_frustrated():
    t1 = HypergraphSelectionTask.generate(num_items=8, set_size=3, degree=1, frustration=0.0, seed=1)
    assert t1.exact_stats.greedy_gap == 0.0

    t3 = HypergraphSelectionTask.generate(num_items=9, set_size=4, degree=3, frustration=0.8, min_greedy_gap=3.0, seed=2)
    assert t3.exact_stats.greedy_gap >= 3.0
    rec = t3.to_record("hg3")

    res_opt = score_hypergraph_response(rec, "Answer: " + ", ".join(t3.exact_stats.opt_set))
    assert res_opt["exact_optimal"] == 1.0
    assert res_opt["rho_greedy"] == pytest.approx(1.0)

    res_gr = score_hypergraph_response(rec, "Answer: " + ", ".join(t3.exact_stats.seq_greedy_set))
    assert res_gr["rho_greedy"] == pytest.approx(0.0)
    assert res_gr["error_mode"] == "greedy_collapse"
