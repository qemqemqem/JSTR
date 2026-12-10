import json
from pathlib import Path

import pytest

from evaluation.analyze_dissociation import RunSpec, run_analysis
from evaluation.generate_jstr_suite import generate_suite
from generation.tasks.hypergraph_selection.hypergraph_selection import HypergraphSelectionTask
from generation.tasks.hypergraph_selection.scoring import score_answer as score_hypergraph
from generation.tasks.match_k.generate_match_k import produce_and_save_match_k
from generation.tasks.match_k.match_k import MatchKCard, MatchKGame
from generation.tasks.match_k.scoring import score_answer as score_match_k
from generation.tasks.sequential_depth.generate_sequential_depth import (
    produce_and_save_sequential_depth,
)
from generation.tasks.sequential_depth.scoring import score_answer as score_seq_depth
from generation.tasks.sequential_depth.sequential_depth import SequentialDepthTask


@pytest.mark.parametrize("k,board_size,num_near", [(2, 10, 2), (3, 12, 3), (4, 12, 2), (5, 11, 2)])
def test_match_k_unique_solution_and_planted_near_sets(k, board_size, num_near):
    game = MatchKGame.generate(
        k=k,
        board_size=board_size,
        dim=4,
        modulus=3,
        num_near_sets=num_near,
        seed=100 + k,
    )
    assert len(game.board) == board_size
    assert len(set(game.board)) == board_size

    all_matches = MatchKGame.find_all_matches(game.board, k=k, modulus=3, dim=4)
    assert len(all_matches) == 1
    assert set(all_matches[0]) == set(game.valid_match)
    assert MatchKGame.count_near_sets(game.board, k=k, modulus=3, dim=4) >= num_near


def test_match_k_set_style_and_scoring_near_set_trap():
    game = MatchKGame.generate(
        k=3, board_size=12, dim=4, modulus=3, num_near_sets=3, style="set", seed=7
    )
    question = {
        "scoring_guide": {
            "task_family": "match_k",
            "k": 3,
            "modulus": 3,
            "dim": 4,
            "style": "set",
            "board": [c.to_dict() for c in game.board],
            "valid_match": [c.to_dict() for c in game.valid_match],
        }
    }

    # Exact on-board solution
    sol_str = ", ".join(c.to_code("set") for c in game.valid_match)
    res_ok = score_match_k(question, f"Answer: {sol_str} Done.")
    assert res_ok["exact_match"] == 1.0
    assert res_ok["fell_for_near_set"] == 0.0

    # Find an actual near-set on the board and verify trap diagnostic fires
    import itertools
    near_combo = next(
        combo
        for combo in itertools.combinations(game.board, 3)
        if MatchKGame.is_near_set(combo, k=3, modulus=3, dim=4)
    )
    near_str = ", ".join(c.to_code("set") for c in near_combo)
    res_trap = score_match_k(question, f"Answer: {near_str} Done.")
    assert res_trap["exact_match"] == 0.0
    assert res_trap["present_but_invalid"] == 1.0
    assert res_trap["fell_for_near_set"] == 1.0

    # Duplicate cards rejected
    c0 = game.board[0].to_code("set")
    res_dup = score_match_k(question, f"Answer: {c0}, {c0}, {c0} Done.")
    assert res_dup["exact_match"] == 0.0

    # Off-board valid set rejected for exact_match, flagged as valid_but_not_present
    board_set = set(game.board)
    for c1 in [MatchKCard((0, 0, 0, 0), 3)]:
        for c2 in [MatchKCard((1, 0, 0, 0), 3), MatchKCard((0, 1, 0, 0), 3), MatchKCard((1, 1, 0, 0), 3)]:
            c3 = MatchKCard(tuple((-(c1.coords[j] + c2.coords[j])) % 3 for j in range(4)), 3)
            if not ({c1, c2, c3} <= board_set):
                off_str = ", ".join(c.to_code("set") for c in (c1, c2, c3))
                res_off = score_match_k(question, f"Answer: {off_str} Done.")
                assert res_off["exact_match"] == 0.0
                assert res_off["valid_but_not_present"] == 1.0
                break


def test_match_k_generator_pairs_think_through(tmp_path):
    out = tmp_path / "match_k.jsonl"
    count = produce_and_save_match_k(
        n=2,
        output_file=str(out),
        k=[3],
        board_size=[10],
        dim=[4],
        modulus=[3],
        num_near_sets=[2],
        think_through=[0, 1],
        seed=11,
    )
    assert count == 4
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0]["scoring_guide"]["board"] == rows[2]["scoring_guide"]["board"]
    assert "Do not think through" in rows[0]["question"]
    assert "Think through your answer" in rows[2]["question"]


def test_sequential_depth_s5_and_cyclic_exact_simulation(tmp_path):
    for grp in ("s5", "cyclic"):
        task = SequentialDepthTask.generate(depth=12, group=grp, group_size=5, seed=21)
        state = task.initial_state
        for perm in task.steps:
            assert sorted(perm) == [0, 1, 2, 3, 4]
            assert perm != [0, 1, 2, 3, 4]
            state = perm[state]
        assert state == task.final_state

        target_sym = task.alphabet[task.final_state]
        wrong_sym = task.alphabet[(task.final_state + 1) % 5]
        question = {
            "scoring_guide": {
                "group_size": 5,
                "final_symbol": target_sym,
            }
        }
        assert score_seq_depth(question, f"Answer: {target_sym} Done.")["exact_match"] == 1.0
        assert score_seq_depth(question, f"Answer: {wrong_sym} Done.")["exact_match"] == 0.0
        assert score_seq_depth(question, "Answer: Z Done.")["valid_symbol"] == 0.0

    out = tmp_path / "seq_depth.jsonl"
    count = produce_and_save_sequential_depth(
        n=2, output_file=str(out), depth=[4], group=["s5"], think_through=[0, 1], seed=33
    )
    assert count == 4
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0]["scoring_guide"]["steps"] == rows[2]["scoring_guide"]["steps"]
    assert rows[0]["scoring_guide"]["final_symbol"] == rows[2]["scoring_guide"]["final_symbol"]


def test_hypergraph_selection_degrees_and_exact_rho_greedy():
    # d=1 (modular control): zero greedy gap
    t1 = HypergraphSelectionTask.generate(num_items=8, set_size=3, degree=1, frustration=0.0, seed=5)
    assert t1.exact_stats.greedy_gap == 0.0
    assert t1.exact_stats.opt_score == t1.exact_stats.seq_greedy_score == t1.exact_stats.unary_greedy_score
    m1 = t1.evaluate_selection(t1.exact_stats.opt_set)
    assert m1["exact_optimal"] == 1.0
    assert m1["rho_greedy"] == 1.0

    # d=2 and d=3 with frustration: positive greedy gap and exact rho_greedy calibration
    for deg in (2, 3):
        t = HypergraphSelectionTask.generate(
            num_items=9, set_size=4, degree=deg, frustration=0.8, min_greedy_gap=3.0, seed=10 + deg
        )
        assert t.exact_stats.greedy_gap >= 3.0
        assert t.exact_stats.opt_score > t.exact_stats.seq_greedy_score

        opt_m = t.evaluate_selection(t.exact_stats.opt_set)
        assert opt_m["exact_optimal"] == 1.0
        assert opt_m["rho_greedy"] == pytest.approx(1.0)
        assert opt_m["exact_percentile"] == pytest.approx(1.0)

        greedy_m = t.evaluate_selection(t.exact_stats.seq_greedy_set)
        assert greedy_m["rho_greedy"] == pytest.approx(0.0)
        assert greedy_m["beats_greedy"] == 0.0

        # Serialization round-trip + scoring parser
        question = {"scoring_guide": t.to_guide_dict()}
        ans = "Answer: I pick " + ", ".join(t.exact_stats.opt_set) + " Done."
        scored = score_hypergraph(question, ans)
        assert scored["exact_optimal"] == 1.0
        assert scored["rho_greedy"] == pytest.approx(1.0)


def test_end_to_end_suite_generation_and_dissociation_analysis(tmp_path):
    suite_dir = tmp_path / "suite"
    manifest = generate_suite(output_dir=str(suite_dir), n_per_cell=2, seed=77, quick=True)
    assert manifest["counts"]["match_k"] > 0
    assert manifest["counts"]["hypergraph_selection"] > 0
    assert manifest["counts"]["sequential_depth"] > 0

    match_rows = [json.loads(l) for l in (suite_dir / "match_k.jsonl").read_text().splitlines()]
    hyper_rows = [json.loads(l) for l in (suite_dir / "hypergraph_selection.jsonl").read_text().splitlines()]
    depth_rows = [json.loads(l) for l in (suite_dir / "sequential_depth.jsonl").read_text().splitlines()]

    # Synthesize two regimes matching JSTR's dissociation prediction:
    # - autoregressive_direct: stronger on shallow depth than high-order joint selection
    # - diffusion_parallel: selective advantage on high-order joint selection over S_5 depth
    def write_synthetic_run(path: Path, joint_acc: float, depth_acc: float, resp_len: int):
        out_rows = []
        for idx, doc in enumerate(match_rows):
            em = 1.0 if (idx % 10) / 10.0 < joint_acc else 0.0
            out_rows.append({"doc": doc, "exact_match": em, "fell_for_near_set": 1.0 - em, "len_response": resp_len + idx})
        for idx, doc in enumerate(hyper_rows):
            opt = 1.0 if (idx % 10) / 10.0 < joint_acc else 0.0
            out_rows.append({"doc": doc, "exact_optimal": opt, "rho_greedy": opt, "beats_greedy": opt, "len_response": resp_len + idx})
        for idx, doc in enumerate(depth_rows):
            em = 1.0 if (idx % 10) / 10.0 < depth_acc else 0.0
            out_rows.append({"doc": doc, "exact_match": em, "valid_symbol": 1.0, "len_response": resp_len + idx})
        path.write_text("\n".join(json.dumps(r) for r in out_rows) + "\n")

    ar_path = tmp_path / "ar_direct.jsonl"
    diff_path = tmp_path / "diffusion.jsonl"
    write_synthetic_run(ar_path, joint_acc=0.2, depth_acc=0.6, resp_len=30)
    write_synthetic_run(diff_path, joint_acc=0.8, depth_acc=0.4, resp_len=30)

    report_dir = tmp_path / "report"
    report = run_analysis(
        [
            RunSpec(model="ar-base", regime="autoregressive_direct", path=ar_path),
            RunSpec(model="dllm-base", regime="diffusion_parallel", path=diff_path),
        ],
        output_dir=report_dir,
    )

    assert report["contrasts"]["delta_jdi_diffusion_vs_ar_direct"] >= 0.5
    assert report["runs"][0]["summary"]["jdi"] < 0.0
    assert report["runs"][1]["summary"]["jdi"] > 0.0
    assert (report_dir / "dissociation_report.json").exists()
    assert (report_dir / "dissociation_report.md").exists()
    assert (report_dir / "dissociation_curves.png").exists()
