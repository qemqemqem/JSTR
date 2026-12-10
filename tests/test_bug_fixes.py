import json
import os
import sys
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pytest

from generation.tasks.dinner_party.dinner_party import DinnerParty, Person
from generation.tasks.dinner_party.generate_dinner_parties import produce_and_save_dinner_parties
from generation.tasks.dinner_party.random_scoring_rules import (
    AlphabeticHostInterestRule,
    EachPersonSpeaksRule,
    FewestInterestsHostRule,
    FewestInterestsLargestValueRule,
    GameScoring,
    LargestInterestValueRule,
    MostCommonInterestRule,
    SingleInterestRule,
)
from generation.tasks.dinner_party.scoring import score_answer as score_dinner_party
from generation.tasks.game_of_set.game_of_set import Card, GameOfSet
from generation.tasks.game_of_set.generate_games_of_set import produce_and_save_games
from generation.tasks.game_of_set.scoring import score_answer as score_game_of_set
from lm_eval.tasks.dinner_party.reporting.graphing import create_graph


def _make_simple_party(rules):
    people = [
        Person("Alice", {"Astronomy": 10, "Art": 10}),
        Person("Bob", {"Astronomy": 5, "Art": 10, "Baking": 4}),
        Person("Cara", {"Cooking": 8, "Art": 2}),
        Person("Dan", {"Astronomy": 10, "Baking": 7}),
    ]
    scoring = GameScoring(scoring_complexity=sum(r.get_cr() for r in rules), rules=rules)
    return DinnerParty(
        task_description="Pick guests",
        people=people,
        set_size=2,
        think_through=0,
        all_interests=["Astronomy", "Art", "Baking", "Cooking"],
        scoring_complexity=scoring.scoring_complexity,
        random_scoring_rules=scoring,
    )


def test_game_scoring_prompt_omits_legacy_top_3_line():
    party = _make_simple_party([SingleInterestRule(None, interest="Art")])
    prompt = party.to_prompt()
    assert "top 3 interests" not in prompt.lower()


def test_full_alphabetical_tie_breaking_same_initial_letter():
    # Insertion order intentionally puts "Astronomy" BEFORE "Art" so first-char-only
    # tie breaking would wrongly pick "Astronomy" instead of "Art".
    alice = Person("Alice", {"Astronomy": 10, "Art": 10})
    bob = Person("Bob", {"Astronomy": 10, "Art": 10})
    people = [alice, bob]

    gs = GameScoring(scoring_complexity=3, rules=[LargestInterestValueRule(None)])
    _, notes = LargestInterestValueRule(None).score_round(people, gs)
    assert notes["interest"] == "Art"

    _, notes = MostCommonInterestRule(None).score_round(people, gs)
    assert notes["interest"] == "Art"

    _, notes = FewestInterestsLargestValueRule(None).score_round([alice], gs)
    assert notes["interest"] == "Art"

    # EachPersonSpeaksRule should also break ties cleanly without crashing
    scores, _ = EachPersonSpeaksRule(None).score_round(people, gs)
    assert scores == {"Alice": 10, "Bob": 10}


def test_host_rules_empty_people_and_no_double_previous_hosts():
    rules = [
        AlphabeticHostInterestRule(None),
        FewestInterestsHostRule(None),
        FewestInterestsLargestValueRule(None),
    ]
    gs = GameScoring(scoring_complexity=sum(r.get_cr() for r in rules), rules=rules)

    # Empty guest selection should return 0 instead of raising ValueError
    assert gs.score_all_rounds([]) == 0

    # Verify previous_hosts does not duplicate host names inside a run
    people = [
        Person("Alice", {"Art": 5}),
        Person("Bob", {"Art": 4, "Music": 3}),
        Person("Cara", {"Art": 2, "Music": 6, "Cooking": 1}),
    ]
    gs.reset()
    for rule in rules:
        _, notes = rule.score_round(people, gs)
        if "host" in notes and notes["host"] not in gs.previous_hosts:
            gs.previous_hosts.append(notes["host"])
    assert len(gs.previous_hosts) == len(set(gs.previous_hosts))


def test_dinner_party_from_dict_preserves_serialized_scoring_rules():
    rule = SingleInterestRule(None, interest="Art")
    party = _make_simple_party([rule])
    data = {
        "task_description": party.task_description,
        "people": [{"name": p.name, "interests": p.interests} for p in party.people],
        "set_size": party.set_size,
        "scoring_complexity": party.scoring_complexity,
        "scoring_rules": party.random_scoring_rules.to_dict(),
    }
    restored = DinnerParty.from_dict(data)
    assert len(restored.random_scoring_rules.rules) == 1
    assert isinstance(restored.random_scoring_rules.rules[0], SingleInterestRule)
    assert restored.random_scoring_rules.rules[0].interest == "Art"
    assert restored.score_set(["Alice", "Bob"]) == 20


def test_generate_dinner_parties_keeps_rules_identical_across_think_through(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "dinner_party.jsonl"
    produce_and_save_dinner_parties(
        n=2,
        output_file=str(out),
        num_people=[8],
        num_interests=[6],
        set_size=[3],
        avg_points=[15],
        points_spread=2,
        min_interests=2,
        max_interests=4,
        bimodal_discount=[0],
        think_through=[0, 1],
        scoring_complexity=[4],
        percent_chain_of_thought=[100],
    )
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 4
    # Rows 0 & 2 are party index 0 under think_through=0 vs 1
    assert rows[0]["scoring_guide"]["people"] == rows[2]["scoring_guide"]["people"]
    assert rows[0]["scoring_guide"]["scoring_rules"] == rows[2]["scoring_guide"]["scoring_rules"]
    assert rows[0]["scoring_guide"]["stored_scores"] == rows[2]["scoring_guide"]["stored_scores"]
    assert rows[0]["scoring_guide"]["parameters"]["think_through"] == 0
    assert rows[2]["scoring_guide"]["parameters"]["think_through"] == 1


def test_dinner_party_scoring_ignores_prose_and_handles_empty():
    party = _make_simple_party([SingleInterestRule(None, interest="Art")])
    question = {
        "scoring_guide": {
            "task_description": party.task_description,
            "people": [{"name": p.name, "interests": p.interests} for p in party.people],
            "set_size": party.set_size,
            "stored_scores": party.stored_scores,
            "target_score": party.target_score,
            "scoring_complexity": party.scoring_complexity,
            "scoring_rules": party.random_scoring_rules.to_dict(),
        }
    }

    # Prose words like "I" and "Done" must not consume guest slots
    res = score_dinner_party(question, "Answer: I choose Alice and Bob. Done.")
    assert res["dinner_score"] == 20

    # Duplicate guest names should not be double-counted
    res_dup = score_dinner_party(question, "Answer: Alice, Alice. Done.")
    assert res_dup["dinner_score"] == 10

    # Completely invalid response should return 0 without crashing
    res_empty = score_dinner_party(question, "Answer: Nobody here. Done.")
    assert res_empty["dinner_score"] == 0


def test_game_of_set_rejects_duplicates_and_invalid_cards():
    c = Card("R", "O", 1, "S")
    assert not GameOfSet.is_valid_set([c, c, c])
    assert not GameOfSet.is_valid_set([c, c, Card("G", "S", 2, "H")])

    with pytest.raises(ValueError):
        Card.from_code("X-Y-9-Z")

    bogus = [Card("X", "O", 1, "S"), Card("Y", "S", 2, "H"), Card("Z", "D", 3, "O")]
    assert not GameOfSet.is_valid_set(bogus)


def test_game_of_set_scoring_requires_on_board_and_handles_empty():
    valid_trio = [
        Card("R", "O", 1, "S"),
        Card("R", "O", 2, "S"),
        Card("R", "O", 3, "S"),
    ]
    board = valid_trio + [
        Card("G", "S", 1, "H"),
        Card("P", "D", 2, "O"),
    ]
    question = {
        "scoring_guide": {
            "board": [c.to_dict() for c in board],
            "valid_set": [c.to_dict() for c in valid_trio],
        }
    }

    # Correct on-board set with trailing "Done."
    ok = score_game_of_set(question, "Answer: R-O-1-S, R-O-2-S, R-O-3-S. Done.")
    assert ok["valid_set"] == 1.0
    assert ok["valid_but_not_present"] == 0.0
    assert ok["present_but_invalid"] == 0.0

    # Valid set NOT on board (e.g., prompt example) must score valid_set = 0.0
    hallucinated = score_game_of_set(question, "Answer: R-O-1-S, G-S-2-H, P-D-3-O")
    assert hallucinated["valid_set"] == 0.0
    assert hallucinated["valid_but_not_present"] == 1.0
    assert hallucinated["present_but_invalid"] == 0.0

    # Same card repeated 3 times must NOT score as valid_set
    triplicate = score_game_of_set(question, "Answer: R-O-1-S, R-O-1-S, R-O-1-S")
    assert triplicate["valid_set"] == 0.0
    assert triplicate["present_but_invalid"] == 1.0

    # Unparseable response must NOT falsely trigger present_but_invalid
    bad = score_game_of_set(question, "I have no idea")
    assert bad["valid_set"] == 0.0
    assert bad["valid_but_not_present"] == 0.0
    assert bad["present_but_invalid"] == 0.0


def test_generate_games_of_set_pairs_think_through_ranges(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "game_of_set.jsonl"
    produce_and_save_games(n=2, output_file=str(out), board_size=[9], think_through=[0, 1])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 4
    # Paired boards across think_through=0 and think_through=1
    assert rows[0]["scoring_guide"]["board"] == rows[2]["scoring_guide"]["board"]
    assert rows[0]["scoring_guide"]["parameters"]["think_through"] == 0
    assert rows[2]["scoring_guide"]["parameters"]["think_through"] == 1
    assert "Do not think through" in rows[0]["question"]
    assert "Think through your answer" in rows[2]["question"]


def test_graphing_handles_unsorted_nonuniform_numeric_axis(tmp_path):
    dummy_input = tmp_path / "results.jsonl"
    dummy_input.write_text("")
    results = []
    # Unsorted and non-uniformly spaced set_size values: 7, 3, 5, 4
    for x, vals in [(7, [0.4, 0.5]), (3, [0.9, 1.0]), (5, [0.6, 0.7]), (4, [0.8, 0.85])]:
        for v in vals:
            results.append({
                "doc": {"scoring_guide": {"parameters": {"set_size": x}}},
                "normalized_score": v,
            })
    args = types.SimpleNamespace(
        input_file=str(dummy_input),
        use_multiple_colors=True,
        display_graph=False,
    )
    create_graph(results, "set_size", "normalized_score", args)
    out_png = tmp_path / "results" / "set_size_normalized_score.png"
    assert out_png.exists() and out_png.stat().st_size > 0
