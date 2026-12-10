import argparse
import copy
import itertools
import json
from pathlib import Path
from typing import Dict, List, Optional

from generation.tasks.match_k.match_k import MatchKGame


def parse_int_list(arg: str) -> List[int]:
    return [int(x) for x in arg.split(",")]


def produce_and_save_match_k(
    n: int,
    output_file: str,
    k: List[int],
    board_size: List[int],
    dim: List[int],
    modulus: List[int],
    num_near_sets: List[int],
    think_through: List[int],
    style: str = "vector",
    seed: Optional[int] = 42,
) -> int:
    """Generate Match-k boards with paired reuse across think_through values."""
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    param_names = ["k", "board_size", "dim", "modulus", "num_near_sets", "think_through"]
    combos = list(itertools.product(k, board_size, dim, modulus, num_near_sets, think_through))
    base_games: Dict[str, MatchKGame] = {}
    written = 0
    item_seed = seed

    with open(out_path, "w") as f:
        for combo in combos:
            params = dict(zip(param_names, combo))
            if params["num_near_sets"] > params["board_size"] - params["k"]:
                continue
            for i in range(n):
                base_params = {p: v for p, v in params.items() if p != "think_through"}
                base_params["index"] = i
                base_key = json.dumps(base_params, sort_keys=True)
                tt = bool(params["think_through"])

                if base_key in base_games:
                    bg = base_games[base_key]
                    game = MatchKGame(
                        board=copy.deepcopy(bg.board),
                        valid_match=copy.deepcopy(bg.valid_match),
                        k=bg.k,
                        modulus=bg.modulus,
                        dim=bg.dim,
                        num_near_sets=bg.num_near_sets,
                        think_through=tt,
                        style=bg.style,
                    )
                else:
                    use_style = "set" if (style == "set" and params["k"] == 3 and params["modulus"] == 3 and params["dim"] == 4) else "vector"
                    game = MatchKGame.generate(
                        k=params["k"],
                        board_size=params["board_size"],
                        dim=params["dim"],
                        modulus=params["modulus"],
                        num_near_sets=params["num_near_sets"],
                        think_through=tt,
                        style=use_style,
                        seed=item_seed,
                    )
                    if item_seed is not None:
                        item_seed += 1
                    base_games[base_key] = game

                record = {
                    "question": game.to_prompt(),
                    "scoring_guide": {
                        "task_family": "match_k",
                        "k": game.k,
                        "modulus": game.modulus,
                        "dim": game.dim,
                        "style": game.style,
                        "board": [c.to_dict() for c in game.board],
                        "valid_match": [c.to_dict() for c in game.valid_match],
                        "num_near_sets_planted": game.num_near_sets,
                        "parameters": {**params, "style": game.style},
                    },
                }
                f.write(json.dumps(record) + "\n")
                written += 1

    return written


def main():
    parser = argparse.ArgumentParser(description="Generate generalized Match-k over F_q^m tasks")
    parser.add_argument("-n", "--num_games", type=int, default=10)
    parser.add_argument("-o", "--output", type=str, default="lm_eval/tasks/jstr_suite/match_k.jsonl")
    parser.add_argument("--k", type=parse_int_list, default="2,3,4")
    parser.add_argument("--board_size", type=parse_int_list, default="10,12")
    parser.add_argument("--dim", type=parse_int_list, default="4")
    parser.add_argument("--modulus", type=parse_int_list, default="3")
    parser.add_argument("--num_near_sets", type=parse_int_list, default="0,3")
    parser.add_argument("--think_through", type=parse_int_list, default="0,1")
    parser.add_argument("--style", choices=["vector", "set"], default="vector")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    count = produce_and_save_match_k(
        n=args.num_games,
        output_file=args.output,
        k=args.k,
        board_size=args.board_size,
        dim=args.dim,
        modulus=args.modulus,
        num_near_sets=args.num_near_sets,
        think_through=args.think_through,
        style=args.style,
        seed=args.seed,
    )
    print(f"Saved {count} Match-k instances to {args.output}")


if __name__ == "__main__":
    main()
