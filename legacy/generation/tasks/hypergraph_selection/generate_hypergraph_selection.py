import argparse
import copy
import itertools
import json
from pathlib import Path
from typing import Dict, List, Optional

from generation.tasks.hypergraph_selection.hypergraph_selection import HypergraphSelectionTask


def parse_int_list(arg: str) -> List[int]:
    return [int(x) for x in arg.split(",")]


def parse_float_list(arg: str) -> List[float]:
    return [float(x) for x in arg.split(",")]


def produce_and_save_hypergraph_selection(
    n: int,
    output_file: str,
    num_items: List[int],
    set_size: List[int],
    degree: List[int],
    frustration: List[float],
    think_through: List[int],
    min_greedy_gap: float = 1.0,
    skin: str = "abstract",
    seed: Optional[int] = 2000,
) -> int:
    """Generate exact hypergraph subset selection tasks paired across think_through."""
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    param_names = ["num_items", "set_size", "degree", "frustration", "think_through"]
    combos = list(itertools.product(num_items, set_size, degree, frustration, think_through))
    base_tasks: Dict[str, HypergraphSelectionTask] = {}
    written = 0
    item_seed = seed

    with open(out_path, "w") as f:
        for combo in combos:
            params = dict(zip(param_names, combo))
            # For d=1 (modular), frustration is always 0; skip redundant non-zero frustration combos
            if params["degree"] == 1 and params["frustration"] > 0:
                continue
            for i in range(n):
                base_params = {p: v for p, v in params.items() if p != "think_through"}
                base_params["index"] = i
                base_key = json.dumps(base_params, sort_keys=True)
                tt = bool(params["think_through"])

                if base_key in base_tasks:
                    bt = base_tasks[base_key]
                    task = HypergraphSelectionTask(
                        items=bt.items.copy(),
                        set_size=bt.set_size,
                        degree=bt.degree,
                        unary_weights=bt.unary_weights.copy(),
                        pair_weights=bt.pair_weights.copy(),
                        triple_weights=bt.triple_weights.copy(),
                        frustration=bt.frustration,
                        think_through=tt,
                        skin=bt.skin,
                        exact_stats=copy.deepcopy(bt.exact_stats),
                    )
                else:
                    req_gap = min_greedy_gap if (params["degree"] >= 2 and params["frustration"] > 0) else 0.0
                    task = HypergraphSelectionTask.generate(
                        num_items=params["num_items"],
                        set_size=params["set_size"],
                        degree=params["degree"],
                        frustration=params["frustration"],
                        min_greedy_gap=req_gap,
                        think_through=tt,
                        skin=skin,
                        seed=item_seed,
                    )
                    if item_seed is not None:
                        item_seed += 1
                    base_tasks[base_key] = task

                record = {
                    "question": task.to_prompt(),
                    "scoring_guide": task.to_guide_dict(parameters={**params, "skin": skin}),
                }
                f.write(json.dumps(record) + "\n")
                written += 1

    return written


def main():
    parser = argparse.ArgumentParser(description="Generate exact hypergraph subset selection tasks")
    parser.add_argument("-n", "--num_tasks", type=int, default=10)
    parser.add_argument("-o", "--output", type=str, default="lm_eval/tasks/jstr_suite/hypergraph_selection.jsonl")
    parser.add_argument("--num_items", type=parse_int_list, default="10")
    parser.add_argument("--set_size", type=parse_int_list, default="4")
    parser.add_argument("--degree", type=parse_int_list, default="1,2,3")
    parser.add_argument("--frustration", type=parse_float_list, default="0.0,0.8")
    parser.add_argument("--min_greedy_gap", type=float, default=2.0)
    parser.add_argument("--think_through", type=parse_int_list, default="0,1")
    parser.add_argument("--skin", choices=["abstract", "dinner_party"], default="abstract")
    parser.add_argument("--seed", type=int, default=2000)
    args = parser.parse_args()

    count = produce_and_save_hypergraph_selection(
        n=args.num_tasks,
        output_file=args.output,
        num_items=args.num_items,
        set_size=args.set_size,
        degree=args.degree,
        frustration=args.frustration,
        think_through=args.think_through,
        min_greedy_gap=args.min_greedy_gap,
        skin=args.skin,
        seed=args.seed,
    )
    print(f"Saved {count} hypergraph selection instances to {args.output}")


if __name__ == "__main__":
    main()
