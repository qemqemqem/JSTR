import argparse
import copy
import itertools
import json
from pathlib import Path
from typing import Dict, List, Optional

from generation.tasks.sequential_depth.sequential_depth import SequentialDepthTask


def parse_int_list(arg: str) -> List[int]:
    return [int(x) for x in arg.split(",")]


def parse_str_list(arg: str) -> List[str]:
    return [x.strip() for x in arg.split(",") if x.strip()]


def produce_and_save_sequential_depth(
    n: int,
    output_file: str,
    depth: List[int],
    group: List[str],
    group_size: int = 5,
    think_through: List[int] = [0, 1],
    seed: Optional[int] = 1000,
) -> int:
    """Generate sequential-depth tasks with paired reuse across think_through values."""
    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    param_names = ["depth", "group", "think_through"]
    combos = list(itertools.product(depth, group, think_through))
    base_tasks: Dict[str, SequentialDepthTask] = {}
    written = 0
    item_seed = seed

    with open(out_path, "w") as f:
        for combo in combos:
            params = dict(zip(param_names, combo))
            for i in range(n):
                base_params = {p: v for p, v in params.items() if p != "think_through"}
                base_params["index"] = i
                base_key = json.dumps(base_params, sort_keys=True)
                tt = bool(params["think_through"])

                if base_key in base_tasks:
                    bt = base_tasks[base_key]
                    task = SequentialDepthTask(
                        group=bt.group,
                        group_size=bt.group_size,
                        depth=bt.depth,
                        initial_state=bt.initial_state,
                        steps=copy.deepcopy(bt.steps),
                        final_state=bt.final_state,
                        think_through=tt,
                    )
                else:
                    task = SequentialDepthTask.generate(
                        depth=params["depth"],
                        group=params["group"],
                        group_size=group_size,
                        think_through=tt,
                        seed=item_seed,
                    )
                    if item_seed is not None:
                        item_seed += 1
                    base_tasks[base_key] = task

                record = {
                    "question": task.to_prompt(),
                    "scoring_guide": {
                        "task_family": "sequential_depth",
                        "group": task.group,
                        "group_size": task.group_size,
                        "depth": task.depth,
                        "initial_state": task.initial_state,
                        "final_state": task.final_state,
                        "final_symbol": task.alphabet[task.final_state],
                        "steps": task.steps,
                        "parameters": {**params, "group_size": group_size},
                    },
                }
                f.write(json.dumps(record) + "\n")
                written += 1

    return written


def main():
    parser = argparse.ArgumentParser(description="Generate sequential-depth control tasks (k=1 output)")
    parser.add_argument("-n", "--num_tasks", type=int, default=10)
    parser.add_argument("-o", "--output", type=str, default="lm_eval/tasks/jstr_suite/sequential_depth.jsonl")
    parser.add_argument("--depth", type=parse_int_list, default="2,4,8,16")
    parser.add_argument("--group", type=parse_str_list, default="s5,cyclic")
    parser.add_argument("--group_size", type=int, default=5)
    parser.add_argument("--think_through", type=parse_int_list, default="0,1")
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()

    count = produce_and_save_sequential_depth(
        n=args.num_tasks,
        output_file=args.output,
        depth=args.depth,
        group=args.group,
        group_size=args.group_size,
        think_through=args.think_through,
        seed=args.seed,
    )
    print(f"Saved {count} sequential-depth instances to {args.output}")


if __name__ == "__main__":
    main()
