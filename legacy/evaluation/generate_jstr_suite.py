"""
Generate a matched 3-task JSTR Dissociation Suite:
1. match_k.jsonl              (flagship: Match-k over F_q^m with planted near-sets)
2. hypergraph_selection.jsonl (exact degree d in {1,2,3} subset selection with f* & f_greedy)
3. sequential_depth.jsonl     (matched k=1 sequential-depth control: S_5 & cyclic)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

from generation.tasks.hypergraph_selection.generate_hypergraph_selection import (
    produce_and_save_hypergraph_selection,
)
from generation.tasks.match_k.generate_match_k import produce_and_save_match_k
from generation.tasks.sequential_depth.generate_sequential_depth import (
    produce_and_save_sequential_depth,
)


def generate_suite(
    output_dir: str = "lm_eval/tasks/jstr_suite",
    n_per_cell: int = 10,
    seed: int = 42,
    quick: bool = False,
) -> Dict[str, object]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if quick:
        match_k_cfg = dict(
            n=n_per_cell,
            k=[2, 3, 4],
            board_size=[10],
            dim=[4],
            modulus=[3],
            num_near_sets=[0, 2],
            think_through=[0, 1],
            style="vector",
            seed=seed,
        )
        hyper_cfg = dict(
            n=n_per_cell,
            num_items=[8],
            set_size=[4],
            degree=[1, 2, 3],
            frustration=[0.0, 0.8],
            min_greedy_gap=2.0,
            think_through=[0, 1],
            skin="abstract",
            seed=seed + 1000,
        )
        depth_cfg = dict(
            n=n_per_cell,
            depth=[2, 4, 8],
            group=["s5", "cyclic"],
            group_size=5,
            think_through=[0, 1],
            seed=seed + 2000,
        )
    else:
        match_k_cfg = dict(
            n=n_per_cell,
            k=[2, 3, 4, 5],
            board_size=[10, 12],
            dim=[4],
            modulus=[3],
            num_near_sets=[0, 2, 4],
            think_through=[0, 1],
            style="vector",
            seed=seed,
        )
        hyper_cfg = dict(
            n=n_per_cell,
            num_items=[10],
            set_size=[4],
            degree=[1, 2, 3],
            frustration=[0.0, 0.8],
            min_greedy_gap=2.0,
            think_through=[0, 1],
            skin="abstract",
            seed=seed + 1000,
        )
        depth_cfg = dict(
            n=n_per_cell,
            depth=[2, 4, 8, 16],
            group=["s5", "cyclic"],
            group_size=5,
            think_through=[0, 1],
            seed=seed + 2000,
        )

    match_k_path = out / "match_k.jsonl"
    hyper_path = out / "hypergraph_selection.jsonl"
    depth_path = out / "sequential_depth.jsonl"

    n_match_k = produce_and_save_match_k(output_file=str(match_k_path), **match_k_cfg)
    n_hyper = produce_and_save_hypergraph_selection(output_file=str(hyper_path), **hyper_cfg)
    n_depth = produce_and_save_sequential_depth(output_file=str(depth_path), **depth_cfg)

    manifest = {
        "output_dir": str(out),
        "counts": {
            "match_k": n_match_k,
            "hypergraph_selection": n_hyper,
            "sequential_depth": n_depth,
            "total": n_match_k + n_hyper + n_depth,
        },
        "configs": {
            "match_k": match_k_cfg,
            "hypergraph_selection": hyper_cfg,
            "sequential_depth": depth_cfg,
        },
    }
    (out / "suite_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Generate the unified JSTR dissociation benchmark suite")
    parser.add_argument("-o", "--output_dir", type=str, default="lm_eval/tasks/jstr_suite")
    parser.add_argument("-n", "--n_per_cell", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Generate a smaller grid for fast smoke tests")
    args = parser.parse_args()

    manifest = generate_suite(
        output_dir=args.output_dir,
        n_per_cell=args.n_per_cell,
        seed=args.seed,
        quick=args.quick,
    )
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
