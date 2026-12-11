"""
Unified JSTR benchmark suite generator (pilot and full paper tiers).

Generates a single standardized JSONL dataset containing all 4 organisms:
  1. match_k: k in {2, 3, 4} with planted near-sets
  2. sequential_depth: S_5 vs cyclic Z_5 at k=1 output
  3. zebra: strictly fixed-grid (4x4, matched clue count) backtracks==0 vs >=1
  4. transform_portfolio: Tiny Python Transform Portfolio 2D (N_eff x c_depth x c_worlds)
     + paired Tool-Offload (c->1) slice + isomorphic Chemical Reaction Network transfer slice
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from jstr.tasks.match_k import MatchKGame
from jstr.tasks.python_subset import PythonSubsetTask
from jstr.tasks.sequential_depth import SequentialDepthTask
from jstr.tasks.transform_portfolio import TransformPortfolioTask
from jstr.tasks.zebra import ZebraTask


def build_pilot_suite(
    output_path: str = "results/pilot_suite.jsonl",
    seed: int = 42,
    n_transform: int = 8,
    n_zebra: int = 12,
    n_match_k: int = 10,
    n_depth: int = 10,
) -> Dict[str, object]:
    """
    Build a tightly calibrated pilot suite (~260-320 total prompts per model)
    designed to test H1, H2, H3, H4, and H6 cleanly under a <=$30 OpenRouter budget.
    """
    records: List[Dict[str, object]] = []
    cur_seed = seed

    # ------------------------------------------------------------------
    # Organism 4a: Python Transform Portfolio 2D Grid (H1 + H2)
    #   frustration in {0.0 (N_eff=1), 0.8 (high N_eff)} x c_depth in {1, 2, 4, 8}
    # ------------------------------------------------------------------
    for frust in (0.0, 0.8):
        for c_depth in (1, 2, 4, 8):
            for i in range(n_transform):
                task = TransformPortfolioTask.generate(
                    num_items=8,
                    set_size=3,
                    c_depth=c_depth,
                    c_worlds=1,
                    frustration=frust,
                    min_greedy_gap=3.0 if frust > 0 else 0.0,
                    skin="python",
                    think_through=True,
                    seed=cur_seed,
                )
                cur_seed += 1
                tag = "mod" if frust == 0.0 else "frust"
                rec = task.to_record(f"tp_py_{tag}_d{c_depth}_w1_{i}", tool_offload=False)
                rec["slice"] = "transform_2d_grid"
                records.append(rec)

                # Paired Tool-Offload (c -> 1) ablation on the hard upper-right cells (H6)
                if frust > 0 and c_depth in (4, 8) and i < max(4, n_transform // 2):
                    rec_tool = task.to_record(f"tp_py_tool_{tag}_d{c_depth}_w1_{i}", tool_offload=True)
                    rec_tool["slice"] = "tool_offload_h6"
                    records.append(rec_tool)

                # Paired Isomorphic Chemical Reaction transfer slice (20% domain invariance check)
                if frust > 0 and c_depth in (1, 4, 8) and i < max(4, n_transform // 2):
                    chem = task.with_skin("chemistry")
                    rec_chem = chem.to_record(f"tp_chem_{tag}_d{c_depth}_w1_{i}", tool_offload=False)
                    rec_chem["slice"] = "chemistry_transfer"
                    records.append(rec_chem)

    # Organism 4b: Multi-World ETR focal-world slice (c_worlds in {2, 4})
    for c_worlds in (2, 4):
        for i in range(max(4, n_transform)):
            task = TransformPortfolioTask.generate(
                num_items=8,
                set_size=3,
                c_depth=2,
                c_worlds=c_worlds,
                frustration=0.8,
                min_greedy_gap=2.0,
                min_focal_gap=3.0,
                world_agg="min",
                skin="python",
                think_through=True,
                seed=cur_seed,
            )
            cur_seed += 1
            rec = task.to_record(f"tp_py_frust_d2_w{c_worlds}_{i}", tool_offload=False)
            rec["slice"] = "transform_worlds"
            records.append(rec)

    # ------------------------------------------------------------------
    # Organism 3: Fixed-Grid Backtrack-Stratified Zebra (H3)
    #   Strictly fixed 4x4 grid, target_clues=11 (±1), backtracks == 0 vs >= 1
    # ------------------------------------------------------------------
    for req_bt, label in ((False, "bt0"), (True, "bt1plus")):
        for i in range(n_zebra):
            z = ZebraTask.generate(
                num_houses=4,
                num_attrs=4,
                require_backtracks=req_bt,
                min_backtracks=1,
                target_clues=11,
                clue_tolerance=1,
                think_through=True,
                seed=cur_seed,
            )
            cur_seed += 1
            rec = z.to_record(f"zebra_4x4_{label}_{i}")
            rec["slice"] = "zebra_isogrid"
            records.append(rec)

    # ------------------------------------------------------------------
    # Organism 1: Generalized Match-k (k in {2, 3, 4}, planted near-sets)
    # ------------------------------------------------------------------
    for k, bsize, near in ((2, 10, 2), (3, 12, 3), (4, 12, 2)):
        for i in range(n_match_k):
            g = MatchKGame.generate(
                k=k,
                board_size=bsize,
                dim=4,
                modulus=3,
                num_near_sets=near,
                think_through=True,
                style="set" if k == 3 else "vector",
                seed=cur_seed,
            )
            cur_seed += 1
            rec = g.to_record(f"matchk_k{k}_n{bsize}_near{near}_{i}")
            rec["slice"] = "match_k"
            records.append(rec)

    # ------------------------------------------------------------------
    # Organism 2: S_5 vs Cyclic Z_5 Sequential Depth Control (k=1 output)
    # ------------------------------------------------------------------
    for grp in ("s5", "cyclic"):
        for depth in (4, 12, 24):
            for i in range(n_depth):
                t = SequentialDepthTask.generate(
                    depth=depth,
                    group=grp,
                    group_size=5,
                    think_through=True,
                    seed=cur_seed,
                )
                cur_seed += 1
                rec = t.to_record(f"seq_{grp}_L{depth}_{i}")
                rec["slice"] = "sequential_depth"
                records.append(rec)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    counts: Dict[str, int] = {}
    for r in records:
        sl = str(r["slice"])
        counts[sl] = counts.get(sl, 0) + 1
    counts["total"] = len(records)

    manifest = {"output_path": str(out), "seed": seed, "counts": counts}
    (out.with_suffix(".manifest.json")).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def build_python_subset_suite(
    output_path: str | Path,
    seed: int = 2026,
    n_per_cell: int = 8,
    n_tool_pairs: int = 8,
    n_unfiltered_diag: int = 12,
    seq_greedy_cap: float = 0.85,
) -> Dict[str, Any]:
    """
    Build the redesigned 3-knob + tool Python function-subset benchmark suite:
      1. Core 3-knob grid: (num_items, subset_size) in {(8, 3), (10, 4)} x steps_per_func in {2, 4}
      2. Paired tool intervention on (8, 3, steps=4) and (10, 4, steps=2):
         - no_tool (already in core grid)
         - tool_unbounded (`tool_call_budget=None`, directly measures pruning fraction alpha)
         - tool_capped (`tool_call_budget=12`, forces strategic pruning before calling)
      3. Appendix A greedy-heuristic diagnostic slice: unfiltered random instances from
         the exact same grammar (`filter_greedy=False`) spanning natural `num_greedy_overrides`.
    """
    records: List[Dict[str, Any]] = []
    cur_seed = seed
    paired_tasks: List[Tuple[str, PythonSubsetTask]] = []

    grid_specs = [
        (8, 3, 2),
        (8, 3, 4),
        (10, 4, 2),
        (10, 4, 4),
    ]
    for n_items, k_size, steps in grid_specs:
        for i in range(n_per_cell):
            task = PythonSubsetTask.generate(
                num_items=n_items,
                subset_size=k_size,
                steps_per_func=steps,
                filter_greedy=True,
                seq_greedy_cap=seq_greedy_cap,
                seed=cur_seed,
            )
            cur_seed += 1
            rec_id = f"pysub_n{n_items}_k{k_size}_s{steps}_{i}"
            records.append(task.to_record(rec_id, slice_name="python_subset_grid", tool_offload=False))
            if (n_items, k_size, steps) in ((8, 3, 4), (10, 4, 2)) and i < n_tool_pairs:
                paired_tasks.append((rec_id, task))

    # Paired tool conditions (unbounded & capped=12) on the exact same instances
    for base_id, task in paired_tasks:
        records.append(
            task.to_record(
                f"{base_id}_tool_unbounded",
                slice_name="python_subset_tool_unbounded",
                tool_offload=True,
                tool_call_budget=None,
            )
        )
        records.append(
            task.to_record(
                f"{base_id}_tool_cap12",
                slice_name="python_subset_tool_cap12",
                tool_offload=True,
                tool_call_budget=12,
            )
        )

    # Appendix A unfiltered greedy-heuristic diagnostic slice
    for i in range(n_unfiltered_diag):
        task = PythonSubsetTask.generate(
            num_items=8,
            subset_size=3,
            steps_per_func=3,
            filter_greedy=False,
            seed=cur_seed,
        )
        cur_seed += 1
        records.append(
            task.to_record(
                f"pysub_unfiltered_n8_k3_s3_{i}",
                slice_name="python_subset_greedy_diag",
                tool_offload=False,
            )
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    counts: Dict[str, int] = {}
    for r in records:
        sl = str(r["slice"])
        counts[sl] = counts.get(sl, 0) + 1
    counts["total"] = len(records)

    manifest = {"output_path": str(out), "seed": seed, "counts": counts}
    (out.with_suffix(".manifest.json")).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def build_scaled_suite(
    output_path: str = "results/scaled_suite.jsonl",
    seed: int = 1000,
    n_transform: int = 10,
    n_zebra: int = 12,
    n_match_k: int = 12,
    n_depth: int = 12,
) -> Dict[str, object]:
    """
    Build the scaled-difficulty paper suite pushing frontier models (Claude Haiku/Sonnet 5.5,
    Gemini 2.5 Pro, Qwen3-32B) off the 100% pilot ceiling:
      - Zebra: fixed-grid 4x4 (11 clues), 5x5 (18 clues), and 6x6 (26 clues), B=0 vs B>=1
      - Transform Portfolio: n=8,k=3 (56) and n=10,k=4 (210) and n=12,k=4 (495),
        using the fixed nonlinear N_eff=1 zero-frustration control + paired Tool-Offload & Chem transfer
      - Match-k: k in {2, 3, 4, 5} with planted near-sets
      - Sequential Depth: S_5 vs cyclic Z_5 at L in {4, 12, 24, 48}
    """
    records: List[Dict[str, object]] = []
    cur_seed = seed

    # 1. Transform Portfolio across breadth tiers (n, k) and eval depths c_depth
    for num_items, set_size, tag_sz in ((8, 3, "n8k3"), (10, 4, "n10k4"), (12, 4, "n12k4")):
        for frust in (0.0, 0.8):
            for c_depth in (1, 2, 4, 8):
                # Keep n12k4 compact on frust only + d=1,4,8 so total suite stays crisp
                if tag_sz == "n12k4" and (frust == 0.0 or c_depth == 2):
                    continue
                for i in range(n_transform):
                    task = TransformPortfolioTask.generate(
                        num_items=num_items,
                        set_size=set_size,
                        c_depth=c_depth,
                        c_worlds=1,
                        frustration=frust,
                        min_greedy_gap=4.0 if frust > 0 else 0.0,
                        skin="python",
                        think_through=True,
                        seed=cur_seed,
                    )
                    cur_seed += 1
                    f_tag = "mod" if frust == 0.0 else "frust"
                    suffix = f"{tag_sz}_{f_tag}_d{c_depth}_w1_{i}"
                    rec = task.to_record(f"tp_py_{suffix}", tool_offload=False)
                    rec["slice"] = "transform_2d_grid"
                    records.append(rec)

                    if frust > 0 and c_depth in (4, 8) and i < max(6, n_transform // 2):
                        rec_tool = task.to_record(f"tp_py_tool_{suffix}", tool_offload=True)
                        rec_tool["slice"] = "tool_offload_h6"
                        records.append(rec_tool)

                    if tag_sz == "n10k4" and frust > 0 and c_depth in (1, 4, 8) and i < max(6, n_transform // 2):
                        chem = task.with_skin("chemistry")
                        rec_chem = chem.to_record(f"tp_chem_{suffix}", tool_offload=False)
                        rec_chem["slice"] = "chemistry_transfer"
                        records.append(rec_chem)

    # Multi-world focal-trap slice at n=10, k=4
    for c_worlds in (2, 4):
        for i in range(n_transform):
            task = TransformPortfolioTask.generate(
                num_items=10,
                set_size=4,
                c_depth=2,
                c_worlds=c_worlds,
                frustration=0.8,
                min_greedy_gap=3.0,
                min_focal_gap=4.0,
                world_agg="min",
                skin="python",
                think_through=True,
                seed=cur_seed,
            )
            cur_seed += 1
            rec = task.to_record(f"tp_py_n10k4_frust_d2_w{c_worlds}_{i}", tool_offload=False)
            rec["slice"] = "transform_worlds"
            records.append(rec)

    # 2. Fixed-grid Zebra across 4x4, 5x5, and 6x6 (strictly matched clue counts)
    for n_h, n_a, t_clues, tol in ((4, 4, 11, 1), (5, 5, 19, 2), (6, 6, 28, 2)):
        for req_bt, label in ((False, "bt0"), (True, "bt1plus")):
            for i in range(n_zebra):
                z = ZebraTask.generate(
                    num_houses=n_h,
                    num_attrs=n_a,
                    require_backtracks=req_bt,
                    min_backtracks=1,
                    target_clues=t_clues,
                    clue_tolerance=tol,
                    think_through=True,
                    seed=cur_seed,
                )
                cur_seed += 1
                rec = z.to_record(f"zebra_{n_h}x{n_a}_{label}_{i}")
                rec["slice"] = f"zebra_{n_h}x{n_a}"
                records.append(rec)

    # 3. Match-k across k in {2, 3, 4, 5}
    for k, bsize, near in ((2, 10, 2), (3, 12, 3), (4, 12, 2), (5, 12, 2)):
        for i in range(n_match_k):
            g = MatchKGame.generate(
                k=k,
                board_size=bsize,
                dim=4,
                modulus=3,
                num_near_sets=near,
                think_through=True,
                style="set" if k == 3 else "vector",
                seed=cur_seed,
            )
            cur_seed += 1
            rec = g.to_record(f"matchk_k{k}_n{bsize}_near{near}_{i}")
            rec["slice"] = "match_k"
            records.append(rec)

    # 4. Sequential depth S_5 vs cyclic Z_5 up to L=48
    for grp in ("s5", "cyclic"):
        for depth in (4, 12, 24, 48):
            for i in range(n_depth):
                t = SequentialDepthTask.generate(
                    depth=depth,
                    group=grp,
                    group_size=5,
                    think_through=True,
                    seed=cur_seed,
                )
                cur_seed += 1
                rec = t.to_record(f"seq_{grp}_L{depth}_{i}")
                rec["slice"] = "sequential_depth"
                records.append(rec)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    counts: Dict[str, int] = {}
    for r in records:
        sl = str(r["slice"])
        counts[sl] = counts.get(sl, 0) + 1
    counts["total"] = len(records)

    manifest = {"output_path": str(out), "seed": seed, "counts": counts}
    (out.with_suffix(".manifest.json")).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def build_python_subset_suite(
    output_path: str | Path,
    seed: int = 2026,
    n_per_cell: int = 8,
    n_tool_pairs: int = 8,
    n_unfiltered_diag: int = 12,
    seq_greedy_cap: float = 0.85,
) -> Dict[str, Any]:
    """
    Build the redesigned 3-knob + tool Python function-subset benchmark suite:
      1. Core 3-knob grid: (num_items, subset_size) in {(8, 3), (10, 4)} x steps_per_func in {2, 4}
      2. Paired tool intervention on (8, 3, steps=4) and (10, 4, steps=2):
         - no_tool (already in core grid)
         - tool_unbounded (`tool_call_budget=None`, directly measures pruning fraction alpha)
         - tool_capped (`tool_call_budget=12`, forces strategic pruning before calling)
      3. Appendix A greedy-heuristic diagnostic slice: unfiltered random instances from
         the exact same grammar (`filter_greedy=False`) spanning natural `num_greedy_overrides`.
    """
    records: List[Dict[str, Any]] = []
    cur_seed = seed
    paired_tasks: List[Tuple[str, PythonSubsetTask]] = []

    grid_specs = [
        (8, 3, 2),
        (8, 3, 4),
        (10, 4, 2),
        (10, 4, 4),
    ]
    for n_items, k_size, steps in grid_specs:
        for i in range(n_per_cell):
            task = PythonSubsetTask.generate(
                num_items=n_items,
                subset_size=k_size,
                steps_per_func=steps,
                filter_greedy=True,
                seq_greedy_cap=seq_greedy_cap,
                seed=cur_seed,
            )
            cur_seed += 1
            rec_id = f"pysub_n{n_items}_k{k_size}_s{steps}_{i}"
            records.append(task.to_record(rec_id, slice_name="python_subset_grid", tool_offload=False))
            if (n_items, k_size, steps) in ((8, 3, 4), (10, 4, 2)) and i < n_tool_pairs:
                paired_tasks.append((rec_id, task))

    # Paired tool conditions (unbounded & capped=12) on the exact same instances
    for base_id, task in paired_tasks:
        records.append(
            task.to_record(
                f"{base_id}_tool_unbounded",
                slice_name="python_subset_tool_unbounded",
                tool_offload=True,
                tool_call_budget=None,
            )
        )
        records.append(
            task.to_record(
                f"{base_id}_tool_cap12",
                slice_name="python_subset_tool_cap12",
                tool_offload=True,
                tool_call_budget=12,
            )
        )

    # Appendix A unfiltered greedy-heuristic diagnostic slice
    for i in range(n_unfiltered_diag):
        task = PythonSubsetTask.generate(
            num_items=8,
            subset_size=3,
            steps_per_func=3,
            filter_greedy=False,
            seed=cur_seed,
        )
        cur_seed += 1
        records.append(
            task.to_record(
                f"pysub_unfiltered_n8_k3_s3_{i}",
                slice_name="python_subset_greedy_diag",
                tool_offload=False,
            )
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    counts: Dict[str, int] = {}
    for r in records:
        sl = str(r["slice"])
        counts[sl] = counts.get(sl, 0) + 1
    counts["total"] = len(records)

    manifest = {"output_path": str(out), "seed": seed, "counts": counts}
    (out.with_suffix(".manifest.json")).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Build the unified JSTR evaluation suite")
    parser.add_argument("--tier", choices=["pilot", "scaled"], default="pilot")
    parser.add_argument("-o", "--output", default="results/pilot_suite.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_transform", type=int, default=8)
    parser.add_argument("--n_zebra", type=int, default=12)
    parser.add_argument("--n_match_k", type=int, default=10)
    parser.add_argument("--n_depth", type=int, default=10)
    args = parser.parse_args()

    fn = build_scaled_suite if args.tier == "scaled" else build_pilot_suite
    manifest = fn(
        output_path=args.output,
        seed=args.seed,
        n_transform=args.n_transform,
        n_zebra=args.n_zebra,
        n_match_k=args.n_match_k,
        n_depth=args.n_depth,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
