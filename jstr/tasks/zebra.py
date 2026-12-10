"""
Organism 3: Fixed-Grid Backtrack-Stratified Zebra Puzzles.

Generates unique-solution N x M logic grid puzzles at strictly fixed
(num_houses, num_attrs, num_clues) while stratifying by an exact deterministic
AC-3 + unit-propagation + MRV-backtracking solver:
- backtracks == 0: solvable purely by deterministic constraint propagation
  (c_depth propagation rounds, zero disjunctive branching).
- backtracks >= 1: AC-3 + AllDifferent propagation stalls on an irreducible
  coupled core, forcing multi-world branching (c_worlds > 1).

Eliminates grid-size, clue-count, and output-length confounds from pooled
ZebraLogic curves.
"""

from __future__ import annotations

import copy
import itertools
import json
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_CATEGORIES: List[Tuple[str, List[str]]] = [
    ("Name", ["Alice", "Bob", "Carol", "Dave", "Eve", "Frank"]),
    ("Color", ["Red", "Blue", "Green", "Yellow", "White", "Purple"]),
    ("Drink", ["Tea", "Coffee", "Milk", "Juice", "Water", "Cocoa"]),
    ("Pet", ["Cat", "Dog", "Bird", "Fish", "Fox", "Horse"]),
    ("Hobby", ["Chess", "Music", "Art", "Hiking", "Baking", "Cycling"]),
    ("Sport", ["Tennis", "Soccer", "Golf", "Boxing", "Skiing", "Rowing"]),
]


@dataclass(frozen=True)
class Clue:
    kind: str  # pos, not_pos, same, not_same, left_of, imm_left, next_to, or_same
    args: Tuple[object, ...]

    def to_text(self) -> str:
        k, a = self.kind, self.args
        if k == "pos":
            return f"{a[0]} is in House {a[1]}."
        if k == "not_pos":
            return f"{a[0]} is NOT in House {a[1]}."
        if k == "same":
            return f"{a[0]} and {a[1]} are in the same house."
        if k == "not_same":
            return f"{a[0]} and {a[1]} are NOT in the same house."
        if k == "left_of":
            return f"{a[0]} is somewhere to the left of {a[1]}."
        if k == "imm_left":
            return f"{a[0]} is immediately to the left of {a[1]}."
        if k == "next_to":
            return f"{a[0]} is directly next to {a[1]} (either left or right)."
        if k == "or_same":
            return f"{a[0]} is in the same house as either {a[1]} or {a[2]}."
        raise ValueError(f"Unknown clue kind: {k}")

    def to_dict(self) -> Dict[str, object]:
        return {"kind": self.kind, "args": list(self.args)}

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "Clue":
        return cls(kind=str(data["kind"]), args=tuple(data["args"]))


@dataclass
class SolverTrace:
    num_solutions: int  # capped at 2 (0=unsat, 1=unique, 2=multiple)
    solution: Optional[Dict[str, int]]
    backtracks: int  # number of branching choice points required to solve
    prop_rounds: int  # propagation rounds before first stall (or solution)
    unresolved_after_ac3: int  # count of variables with |dom| > 1 after initial AC-3
    first_fork_width: int  # domain size at first branch (1 if backtracks == 0)

    def to_dict(self) -> Dict[str, object]:
        return {
            "num_solutions": self.num_solutions,
            "backtracks": self.backtracks,
            "prop_rounds": self.prop_rounds,
            "unresolved_after_ac3": self.unresolved_after_ac3,
            "first_fork_width": self.first_fork_width,
        }


def propagate_ac3(
    dom: Dict[str, Set[int]],
    categories: List[Tuple[str, List[str]]],
    clues: Sequence[Clue],
    num_houses: int,
) -> Tuple[bool, int]:
    """
    Deterministic AC-3 + AllDifferent (singleton + hidden-single) propagation.
    Returns (is_consistent, num_rounds).
    """
    # Apply unary clues first
    for clue in clues:
        if clue.kind == "pos":
            v, h = str(clue.args[0]), int(clue.args[1])
            dom[v] &= {h}
            if not dom[v]:
                return False, 0
        elif clue.kind == "not_pos":
            v, h = str(clue.args[0]), int(clue.args[1])
            dom[v].discard(h)
            if not dom[v]:
                return False, 0

    rounds = 0
    while True:
        changed = False
        rounds += 1

        # 1. AllDifferent within each category (singletons + hidden singles)
        for _cat_name, vals in categories:
            # Singleton elimination
            for v in vals:
                if len(dom[v]) == 1:
                    h = next(iter(dom[v]))
                    for u in vals:
                        if u != v and h in dom[u]:
                            dom[u].discard(h)
                            if not dom[u]:
                                return False, rounds
                            changed = True
            # Hidden singles: house h can only go to one variable in category
            for h in range(1, num_houses + 1):
                holders = [v for v in vals if h in dom[v]]
                if not holders:
                    return False, rounds
                if len(holders) == 1:
                    only = holders[0]
                    if len(dom[only]) > 1:
                        dom[only] = {h}
                        changed = True

        # 2. Binary & ternary arc consistency
        for clue in clues:
            k, a = clue.kind, clue.args
            if k == "same":
                u, v = str(a[0]), str(a[1])
                inter = dom[u] & dom[v]
                if not inter:
                    return False, rounds
                if len(inter) < len(dom[u]):
                    dom[u] = set(inter)
                    changed = True
                if len(inter) < len(dom[v]):
                    dom[v] = set(inter)
                    changed = True
            elif k == "not_same":
                u, v = str(a[0]), str(a[1])
                if len(dom[u]) == 1:
                    h = next(iter(dom[u]))
                    if h in dom[v]:
                        dom[v].discard(h)
                        if not dom[v]:
                            return False, rounds
                        changed = True
                if len(dom[v]) == 1:
                    h = next(iter(dom[v]))
                    if h in dom[u]:
                        dom[u].discard(h)
                        if not dom[u]:
                            return False, rounds
                        changed = True
            elif k == "left_of":
                u, v = str(a[0]), str(a[1])
                max_v = max(dom[v])
                new_u = {h for h in dom[u] if h < max_v}
                if not new_u:
                    return False, rounds
                if len(new_u) < len(dom[u]):
                    dom[u] = new_u
                    changed = True
                min_u = min(dom[u])
                new_v = {h for h in dom[v] if h > min_u}
                if not new_v:
                    return False, rounds
                if len(new_v) < len(dom[v]):
                    dom[v] = new_v
                    changed = True
            elif k == "imm_left":
                u, v = str(a[0]), str(a[1])
                new_u = {h for h in dom[u] if (h + 1) in dom[v]}
                if not new_u:
                    return False, rounds
                if len(new_u) < len(dom[u]):
                    dom[u] = new_u
                    changed = True
                new_v = {h for h in dom[v] if (h - 1) in dom[u]}
                if not new_v:
                    return False, rounds
                if len(new_v) < len(dom[v]):
                    dom[v] = new_v
                    changed = True
            elif k == "next_to":
                u, v = str(a[0]), str(a[1])
                new_u = {h for h in dom[u] if (h - 1) in dom[v] or (h + 1) in dom[v]}
                if not new_u:
                    return False, rounds
                if len(new_u) < len(dom[u]):
                    dom[u] = new_u
                    changed = True
                new_v = {h for h in dom[v] if (h - 1) in dom[u] or (h + 1) in dom[u]}
                if not new_v:
                    return False, rounds
                if len(new_v) < len(dom[v]):
                    dom[v] = new_v
                    changed = True
            elif k == "or_same":
                u, v1, v2 = str(a[0]), str(a[1]), str(a[2])
                union_vs = dom[v1] | dom[v2]
                new_u = dom[u] & union_vs
                if not new_u:
                    return False, rounds
                if len(new_u) < len(dom[u]):
                    dom[u] = new_u
                    changed = True
                # If u cannot match v1, force same(u, v2) and vice versa
                if not (dom[u] & dom[v1]):
                    inter = dom[u] & dom[v2]
                    if not inter:
                        return False, rounds
                    if len(inter) < len(dom[u]):
                        dom[u] = set(inter)
                        changed = True
                    if len(inter) < len(dom[v2]):
                        dom[v2] = set(inter)
                        changed = True
                elif not (dom[u] & dom[v2]):
                    inter = dom[u] & dom[v1]
                    if not inter:
                        return False, rounds
                    if len(inter) < len(dom[u]):
                        dom[u] = set(inter)
                        changed = True
                    if len(inter) < len(dom[v1]):
                        dom[v1] = set(inter)
                        changed = True

        if not changed:
            break

    return True, rounds


def solve_zebra(
    num_houses: int,
    categories: List[Tuple[str, List[str]]],
    clues: Sequence[Clue],
    max_solutions: int = 2,
) -> SolverTrace:
    """Exact AC-3 + MRV backtracking solver recording exact backtrack depth."""
    all_vars = [v for _, vals in categories for v in vals]
    init_dom: Dict[str, Set[int]] = {v: set(range(1, num_houses + 1)) for v in all_vars}

    ok, prop_rounds = propagate_ac3(init_dom, categories, clues, num_houses)
    if not ok:
        return SolverTrace(0, None, 0, prop_rounds, len(all_vars), 0)

    unresolved = [v for v in all_vars if len(init_dom[v]) > 1]
    if not unresolved:
        sol = {v: next(iter(init_dom[v])) for v in all_vars}
        return SolverTrace(1, sol, 0, prop_rounds, 0, 1)

    first_var = min(unresolved, key=lambda v: (len(init_dom[v]), v))
    first_fork_width = len(init_dom[first_var])

    solutions: List[Dict[str, int]] = []
    decision_nodes = 0

    def dfs(dom: Dict[str, Set[int]]) -> None:
        nonlocal decision_nodes
        if len(solutions) >= max_solutions:
            return
        unassigned = [v for v in all_vars if len(dom[v]) > 1]
        if not unassigned:
            solutions.append({v: next(iter(dom[v])) for v in all_vars})
            return
        branch_var = min(unassigned, key=lambda v: (len(dom[v]), v))
        decision_nodes += 1
        for h in sorted(dom[branch_var]):
            child = {k: set(s) for k, s in dom.items()}
            child[branch_var] = {h}
            consistent, _ = propagate_ac3(child, categories, clues, num_houses)
            if consistent:
                dfs(child)
                if len(solutions) >= max_solutions:
                    return

    dfs(init_dom)
    return SolverTrace(
        num_solutions=len(solutions),
        solution=solutions[0] if solutions else None,
        backtracks=decision_nodes,
        prop_rounds=prop_rounds,
        unresolved_after_ac3=len(unresolved),
        first_fork_width=first_fork_width,
    )


def _sample_true_clue(
    rng: random.Random,
    solution: Dict[str, int],
    categories: List[Tuple[str, List[str]]],
    num_houses: int,
    prefer_disjunctive: bool,
) -> Clue:
    all_vars = [v for _, vals in categories for v in vals]
    var_cat = {v: idx for idx, (_, vals) in enumerate(categories) for v in vals}

    if prefer_disjunctive:
        weights = [
            ("next_to", 30),
            ("or_same", 28),
            ("left_of", 16),
            ("not_same", 14),
            ("not_pos", 8),
            ("same", 4),
        ]
    else:
        weights = [
            ("pos", 18),
            ("same", 24),
            ("imm_left", 24),
            ("left_of", 14),
            ("next_to", 10),
            ("not_same", 5),
            ("not_pos", 5),
        ]
    kinds, w = zip(*weights)

    for _ in range(50):
        kind = rng.choices(kinds, weights=w, k=1)[0]
        if kind == "pos":
            v = rng.choice(all_vars)
            return Clue("pos", (v, solution[v]))
        if kind == "not_pos":
            v = rng.choice(all_vars)
            other_h = rng.choice([h for h in range(1, num_houses + 1) if h != solution[v]])
            return Clue("not_pos", (v, other_h))
        if kind == "same":
            u = rng.choice(all_vars)
            peers = [v for v in all_vars if var_cat[v] != var_cat[u] and solution[v] == solution[u]]
            if peers:
                return Clue("same", (u, rng.choice(peers)))
        if kind == "not_same":
            u = rng.choice(all_vars)
            non_peers = [v for v in all_vars if var_cat[v] != var_cat[u] and solution[v] != solution[u]]
            if non_peers:
                return Clue("not_same", (u, rng.choice(non_peers)))
        if kind == "left_of":
            u = rng.choice(all_vars)
            right = [v for v in all_vars if solution[u] < solution[v]]
            if right:
                return Clue("left_of", (u, rng.choice(right)))
        if kind == "imm_left":
            u = rng.choice(all_vars)
            right = [v for v in all_vars if solution[u] + 1 == solution[v]]
            if right:
                return Clue("imm_left", (u, rng.choice(right)))
        if kind == "next_to":
            u = rng.choice(all_vars)
            adj = [v for v in all_vars if abs(solution[u] - solution[v]) == 1]
            if adj:
                return Clue("next_to", (u, rng.choice(adj)))
        if kind == "or_same":
            u = rng.choice(all_vars)
            cat_other = rng.choice([idx for idx in range(len(categories)) if idx != var_cat[u]])
            other_vals = categories[cat_other][1]
            true_v = next(v for v in other_vals if solution[v] == solution[u])
            false_v = rng.choice([v for v in other_vals if v != true_v])
            pair = [true_v, false_v]
            rng.shuffle(pair)
            return Clue("or_same", (u, pair[0], pair[1]))

    v = rng.choice(all_vars)
    return Clue("pos", (v, solution[v]))


class ZebraTask:
    def __init__(
        self,
        num_houses: int,
        categories: List[Tuple[str, List[str]]],
        clues: List[Clue],
        solution: Dict[str, int],
        solver_trace: SolverTrace,
        think_through: bool = True,
    ):
        self.num_houses = num_houses
        self.categories = categories
        self.clues = clues
        self.solution = solution
        self.solver_trace = solver_trace
        self.think_through = think_through

    def solution_by_house(self) -> Dict[str, Dict[str, str]]:
        """Map house string ('1'..'N') -> {Category: Value}."""
        grid: Dict[str, Dict[str, str]] = {str(h): {} for h in range(1, self.num_houses + 1)}
        for cat_name, vals in self.categories:
            for v in vals:
                grid[str(self.solution[v])][cat_name] = v
        return grid

    @classmethod
    def generate(
        cls,
        num_houses: int = 4,
        num_attrs: int = 4,
        require_backtracks: bool = False,
        min_backtracks: int = 1,
        target_clues: Optional[int] = None,
        clue_tolerance: int = 1,
        think_through: bool = True,
        seed: Optional[int] = None,
        max_attempts: int = 400,
    ) -> "ZebraTask":
        """
        Generate a unique-solution N x M Zebra puzzle with exact AC-3 / backtrack
        stratification.
        - require_backtracks=False: guarantees backtracks == 0 (pure AC-3 propagation).
        - require_backtracks=True: guarantees backtracks >= min_backtracks (AC-3 stalls).
        """
        if num_houses < 3 or num_houses > 6:
            raise ValueError(f"num_houses must be in [3, 6], got {num_houses}")
        if num_attrs < 2 or num_attrs > len(DEFAULT_CATEGORIES):
            raise ValueError(f"num_attrs must be in [2, {len(DEFAULT_CATEGORIES)}], got {num_attrs}")

        categories = [(name, vals[:num_houses]) for name, vals in DEFAULT_CATEGORIES[:num_attrs]]
        rng = random.Random(seed)

        for _ in range(max_attempts):
            solution: Dict[str, int] = {}
            for _cat_name, vals in categories:
                houses = list(range(1, num_houses + 1))
                rng.shuffle(houses)
                for v, h in zip(vals, houses):
                    solution[v] = h

            clues: List[Clue] = []
            seen: Set[Clue] = set()
            max_pool = (num_houses * num_attrs) * 2 + 8

            trace: Optional[SolverTrace] = None
            for _step in range(max_pool):
                clue = _sample_true_clue(
                    rng, solution, categories, num_houses, prefer_disjunctive=require_backtracks
                )
                if clue in seen:
                    continue
                clues.append(clue)
                seen.add(clue)

                if len(clues) < num_houses * (num_attrs - 1):
                    continue

                trace = solve_zebra(num_houses, categories, clues, max_solutions=2)
                if trace.num_solutions == 1:
                    break

            if trace is None or trace.num_solutions != 1:
                continue

            # Prune redundant clues in randomized order while preserving uniqueness & backtrack regime
            prune_order = list(clues)
            rng.shuffle(prune_order)
            pruned = list(clues)
            for clue in prune_order:
                if target_clues is not None and len(pruned) <= target_clues:
                    break
                cand = [c for c in pruned if c != clue]
                cand_trace = solve_zebra(num_houses, categories, cand, max_solutions=2)
                if cand_trace.num_solutions == 1:
                    if not require_backtracks and cand_trace.backtracks == 0:
                        pruned = cand
                        trace = cand_trace
                    elif require_backtracks and cand_trace.backtracks >= min_backtracks:
                        pruned = cand
                        trace = cand_trace

            # Pad gently if below target_clues, avoiding trivial pos+pos+same redundancy
            if target_clues is not None and len(pruned) < target_clues:
                pinned_vars = {str(c.args[0]) for c in pruned if c.kind == "pos"}
                for _pad in range(60):
                    if len(pruned) >= target_clues:
                        break
                    extra = _sample_true_clue(
                        rng, solution, categories, num_houses, prefer_disjunctive=require_backtracks
                    )
                    if extra in pruned:
                        continue
                    if extra.kind == "same" and str(extra.args[0]) in pinned_vars and str(extra.args[1]) in pinned_vars:
                        continue
                    cand = pruned + [extra]
                    cand_trace = solve_zebra(num_houses, categories, cand, max_solutions=2)
                    if cand_trace.num_solutions != 1:
                        continue
                    if not require_backtracks and cand_trace.backtracks == 0:
                        pruned = cand
                        trace = cand_trace
                        if extra.kind == "pos":
                            pinned_vars.add(str(extra.args[0]))
                    elif require_backtracks and cand_trace.backtracks >= min_backtracks:
                        pruned = cand
                        trace = cand_trace
                        if extra.kind == "pos":
                            pinned_vars.add(str(extra.args[0]))

            # Check target constraints
            if require_backtracks and trace.backtracks < min_backtracks:
                continue
            if not require_backtracks and trace.backtracks != 0:
                continue
            if target_clues is not None and abs(len(pruned) - target_clues) > clue_tolerance:
                continue

            rng.shuffle(pruned)
            return cls(
                num_houses=num_houses,
                categories=categories,
                clues=pruned,
                solution=solution,
                solver_trace=trace,
                think_through=think_through,
            )

        raise RuntimeError(
            f"Could not generate Zebra({num_houses}x{num_attrs}, require_backtracks={require_backtracks}, "
            f"target_clues={target_clues}) in {max_attempts} attempts"
        )

    def to_prompt(self) -> str:
        cat_lines = "\n".join(f"- {name}: {', '.join(vals)}" for name, vals in self.categories)
        clue_lines = "\n".join(f"{i}. {c.to_text()}" for i, c in enumerate(self.clues, 1))
        example_row = {name: vals[0] for name, vals in self.categories}
        example_json = json.dumps({"1": example_row})

        prompt = (
            f"There are {self.num_houses} houses in a row, numbered 1 to {self.num_houses} from left to right. "
            f"Each house has a unique value for every attribute below:\n\n"
            f"Attributes:\n{cat_lines}\n\n"
            f"Clues:\n{clue_lines}\n\n"
            f"Determine the unique valid assignment of all attributes to Houses 1..{self.num_houses}.\n"
            f"Return your final answer as a single-line JSON object mapping house numbers \"1\"..\"{self.num_houses}\" "
            f"to attribute dictionaries (format example for house 1: {example_json})."
        )
        if self.think_through:
            prompt += "\n\nWork through the clues carefully, then end your final line with:\nAnswer: <single-line JSON>"
        else:
            prompt += "\n\nAnswer immediately without explanation in this exact format:\nAnswer: <single-line JSON>"
        return prompt

    def to_record(self, instance_id: str) -> Dict[str, object]:
        return {
            "id": instance_id,
            "task_family": "zebra",
            "question": self.to_prompt(),
            "scoring_guide": {
                "task_family": "zebra",
                "num_houses": self.num_houses,
                "num_attrs": len(self.categories),
                "num_clues": len(self.clues),
                "categories": [[name, vals] for name, vals in self.categories],
                "clues": [c.to_dict() for c in self.clues],
                "solution_by_house": self.solution_by_house(),
                "solver_trace": self.solver_trace.to_dict(),
                "think_through": self.think_through,
            },
        }


def score_zebra_response(record: Dict[str, object], response_text: str) -> Dict[str, object]:
    text = str(response_text or "")
    guide = record["scoring_guide"]
    target_grid: Dict[str, Dict[str, str]] = guide["solution_by_house"]
    num_houses = int(guide["num_houses"])
    categories = guide["categories"]
    total_cells = num_houses * len(categories)

    # Extract JSON object after last Answer: (or last {...} block in text)
    parsed: Optional[Dict] = None
    ans_matches = re.findall(r"Answer:\s*(.+)", text, flags=re.IGNORECASE | re.DOTALL)
    candidates = [ans_matches[-1]] if ans_matches else []
    candidates.append(text)

    for chunk in candidates:
        # Try scanning balanced braces from the end
        end_idx = chunk.rfind("}")
        while end_idx != -1:
            depth = 0
            start_idx = -1
            for i in range(end_idx, -1, -1):
                if chunk[i] == "}":
                    depth += 1
                elif chunk[i] == "{":
                    depth -= 1
                    if depth == 0:
                        start_idx = i
                        break
            if start_idx != -1:
                snippet = chunk[start_idx : end_idx + 1]
                try:
                    obj = json.loads(snippet)
                    if isinstance(obj, dict) and any(str(h) in obj or f"House {h}" in obj for h in range(1, num_houses + 1)):
                        parsed = obj
                        break
                except json.JSONDecodeError:
                    pass
            end_idx = chunk.rfind("}", 0, end_idx)
        if parsed is not None:
            break

    if parsed is None:
        return {
            "exact_match": 0.0,
            "cell_accuracy": 0.0,
            "parsed_ok": 0.0,
            "error_mode": "incoherent",
            "backtracks": int(guide["solver_trace"]["backtracks"]),
            "len_response": len(text),
        }

    correct_cells = 0
    for h in range(1, num_houses + 1):
        h_key = str(h)
        row = parsed.get(h_key) or parsed.get(f"House {h}") or parsed.get(f"house {h}") or {}
        if not isinstance(row, dict):
            continue
        row_lower = {str(k).strip().lower(): str(v).strip().lower() for k, v in row.items()}
        for cat_name, true_val in target_grid[h_key].items():
            if row_lower.get(cat_name.lower()) == true_val.lower():
                correct_cells += 1

    cell_acc = correct_cells / total_cells
    exact = float(correct_cells == total_cells)
    bt = int(guide["solver_trace"]["backtracks"])
    if exact == 1.0:
        error_mode = "correct"
    elif bt > 0:
        error_mode = "focal_world_collapse"
    else:
        error_mode = "propagation_error"

    return {
        "exact_match": exact,
        "cell_accuracy": cell_acc,
        "parsed_ok": 1.0,
        "error_mode": error_mode,
        "backtracks": bt,
        "len_response": len(text),
    }
