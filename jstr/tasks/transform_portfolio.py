"""
Organism 4: Complex-Evaluation Selection Engine
  - Primary Flagship Skin (80%): Tiny Python Transform Portfolio (`skin="python"`)
  - Isomorphic Non-Code Transfer Skin (20%): Chemical Reaction Network (`skin="chemistry"`)

Choose exactly k distinct transforms/reagents S from n candidates (applied in
ascending index order) over c_depth sequential cycles across c_worlds initial
input worlds/conditions, maximizing worst-case (min) or mean final target value.

Orthogonal knobs:
- Selection breadth / frustration: Delta_greedy = f* - f_greedy > 0 via planted
  catalyst/threshold synergies whose individual transforms look mediocre/negative
  alone while distractors offer tempting unary boosts.
- Evaluation depth c_depth in {1, 2, 4, 8}: serial state evolution cycles per
  candidate evaluation.
- Alternative worlds c_worlds in {1, 2, 4}: distinct initial conditions; under
  worst-case (`agg="min"`) evaluation, plants a focal-world trap scoring high on
  World 1 but crashing on World 2+ (directly isolating ETR focal-world collapse).
- Tool-Offloaded Verification (c -> 1): `eval_candidate_tool()` provides exact
  ground-truth f(S) for the causal intervention in Hypothesis H6.
"""

from __future__ import annotations

import itertools
import math
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


def _fmt_add(var: str, delta: int) -> str:
    if delta >= 0:
        return f"{var} + {delta}"
    return f"{var} - {-delta}"


@dataclass(frozen=True)
class TransformSpec:
    """
    A deterministic integer state transform on (x, y) [Python] or (A, B) [Chemistry].
    Keep all primitives simple, readable, and bounded so LLMs never hit overflow.

    Kinds:
      - 'linear':    x += dx; y += dy
      - 'prime':     y += dy; x += dx            (builds secondary catalyst y, often dx <= 0)
      - 'catalyst':  if y >= thresh: x += bonus; y -= cost  else: x += fallback
      - 'cond_x':    if x >= thresh: x += dx; y += dy       else: x += fallback
      - 'synergy':   if x >= t1 and y >= t2: x += bonus     else: y += fallback
      - 'hazard':    if y < thresh: x -= penalty            else: x += bonus
      - 'osc':       if (x + y) % 2 == 0: (x + a, y + b)    else: (x + c, y + d)
                     (nonlinear, non-commutative parity step for zero-frustration c_depth control)
    """
    idx: int  # 1-based index
    kind: str
    params: Dict[str, int]

    def name(self, skin: str = "python") -> str:
        return f"f{self.idx}" if skin == "python" else f"R{self.idx}"

    def apply(self, x: int, y: int) -> Tuple[int, int]:
        p = self.params
        k = self.kind
        if k in ("linear", "prime"):
            return x + p["dx"], y + p["dy"]
        if k == "catalyst":
            if y >= p["thresh"]:
                return x + p["bonus"], y - p["cost"]
            return x + p["fallback"], y
        if k == "cond_x":
            if x >= p["thresh"]:
                return x + p["dx"], y + p["dy"]
            return x + p["fallback"], y
        if k == "synergy":
            if x >= p["t1"] and y >= p["t2"]:
                return x + p["bonus"], y - p.get("cost", 0)
            return x, y + p["fallback"]
        if k == "hazard":
            if y < p["thresh"]:
                return x - p["penalty"], y
            return x + p["bonus"], y - p.get("cost", 0)
        if k == "osc":
            if (x + y) % 2 == 0:
                return x + p["a"], y + p["b"]
            return x + p["c"], y + p["d"]
        raise ValueError(f"Unknown transform kind: {k}")

    def to_code(self, skin: str = "python") -> str:
        p = self.params
        k = self.kind
        nm = self.name(skin)
        if skin == "python":
            if k in ("linear", "prime"):
                return f"def {nm}(x, y): return ({_fmt_add('x', p['dx'])}, {_fmt_add('y', p['dy'])})"
            if k == "catalyst":
                return (
                    f"def {nm}(x, y): return ({_fmt_add('x', p['bonus'])}, {_fmt_add('y', -p['cost'])}) "
                    f"if y >= {p['thresh']} else ({_fmt_add('x', p['fallback'])}, y)"
                )
            if k == "cond_x":
                return (
                    f"def {nm}(x, y): return ({_fmt_add('x', p['dx'])}, {_fmt_add('y', p['dy'])}) "
                    f"if x >= {p['thresh']} else ({_fmt_add('x', p['fallback'])}, y)"
                )
            if k == "synergy":
                return (
                    f"def {nm}(x, y): return ({_fmt_add('x', p['bonus'])}, {_fmt_add('y', -p.get('cost', 0))}) "
                    f"if (x >= {p['t1']} and y >= {p['t2']}) else (x, {_fmt_add('y', p['fallback'])})"
                )
            if k == "hazard":
                return (
                    f"def {nm}(x, y): return ({_fmt_add('x', -p['penalty'])}, y) "
                    f"if y < {p['thresh']} else ({_fmt_add('x', p['bonus'])}, {_fmt_add('y', -p.get('cost', 0))})"
                )
            if k == "osc":
                return (
                    f"def {nm}(x, y): return ({_fmt_add('x', p['a'])}, {_fmt_add('y', p['b'])}) "
                    f"if (x + y) % 2 == 0 else ({_fmt_add('x', p['c'])}, {_fmt_add('y', p['d'])})"
                )
        else:
            # Isomorphic Chemical Reaction Network rendering (A = target yield, B = catalyst)
            if k in ("linear", "prime"):
                return f"- {nm}: changes A by {p['dx']:+d} and B by {p['dy']:+d}."
            if k == "catalyst":
                return (
                    f"- {nm}: if B >= {p['thresh']}, changes A by {p['bonus']:+d} and B by {-p['cost']:+d}; "
                    f"otherwise changes A by {p['fallback']:+d} (B unchanged)."
                )
            if k == "cond_x":
                return (
                    f"- {nm}: if A >= {p['thresh']}, changes A by {p['dx']:+d} and B by {p['dy']:+d}; "
                    f"otherwise changes A by {p['fallback']:+d} (B unchanged)."
                )
            if k == "synergy":
                return (
                    f"- {nm}: if A >= {p['t1']} and B >= {p['t2']}, changes A by {p['bonus']:+d} "
                    f"and B by {-p.get('cost', 0):+d}; otherwise changes B by {p['fallback']:+d} (A unchanged)."
                )
            if k == "hazard":
                return (
                    f"- {nm}: if B < {p['thresh']}, changes A by {-p['penalty']:+d} (B unchanged); "
                    f"otherwise changes A by {p['bonus']:+d} and B by {-p.get('cost', 0):+d}."
                )
            if k == "osc":
                return (
                    f"- {nm}: if (A + B) is even, changes A by {p['a']:+d} and B by {p['b']:+d}; "
                    f"otherwise changes A by {p['c']:+d} and B by {p['d']:+d}."
                )
        raise ValueError(f"Unsupported skin={skin!r}, kind={k!r}")

    def to_dict(self) -> Dict[str, object]:
        return {"idx": self.idx, "kind": self.kind, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "TransformSpec":
        return cls(
            idx=int(data["idx"]),
            kind=str(data["kind"]),
            params={k: int(v) for k, v in data["params"].items()},
        )


@dataclass
class PortfolioExactStats:
    opt_score: float
    opt_indices: List[int]
    min_score: float
    mean_score: float
    std_score: float
    unary_greedy_score: float
    unary_greedy_indices: List[int]
    seq_greedy_score: float
    seq_greedy_indices: List[int]
    focal_world_opt_score: float
    focal_world_opt_indices: List[int]
    greedy_gap: float
    focal_world_gap: float
    num_subsets: int

    def to_dict(self) -> Dict[str, object]:
        return self.__dict__.copy()

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "PortfolioExactStats":
        return cls(
            opt_score=float(data["opt_score"]),
            opt_indices=[int(i) for i in data["opt_indices"]],
            min_score=float(data["min_score"]),
            mean_score=float(data["mean_score"]),
            std_score=float(data["std_score"]),
            unary_greedy_score=float(data["unary_greedy_score"]),
            unary_greedy_indices=[int(i) for i in data["unary_greedy_indices"]],
            seq_greedy_score=float(data["seq_greedy_score"]),
            seq_greedy_indices=[int(i) for i in data["seq_greedy_indices"]],
            focal_world_opt_score=float(data["focal_world_opt_score"]),
            focal_world_opt_indices=[int(i) for i in data["focal_world_opt_indices"]],
            greedy_gap=float(data["greedy_gap"]),
            focal_world_gap=float(data["focal_world_gap"]),
            num_subsets=int(data["num_subsets"]),
        )


class TransformPortfolioTask:
    def __init__(
        self,
        transforms: List[TransformSpec],
        set_size: int,
        c_depth: int,
        worlds: List[Tuple[int, int]],
        world_agg: str = "min",  # "min" (robust worst-case) or "sum"
        skin: str = "python",
        frustration: float = 0.8,
        think_through: bool = True,
        exact_stats: Optional[PortfolioExactStats] = None,
    ):
        if skin not in ("python", "chemistry"):
            raise ValueError(f"skin must be 'python' or 'chemistry', got {skin!r}")
        if world_agg not in ("min", "sum"):
            raise ValueError(f"world_agg must be 'min' or 'sum', got {world_agg!r}")
        self.transforms = sorted(transforms, key=lambda t: t.idx)
        self.by_idx = {t.idx: t for t in self.transforms}
        self.set_size = set_size
        self.c_depth = c_depth
        self.worlds = [(int(x), int(y)) for x, y in worlds]
        self.world_agg = world_agg
        self.skin = skin
        self.frustration = float(frustration)
        self.think_through = bool(think_through)
        self.exact_stats = exact_stats if exact_stats is not None else self.solve_exact()

    def simulate_world(self, selected_indices: Sequence[int], world: Tuple[int, int]) -> Tuple[int, int]:
        x, y = world
        ordered = [self.by_idx[i] for i in sorted(set(selected_indices)) if i in self.by_idx]
        for _ in range(self.c_depth):
            for fn in ordered:
                x, y = fn.apply(x, y)
        return x, y

    def evaluate_per_world(self, selected_indices: Sequence[int]) -> List[int]:
        return [self.simulate_world(selected_indices, w)[0] for w in self.worlds]

    def score_indices(self, selected_indices: Sequence[int]) -> float:
        per_w = self.evaluate_per_world(selected_indices)
        if not per_w:
            return 0.0
        return float(min(per_w) if self.world_agg == "min" else sum(per_w))

    def solve_exact(self) -> PortfolioExactStats:
        idxs = [t.idx for t in self.transforms]
        all_scores: List[float] = []
        best_score = -math.inf
        best_set: List[int] = []
        min_score = math.inf
        focal_best_w0 = -math.inf
        focal_best_set: List[int] = []

        for combo in itertools.combinations(idxs, self.set_size):
            per_w = self.evaluate_per_world(combo)
            s = float(min(per_w) if self.world_agg == "min" else sum(per_w))
            all_scores.append(s)
            if s > best_score:
                best_score = s
                best_set = list(combo)
            if s < min_score:
                min_score = s
            if per_w[0] > focal_best_w0:
                focal_best_w0 = float(per_w[0])
                focal_best_set = list(combo)

        n_sub = len(all_scores)
        mean_s = sum(all_scores) / n_sub
        std_s = math.sqrt(sum((s - mean_s) ** 2 for s in all_scores) / n_sub)

        # Unary top-k baseline: rank each transform by its solo score
        solo_scores = {i: self.score_indices([i]) for i in idxs}
        unary_set = sorted(idxs, key=lambda i: (-solo_scores[i], i))[: self.set_size]
        unary_score = self.score_indices(unary_set)

        # Exact sequential greedy baseline
        seq_set: List[int] = []
        rem = list(idxs)
        for _ in range(self.set_size):
            best_c = max(rem, key=lambda c: (self.score_indices(seq_set + [c]), -c))
            seq_set.append(best_c)
            rem.remove(best_c)
        seq_set_sorted = sorted(seq_set)
        seq_score = self.score_indices(seq_set_sorted)

        focal_true_score = self.score_indices(focal_best_set)

        return PortfolioExactStats(
            opt_score=best_score,
            opt_indices=best_set,
            min_score=min_score,
            mean_score=mean_s,
            std_score=std_s,
            unary_greedy_score=unary_score,
            unary_greedy_indices=sorted(unary_set),
            seq_greedy_score=seq_score,
            seq_greedy_indices=seq_set_sorted,
            focal_world_opt_score=focal_true_score,
            focal_world_opt_indices=focal_best_set,
            greedy_gap=best_score - seq_score,
            focal_world_gap=best_score - focal_true_score,
            num_subsets=n_sub,
        )

    def exact_percentile(self, score: float) -> float:
        idxs = [t.idx for t in self.transforms]
        le = sum(
            1 for combo in itertools.combinations(idxs, self.set_size)
            if self.score_indices(combo) <= score
        )
        return le / self.exact_stats.num_subsets

    def with_skin(self, skin: str) -> "TransformPortfolioTask":
        """Return an exact mathematically isomorphic copy in another surface skin."""
        return TransformPortfolioTask(
            transforms=list(self.transforms),
            set_size=self.set_size,
            c_depth=self.c_depth,
            worlds=list(self.worlds),
            world_agg=self.world_agg,
            skin=skin,
            frustration=self.frustration,
            think_through=self.think_through,
            exact_stats=self.exact_stats,
        )

    @classmethod
    def generate(
        cls,
        num_items: int = 8,
        set_size: int = 3,
        c_depth: int = 2,
        c_worlds: int = 1,
        frustration: float = 0.8,
        min_greedy_gap: float = 3.0,
        min_focal_gap: float = 0.0,
        world_agg: str = "min",
        skin: str = "python",
        think_through: bool = True,
        seed: Optional[int] = None,
        max_attempts: int = 150,
    ) -> "TransformPortfolioTask":
        """
        Generate an exact-solvable TransformPortfolioTask with controlled:
        - frustration / greedy gap (Delta_greedy >= min_greedy_gap when frustration > 0)
        - evaluation depth c_depth
        - alternative worlds c_worlds (with optional focal-world trap when c_worlds > 1)
        """
        if set_size < 2 or set_size >= num_items:
            raise ValueError(f"Require 2 <= set_size < num_items, got {set_size}, {num_items}")
        if c_depth < 1 or c_worlds < 1:
            raise ValueError("c_depth and c_worlds must be >= 1")
        if math.comb(num_items, set_size) > 20000:
            raise ValueError("C(num_items, set_size) exceeds exact solver limit")

        rng = random.Random(seed)
        best_fallback: Optional[TransformPortfolioTask] = None

        for _ in range(max_attempts):
            # Initial worlds: World 1 has higher initial y so a fragile focal-world trap
            # can look great on World 1 while crashing on World 2+ (which start with low y).
            worlds: List[Tuple[int, int]] = []
            for w_idx in range(c_worlds):
                if c_worlds == 1:
                    worlds.append((rng.randint(2, 5), rng.randint(0, 2)))
                elif w_idx == 0:
                    worlds.append((rng.randint(3, 6), rng.randint(5, 7)))
                else:
                    worlds.append((rng.randint(2, 5), rng.randint(0, 1)))

            all_slots = list(range(1, num_items + 1))
            if frustration <= 0.0:
                # Non-frustrated (Delta_greedy == 0) NONLINEAR control:
                # Uses parity-dependent 'osc' transforms so single-candidate evaluation
                # genuinely requires c_depth serial steps (cannot fold analytically to
                # x0 + c_depth * sum(dx)), while greedy selection still finds S*!
                specs = []
                for i in all_slots:
                    a = rng.randint(1, 8)
                    c_val = rng.randint(1, 8)
                    b = rng.randint(0, 3)
                    d_val = rng.randint(0, 3)
                    # Guarantee parity changes across states (non-trivial nonlinearity)
                    if (a + b) % 2 == 0 and (c_val + d_val) % 2 == 0:
                        b += 1
                    specs.append(
                        TransformSpec(
                            idx=i,
                            kind="osc",
                            params={"a": a, "b": b, "c": c_val, "d": d_val},
                        )
                    )
                cand_mod = cls(
                    transforms=specs,
                    set_size=set_size,
                    c_depth=c_depth,
                    worlds=worlds,
                    world_agg=world_agg,
                    skin=skin,
                    frustration=0.0,
                    think_through=think_through,
                )
                if cand_mod.exact_stats.greedy_gap == 0.0:
                    return cand_mod
                if best_fallback is None or cand_mod.exact_stats.greedy_gap < best_fallback.exact_stats.greedy_gap:
                    best_fallback = cand_mod
                continue

            # Plant a synergistic set S* ordered in ascending slots:
            # early slot primes y (slight negative/zero dx so greedy skips it!),
            # later slots amplify x once y >= thresh!
            planted_slots = sorted(rng.sample(all_slots, set_size))
            other_slots = [s for s in all_slots if s not in planted_slots]
            specs_by_slot: Dict[int, TransformSpec] = {}

            prime_dy = rng.randint(4, 6)
            thresh = prime_dy + (2 if c_worlds > 1 else 0)
            if c_worlds > 1:
                thresh = prime_dy  # reliably triggered across all worlds once primed!

            # First planted transform: catalyst primer (weak or negative immediate dx!)
            specs_by_slot[planted_slots[0]] = TransformSpec(
                idx=planted_slots[0],
                kind="prime",
                params={"dx": rng.randint(-2, 0), "dy": prime_dy},
            )
            # Remaining planted transforms: threshold-gated amplifiers
            for pos_i, slot in enumerate(planted_slots[1:], 1):
                if pos_i == 1:
                    specs_by_slot[slot] = TransformSpec(
                        idx=slot,
                        kind="catalyst",
                        params={
                            "thresh": thresh,
                            "bonus": rng.randint(9, 13),
                            "cost": rng.randint(1, 2),
                            "fallback": rng.randint(-1, 1),
                        },
                    )
                else:
                    specs_by_slot[slot] = TransformSpec(
                        idx=slot,
                        kind="synergy",
                        params={
                            "t1": rng.randint(6, 10),
                            "t2": max(2, thresh - 2),
                            "bonus": rng.randint(8, 12),
                            "cost": rng.randint(0, 2),
                            "fallback": rng.randint(1, 2),
                        },
                    )

            # Distractor slots: strong linear greedy traps + (if c_worlds > 1) a focal-world hazard
            for d_i, slot in enumerate(other_slots):
                if c_worlds > 1 and d_i == 0:
                    # Huge bonus on World 1 (y >= 5) but steep penalty on World 2+ (y < 5)!
                    specs_by_slot[slot] = TransformSpec(
                        idx=slot,
                        kind="hazard",
                        params={
                            "thresh": 5,
                            "bonus": rng.randint(14, 18),
                            "penalty": rng.randint(6, 10),
                            "cost": 0,
                        },
                    )
                elif d_i < set_size:
                    # Tempting unary linear boosters that trap greedy search
                    specs_by_slot[slot] = TransformSpec(
                        idx=slot,
                        kind="linear",
                        params={"dx": rng.randint(3, 5), "dy": rng.randint(0, 1)},
                    )
                else:
                    # Mixed background conditional / linear transforms
                    if rng.random() < 0.5:
                        specs_by_slot[slot] = TransformSpec(
                            idx=slot,
                            kind="cond_x",
                            params={
                                "thresh": rng.randint(8, 14),
                                "dx": rng.randint(4, 6),
                                "dy": rng.randint(0, 1),
                                "fallback": rng.randint(1, 2),
                            },
                        )
                    else:
                        specs_by_slot[slot] = TransformSpec(
                            idx=slot,
                            kind="linear",
                            params={"dx": rng.randint(1, 4), "dy": rng.randint(0, 2)},
                        )

            task = cls(
                transforms=[specs_by_slot[s] for s in all_slots],
                set_size=set_size,
                c_depth=c_depth,
                worlds=worlds,
                world_agg=world_agg,
                skin=skin,
                frustration=frustration,
                think_through=think_through,
            )

            ok_greedy = task.exact_stats.greedy_gap >= min_greedy_gap
            ok_focal = (c_worlds == 1) or (task.exact_stats.focal_world_gap >= min_focal_gap)
            if ok_greedy and ok_focal:
                return task

            score_fit = (
                min(task.exact_stats.greedy_gap, min_greedy_gap)
                + (min(task.exact_stats.focal_world_gap, min_focal_gap) if c_worlds > 1 else 0.0)
            )
            if best_fallback is None or score_fit > (
                min(best_fallback.exact_stats.greedy_gap, min_greedy_gap)
                + (min(best_fallback.exact_stats.focal_world_gap, min_focal_gap) if c_worlds > 1 else 0.0)
            ):
                best_fallback = task

        assert best_fallback is not None
        return best_fallback

    def to_prompt(self, tool_offload: bool = False) -> str:
        example = ", ".join(t.name(self.skin) for t in self.transforms[: self.set_size])
        agg_desc = (
            "the MINIMUM (worst-case) final value across all initial inputs"
            if (len(self.worlds) > 1 and self.world_agg == "min")
            else ("the SUM of final values across all initial inputs" if len(self.worlds) > 1 else "the final value")
        )

        if self.skin == "python":
            fn_block = "\n".join(t.to_code("python") for t in self.transforms)
            worlds_str = ", ".join(f"({x}, {y})" for x, y in self.worlds)
            prompt = (
                f"You are given {len(self.transforms)} Python state-transform functions:\n\n"
                f"```python\n{fn_block}\n```\n\n"
                f"Given a chosen subset S of exactly {self.set_size} distinct functions (applied in ascending index order), "
                f"each initial state `(x, y)` is evaluated by running:\n\n"
                f"```python\n"
                f"def evaluate(S, x, y):\n"
                f"    for _ in range({self.c_depth}):\n"
                f"        for fn in sorted(S):\n"
                f"            x, y = fn(x, y)\n"
                f"    return x\n"
                f"```\n\n"
                f"Initial state(s) `(x, y)`: {worlds_str}\n\n"
                f"Goal: Choose exactly {self.set_size} distinct functions to MAXIMIZE {agg_desc}."
            )
        else:
            rxn_block = "\n".join(t.to_code("chemistry") for t in self.transforms)
            cond_lines = "\n".join(
                f"- Condition {i}: initial A = {x}, initial B = {y}"
                for i, (x, y) in enumerate(self.worlds, 1)
            )
            prompt = (
                f"You are designing a chemical synthesis from {len(self.transforms)} candidate reagents. "
                f"Each reagent modifies target compound A and catalyst B:\n\n"
                f"{rxn_block}\n\n"
                f"Protocol: Choose exactly {self.set_size} distinct reagents. In each of {self.c_depth} sequential reaction cycles, "
                f"the chosen reagents react in ascending index order (e.g., R1 before R3 before R5). "
                f"The yield of a condition is the final value of A after all {self.c_depth} cycles.\n\n"
                f"Initial reaction condition(s):\n{cond_lines}\n\n"
                f"Goal: Choose exactly {self.set_size} distinct reagents to MAXIMIZE {agg_desc}."
            )

        if tool_offload:
            prompt += (
                "\n\nYou have access to the `eval_candidate` tool, which computes the exact score of any "
                f"candidate subset of {self.set_size} items. You have a budget of at most 12 tool calls—"
                "analyze the functions strategically to prune poor subsets before calling the tool, "
                f"then end your final line with:\nAnswer: {example}"
            )
        elif self.think_through:
            prompt += (
                "\n\nThink carefully and compute candidate scores, then end your final line with:\n"
                f"Answer: {example}"
            )
        else:
            prompt += (
                "\n\nAnswer immediately without explanation in this exact format:\n"
                f"Answer: {example}"
            )
        return prompt

    def to_record(self, instance_id: str, tool_offload: bool = False) -> Dict[str, object]:
        return {
            "id": instance_id,
            "task_family": "transform_portfolio",
            "question": self.to_prompt(tool_offload=tool_offload),
            "scoring_guide": {
                "task_family": "transform_portfolio",
                "skin": self.skin,
                "num_items": len(self.transforms),
                "set_size": self.set_size,
                "c_depth": self.c_depth,
                "c_worlds": len(self.worlds),
                "world_agg": self.world_agg,
                "frustration": self.frustration,
                "think_through": self.think_through,
                "tool_offload": tool_offload,
                "worlds": [list(w) for w in self.worlds],
                "transforms": [t.to_dict() for t in self.transforms],
                "exact_stats": self.exact_stats.to_dict(),
            },
        }

    @classmethod
    def from_guide(cls, guide: Dict[str, object]) -> "TransformPortfolioTask":
        return cls(
            transforms=[TransformSpec.from_dict(t) for t in guide["transforms"]],
            set_size=int(guide["set_size"]),
            c_depth=int(guide["c_depth"]),
            worlds=[tuple(w) for w in guide["worlds"]],
            world_agg=str(guide.get("world_agg", "min")),
            skin=str(guide.get("skin", "python")),
            frustration=float(guide.get("frustration", 0.0)),
            think_through=bool(guide.get("think_through", True)),
            exact_stats=PortfolioExactStats.from_dict(guide["exact_stats"])
            if "exact_stats" in guide
            else None,
        )


def parse_item_indices(text: str, skin: str, valid_indices: Sequence[int]) -> List[int]:
    """Extract unique valid item indices (f1/f_1 or R1/R_1) in order of appearance."""
    prefix = "f" if skin == "python" else "R"
    valid_set = set(valid_indices)
    found: List[int] = []
    seen = set()
    for m in re.finditer(rf"\b{prefix}_?(\d+)\b", text, flags=re.IGNORECASE):
        idx = int(m.group(1))
        if idx in valid_set and idx not in seen:
            seen.add(idx)
            found.append(idx)
    return found


def eval_candidate_tool(record: Dict[str, object], selected_items: Sequence[object]) -> Dict[str, object]:
    """Exact simulator tool (c -> 1) for Hypothesis H6 Tool-Offload intervention."""
    task = TransformPortfolioTask.from_guide(record["scoring_guide"])
    valid_indices = [t.idx for t in task.transforms]
    raw_str = ", ".join(str(x) for x in selected_items)
    indices = parse_item_indices(raw_str, task.skin, valid_indices)
    # Also accept plain integers if the model passes [1, 3, 5]
    if not indices:
        for x in selected_items:
            try:
                ix = int(x)
                if ix in task.by_idx and ix not in indices:
                    indices.append(ix)
            except (TypeError, ValueError):
                pass
    if len(indices) != task.set_size:
        return {
            "error": f"Expected exactly {task.set_size} distinct valid items, got {len(indices)}.",
            "valid": False,
        }
    per_w = task.evaluate_per_world(indices)
    total = task.score_indices(indices)
    names = [task.by_idx[i].name(task.skin) for i in sorted(indices)]
    return {
        "valid": True,
        "selected": names,
        "per_world_scores": per_w,
        "score": total,
    }


def score_transform_portfolio_response(
    record: Dict[str, object], response_text: str
) -> Dict[str, object]:
    text = str(response_text or "")
    matches = re.findall(r"Answer:\s*([^\n]+)", text, flags=re.IGNORECASE)
    extracted = matches[-1].strip() if matches else (
        [l.strip() for l in text.split("\n") if l.strip()][-1] if text.strip() else ""
    )
    extracted = re.sub(r"\s*Done\.?\s*$", "", extracted, flags=re.IGNORECASE).strip()

    task = TransformPortfolioTask.from_guide(record["scoring_guide"])
    valid_indices = [t.idx for t in task.transforms]
    chosen = parse_item_indices(extracted, task.skin, valid_indices)[: task.set_size]
    valid_sel = len(chosen) == task.set_size
    score = task.score_indices(chosen) if valid_sel else 0.0

    st = task.exact_stats
    denom_opt = st.opt_score - st.mean_score
    rho_opt = (score - st.mean_score) / denom_opt if denom_opt > 0 else float(valid_sel and score >= st.opt_score)
    if st.greedy_gap > 0:
        rho_greedy = (score - st.seq_greedy_score) / st.greedy_gap
    else:
        rho_greedy = 1.0 if (valid_sel and score >= st.opt_score) else rho_opt

    exact_opt = valid_sel and score >= st.opt_score
    chosen_set = set(chosen)
    if exact_opt:
        error_mode = "correct"
    elif not valid_sel:
        error_mode = "incoherent"
    elif len(task.worlds) > 1 and st.focal_world_gap > 0 and chosen_set == set(st.focal_world_opt_indices):
        error_mode = "focal_world_collapse"
    elif chosen_set == set(st.seq_greedy_indices) or chosen_set == set(st.unary_greedy_indices):
        error_mode = "greedy_collapse"
    else:
        error_mode = "suboptimal_selection"

    return {
        "score": score,
        "rho_greedy": rho_greedy,
        "rho_opt": rho_opt,
        "exact_optimal": float(exact_opt),
        "beats_greedy": float(valid_sel and score > st.seq_greedy_score),
        "valid_selection": float(valid_sel),
        "exact_percentile": task.exact_percentile(score) if valid_sel else 0.0,
        "greedy_gap": st.greedy_gap,
        "focal_world_gap": st.focal_world_gap,
        "chosen_indices": sorted(chosen),
        "error_mode": error_mode,
        "len_response": len(text),
    }
