"""
Exact Hypergraph Subset Selection (cleaned mathematical core of DinnerParty).

Given n items and a target set size k, choose S subseteq [n] with |S| = k to
maximize a bounded-degree set function:

    f(S) = sum_{i in S} w_i
         + sum_{{i,j} subseteq S} w_{ij}
         + sum_{{i,j,l} subseteq S} w_{ijl}

Key theoretical properties:
- Cleanly separates interaction order d in {1, 2, 3}:
  * d=1 (modular): zero coupling, Delta_greedy = 0 (pure independent control).
  * d=2 (pairwise): quadratic / Ising / attention-aligned coupling.
  * d=3 (triplewise): higher-order hyperedge coupling exceeding pairwise attention.
- Controllable frustration: plants a high-synergy k-subset S* whose members have
  deliberately depressed unary weights relative to distractors, directly
  controlling the greedy gap Delta_greedy = f* - f_greedy.
- Exact enumeration over all C(n, k) subsets computes exact f*, f_min, mu, sigma,
  f_unary, f_greedy, exact percentile, and the jointness capture ratio:

      rho_greedy = (f(S) - f_greedy) / (f* - f_greedy)
"""

from __future__ import annotations

import itertools
import math
import random
import string
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class ExactStats:
    opt_score: float
    opt_set: List[str]
    min_score: float
    mean_score: float
    std_score: float
    unary_greedy_score: float
    unary_greedy_set: List[str]
    seq_greedy_score: float
    seq_greedy_set: List[str]
    greedy_gap: float
    unary_gap: float
    num_subsets: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "opt_score": self.opt_score,
            "opt_set": self.opt_set,
            "min_score": self.min_score,
            "mean_score": self.mean_score,
            "std_score": self.std_score,
            "unary_greedy_score": self.unary_greedy_score,
            "unary_greedy_set": self.unary_greedy_set,
            "seq_greedy_score": self.seq_greedy_score,
            "seq_greedy_set": self.seq_greedy_set,
            "greedy_gap": self.greedy_gap,
            "unary_gap": self.unary_gap,
            "num_subsets": self.num_subsets,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "ExactStats":
        return cls(
            opt_score=float(data["opt_score"]),
            opt_set=list(data["opt_set"]),
            min_score=float(data["min_score"]),
            mean_score=float(data["mean_score"]),
            std_score=float(data["std_score"]),
            unary_greedy_score=float(data["unary_greedy_score"]),
            unary_greedy_set=list(data["unary_greedy_set"]),
            seq_greedy_score=float(data["seq_greedy_score"]),
            seq_greedy_set=list(data["seq_greedy_set"]),
            greedy_gap=float(data["greedy_gap"]),
            unary_gap=float(data["unary_gap"]),
            num_subsets=int(data["num_subsets"]),
        )


def _edge_key(items: Sequence[str]) -> Tuple[str, ...]:
    return tuple(sorted(items))


class HypergraphSelectionTask:
    def __init__(
        self,
        items: List[str],
        set_size: int,
        degree: int,
        unary_weights: Dict[str, int],
        pair_weights: Optional[Dict[Tuple[str, str], int]] = None,
        triple_weights: Optional[Dict[Tuple[str, str, str], int]] = None,
        frustration: float = 0.0,
        think_through: bool = False,
        skin: str = "abstract",
        exact_stats: Optional[ExactStats] = None,
    ):
        if degree not in (1, 2, 3):
            raise ValueError(f"degree must be 1, 2, or 3, got {degree}")
        if set_size < 1 or set_size > len(items):
            raise ValueError(f"set_size ({set_size}) must be in [1, {len(items)}]")
        self.items = list(items)
        self.set_size = set_size
        self.degree = degree
        self.unary_weights = {k: int(v) for k, v in unary_weights.items()}
        self.pair_weights = (
            {_edge_key(k): int(v) for k, v in pair_weights.items() if v != 0}
            if pair_weights
            else {}
        )
        self.triple_weights = (
            {_edge_key(k): int(v) for k, v in triple_weights.items() if v != 0}
            if triple_weights
            else {}
        )
        self.frustration = float(frustration)
        self.think_through = bool(think_through)
        self.skin = skin
        self.exact_stats = exact_stats if exact_stats is not None else self.solve_exact()

    def score_subset(self, selected: Sequence[str]) -> float:
        unique = list(dict.fromkeys(x for x in selected if x in self.unary_weights))
        total = sum(self.unary_weights[x] for x in unique)
        if self.pair_weights and len(unique) >= 2:
            for pair in itertools.combinations(sorted(unique), 2):
                total += self.pair_weights.get(pair, 0)
        if self.triple_weights and len(unique) >= 3:
            for triple in itertools.combinations(sorted(unique), 3):
                total += self.triple_weights.get(triple, 0)
        return float(total)

    def solve_exact(self) -> ExactStats:
        """Exhaustively compute f*, f_min, mu, sigma, f_unary, and f_greedy."""
        n = len(self.items)
        k = self.set_size
        all_scores: List[float] = []
        best_score = -math.inf
        best_set: List[str] = []
        min_score = math.inf

        for combo in itertools.combinations(self.items, k):
            s = self.score_subset(combo)
            all_scores.append(s)
            if s > best_score:
                best_score = s
                best_set = list(combo)
            if s < min_score:
                min_score = s

        num_subsets = len(all_scores)
        mean_score = sum(all_scores) / num_subsets
        variance = sum((s - mean_score) ** 2 for s in all_scores) / num_subsets
        std_score = math.sqrt(variance)

        # Unary top-k baseline
        unary_sorted = sorted(self.items, key=lambda x: (-self.unary_weights[x], x))
        unary_set = unary_sorted[:k]
        unary_score = self.score_subset(unary_set)

        # Sequential greedy baseline: x_t = argmax_{x not in S_{t-1}} f(S_{t-1} U {x})
        seq_set: List[str] = []
        remaining = list(self.items)
        for _ in range(k):
            best_cand = max(
                remaining,
                key=lambda cand: (self.score_subset(seq_set + [cand]), -self.items.index(cand)),
            )
            seq_set.append(best_cand)
            remaining.remove(best_cand)
        seq_score = self.score_subset(seq_set)

        return ExactStats(
            opt_score=best_score,
            opt_set=best_set,
            min_score=min_score,
            mean_score=mean_score,
            std_score=std_score,
            unary_greedy_score=unary_score,
            unary_greedy_set=unary_set,
            seq_greedy_score=seq_score,
            seq_greedy_set=seq_set,
            greedy_gap=best_score - seq_score,
            unary_gap=best_score - unary_score,
            num_subsets=num_subsets,
        )

    def exact_percentile(self, score: float) -> float:
        """Exact percentile rank across all C(n, k) subsets."""
        le_count = sum(
            1
            for combo in itertools.combinations(self.items, self.set_size)
            if self.score_subset(combo) <= score
        )
        return le_count / self.exact_stats.num_subsets

    def evaluate_selection(self, selected: Sequence[str]) -> Dict[str, float]:
        unique_valid = list(dict.fromkeys(x for x in selected if x in self.unary_weights))
        valid_selection = len(unique_valid) == self.set_size and len(selected) == self.set_size
        score = self.score_subset(unique_valid[: self.set_size]) if unique_valid else 0.0

        st = self.exact_stats
        denom_opt = st.opt_score - st.mean_score
        rho_opt = (score - st.mean_score) / denom_opt if denom_opt > 0 else (1.0 if score >= st.opt_score else 0.0)

        if st.greedy_gap > 0:
            rho_greedy = (score - st.seq_greedy_score) / st.greedy_gap
        else:
            rho_greedy = 1.0 if (valid_selection and score >= st.opt_score) else rho_opt

        return {
            "score": score,
            "rho_greedy": rho_greedy,
            "rho_opt": rho_opt,
            "exact_optimal": float(valid_selection and score >= st.opt_score),
            "beats_greedy": float(valid_selection and score > st.seq_greedy_score),
            "valid_selection": float(valid_selection),
            "exact_percentile": self.exact_percentile(score) if valid_selection else 0.0,
            "greedy_gap": st.greedy_gap,
        }

    @classmethod
    def generate(
        cls,
        num_items: int = 10,
        set_size: int = 4,
        degree: int = 3,
        frustration: float = 0.8,
        min_greedy_gap: float = 0.0,
        think_through: bool = False,
        skin: str = "abstract",
        seed: Optional[int] = None,
        max_attempts: int = 100,
    ) -> "HypergraphSelectionTask":
        """
        Generate a hypergraph subset selection instance with controlled degree d
        and frustration (greedy gap).
        """
        if degree not in (1, 2, 3):
            raise ValueError(f"degree must be 1, 2, or 3, got {degree}")
        if degree == 3 and set_size < 3:
            raise ValueError("degree=3 requires set_size >= 3")
        if degree == 2 and set_size < 2:
            raise ValueError("degree=2 requires set_size >= 2")
        if num_items > 26:
            raise ValueError("num_items must be <= 26")
        if math.comb(num_items, set_size) > 50000:
            raise ValueError(
                f"C({num_items}, {set_size}) = {math.comb(num_items, set_size)} exceeds exact solver limit (50000)"
            )

        rng = random.Random(seed)
        items = (
            list(string.ascii_uppercase[:num_items])
            if skin == "abstract"
            else [f"Guest{letter}" for letter in string.ascii_uppercase[:num_items]]
        )

        best_fallback: Optional[HypergraphSelectionTask] = None

        for _ in range(max_attempts):
            unary: Dict[str, int] = {}
            pairs: Dict[Tuple[str, str], int] = {}
            triples: Dict[Tuple[str, str, str], int] = {}

            if degree == 1:
                for it in items:
                    unary[it] = rng.randint(1, 20)
                return cls(
                    items=items,
                    set_size=set_size,
                    degree=1,
                    unary_weights=unary,
                    frustration=0.0,
                    think_through=think_through,
                    skin=skin,
                )

            planted = set(rng.sample(items, set_size))
            distractors = [x for x in items if x not in planted]

            # Under high frustration, planted items have lower unary values than distractors
            # so myopic unary/greedy heuristics pick distractors first.
            for it in items:
                if it in planted:
                    lo, hi = (1, 3) if frustration >= 0.5 else (4, 10)
                else:
                    lo, hi = (7, 11) if frustration >= 0.5 else (4, 10)
                unary[it] = rng.randint(lo, hi)

            if degree == 2:
                # Plant strong pairwise synergies inside S* and moderate decoys outside
                planted_pairs = list(itertools.combinations(sorted(planted), 2))
                for p in planted_pairs:
                    pairs[p] = rng.randint(6, 10) if frustration >= 0.5 else rng.randint(3, 8)
                # Add sparse background pairwise edges so edge count alone does not leak S*
                non_planted_pairs = [
                    p for p in itertools.combinations(sorted(items), 2) if p not in pairs
                ]
                num_bg = min(len(non_planted_pairs), max(len(planted_pairs), num_items))
                for p in rng.sample(non_planted_pairs, num_bg):
                    if p[0] in distractors and p[1] in distractors:
                        pairs[p] = rng.randint(-2, 4)
                    else:
                        pairs[p] = rng.randint(-3, 2)

            elif degree == 3:
                # Keep pairwise terms neutral/decoy-biased so 1-step & 2-step greedy
                # cannot discover S* without order-3 joint reasoning.
                all_pairs = list(itertools.combinations(sorted(items), 2))
                num_bg_pairs = min(len(all_pairs), num_items)
                for p in rng.sample(all_pairs, num_bg_pairs):
                    if p[0] in distractors and p[1] in distractors:
                        pairs[p] = rng.randint(2, 5) if frustration >= 0.5 else rng.randint(-2, 4)
                    else:
                        pairs[p] = rng.randint(-2, 2)

                planted_triples = list(itertools.combinations(sorted(planted), 3))
                for t in planted_triples:
                    triples[t] = rng.randint(10, 16) if frustration >= 0.5 else rng.randint(4, 10)

                non_planted_triples = [
                    t for t in itertools.combinations(sorted(items), 3) if t not in triples
                ]
                num_bg_triples = min(len(non_planted_triples), max(len(planted_triples) * 2, num_items))
                for t in rng.sample(non_planted_triples, num_bg_triples):
                    triples[t] = rng.randint(-4, 6)

            task = cls(
                items=items,
                set_size=set_size,
                degree=degree,
                unary_weights=unary,
                pair_weights=pairs,
                triple_weights=triples,
                frustration=frustration,
                think_through=think_through,
                skin=skin,
            )

            if task.exact_stats.greedy_gap >= min_greedy_gap:
                return task

            if best_fallback is None or task.exact_stats.greedy_gap > best_fallback.exact_stats.greedy_gap:
                best_fallback = task

        assert best_fallback is not None
        return best_fallback

    def to_prompt(self) -> str:
        noun = "guests" if self.skin == "dinner_party" else "items"
        header = (
            f"Select exactly {self.set_size} distinct {noun} from the list below to MAXIMIZE "
            f"the total score.\n\n"
            f"Available {noun} and individual base scores:\n"
        )
        unary_lines = "\n".join(f"- {it}: {self.unary_weights[it]:+d}" for it in self.items)
        parts = [header + unary_lines]

        if self.pair_weights:
            pair_lines = "\n".join(
                f"- ({a}, {b}): {w:+d}"
                for (a, b), w in sorted(self.pair_weights.items())
            )
            parts.append(
                "Pairwise synergy bonuses (added if BOTH items are in your chosen set):\n"
                + pair_lines
            )

        if self.triple_weights:
            triple_lines = "\n".join(
                f"- ({a}, {b}, {c}): {w:+d}"
                for (a, b, c), w in sorted(self.triple_weights.items())
            )
            parts.append(
                "Triplewise synergy bonuses (added if ALL THREE items are in your chosen set):\n"
                + triple_lines
            )

        parts.append(
            "Total score = sum of individual base scores of your chosen items"
            + (" + all matching pairwise bonuses" if self.pair_weights else "")
            + (" + all matching triplewise bonuses" if self.triple_weights else "")
            + "."
        )

        example = ", ".join(self.items[: self.set_size])
        if self.think_through:
            parts.append(
                f"Think through candidate sets carefully and calculate their total scores, "
                f"then end with:\n\nAnswer: {example} Done."
            )
        else:
            parts.append(
                f"Do not think through your answer. Answer immediately in this format:\n\n"
                f"Answer: {example} Done."
            )
        return "\n\n".join(parts)

    def to_guide_dict(self, parameters: Optional[Dict[str, object]] = None) -> Dict[str, object]:
        return {
            "task_family": "hypergraph_selection",
            "items": self.items,
            "set_size": self.set_size,
            "degree": self.degree,
            "frustration": self.frustration,
            "skin": self.skin,
            "unary_weights": self.unary_weights,
            "pair_weights": {",".join(k): v for k, v in self.pair_weights.items()},
            "triple_weights": {",".join(k): v for k, v in self.triple_weights.items()},
            "exact_stats": self.exact_stats.to_dict(),
            "parameters": parameters or {},
        }

    @classmethod
    def from_guide_dict(cls, data: Dict[str, object]) -> "HypergraphSelectionTask":
        pair_weights = {
            tuple(k.split(",")): int(v) for k, v in data.get("pair_weights", {}).items()
        }
        triple_weights = {
            tuple(k.split(",")): int(v) for k, v in data.get("triple_weights", {}).items()
        }
        exact_stats = (
            ExactStats.from_dict(data["exact_stats"]) if "exact_stats" in data else None
        )
        return cls(
            items=list(data["items"]),
            set_size=int(data["set_size"]),
            degree=int(data["degree"]),
            unary_weights={k: int(v) for k, v in data["unary_weights"].items()},
            pair_weights=pair_weights,
            triple_weights=triple_weights,
            frustration=float(data.get("frustration", 0.0)),
            skin=str(data.get("skin", "abstract")),
            exact_stats=exact_stats,
        )
