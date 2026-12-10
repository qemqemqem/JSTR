"""
Static Hypergraph Subset Selection (c_depth=1 boundary slice of Organism 4).

Bounded-degree d in {1, 2, 3} set-function maximization with exact exhaustive
f*, f_greedy, greedy_gap Delta_greedy, and jointness capture ratio rho_greedy.
"""

from __future__ import annotations

import itertools
import math
import random
import re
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
        return self.__dict__.copy()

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
        think_through: bool = True,
        exact_stats: Optional[ExactStats] = None,
    ):
        if degree not in (1, 2, 3):
            raise ValueError(f"degree must be 1, 2, or 3, got {degree}")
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
        all_scores: List[float] = []
        best_score = -math.inf
        best_set: List[str] = []
        min_score = math.inf
        for combo in itertools.combinations(self.items, self.set_size):
            s = self.score_subset(combo)
            all_scores.append(s)
            if s > best_score:
                best_score = s
                best_set = list(combo)
            if s < min_score:
                min_score = s
        n_sub = len(all_scores)
        mean_s = sum(all_scores) / n_sub
        std_s = math.sqrt(sum((s - mean_s) ** 2 for s in all_scores) / n_sub)

        unary_set = sorted(self.items, key=lambda x: (-self.unary_weights[x], x))[: self.set_size]
        unary_score = self.score_subset(unary_set)

        seq_set: List[str] = []
        remaining = list(self.items)
        for _ in range(self.set_size):
            best_c = max(remaining, key=lambda c: (self.score_subset(seq_set + [c]), -self.items.index(c)))
            seq_set.append(best_c)
            remaining.remove(best_c)
        seq_score = self.score_subset(seq_set)

        return ExactStats(
            opt_score=best_score,
            opt_set=best_set,
            min_score=min_score,
            mean_score=mean_s,
            std_score=std_s,
            unary_greedy_score=unary_score,
            unary_greedy_set=unary_set,
            seq_greedy_score=seq_score,
            seq_greedy_set=seq_set,
            greedy_gap=best_score - seq_score,
            unary_gap=best_score - unary_score,
            num_subsets=n_sub,
        )

    def exact_percentile(self, score: float) -> float:
        le = sum(1 for c in itertools.combinations(self.items, self.set_size) if self.score_subset(c) <= score)
        return le / self.exact_stats.num_subsets

    def evaluate_selection(self, selected: Sequence[str]) -> Dict[str, object]:
        unique_valid = list(dict.fromkeys(x for x in selected if x in self.unary_weights))
        valid = len(unique_valid) == self.set_size and len(selected) == self.set_size
        score = self.score_subset(unique_valid[: self.set_size]) if unique_valid else 0.0
        st = self.exact_stats
        denom_opt = st.opt_score - st.mean_score
        rho_opt = (score - st.mean_score) / denom_opt if denom_opt > 0 else float(score >= st.opt_score)
        if st.greedy_gap > 0:
            rho_greedy = (score - st.seq_greedy_score) / st.greedy_gap
        else:
            rho_greedy = 1.0 if (valid and score >= st.opt_score) else rho_opt

        exact_opt = valid and score >= st.opt_score
        if exact_opt:
            error_mode = "correct"
        elif not valid:
            error_mode = "incoherent"
        elif set(unique_valid) == set(st.seq_greedy_set) or set(unique_valid) == set(st.unary_greedy_set):
            error_mode = "greedy_collapse"
        else:
            error_mode = "suboptimal_selection"

        return {
            "score": score,
            "rho_greedy": rho_greedy,
            "rho_opt": rho_opt,
            "exact_optimal": float(exact_opt),
            "beats_greedy": float(valid and score > st.seq_greedy_score),
            "valid_selection": float(valid),
            "exact_percentile": self.exact_percentile(score) if valid else 0.0,
            "greedy_gap": st.greedy_gap,
            "error_mode": error_mode,
        }

    @classmethod
    def generate(
        cls,
        num_items: int = 10,
        set_size: int = 4,
        degree: int = 3,
        frustration: float = 0.8,
        min_greedy_gap: float = 2.0,
        think_through: bool = True,
        seed: Optional[int] = None,
        max_attempts: int = 100,
    ) -> "HypergraphSelectionTask":
        rng = random.Random(seed)
        items = list(string.ascii_uppercase[:num_items])
        best_fallback: Optional[HypergraphSelectionTask] = None

        for _ in range(max_attempts):
            unary: Dict[str, int] = {}
            pairs: Dict[Tuple[str, str], int] = {}
            triples: Dict[Tuple[str, str, str], int] = {}

            if degree == 1:
                for it in items:
                    unary[it] = rng.randint(1, 20)
                return cls(items, set_size, 1, unary, frustration=0.0, think_through=think_through)

            planted = set(rng.sample(items, set_size))
            distractors = [x for x in items if x not in planted]
            for it in items:
                lo, hi = ((1, 3) if it in planted else (7, 11)) if frustration >= 0.5 else (4, 10)
                unary[it] = rng.randint(lo, hi)

            if degree == 2:
                planted_pairs = list(itertools.combinations(sorted(planted), 2))
                for p in planted_pairs:
                    pairs[p] = rng.randint(6, 10) if frustration >= 0.5 else rng.randint(3, 8)
                other_pairs = [p for p in itertools.combinations(sorted(items), 2) if p not in pairs]
                for p in rng.sample(other_pairs, min(len(other_pairs), max(len(planted_pairs), num_items))):
                    pairs[p] = rng.randint(-2, 4) if (p[0] in distractors and p[1] in distractors) else rng.randint(-3, 2)
            else:
                all_pairs = list(itertools.combinations(sorted(items), 2))
                for p in rng.sample(all_pairs, min(len(all_pairs), num_items)):
                    if p[0] in distractors and p[1] in distractors and frustration >= 0.5:
                        pairs[p] = rng.randint(2, 5)
                    else:
                        pairs[p] = rng.randint(-2, 2)
                planted_triples = list(itertools.combinations(sorted(planted), 3))
                for t in planted_triples:
                    triples[t] = rng.randint(10, 16) if frustration >= 0.5 else rng.randint(4, 10)
                other_triples = [t for t in itertools.combinations(sorted(items), 3) if t not in triples]
                for t in rng.sample(other_triples, min(len(other_triples), max(len(planted_triples) * 2, num_items))):
                    triples[t] = rng.randint(-4, 6)

            task = cls(items, set_size, degree, unary, pairs, triples, frustration=frustration, think_through=think_through)
            if task.exact_stats.greedy_gap >= min_greedy_gap:
                return task
            if best_fallback is None or task.exact_stats.greedy_gap > best_fallback.exact_stats.greedy_gap:
                best_fallback = task

        assert best_fallback is not None
        return best_fallback

    def to_prompt(self) -> str:
        parts = [
            f"Select exactly {self.set_size} distinct items from the list below to MAXIMIZE the total score.\n\n"
            "Individual base scores:\n" + "\n".join(f"- {it}: {self.unary_weights[it]:+d}" for it in self.items)
        ]
        if self.pair_weights:
            parts.append(
                "Pairwise synergy bonuses (added if BOTH items are selected):\n"
                + "\n".join(f"- ({a}, {b}): {w:+d}" for (a, b), w in sorted(self.pair_weights.items()))
            )
        if self.triple_weights:
            parts.append(
                "Triplewise synergy bonuses (added if ALL THREE items are selected):\n"
                + "\n".join(f"- ({a}, {b}, {c}): {w:+d}" for (a, b, c), w in sorted(self.triple_weights.items()))
            )
        example = ", ".join(self.items[: self.set_size])
        if self.think_through:
            parts.append(f"Think carefully and compute candidate totals, then end your final line with:\nAnswer: {example}")
        else:
            parts.append(f"Answer immediately without explanation in this exact format:\nAnswer: {example}")
        return "\n\n".join(parts)

    def to_record(self, instance_id: str) -> Dict[str, object]:
        return {
            "id": instance_id,
            "task_family": "hypergraph_selection",
            "question": self.to_prompt(),
            "scoring_guide": {
                "task_family": "hypergraph_selection",
                "items": self.items,
                "set_size": self.set_size,
                "degree": self.degree,
                "frustration": self.frustration,
                "think_through": self.think_through,
                "unary_weights": self.unary_weights,
                "pair_weights": {",".join(k): v for k, v in self.pair_weights.items()},
                "triple_weights": {",".join(k): v for k, v in self.triple_weights.items()},
                "exact_stats": self.exact_stats.to_dict(),
            },
        }

    @classmethod
    def from_guide(cls, guide: Dict[str, object]) -> "HypergraphSelectionTask":
        return cls(
            items=list(guide["items"]),
            set_size=int(guide["set_size"]),
            degree=int(guide["degree"]),
            unary_weights={k: int(v) for k, v in guide["unary_weights"].items()},
            pair_weights={tuple(k.split(",")): int(v) for k, v in guide.get("pair_weights", {}).items()},
            triple_weights={tuple(k.split(",")): int(v) for k, v in guide.get("triple_weights", {}).items()},
            frustration=float(guide.get("frustration", 0.0)),
            think_through=bool(guide.get("think_through", True)),
            exact_stats=ExactStats.from_dict(guide["exact_stats"]) if "exact_stats" in guide else None,
        )


def score_hypergraph_response(record: Dict[str, object], response_text: str) -> Dict[str, object]:
    text = str(response_text or "")
    matches = re.findall(r"Answer:\s*([^\n]+)", text, flags=re.IGNORECASE)
    extracted = matches[-1].strip() if matches else (
        [l.strip() for l in text.split("\n") if l.strip()][-1] if text.strip() else ""
    )
    extracted = re.sub(r"\s*Done\.?\s*$", "", extracted, flags=re.IGNORECASE).strip()

    task = HypergraphSelectionTask.from_guide(record["scoring_guide"])
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(it) for it in sorted(task.items, key=len, reverse=True)) + r")\b")
    seen = set()
    selected = []
    for tok in pattern.findall(extracted):
        if tok not in seen:
            seen.add(tok)
            selected.append(tok)
    res = task.evaluate_selection(selected[: task.set_size])
    res["len_response"] = len(text)
    return res
