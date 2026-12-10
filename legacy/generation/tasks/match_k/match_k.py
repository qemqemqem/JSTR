"""
Generalized Match-k over F_q^m (flagship joint-selection benchmark).

Unifies the classic card game of Set (k=3, q=3, m=4) with the Match-k family
from transformer circuit complexity (Sanford, Hsu, & Telgarsky, 2023):
given n distinct vectors in F_q^m, find the unique k distinct vectors whose
coordinate-wise sum is 0 (mod q).

Key theoretical axes:
- Interaction order k in {2, 3, 4, 5}: k=2 is attention-native pairwise matching;
  k>=3 requires higher-order joint selection with zero marginal signal for any
  subset of size < k.
- Board size n: scales the combinatorial width / attention capacity bottleneck.
- Planted near-sets (num_near_sets): injects decoys satisfying m-1 of m
  coordinates with (k-1) cards of the solution, creating controlled local-optimum
  frustration.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

SET_COLORS = ("R", "G", "P")
SET_SHAPES = ("O", "S", "D")
SET_NUMBERS = ("1", "2", "3")
SET_SHADINGS = ("S", "H", "O")
SET_ALPHABETS = (SET_COLORS, SET_SHAPES, SET_NUMBERS, SET_SHADINGS)


def _vec_add(a: Tuple[int, ...], b: Tuple[int, ...], modulus: int) -> Tuple[int, ...]:
    return tuple((x + y) % modulus for x, y in zip(a, b))


def _vec_neg(a: Tuple[int, ...], modulus: int) -> Tuple[int, ...]:
    return tuple((-x) % modulus for x in a)


def _vec_sum(vecs: Sequence[Tuple[int, ...]], modulus: int) -> Tuple[int, ...]:
    dim = len(vecs[0])
    return tuple(sum(v[j] for v in vecs) % modulus for j in range(dim))


@dataclass(frozen=True)
class MatchKCard:
    """A card / vector in F_q^m."""

    coords: Tuple[int, ...]
    modulus: int = 3

    def __post_init__(self):
        if self.modulus < 2:
            raise ValueError(f"modulus must be >= 2, got {self.modulus}")
        if not self.coords:
            raise ValueError("coords must be non-empty")
        for v in self.coords:
            if not isinstance(v, int) or not (0 <= v < self.modulus):
                raise ValueError(f"Coordinate {v!r} out of range [0, {self.modulus})")

    @property
    def dim(self) -> int:
        return len(self.coords)

    def to_code(self, style: str = "vector") -> str:
        if style == "set":
            if self.modulus != 3 or self.dim != 4:
                raise ValueError("style='set' requires modulus=3 and dim=4")
            return "-".join(SET_ALPHABETS[j][self.coords[j]] for j in range(4))
        return "-".join(str(v) for v in self.coords)

    @classmethod
    def from_code(cls, code: str, modulus: int = 3, dim: int = 4, style: str = "vector") -> "MatchKCard":
        parts = code.strip().rstrip(".").split("-")
        if len(parts) != dim:
            raise ValueError(f"Expected {dim} coordinates in {code!r}, got {len(parts)}")
        if style == "set":
            if modulus != 3 or dim != 4:
                raise ValueError("style='set' requires modulus=3 and dim=4")
            coords = []
            for j, token in enumerate(parts):
                if token not in SET_ALPHABETS[j]:
                    raise ValueError(f"Invalid Set token {token!r} at position {j} in {code!r}")
                coords.append(SET_ALPHABETS[j].index(token))
            return cls(tuple(coords), modulus=3)
        coords = tuple(int(p) for p in parts)
        return cls(coords, modulus=modulus)

    def to_dict(self) -> Dict[str, object]:
        return {"coords": list(self.coords), "modulus": self.modulus}

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "MatchKCard":
        return cls(coords=tuple(int(x) for x in data["coords"]), modulus=int(data["modulus"]))


class MatchKGame:
    """A Match-k board over F_q^m with exactly one valid k-tuple."""

    def __init__(
        self,
        board: List[MatchKCard],
        valid_match: List[MatchKCard],
        k: int = 3,
        modulus: int = 3,
        dim: int = 4,
        num_near_sets: int = 0,
        think_through: bool = False,
        style: str = "vector",
    ):
        if style == "set" and (k != 3 or modulus != 3 or dim != 4):
            raise ValueError("style='set' is only valid when k=3, modulus=3, dim=4")
        self.board = board
        self.valid_match = valid_match
        self.k = k
        self.modulus = modulus
        self.dim = dim
        self.num_near_sets = num_near_sets
        self.think_through = think_through
        self.style = style

    @staticmethod
    def is_valid_match(cards: Sequence[MatchKCard], k: int, modulus: int, dim: int) -> bool:
        """Return True iff cards are k distinct vectors in F_q^m summing to 0 (mod q)."""
        if len(cards) != k:
            return False
        if len(set(cards)) != k:
            return False
        for card in cards:
            if card.modulus != modulus or card.dim != dim:
                return False
        return all(sum(card.coords[j] for card in cards) % modulus == 0 for j in range(dim))

    @staticmethod
    def is_near_set(cards: Sequence[MatchKCard], k: int, modulus: int, dim: int) -> bool:
        """Return True iff cards are k distinct vectors failing on exactly 1 of m coordinates."""
        if len(cards) != k or len(set(cards)) != k:
            return False
        for card in cards:
            if card.modulus != modulus or card.dim != dim:
                return False
        nonzero_coords = sum(
            1 for j in range(dim) if sum(card.coords[j] for card in cards) % modulus != 0
        )
        return nonzero_coords == 1

    @classmethod
    def find_all_matches(
        cls, board: Sequence[MatchKCard], k: int, modulus: int, dim: int
    ) -> List[List[MatchKCard]]:
        """Exhaustively find all valid k-tuples on the board."""
        matches: List[List[MatchKCard]] = []
        for combo in itertools.combinations(board, k):
            if cls.is_valid_match(combo, k=k, modulus=modulus, dim=dim):
                matches.append(list(combo))
        return matches

    @classmethod
    def count_near_sets(
        cls, board: Sequence[MatchKCard], k: int, modulus: int, dim: int
    ) -> int:
        """Count distinct k-tuples on the board that satisfy exactly m-1 of m coordinates."""
        return sum(
            1
            for combo in itertools.combinations(board, k)
            if cls.is_near_set(combo, k=k, modulus=modulus, dim=dim)
        )

    @classmethod
    def generate(
        cls,
        k: int = 3,
        board_size: int = 12,
        dim: int = 4,
        modulus: int = 3,
        num_near_sets: int = 0,
        think_through: bool = False,
        style: str = "vector",
        seed: Optional[int] = None,
        max_attempts: int = 200,
    ) -> "MatchKGame":
        """
        Constructively generate a Match-k board over F_q^m with:
        1. Exactly one valid k-tuple summing to 0 (mod q), and
        2. At least `num_near_sets` planted decoy cards forming (m-1)/m near-sets
           with (k-1)-subsets of the planted solution.
        """
        if k < 2:
            raise ValueError(f"k must be >= 2, got {k}")
        if k == 2 and modulus < 3:
            raise ValueError("k=2 requires modulus >= 3 so distinct vectors can sum to 0 (mod q)")
        if board_size < k:
            raise ValueError(f"board_size ({board_size}) must be >= k ({k})")
        if num_near_sets < 0 or num_near_sets > board_size - k:
            raise ValueError(f"num_near_sets ({num_near_sets}) must be in [0, board_size - k]")
        if style == "set" and (k != 3 or modulus != 3 or dim != 4):
            raise ValueError("style='set' requires k=3, modulus=3, dim=4")

        rng = random.Random(seed)
        space_size = modulus ** dim
        if board_size > space_size:
            raise ValueError(f"board_size ({board_size}) exceeds |F_q^m| = {space_size}")

        for _ in range(max_attempts):
            # 1. Plant a valid k-tuple of distinct vectors summing to 0 (mod q)
            planted: List[Tuple[int, ...]] = []
            planted_set: Set[Tuple[int, ...]] = set()
            for _sample_try in range(100):
                prefix: List[Tuple[int, ...]] = []
                prefix_set: Set[Tuple[int, ...]] = set()
                while len(prefix) < k - 1:
                    vec = tuple(rng.randrange(modulus) for _ in range(dim))
                    if vec not in prefix_set:
                        prefix.append(vec)
                        prefix_set.add(vec)
                closing = _vec_neg(_vec_sum(prefix, modulus), modulus)
                if closing not in prefix_set:
                    planted = prefix + [closing]
                    planted_set = set(planted)
                    break
            if not planted:
                continue

            # Track exact sums of r-subsets of current board (for r = 1 .. k-1).
            # A new card c introduces a new valid k-tuple iff -c in subset_sums[k-1].
            board_vecs: List[Tuple[int, ...]] = []
            board_set: Set[Tuple[int, ...]] = set()
            subset_sums: Dict[int, Set[Tuple[int, ...]]] = {r: set() for r in range(1, k)}

            def add_card(vec: Tuple[int, ...]) -> None:
                for r in range(k - 1, 1, -1):
                    subset_sums[r].update(_vec_add(s, vec, modulus) for s in subset_sums[r - 1])
                subset_sums[1].add(vec)
                board_vecs.append(vec)
                board_set.add(vec)

            for vec in planted:
                add_card(vec)

            # 2. Plant near-set decoys against (k-1)-subsets of the planted solution
            planted_decoys = 0
            if num_near_sets > 0:
                candidate_decoys: List[Tuple[int, ...]] = []
                for sub in itertools.combinations(planted, k - 1):
                    close = _vec_neg(_vec_sum(sub, modulus), modulus)
                    for coord_idx in range(dim):
                        for delta in range(1, modulus):
                            decoy = list(close)
                            decoy[coord_idx] = (decoy[coord_idx] + delta) % modulus
                            candidate_decoys.append(tuple(decoy))
                rng.shuffle(candidate_decoys)
                for decoy in candidate_decoys:
                    if planted_decoys >= num_near_sets:
                        break
                    if decoy in board_set:
                        continue
                    if _vec_neg(decoy, modulus) in subset_sums[k - 1]:
                        continue
                    add_card(decoy)
                    planted_decoys += 1

            if planted_decoys < num_near_sets:
                continue

            # 3. Fill remaining slots up to board_size without introducing extra matches
            fill_failures = 0
            while len(board_vecs) < board_size and fill_failures < 500:
                cand = tuple(rng.randrange(modulus) for _ in range(dim))
                if cand in board_set or _vec_neg(cand, modulus) in subset_sums[k - 1]:
                    fill_failures += 1
                    continue
                add_card(cand)
                fill_failures = 0

            if len(board_vecs) == board_size:
                rng.shuffle(board_vecs)
                board_cards = [MatchKCard(v, modulus=modulus) for v in board_vecs]
                valid_cards = [MatchKCard(v, modulus=modulus) for v in planted]
                return cls(
                    board=board_cards,
                    valid_match=valid_cards,
                    k=k,
                    modulus=modulus,
                    dim=dim,
                    num_near_sets=planted_decoys,
                    think_through=think_through,
                    style=style,
                )

        raise RuntimeError(
            f"Could not generate unique-solution Match-{k} board (n={board_size}, "
            f"q={modulus}, m={dim}, near_sets={num_near_sets}) in {max_attempts} attempts"
        )

    def to_prompt(self) -> str:
        cards_formatted = "\n".join(card.to_code(style=self.style) for card in self.board)
        if self.style == "set":
            example = ", ".join(
                MatchKCard(coords, modulus=3).to_code("set")
                for coords in ((0, 0, 0, 0), (1, 1, 1, 1), (2, 2, 2, 2))
            )
            prompt = (
                f"Here is a game board with {len(self.board)} cards for the game of Set:\n\n"
                f"{cards_formatted}\n\n"
                "Find the unique valid set of 3 distinct cards on the board. "
                "For each attribute (color, shape, number, shading), the 3 cards must either "
                "all match or all differ.\n\n"
                "Express your answer as 3 card codes separated by commas."
            )
        else:
            example_vecs = [tuple([0] * self.dim) for _ in range(self.k)]
            example = ", ".join("-".join(str(x) for x in v) for v in example_vecs)
            prompt = (
                f"Here is a board with {len(self.board)} vectors in Z_{self.modulus}^{self.dim}:\n\n"
                f"{cards_formatted}\n\n"
                f"Find the unique set of {self.k} distinct vectors from the board whose "
                f"coordinate-wise sum is 0 modulo {self.modulus} in every coordinate.\n\n"
                f"Express your answer as {self.k} vector codes from the board separated by commas."
            )

        if self.think_through:
            prompt += (
                "\n\nThink through your answer carefully by testing combinations until you verify "
                f"the exact solution, then end with:\n\nAnswer: {example} Done."
            )
        else:
            prompt += (
                "\n\nDo not think through your answer. Answer immediately in this format:\n\n"
                f"Answer: {example} Done."
            )
        return prompt
