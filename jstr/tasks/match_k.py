"""
Organism 1: Generalized Match-k over F_q^m (flagship algebraic joint selection).

Unifies the classic card game of Set (k=3, q=3, m=4) with the Match-k family
from transformer circuit complexity (Sanford, Hsu, & Telgarsky, 2023):
given n distinct vectors in F_q^m, find the unique k distinct vectors whose
coordinate-wise sum is 0 (mod q).
"""

from __future__ import annotations

import itertools
import random
import re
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
        return cls(tuple(int(p) for p in parts), modulus=modulus)

    def to_dict(self) -> Dict[str, object]:
        return {"coords": list(self.coords), "modulus": self.modulus}

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "MatchKCard":
        return cls(coords=tuple(int(x) for x in data["coords"]), modulus=int(data["modulus"]))


class MatchKGame:
    def __init__(
        self,
        board: List[MatchKCard],
        valid_match: List[MatchKCard],
        k: int = 3,
        modulus: int = 3,
        dim: int = 4,
        num_near_sets: int = 0,
        think_through: bool = True,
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
        if len(cards) != k or len(set(cards)) != k:
            return False
        for card in cards:
            if card.modulus != modulus or card.dim != dim:
                return False
        return all(sum(card.coords[j] for card in cards) % modulus == 0 for j in range(dim))

    @staticmethod
    def is_near_set(cards: Sequence[MatchKCard], k: int, modulus: int, dim: int) -> bool:
        if len(cards) != k or len(set(cards)) != k:
            return False
        for card in cards:
            if card.modulus != modulus or card.dim != dim:
                return False
        nonzero = sum(1 for j in range(dim) if sum(card.coords[j] for card in cards) % modulus != 0)
        return nonzero == 1

    @classmethod
    def find_all_matches(
        cls, board: Sequence[MatchKCard], k: int, modulus: int, dim: int
    ) -> List[List[MatchKCard]]:
        return [
            list(combo)
            for combo in itertools.combinations(board, k)
            if cls.is_valid_match(combo, k=k, modulus=modulus, dim=dim)
        ]

    @classmethod
    def count_near_sets(cls, board: Sequence[MatchKCard], k: int, modulus: int, dim: int) -> int:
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
        think_through: bool = True,
        style: str = "vector",
        seed: Optional[int] = None,
        max_attempts: int = 200,
    ) -> "MatchKGame":
        if k < 2:
            raise ValueError(f"k must be >= 2, got {k}")
        if k == 2 and modulus < 3:
            raise ValueError("k=2 requires modulus >= 3")
        if board_size < k:
            raise ValueError(f"board_size ({board_size}) must be >= k ({k})")
        if num_near_sets < 0 or num_near_sets > board_size - k:
            raise ValueError(f"num_near_sets ({num_near_sets}) must be in [0, board_size - k]")
        if style == "set" and (k != 3 or modulus != 3 or dim != 4):
            raise ValueError("style='set' requires k=3, modulus=3, dim=4")

        rng = random.Random(seed)
        if board_size > modulus ** dim:
            raise ValueError(f"board_size ({board_size}) exceeds |F_q^m| = {modulus ** dim}")

        for _ in range(max_attempts):
            planted: List[Tuple[int, ...]] = []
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
                    break
            if not planted:
                continue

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
                    if decoy in board_set or _vec_neg(decoy, modulus) in subset_sums[k - 1]:
                        continue
                    add_card(decoy)
                    planted_decoys += 1

            if planted_decoys < num_near_sets:
                continue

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
                return cls(
                    board=[MatchKCard(v, modulus=modulus) for v in board_vecs],
                    valid_match=[MatchKCard(v, modulus=modulus) for v in planted],
                    k=k,
                    modulus=modulus,
                    dim=dim,
                    num_near_sets=planted_decoys,
                    think_through=think_through,
                    style=style,
                )

        raise RuntimeError(f"Could not generate unique Match-{k} board in {max_attempts} attempts")

    def to_prompt(self) -> str:
        cards_formatted = "\n".join(card.to_code(style=self.style) for card in self.board)
        if self.style == "set":
            example = "R-O-1-S, G-S-2-H, P-D-3-O"
            prompt = (
                f"Here is a game board with {len(self.board)} cards for the game of Set:\n\n"
                f"{cards_formatted}\n\n"
                "Find the unique valid set of 3 distinct cards on the board. "
                "For each attribute (color, shape, number, shading), the 3 cards must either "
                "all match or all differ.\n\n"
                "Express your answer as 3 card codes separated by commas."
            )
        else:
            example_vecs = [
                tuple((i // (self.modulus ** j)) % self.modulus for j in range(self.dim))
                for i in range(self.k)
            ]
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
                "\n\nThink carefully and verify your candidate set, then end your final line with:\n"
                f"Answer: {example}"
            )
        else:
            prompt += (
                "\n\nAnswer immediately without explanation in this exact format:\n"
                f"Answer: {example}"
            )
        return prompt

    def to_record(self, instance_id: str) -> Dict[str, object]:
        return {
            "id": instance_id,
            "task_family": "match_k",
            "question": self.to_prompt(),
            "scoring_guide": {
                "task_family": "match_k",
                "k": self.k,
                "board_size": len(self.board),
                "modulus": self.modulus,
                "dim": self.dim,
                "style": self.style,
                "num_near_sets_planted": self.num_near_sets,
                "think_through": self.think_through,
                "board": [c.to_dict() for c in self.board],
                "valid_match": [c.to_dict() for c in self.valid_match],
            },
        }


def score_match_k_response(record: Dict[str, object], response_text: str) -> Dict[str, object]:
    """Score a model response to a Match-k task record."""
    text = str(response_text or "")
    matches = re.findall(r"Answer:\s*([^\n]+)", text, flags=re.IGNORECASE)
    if matches:
        extracted = matches[-1].strip()
    else:
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        extracted = lines[-1] if lines else ""
    extracted = re.sub(r"\s*Done\.?\s*$", "", extracted, flags=re.IGNORECASE).strip()

    guide = record["scoring_guide"]
    k = int(guide["k"])
    modulus = int(guide["modulus"])
    dim = int(guide["dim"])
    style = str(guide.get("style", "vector"))
    board = [MatchKCard.from_dict(c) for c in guide["board"]]
    board_set = set(board)

    # Extract card codes cleanly even if wrapped in backticks, parens, or prose
    if style == "set":
        raw_codes = re.findall(r"\b[RGP]-[OSD]-[123]-[SHO]\b", extracted)
    else:
        coord_re = r"\b" + "-".join([rf"[0-{modulus - 1}]"] * dim) + r"\b"
        raw_codes = re.findall(coord_re, extracted)
        if not raw_codes:
            # Fallback for tuple notation like (0, 0, 2, 1)
            tup_re = r"\(\s*" + r"\s*,\s*".join([rf"([0-{modulus - 1}])"] * dim) + r"\s*\)"
            raw_codes = ["-".join(groups) for groups in re.findall(tup_re, extracted)]

    selected_cards: List[MatchKCard] = []
    for code in raw_codes[:k]:
        try:
            selected_cards.append(MatchKCard.from_code(code, modulus=modulus, dim=dim, style=style))
        except ValueError:
            pass

    has_k_distinct = len(selected_cards) == k and len(set(selected_cards)) == k
    is_valid_tuple = has_k_distinct and MatchKGame.is_valid_match(
        selected_cards, k=k, modulus=modulus, dim=dim
    )
    is_in_board = has_k_distinct and all(c in board_set for c in selected_cards)
    is_near = (
        is_in_board
        and not is_valid_tuple
        and MatchKGame.is_near_set(selected_cards, k=k, modulus=modulus, dim=dim)
    )

    if is_valid_tuple and is_in_board:
        error_mode = "correct"
    elif is_near:
        error_mode = "near_set_trap"
    elif is_valid_tuple and not is_in_board:
        error_mode = "off_board_hallucination"
    elif is_in_board and not is_valid_tuple:
        error_mode = "invalid_on_board"
    else:
        error_mode = "incoherent"

    return {
        "exact_match": float(is_valid_tuple and is_in_board),
        "valid_but_not_present": float(is_valid_tuple and not is_in_board),
        "present_but_invalid": float(is_in_board and not is_valid_tuple),
        "fell_for_near_set": float(is_near),
        "error_mode": error_mode,
        "len_response": len(text),
    }
