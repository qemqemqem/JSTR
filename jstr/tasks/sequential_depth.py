"""
Organism 2: Matched Sequential-Depth Control (k=1 output, arity-2 transitions).

Isolates pure sequential depth c_depth with zero multi-element selection breadth
(N_eff = 1, c_worlds = 1):
- 's5': Non-solvable symmetric group S_5 (NC^1-complete by Barrington's theorem).
- 'cyclic': Abelian modular shifts in Z_5 (TC^0 solvable shortcut control).
"""

from __future__ import annotations

import random
import re
import string
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class SequentialDepthTask:
    group: str
    group_size: int
    depth: int
    initial_state: int
    steps: List[List[int]]
    final_state: int
    think_through: bool = True

    @property
    def alphabet(self) -> List[str]:
        return list(string.ascii_uppercase[: self.group_size])

    @staticmethod
    def simulate(initial_state: int, steps: List[List[int]]) -> int:
        state = initial_state
        for perm in steps:
            state = perm[state]
        return state

    @classmethod
    def generate(
        cls,
        depth: int = 8,
        group: str = "s5",
        group_size: int = 5,
        think_through: bool = True,
        seed: Optional[int] = None,
    ) -> "SequentialDepthTask":
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        if group not in ("s5", "cyclic"):
            raise ValueError(f"group must be 's5' or 'cyclic', got {group!r}")
        if group_size < 2 or group_size > 26:
            raise ValueError(f"group_size must be in [2, 26], got {group_size}")
        if group == "s5" and group_size < 5:
            raise ValueError("group='s5' requires group_size >= 5")

        rng = random.Random(seed)
        initial_state = rng.randrange(group_size)
        steps: List[List[int]] = []
        identity = list(range(group_size))

        for _ in range(depth):
            if group == "s5":
                perm = list(identity)
                while True:
                    rng.shuffle(perm)
                    if perm != identity:
                        break
                steps.append(perm)
            else:
                shift = rng.randrange(1, group_size)
                steps.append([(i + shift) % group_size for i in range(group_size)])

        return cls(
            group=group,
            group_size=group_size,
            depth=depth,
            initial_state=initial_state,
            steps=steps,
            final_state=cls.simulate(initial_state, steps),
            think_through=think_through,
        )

    def to_prompt(self) -> str:
        syms = self.alphabet
        lines = [
            f"Step {idx}: " + ", ".join(f"{syms[i]}->{syms[perm[i]]}" for i in range(self.group_size))
            for idx, perm in enumerate(self.steps, 1)
        ]
        prompt = (
            f"Track a single state symbol from {{{', '.join(syms)}}} across {self.depth} "
            f"sequential transformations.\n\n"
            f"Initial state: {syms[self.initial_state]}\n\n"
            f"Transformations (apply strictly in order from Step 1 to Step {self.depth}):\n"
            + "\n".join(lines)
            + f"\n\nWhat is the single final state symbol after Step {self.depth}?"
        )
        if self.think_through:
            prompt += "\n\nTrace the state step by step, then end your final line with:\nAnswer: A"
        else:
            prompt += "\n\nAnswer immediately without explanation in this exact format:\nAnswer: A"
        return prompt

    def to_record(self, instance_id: str) -> Dict[str, object]:
        return {
            "id": instance_id,
            "task_family": "sequential_depth",
            "question": self.to_prompt(),
            "scoring_guide": {
                "task_family": "sequential_depth",
                "group": self.group,
                "group_size": self.group_size,
                "depth": self.depth,
                "think_through": self.think_through,
                "initial_state": self.initial_state,
                "final_state": self.final_state,
                "final_symbol": self.alphabet[self.final_state],
                "steps": self.steps,
            },
        }


def score_sequential_depth_response(record: Dict[str, object], response_text: str) -> Dict[str, object]:
    text = str(response_text or "")
    matches = re.findall(r"Answer:\s*([^\n]+)", text, flags=re.IGNORECASE)
    if matches:
        extracted = matches[-1].strip()
    else:
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        extracted = lines[-1] if lines else ""
    extracted = re.sub(r"\s*Done\.?\s*$", "", extracted, flags=re.IGNORECASE).strip()

    guide = record["scoring_guide"]
    group_size = int(guide["group_size"])
    valid_syms = set(string.ascii_uppercase[:group_size])
    target = str(guide["final_symbol"])

    found = re.findall(r"\b([A-Z])\b", extracted.upper())
    predicted = found[0] if found else ""
    is_valid = predicted in valid_syms
    is_exact = predicted == target

    return {
        "exact_match": float(is_exact),
        "valid_symbol": float(is_valid),
        "error_mode": "correct" if is_exact else ("depth_tracking_error" if is_valid else "incoherent"),
        "len_response": len(text),
    }
