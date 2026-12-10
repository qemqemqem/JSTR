"""
Matched sequential-depth control task (k=1 output, arity-2 local transitions).

Provides the falsifiable contrast axis for JSTR:
- Output cardinality is strictly k=1 (a single final state symbol).
- Difficulty scales purely with sequential depth L rather than simultaneous
  multi-element selection width.

Supports two algebraic state-tracking regimes:
- 's5' (default): Iterated permutation application in the non-solvable symmetric
  group S_5 (NC^1-complete by Barrington's theorem; cannot be shortcut in
  constant-depth TC^0 without CoT / test-time compute).
- 'cyclic': Iterated modular shifts in Z_m (abelian / solvable control where
  constant-depth parallel addition suffices in TC^0).
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class SequentialDepthTask:
    group: str  # "s5" or "cyclic"
    group_size: int
    depth: int
    initial_state: int
    steps: List[List[int]]  # Each step is a permutation list p where new_state = p[state]
    final_state: int
    think_through: bool = False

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
        think_through: bool = False,
        seed: Optional[int] = None,
    ) -> "SequentialDepthTask":
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        if group not in ("s5", "cyclic"):
            raise ValueError(f"group must be 's5' or 'cyclic', got {group!r}")
        if group_size < 2 or group_size > 26:
            raise ValueError(f"group_size must be in [2, 26], got {group_size}")
        if group == "s5" and group_size < 5:
            raise ValueError("group='s5' requires group_size >= 5 for non-solvability")

        rng = random.Random(seed)
        initial_state = rng.randrange(group_size)
        steps: List[List[int]] = []

        for _ in range(depth):
            if group == "s5":
                # Sample non-identity permutation uniformly from S_m
                perm = list(range(group_size))
                while True:
                    rng.shuffle(perm)
                    if perm != list(range(group_size)):
                        break
                steps.append(perm)
            else:
                # Non-zero shift in Z_m represented as a permutation table
                shift = rng.randrange(1, group_size)
                perm = [(i + shift) % group_size for i in range(group_size)]
                steps.append(perm)

        final_state = cls.simulate(initial_state, steps)
        return cls(
            group=group,
            group_size=group_size,
            depth=depth,
            initial_state=initial_state,
            steps=steps,
            final_state=final_state,
            think_through=think_through,
        )

    def to_prompt(self) -> str:
        syms = self.alphabet
        lines = []
        for idx, perm in enumerate(self.steps, 1):
            mapping = ", ".join(f"{syms[i]}->{syms[perm[i]]}" for i in range(self.group_size))
            lines.append(f"Step {idx}: {mapping}")
        steps_str = "\n".join(lines)
        start_sym = syms[self.initial_state]

        prompt = (
            f"Track a single state symbol from {{{', '.join(syms)}}} across {self.depth} "
            f"sequential transformations.\n\n"
            f"Initial state: {start_sym}\n\n"
            f"Transformations (apply in order from Step 1 to Step {self.depth}):\n"
            f"{steps_str}\n\n"
            f"What is the single final state symbol after Step {self.depth}?"
        )

        if self.think_through:
            prompt += (
                "\n\nTrace the state step by step from Step 1 to the final step, then end with:\n\n"
                "Answer: A Done."
            )
        else:
            prompt += (
                "\n\nDo not think through your answer. Answer immediately with a single letter in this format:\n\n"
                "Answer: A Done."
            )
        return prompt
