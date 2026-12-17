"""
Interaction-order (Walsh) analysis of a binary 2^n score landscape.

Given the scores of all 2^n subsets, the Walsh-Hadamard transform splits the score variance
into the parts carried by single functions (order 1, i.e. what an additive model explains),
by pairs (order 2), by triples, and so on. For a full uniform cube this is exact:

  additive R^2           = variance share at order 1
  additive+pairwise R^2  = variance share at orders 1-2
  beyond-pairwise share  = 1 - (orders 1-2)

This is the standard epistasis decomposition for pseudo-Boolean functions. It replaces the
earlier least-squares fits (identical numbers, but O(n 2^n) instead of a 16M x 300 regression).
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def fwht(values: np.ndarray) -> np.ndarray:
    """Unnormalised fast Walsh-Hadamard transform (length must be a power of two)."""
    a = np.asarray(values, dtype=np.float64).copy()
    n = a.shape[0]
    if n & (n - 1):
        raise ValueError("length must be a power of two")
    h = 1
    while h < n:
        a = a.reshape(-1, 2 * h)
        left = a[:, :h].copy()
        right = a[:, h:].copy()
        a[:, :h] = left + right
        a[:, h:] = left - right
        a = a.reshape(-1)
        h *= 2
    return a


def popcounts(num_items: int) -> np.ndarray:
    masks = np.arange(1 << num_items, dtype=np.int64)
    pc = np.zeros(1 << num_items, dtype=np.int16)
    for i in range(num_items):
        pc += ((masks >> i) & 1).astype(np.int16)
    return pc


def interaction_spectrum(scores: np.ndarray) -> Dict[str, object]:
    """Variance share by interaction order, plus summary numbers."""
    scores = np.asarray(scores, dtype=np.float64)
    size = scores.shape[0]
    n = size.bit_length() - 1
    coeffs = fwht(scores) / size
    power = coeffs**2
    power[0] = 0.0
    total = power.sum()
    order = popcounts(n)
    by_order = np.bincount(order, weights=power, minlength=n + 1)
    shares: List[float] = (by_order / total).tolist() if total > 0 else [0.0] * (n + 1)
    mean_order = float((np.arange(n + 1) * by_order).sum() / total) if total > 0 else 0.0
    return {
        "num_items": n,
        "variance_share_by_order": shares,  # index k = share of variance at order k (index 0 is 0)
        "additive_r2": shares[1],
        "pairwise_r2": shares[1] + (shares[2] if n >= 2 else 0.0),
        "beyond_pairwise": 1.0 - shares[1] - (shares[2] if n >= 2 else 0.0),
        "beyond_third": 1.0 - sum(shares[1:4]),
        "mean_order": mean_order,
    }
