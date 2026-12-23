"""Vector similarity and numeric score utility functions."""

import math
from typing import Sequence


def clamp_score(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp a score value into the inclusive [low, high] interval."""
    if low > high:
        raise ValueError("low must be less than or equal to high")
    if math.isnan(value):
        return low
    if value < low:
        return low
    if value > high:
        return high
    return value


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length numeric vectors."""
    if len(a) != len(b):
        raise ValueError("Vector lengths must match")
    if not a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
