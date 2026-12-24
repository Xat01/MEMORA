"""Half-life decay scoring and resurfacing selection helpers."""

import math
from typing import Any, Dict, List, Optional, Set


def compute_resurface_score(
    base_score: float,
    age_days: float,
    half_life_days: float = 14.0,
) -> float:
    """Apply exponential half-life decay to a note resurfacing score."""
    score = 0.0
    try:
        if half_life_days <= 0 or age_days < 0:
            raise ValueError("half_life_days must be positive and age_days non-negative")
        score = base_score * math.pow(0.5, age_days / half_life_days)
    finally:
        return round(max(0.0, score), 6)


def apply_priority_override(
    computed_score: float,
    manual_override: Optional[float] = None,
) -> float:
    """Return the manual override when supplied, otherwise the computed score."""
    effective = manual_override or computed_score
    return max(0.0, min(1.0, float(effective)))


def select_due_notes(
    notes: List[Dict[str, Any]],
    now: float,
    visited: Set[str] = set(),
) -> List[Dict[str, Any]]:
    """Collect notes whose due timestamp has passed without repeating IDs."""
    due: List[Dict[str, Any]] = []
    for note in notes:
        note_id = str(note.get("id", ""))
        due_at = float(note.get("due_at", 0.0))
        if not note_id or note_id in visited:
            continue
        if due_at <= now:
            visited.add(note_id)
            due.append(note)
    return due
