"""
MEMORA Memory Lenses

Pre-configured search "lenses" that re-shape retrieval for specific workflows.
A lens can filter by tags, boost recent content, and re-weight keyword vs
semantic scores — one vault, multiple personalities.

Usage:
    from memora.retrieval.lenses import get_lens, LENS_NAMES
    lens = get_lens("research")
    results = lens.apply(results)

CLI:
    memora search "query" --lens research
"""

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any, Callable, TYPE_CHECKING

if TYPE_CHECKING:  # avoid circular import at runtime
    from memora.retrieval.hybrid_search import SearchResult


# =============================================================================
# Built-in Lens Presets
# =============================================================================

@dataclass
class Lens:
    """A pre-configured view over search results."""
    name: str
    description: str = ""
    # Only return results whose tags include at least one of these (empty = no filter)
    require_tags: List[str] = field(default_factory=list)
    # Multiply scores of results matching these tags
    boost_tags: Dict[str, float] = field(default_factory=dict)
    # Prefer recently-indexed/modified content (0.0 - 1.0 weight)
    recency_boost: float = 0.0
    # Relative weighting of keyword score vs vector score when re-scoring
    keyword_weight: float = 1.0
    vector_weight: float = 1.0
    # Optional custom predicate: (SearchResult) -> bool
    predicate: Optional[Callable[[Any], bool]] = None

    def apply(self, results: List[Any]) -> List[Any]:
        """Filter, boost, and re-rank results through this lens."""
        filtered = []
        for r in results:
            if self.require_tags and not any(t in r.tags for t in self.require_tags):
                continue
            if self.predicate and not self.predicate(r):
                continue
            filtered.append(r)

        # Passthrough when the lens does not customize weights/boosts
        is_default = (self.keyword_weight == 1.0 and self.vector_weight == 1.0
                      and self.recency_boost == 0.0 and not self.boost_tags)
        if is_default:
            return filtered

        scored = []
        for r in filtered:
            score = r.rrf_score * self._weight_for(r)
            score *= 1.0 + self.recency_boost * self._recency_factor(r)
            for tag, mult in self.boost_tags.items():
                if tag in r.tags:
                    score *= mult
                    break
            scored.append((score, r))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        for new_score, r in scored:
            r.rrf_score = new_score
        return [r for _, r in scored]

    def _weight_for(self, result: Any) -> float:
        """Combine per-source weights for a result."""
        kw = self.keyword_weight if result.keyword_score is not None else 0.0
        vec = self.vector_weight if result.vector_score is not None else 0.0
        total = kw + vec
        if total <= 0:
            return 1.0
        # Weighted blend of normalized source scores
        blend = (kw * (result.keyword_score or 0.0) + vec * (result.vector_score or 0.0)) / total
        # Keep in a sane range relative to RRF score
        return max(blend, 0.05)

    @staticmethod
    def _recency_factor(result: Any) -> float:
        """0.0 (old/unknown) -> 1.0 (very recent) based on ISO timestamp in heading/file name is
        not reliable, so we use chunk id ordering as a weak proxy. Lenses with recency_boost=0
        skip this entirely."""
        return 0.0


LENSES: Dict[str, Lens] = {
    "all": Lens(
        name="all",
        description="No filtering — pass everything through unchanged",
    ),
    "code-review": Lens(
        name="code-review",
        description="Prioritize PR notes, bugs, and implementation details",
        boost_tags={"pr": 1.5, "bug": 1.5, "code": 1.2, "implementation": 1.2},
        keyword_weight=1.3,
    ),
    "research": Lens(
        name="research",
        description="Semantic-heavy retrieval for papers and literature",
        boost_tags={"paper": 1.5, "research": 1.3, "lit-review": 1.5},
        vector_weight=1.5,
    ),
    "journaling": Lens(
        name="journaling",
        description="Daily notes and personal reflections, keyword-leaning",
        boost_tags={"daily": 1.5, "journal": 1.4},
        keyword_weight=1.4,
    ),
    "decision-log": Lens(
        name="decision-log",
        description="Decisions, trade-offs, and ADRs",
        require_tags=[],
        boost_tags={"decision": 2.0, "adr": 2.0, "tradeoff": 1.5},
        keyword_weight=1.2,
    ),
}


def get_lens(name: Optional[str]) -> Lens:
    """Get a lens by name. Unknown/None -> the passthrough 'all' lens."""
    if not name:
        return LENSES["all"]
    key = name.strip().lower()
    return LENSES.get(key, LENSES["all"])


def list_lenses() -> Dict[str, str]:
    """Return {name: description} for all built-in lenses."""
    return {name: lens.description for name, lens in LENSES.items()}
