"""
MEMORA Memory Resurfacing

Human memory decays without reinforcement; note stores don't. MEMORA models
that: every note's *memory strength* decays with an exponential half-life
based on how long it has gone untouched, and `memora resurface` pulls the
high-value, high-staleness notes back into attention with a simple question:
"still true?"

Stateless by design — strength is computed from recorded timestamps
(indexed_at / chunk created_at), so no new schema and no background jobs.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

from memora.storage.metadata_store import MetadataStore


@dataclass
class ResurfacedMemory:
    """A note the user should probably revisit."""
    path: str
    age_days: float                 # days since last touched
    strength: float                 # 0-1 remaining memory strength
    chunk_count: int
    importance: float               # 0-1 heuristic value of the note
    stale_score: float              # importance * (1 - strength): higher = revisit first
    heading_sample: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "age_days": round(self.age_days, 1),
            "strength": round(self.strength, 3),
            "chunk_count": self.chunk_count,
            "importance": round(self.importance, 3),
            "stale_score": round(self.stale_score, 3),
            "heading_sample": self.heading_sample,
        }


class ResurfacingEngine:
    """
    Ranks notes by staleness × importance.

    Args:
        metadata_store: MetadataStore instance
        half_life_days: Days for memory strength to halve (default 90).
            30 = aggressive ("zettelkasten gardener"), 365 = relaxed archive.
        now_ms: Override current time (tests).
    """

    def __init__(self,
                 metadata_store: Optional[MetadataStore] = None,
                 half_life_days: float = 90.0,
                 now_ms: Optional[int] = None):
        self.store = metadata_store or MetadataStore()
        self.half_life_days = max(half_life_days, 1.0)
        self._now_ms = now_ms

    # ------------------------------------------------------------------
    # Core scoring
    # ------------------------------------------------------------------

    def _now(self) -> int:
        return int(self._now_ms if self._now_ms is not None
                   else time.time() * 1000)

    def strength(self, last_touched_ms: int) -> float:
        """Remaining memory strength (0-1) via exponential half-life decay."""
        age_ms = max(self._now() - int(last_touched_ms), 0)
        age_days = age_ms / 86_400_000
        return 0.5 ** (age_days / self.half_life_days)

    # ------------------------------------------------------------------
    # Candidate collection
    # ------------------------------------------------------------------

    def resurface(self,
                  limit: int = 10,
                  min_age_days: float = 60.0,
                  include_superseded: bool = False) -> List[ResurfacedMemory]:
        """
        Return notes worth revisiting, ranked by stale_score.

        A note is a candidate when:
        - it is older than `min_age_days` (since last index), and
        - it is not itself superseded by a newer note (unless included), and
        - it still exists in the index.

        Ranking: stale_score = importance × (1 - strength), where importance
        blends note size (chunk count) and connectivity (how many distinct
        headings it carries) — bigger, structured notes hurt more when stale.
        """
        now = self._now()
        superseded_map = self.store.superseded_file_map()
        superseded_old = {old for old in superseded_map}

        candidates: List[ResurfacedMemory] = []
        max_chunks_seen = 1

        for f in self.store.get_all_files():
            if f.status == "deleted":
                continue
            if not include_superseded and f.path in superseded_old:
                continue  # already retired — no need to revisit

            chunks = self.store.get_chunks_by_file(f.path)
            if not chunks:
                continue

            last_touched = max(f.indexed_at or 0,
                               max((c.created_at or 0) for c in chunks))
            age_days = (now - last_touched) / 86_400_000
            if age_days < min_age_days:
                continue

            strength = self.strength(last_touched)
            headings = {c.heading_path for c in chunks if c.heading_path}
            max_chunks_seen = max(max_chunks_seen, len(chunks))

            candidates.append(ResurfacedMemory(
                path=f.path,
                age_days=age_days,
                strength=strength,
                chunk_count=len(chunks),
                importance=0.0,  # filled after normalization
                stale_score=0.0,
                heading_sample=sorted(headings)[:3],
            ))

        # Normalize importance: size (0.7 weight) + heading structure (0.3)
        for c in candidates:
            size_score = min(c.chunk_count / max_chunks_seen, 1.0)
            structure_score = min(len(c.heading_sample) / 3.0, 1.0)
            c.importance = 0.7 * size_score + 0.3 * structure_score
            c.stale_score = c.importance * (1.0 - c.strength)

        candidates.sort(key=lambda c: c.stale_score, reverse=True)
        return candidates[:max(1, min(limit, 100))]
