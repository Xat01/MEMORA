"""
MEMORA Answer Provenance

Every retrieved chunk can carry a full trust trail: where it came from, when
it entered the index, which embedding model produced its vectors, whether the
note has been superseded, and whether it was part of a resolved contradiction.

Design: a post-search enrichment pass — batch queries only (one round trip
per table), so cost is O(1) store hits per search regardless of result count.
Stateless and additive: results without a store reference simply pass through.
"""

import time
from typing import Dict, List, Optional, Any

from memora.storage.metadata_store import MetadataStore


class ProvenanceEnricher:
    """
    Attaches a provenance block to SearchResults.

    Usage:
        enricher = ProvenanceEnricher(metadata_store)
        results = enricher.enrich(results)

    Each result gains `result.provenance`:
        {
            "source_file": ...,
            "heading_path": ...,
            "chunk_index": ...,
            "indexed_at": "2026-12-14 22:10",   # chunk creation time
            "embedding_model": "nomic-embed-text",
            "embedding_dimensions": 768,
            "memora_version": "0.2.0",
            "file_status": "indexed",
            "superseded_by": ["newer.md"] | None,
            "contradiction_flagged": True | False,   # part of a sighted pair
        }
    """

    def __init__(self,
                 metadata_store: Optional[MetadataStore] = None,
                 memora_version: str = "unknown"):
        self.store = metadata_store or MetadataStore()
        self.memora_version = memora_version
        # Model info is immutable per index — fetch once
        self._model = self.store.get_meta("embedding_model") or "unknown"
        self._dims = self.store.get_meta("embedding_dimensions") or "?"
        self._superseded_map: Optional[Dict[str, List[str]]] = None
        self._flagged_chunks: Optional[set] = None

    # ------------------------------------------------------------------
    # Lazy lookups (per-enricher lifetime)
    # ------------------------------------------------------------------

    def _superseded(self) -> Dict[str, List[str]]:
        if self._superseded_map is None:
            self._superseded_map = self.store.superseded_file_map()
        return self._superseded_map

    def _flagged(self) -> set:
        """Chunk ids that belong to any sighted contradiction pair."""
        if self._flagged_chunks is None:
            flagged = set()
            try:
                for row in self.store.all_sightings():
                    key = row["pair_key"]
                    if "::" in key:
                        a, b = key.split("::", 1)
                        flagged.update((a, b))
            except Exception:
                pass
            self._flagged_chunks = flagged
        return self._flagged_chunks

    # ------------------------------------------------------------------
    # Enrichment
    # ------------------------------------------------------------------

    def enrich(self, results: List[Any]) -> List[Any]:
        """Attach `provenance` to each result. Missing data degrades quietly."""
        if not results:
            return results

        chunk_ids = [getattr(r, "chunk_id", None) for r in results]
        chunk_ids = [c for c in chunk_ids if c]

        chunk_meta: Dict[str, dict] = {}
        if chunk_ids:
            try:
                with self.store._conn() as conn:
                    placeholders = ",".join("?" * len(chunk_ids))
                    rows = conn.execute(
                        f"SELECT id, file_path, created_at FROM chunks "
                        f"WHERE id IN ({placeholders})", chunk_ids).fetchall()
                    chunk_meta = {r["id"]: dict(r) for r in rows}
            except Exception:
                chunk_meta = {}

        file_paths = {cm.get("file_path") for cm in chunk_meta.values() if cm.get("file_path")}
        file_status: Dict[str, str] = {}
        if file_paths:
            try:
                placeholders = ",".join("?" * len(file_paths))
                with self.store._conn() as conn:
                    rows = conn.execute(
                        f"SELECT path, status FROM files "
                        f"WHERE path IN ({placeholders})", list(file_paths)).fetchall()
                    file_status = {r["path"]: r["status"] for r in rows}
            except Exception:
                file_status = {}

        superseded = self._superseded()
        flagged = self._flagged()

        for r in results:
            cid = getattr(r, "chunk_id", None)
            cm = chunk_meta.get(cid, {})
            file_path = cm.get("file_path") or getattr(r, "file_path", "") or ""
            created = cm.get("created_at")

            r.provenance = {
                "source_file": file_path,
                "heading_path": getattr(r, "heading_path", "") or "",
                "chunk_index": getattr(r, "chunk_index", 0) or 0,
                "indexed_at": (time.strftime("%Y-%m-%d %H:%M",
                                             time.localtime(created / 1000))
                               if created else None),
                "embedding_model": self._model,
                "embedding_dimensions": self._dims,
                "memora_version": self.memora_version,
                "file_status": file_status.get(file_path),
                "superseded_by": superseded.get(file_path) or None,
                "contradiction_flagged": cid in flagged if cid else False,
            }
        return results

    @staticmethod
    def format_line(provenance: dict) -> str:
        """One-line human/agent-readable provenance summary."""
        if not provenance:
            return ""
        bits = [f"src: {provenance.get('source_file', '?')}"
                f"#{provenance.get('chunk_index', 0)}"]
        if provenance.get("indexed_at"):
            bits.append(f"indexed: {provenance['indexed_at']}")
        bits.append(f"model: {provenance.get('embedding_model', '?')}")
        if provenance.get("superseded_by"):
            bits.append(f"SUPERSEDED by {', '.join(provenance['superseded_by'])}")
        if provenance.get("contradiction_flagged"):
            bits.append("contradiction-flagged")
        if provenance.get("file_status") and provenance["file_status"] != "indexed":
            bits.append(f"status: {provenance['file_status']}")
        return " | ".join(bits)
