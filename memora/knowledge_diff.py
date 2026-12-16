"""
MEMORA Knowledge Diff

Reports how your *knowledge* changed — not your files. Two modes:

1. Snapshot diff (default):   `memora diff`
   Compares against the last stored snapshot; `--update` saves the current
   state as the new baseline. First run creates the baseline.

2. Time-window diff:          `memora diff --since 2w`
   Uses recorded timestamps (chunk creation, supersessions, contradiction
   sightings, resolutions) to report everything that happened in a window.

The unit of change is *knowledge*, not bytes: new/changed/vanished files are
reported alongside new contradictions, resolved contradictions, and
supersession lineage events.
"""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

from memora.storage.metadata_store import MetadataStore


# ---------------------------------------------------------------------------
# Duration parsing: "2w", "3d", "12h", "30m", "90s"
# ---------------------------------------------------------------------------

_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhdw])\s*$", re.IGNORECASE)
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}


def parse_duration(text: str) -> int:
    """Parse a human duration like '2w' into milliseconds. Raises ValueError."""
    m = _DURATION_RE.match(text or "")
    if not m:
        raise ValueError(
            f"Invalid duration: {text!r}. Use forms like 30m, 12h, 7d, 2w")
    return int(float(m.group(1)) * _UNIT_SECONDS[m.group(2).lower()] * 1000)


@dataclass
class DiffReport:
    """Structured result of a knowledge diff."""
    mode: str = "snapshot"                # "snapshot" or "window"
    since_iso: str = ""                   # human-readable window start
    baseline_iso: str = ""                # when the compared snapshot was taken
    new_files: List[str] = field(default_factory=list)
    changed_files: List[str] = field(default_factory=list)
    vanished_files: List[str] = field(default_factory=list)
    new_contradictions: List[dict] = field(default_factory=list)
    resolved_contradictions: List[dict] = field(default_factory=list)
    new_supersessions: List[dict] = field(default_factory=list)
    chunks_touched: int = 0
    is_baseline: bool = False             # True when this run only created baseline

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "since": self.since_iso,
            "baseline_at": self.baseline_iso,
            "new_files": self.new_files,
            "changed_files": self.changed_files,
            "vanished_files": self.vanished_files,
            "new_contradictions": self.new_contradictions,
            "resolved_contradictions": self.resolved_contradictions,
            "new_supersessions": self.new_supersessions,
            "chunks_touched": self.chunks_touched,
            "is_baseline": self.is_baseline,
        }

    @property
    def total_changes(self) -> int:
        return (len(self.new_files) + len(self.changed_files) +
                len(self.vanished_files) + len(self.new_contradictions) +
                len(self.resolved_contradictions) + len(self.new_supersessions))

    def summary_line(self) -> str:
        if self.is_baseline:
            return "Baseline created — run `memora diff` again later to see changes."
        parts = [
            f"{len(self.new_files)} new",
            f"{len(self.changed_files)} changed",
            f"{len(self.vanished_files)} vanished",
            f"{len(self.new_contradictions)} new contradictions",
            f"{len(self.resolved_contradictions)} resolved",
            f"{len(self.new_supersessions)} supersessions",
        ]
        return f"{self.total_changes} knowledge changes ({', '.join(parts)})"


class KnowledgeDiffEngine:
    """Builds snapshots and computes knowledge diffs."""

    def __init__(self, metadata_store: Optional[MetadataStore] = None):
        self.store = metadata_store or MetadataStore()

    # ------------------------------------------------------------------
    # Snapshot construction
    # ------------------------------------------------------------------

    def build_snapshot(self) -> dict:
        """Capture the current knowledge state as a JSON-able dict."""
        files = {}
        for f in self.store.get_all_files():
            if f.status == "deleted":
                continue
            chunks = self.store.get_chunks_by_file(f.path)
            files[f.path] = {
                "content_hash": f.content_hash,
                "chunk_count": len(chunks),
                "indexed_at": f.indexed_at,
            }
        return {
            "files": files,
            "supersessions": sorted(
                f"{r['new_path']}|{r['old_path']}"
                for r in self.store.get_supersessions()),
            "contradictions": sorted(r["pair_key"] for r in self.store.all_sightings()),
        }

    # ------------------------------------------------------------------
    # Snapshot diff
    # ------------------------------------------------------------------

    def diff_against_snapshot(self, update: bool = True) -> DiffReport:
        """
        Diff current state against the last snapshot.

        If no snapshot exists, one is created and `is_baseline=True` returned.
        With `update=True` a fresh snapshot is saved afterwards.
        """
        report = DiffReport(mode="snapshot")
        old = self.store.get_snapshot()

        if old is None:
            self.store.save_snapshot(self.build_snapshot())
            report.is_baseline = True
            report.baseline_iso = time.strftime("%Y-%m-%d %H:%M")
            return report

        report.baseline_iso = time.strftime(
            "%Y-%m-%d %H:%M", time.localtime(
                int(self.store.get_meta("knowledge_snapshot_at") or 0) / 1000))

        current = self.build_snapshot()
        old_files: Dict[str, dict] = old.get("files", {})
        new_files_map: Dict[str, dict] = current.get("files", {})

        for path in new_files_map:
            if path not in old_files:
                report.new_files.append(path)
            elif old_files[path].get("content_hash") != new_files_map[path].get("content_hash"):
                report.changed_files.append(path)
        for path in old_files:
            if path not in new_files_map:
                report.vanished_files.append(path)

        old_sup = set(old.get("supersessions", []))
        cur_sup = set(current.get("supersessions", []))
        for key in sorted(cur_sup - old_sup):
            new_path, old_path = key.split("|", 1)
            report.new_supersessions.append({"new_path": new_path, "old_path": old_path})

        old_con = set(old.get("contradictions", []))
        cur_con = set(current.get("contradictions", []))
        by_key = {r["pair_key"]: r for r in self.store.all_sightings()}
        for key in sorted(cur_con - old_con):
            report.new_contradictions.append(by_key.get(key, {"pair_key": key}))

        report.chunks_touched = sum(new_files_map[p].get("chunk_count", 0)
                                    for p in report.new_files)
        for path in report.changed_files:
            report.chunks_touched += new_files_map[path].get("chunk_count", 0)

        if update:
            self.store.save_snapshot(current)

        for lst in (report.new_files, report.changed_files,
                    report.vanished_files):
            lst.sort()
        return report

    # ------------------------------------------------------------------
    # Time-window diff
    # ------------------------------------------------------------------

    def diff_since(self, duration_text: str) -> DiffReport:
        """Diff using recorded timestamps within a duration window."""
        window_ms = parse_duration(duration_text)
        now_ms = int(time.time() * 1000)
        cutoff = now_ms - window_ms

        report = DiffReport(mode="window")
        report.since_iso = time.strftime(
            "%Y-%m-%d %H:%M", time.localtime(cutoff / 1000))

        # New knowledge: chunks created in window (grouped by file, new files
        # = files whose first chunk appeared in window)
        first_chunk: Dict[str, int] = {}
        changed: Dict[str, int] = {}
        with self.store._conn() as conn:
            rows = conn.execute("""
                SELECT file_path, MIN(created_at) AS first_at,
                       MAX(created_at) AS last_at, COUNT(*) AS n
                FROM chunks
                GROUP BY file_path
            """).fetchall()
            for r in rows:
                first_chunk[r["file_path"]] = r["first_at"]
                if r["last_at"] >= cutoff:
                    changed[r["file_path"]] = r["n"]
                    report.chunks_touched += r["n"]

        for path, last_at in changed.items():
            if first_chunk.get(path, 0) >= cutoff:
                report.new_files.append(path)
            else:
                report.changed_files.append(path)

        # Vanished: files tracked in meta from a previous window run but gone
        prev = self.store.get_snapshot()
        if prev:
            for path in prev.get("files", {}):
                if path not in first_chunk:
                    report.vanished_files.append(path)
            report.vanished_files.sort()

        # Lineage events
        for r in self.store.get_supersessions():
            if r["created_at"] >= cutoff:
                report.new_supersessions.append(
                    {"new_path": r["new_path"], "old_path": r["old_path"],
                     "reason": r.get("reason") or "",
                     "at": time.strftime("%Y-%m-%d %H:%M",
                                         time.localtime(r["created_at"] / 1000))})

        # Contradiction history
        for r in self.store.sightings_since(cutoff):
            report.new_contradictions.append(r)
        resolved_keys = self.store.resolved_pair_keys()
        now_resolved = []
        with self.store._conn() as conn:
            rows = conn.execute("""
                SELECT pair_key, resolution, created_at
                FROM contradiction_resolutions WHERE created_at >= ?
                ORDER BY created_at DESC
            """, (cutoff,)).fetchall()
            now_resolved = [dict(x) for x in rows]
        for r in now_resolved:
            report.resolved_contradictions.append(r)

        for lst in (report.new_files, report.changed_files):
            lst.sort()
        return report
