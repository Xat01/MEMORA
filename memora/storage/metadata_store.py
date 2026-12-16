"""
MEMORA Metadata Store

SQLite-based metadata storage with FTS5 full-text search for keywords.
Tracks files, chunks, and enables incremental indexing.
"""

import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from memora.config import get_config


@dataclass
class FileRecord:
    """Represents a tracked vault file."""
    path: str
    mtime: int
    size: int
    frontmatter_hash: str
    content_hash: str
    indexed_at: int
    status: str  # 'indexed', 'modified', 'deleted'


@dataclass
class ChunkRecord:
    """Represents a text chunk with metadata."""
    id: str
    file_path: str
    chunk_index: int
    heading_path: str
    start_char: int
    end_char: int
    token_count: int
    chunk_hash: str
    vector_id: str
    created_at: int


class MetadataStore:
    """
    SQLite metadata store with FTS5 for keyword search.

    Schema:
    - files: Track vault files with hashes for change detection
    - chunks: Track individual chunks with metadata
    - chunks_fts: FTS5 virtual table for full-text search
    """

    def __init__(self, db_path: Optional[Path] = None):
        if db_path is None:
            try:
                self.config = get_config()
                self.db_path = self.config.sqlite_path
            except Exception:
                self.config = None
                self.db_path = Path("./data/memora.db")
        else:
            self.config = None
            self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        """Initialize database schema."""
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.executescript("""
                -- Files table: tracks vault files for incremental indexing
                CREATE TABLE IF NOT EXISTS files (
                    path TEXT PRIMARY KEY,
                    mtime INTEGER NOT NULL,
                    size INTEGER NOT NULL,
                    frontmatter_hash TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    indexed_at INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'indexed'
                        CHECK (status IN ('indexed', 'modified', 'deleted'))
                );

                -- Chunks table: tracks individual text chunks
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    heading_path TEXT,
                    start_char INTEGER NOT NULL,
                    end_char INTEGER NOT NULL,
                    token_count INTEGER NOT NULL,
                    chunk_hash TEXT NOT NULL,
                    vector_id TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    FOREIGN KEY (file_path) REFERENCES files(path)
                );

                -- FTS5 virtual table for keyword search
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    content,
                    heading_path,
                    file_path,
                    tokenize='porter unicode61'
                );

                -- Indexes for performance
                CREATE INDEX IF NOT EXISTS idx_chunks_file_path ON chunks(file_path);
                CREATE INDEX IF NOT EXISTS idx_chunks_vector_id ON chunks(vector_id);
                CREATE INDEX IF NOT EXISTS idx_files_status ON files(status);
                CREATE INDEX IF NOT EXISTS idx_files_mtime ON files(mtime);

                -- Metadata table for index configuration
                CREATE TABLE IF NOT EXISTS index_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                -- Supersession lineage: which note/file replaces which.
                -- Temporal memory primitive: queries can then prefer current
                -- truth and expose lineage ("superseded by X on <date>").
                CREATE TABLE IF NOT EXISTS supersessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    new_path TEXT NOT NULL,
                    old_path TEXT NOT NULL,
                    reason TEXT,
                    created_at INTEGER NOT NULL,
                    UNIQUE (new_path, old_path)
                );
                CREATE INDEX IF NOT EXISTS idx_supersessions_old
                    ON supersessions(old_path);
                CREATE INDEX IF NOT EXISTS idx_supersessions_new
                    ON supersessions(new_path);

                -- Contradiction resolutions: user decisions on detected
                -- conflicting pairs, so they are not re-reported forever.
                CREATE TABLE IF NOT EXISTS contradiction_resolutions (
                    pair_key TEXT PRIMARY KEY,
                    resolution TEXT NOT NULL
                        CHECK (resolution IN ('a_over_b', 'b_over_a', 'dismiss')),
                    created_at INTEGER NOT NULL
                );

                -- Contradiction sightings: history of detected pairs, so
                -- knowledge diffs can report "new contradictions since X".
                CREATE TABLE IF NOT EXISTS contradiction_sightings (
                    pair_key TEXT PRIMARY KEY,
                    file_a TEXT NOT NULL,
                    file_b TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0,
                    first_seen INTEGER NOT NULL,
                    last_seen INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sightings_first_seen
                    ON contradiction_sightings(first_seen);

                -- Obsidian wikilinks ([[Note]]) extracted at index time.
                -- These power backlink queries and the link-aware graph.
                CREATE TABLE IF NOT EXISTS wikilinks (
                    source_path TEXT NOT NULL,
                    target_raw TEXT NOT NULL,
                    target_key TEXT NOT NULL,
                    line INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (source_path, target_key, line)
                );
                CREATE INDEX IF NOT EXISTS idx_wikilinks_key
                    ON wikilinks(target_key);
                CREATE INDEX IF NOT EXISTS idx_wikilinks_source
                    ON wikilinks(source_path);
            """)

    @contextmanager
    def _conn(self):
        """Context manager for database connections."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # =========================================================================
    # File Operations
    # =========================================================================

    def upsert_file(self, record: FileRecord) -> None:
        """Insert or update a file record."""
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO files (path, mtime, size, frontmatter_hash, content_hash, indexed_at, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    mtime=excluded.mtime,
                    size=excluded.size,
                    frontmatter_hash=excluded.frontmatter_hash,
                    content_hash=excluded.content_hash,
                    indexed_at=excluded.indexed_at,
                    status=excluded.status
            """, (record.path, record.mtime, record.size, record.frontmatter_hash,
                  record.content_hash, record.indexed_at, record.status))

    def get_file(self, path: str) -> Optional[FileRecord]:
        """Get file record by path."""
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM files WHERE path = ?", (path,)).fetchone()
            if row:
                return FileRecord(**dict(row))
            return None

    def get_all_files(self) -> list[FileRecord]:
        """Get all file records."""
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM files").fetchall()
            return [FileRecord(**dict(row)) for row in rows]

    def get_files_by_status(self, status: str) -> list[FileRecord]:
        """Get files by status."""
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM files WHERE status = ?", (status,)).fetchall()
            return [FileRecord(**dict(row)) for row in rows]

    def mark_deleted(self, path: str) -> None:
        """Mark a file as deleted."""
        with self._conn() as conn:
            conn.execute("UPDATE files SET status = 'deleted' WHERE path = ?", (path,))

    def delete_file_record(self, path: str) -> None:
        """Permanently delete file record and associated chunks."""
        with self._conn() as conn:
            conn.execute("DELETE FROM chunks WHERE file_path = ?", (path,))
            conn.execute("DELETE FROM chunks_fts WHERE file_path = ?", (path,))
            conn.execute("DELETE FROM files WHERE path = ?", (path,))

    # =========================================================================
    # Chunk Operations
    # =========================================================================

    def upsert_chunk(self, record: ChunkRecord) -> None:
        """Insert or update a chunk record."""
        self.batch_upsert_chunks([record])

    def batch_upsert_chunks(self, records: list[ChunkRecord]) -> None:
        """Insert or update multiple chunk records in a single transaction."""
        if not records:
            return
        with self._conn() as conn:
            conn.executemany("""
                INSERT INTO chunks (id, file_path, chunk_index, heading_path, start_char, end_char,
                                   token_count, chunk_hash, vector_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    file_path=excluded.file_path,
                    chunk_index=excluded.chunk_index,
                    heading_path=excluded.heading_path,
                    start_char=excluded.start_char,
                    end_char=excluded.end_char,
                    token_count=excluded.token_count,
                    chunk_hash=excluded.chunk_hash,
                    vector_id=excluded.vector_id,
                    created_at=excluded.created_at
            """, [(r.id, r.file_path, r.chunk_index, r.heading_path,
                   r.start_char, r.end_char, r.token_count,
                   r.chunk_hash, r.vector_id, r.created_at) for r in records])

    def get_chunk(self, chunk_id: str) -> Optional[ChunkRecord]:
        """Get chunk by ID."""
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
            if row:
                return ChunkRecord(**dict(row))
            return None

    def get_chunks_by_id(self, chunk_id: str) -> list[dict]:
        """Look up a chunk by id (FTS table — works for all indexed chunks)."""
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT chunk_id AS id, file_path, heading_path
                FROM chunks_fts WHERE chunk_id = ?
            """, (chunk_id,)).fetchall()
            return [dict(r) for r in rows]

    def get_chunks_by_file(self, file_path: str) -> list[ChunkRecord]:
        """Get all chunks for a file."""
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM chunks WHERE file_path = ? ORDER BY chunk_index",
                               (file_path,)).fetchall()
            return [ChunkRecord(**dict(row)) for row in rows]

    def delete_chunks_by_file(self, file_path: str) -> None:
        """Delete all chunks for a file."""
        with self._conn() as conn:
            chunk_ids = [row[0] for row in
                        conn.execute("SELECT id FROM chunks WHERE file_path = ?", (file_path,))]
            if chunk_ids:
                placeholders = ",".join("?" * len(chunk_ids))
                conn.execute(f"DELETE FROM chunks_fts WHERE chunk_id IN ({placeholders})", chunk_ids)
            conn.execute("DELETE FROM chunks WHERE file_path = ?", (file_path,))

    # =========================================================================
    # FTS5 Keyword Search
    # =========================================================================

    def upsert_fts(self, chunk_id: str, content: str, heading_path: str, file_path: str) -> None:
        """Insert or update FTS5 entry for a chunk."""
        self.batch_upsert_fts([(chunk_id, content, heading_path, file_path)])

    def batch_upsert_fts(self, entries: list[tuple[str, str, str, str]]) -> None:
        """
        Insert or update multiple FTS5 entries in a single transaction.
        entries: list of (chunk_id, content, heading_path, file_path)
        """
        if not entries:
            return
        with self._conn() as conn:
            chunk_ids = [e[0] for e in entries]
            for i in range(0, len(chunk_ids), 500):
                batch_ids = chunk_ids[i:i + 500]
                placeholders = ",".join("?" * len(batch_ids))
                conn.execute(f"DELETE FROM chunks_fts WHERE chunk_id IN ({placeholders})", batch_ids)
            conn.executemany("""
                INSERT INTO chunks_fts (chunk_id, content, heading_path, file_path)
                VALUES (?, ?, ?, ?)
            """, entries)

    def delete_fts(self, chunk_id: str) -> None:
        """Delete FTS5 entry."""
        with self._conn() as conn:
            conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (chunk_id,))

    def keyword_search(self, query: str, k: int = 10) -> list[dict]:
        """
        Full-text search using FTS5 BM25 ranking.

        Returns list of dicts with: chunk_id, content, heading_path, file_path, rank
        """
        safe_query = _escape_fts5_query(query)
        if not safe_query:
            return []
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT chunk_id, content, heading_path, file_path,
                       bm25(chunks_fts) as rank
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY rank
                LIMIT ?
            """, (safe_query, k)).fetchall()
            return [dict(row) for row in rows]

    def get_all_fts_chunks(self, limit: int = 5000) -> list[dict]:
        """
        Get all indexed chunks with content (no query required).

        Returns list of dicts with: chunk_id, content, heading_path, file_path
        """
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT chunk_id, content, heading_path, file_path
                FROM chunks_fts
                LIMIT ?
            """, (limit,)).fetchall()
            return [dict(row) for row in rows]

    # =========================================================================
    # Supersession Lineage (temporal memory)
    # =========================================================================

    def add_supersession(self, new_path: str, old_path: str,
                         reason: Optional[str] = None) -> bool:
        """
        Record that `new_path` replaces `old_path`.

        Returns False (no-op) on a self-reference or duplicate.
        """
        if new_path == old_path:
            return False
        with self._conn() as conn:
            try:
                conn.execute("""
                    INSERT INTO supersessions (new_path, old_path, reason, created_at)
                    VALUES (?, ?, ?, ?)
                """, (new_path, old_path, reason, int(time.time() * 1000)))
                return True
            except sqlite3.IntegrityError:
                return False

    def get_supersessions(self) -> list[dict]:
        """All supersession records (newest first)."""
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT new_path, old_path, reason, created_at
                FROM supersessions ORDER BY created_at DESC
            """).fetchall()
            return [dict(r) for r in rows]

    def get_superseded_by(self, path: str) -> list[dict]:
        """Records where `path` was replaced (newest first)."""
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT new_path, old_path, reason, created_at
                FROM supersessions WHERE old_path = ?
                ORDER BY created_at DESC
            """, (path,)).fetchall()
            return [dict(r) for r in rows]

    def get_supersedes(self, path: str) -> list[dict]:
        """Records where `path` replaced something (newest first)."""
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT new_path, old_path, reason, created_at
                FROM supersessions WHERE new_path = ?
                ORDER BY created_at DESC
            """, (path,)).fetchall()
            return [dict(r) for r in rows]

    def is_superseded(self, path: str) -> bool:
        """True if any *indexed* (non-deleted) file currently replaces `path`."""
        with self._conn() as conn:
            row = conn.execute("""
                SELECT 1 FROM supersessions s
                JOIN files f ON f.path = s.new_path AND f.status != 'deleted'
                WHERE s.old_path = ?
                LIMIT 1
            """, (path,)).fetchone()
            return row is not None

    def remove_supersession(self, new_path: str, old_path: str) -> bool:
        """Delete a supersession link (undo)."""
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM supersessions WHERE new_path = ? AND old_path = ?",
                (new_path, old_path))
            return cur.rowcount > 0

    def superseded_file_map(self) -> dict[str, list[str]]:
        """
        Map of old_path -> [new_path, ...] considering only replacements whose
        new file is still indexed (non-deleted). Used to rank search results.
        """
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT old_path, new_path FROM supersessions s
                JOIN files f ON f.path = s.new_path AND f.status != 'deleted'
            """).fetchall()
        out: dict[str, list[str]] = {}
        for r in rows:
            out.setdefault(r["old_path"], []).append(r["new_path"])
        return out

    # =========================================================================
    # Contradiction Resolutions
    # =========================================================================

    def add_resolution(self, pair_key: str, resolution: str) -> bool:
        """
        Record a user decision for a contradiction pair.

        resolution: 'a_over_b' (supersede B by A), 'b_over_a', or 'dismiss'.
        Re-resolving overwrites the previous decision.
        """
        if resolution not in ("a_over_b", "b_over_a", "dismiss"):
            return False
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO contradiction_resolutions (pair_key, resolution, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(pair_key) DO UPDATE SET
                    resolution = excluded.resolution,
                    created_at = excluded.created_at
            """, (pair_key, resolution, int(time.time() * 1000)))
            return True

    def resolved_pair_keys(self) -> set[str]:
        """Keys of all resolved contradiction pairs."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT pair_key FROM contradiction_resolutions").fetchall()
            return {r["pair_key"] for r in rows}

    def get_resolution(self, pair_key: str) -> Optional[str]:
        """Resolution for a pair key, or None."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT resolution FROM contradiction_resolutions WHERE pair_key = ?",
                (pair_key,)).fetchone()
            return row["resolution"] if row else None

    def remove_resolution(self, pair_key: str) -> bool:
        """Forget a decision (pair will be re-reported on next scan)."""
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM contradiction_resolutions WHERE pair_key = ?",
                (pair_key,))
            return cur.rowcount > 0

    # =========================================================================
    # Contradiction Sightings (history for knowledge diff)
    # =========================================================================

    def record_sightings(self, pairs: list[dict], now_ms: Optional[int] = None) -> None:
        """
        Upsight detected contradiction pairs.

        pairs: list of dicts with pair_key, file_a, file_b, confidence.
        first_seen is preserved for known keys; last_seen always refreshed.
        """
        if not pairs:
            return
        now = int(now_ms if now_ms is not None else time.time() * 1000)
        with self._conn() as conn:
            conn.executemany("""
                INSERT INTO contradiction_sightings
                    (pair_key, file_a, file_b, confidence, first_seen, last_seen)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(pair_key) DO UPDATE SET
                    confidence = excluded.confidence,
                    last_seen = excluded.last_seen
            """, [(p["pair_key"], p["file_a"], p["file_b"],
                   float(p.get("confidence", 0)), now, now) for p in pairs])

    def sightings_since(self, since_ms: int) -> list[dict]:
        """Contradiction pairs first seen at/after `since_ms` (epoch ms)."""
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT pair_key, file_a, file_b, confidence, first_seen, last_seen
                FROM contradiction_sightings
                WHERE first_seen >= ?
                ORDER BY first_seen DESC
            """, (since_ms,)).fetchall()
            return [dict(r) for r in rows]

    def all_sightings(self) -> list[dict]:
        """Every recorded contradiction sighting."""
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT pair_key, file_a, file_b, confidence, first_seen, last_seen
                FROM contradiction_sightings
                ORDER BY first_seen DESC
            """).fetchall()
            return [dict(r) for r in rows]

    # =========================================================================
    # Wikilinks (Obsidian [[links]])
    # =========================================================================

    def replace_wikilinks(self, source_path: str,
                          links: list[tuple[str, str, int]]) -> None:
        """Replace every stored wikilink for a file.

        ``links`` is a list of ``(target_raw, target_key, line)`` tuples.
        """
        with self._conn() as conn:
            conn.execute(
                "DELETE FROM wikilinks WHERE source_path = ?", (source_path,)
            )
            if links:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO wikilinks
                        (source_path, target_raw, target_key, line)
                    VALUES (?, ?, ?, ?)
                    """,
                    [(source_path, raw, key, line) for raw, key, line in links],
                )

    def delete_wikilinks_for_source(self, source_path: str) -> None:
        """Remove all outgoing wikilinks recorded for a file."""
        with self._conn() as conn:
            conn.execute(
                "DELETE FROM wikilinks WHERE source_path = ?", (source_path,)
            )

    def get_wikilinks(self, source_path: str) -> list[dict]:
        """Outgoing wikilinks for a file, ordered by line."""
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT source_path, target_raw, target_key, line
                FROM wikilinks WHERE source_path = ?
                ORDER BY line
                """,
                (source_path,),
            ).fetchall()
            return [dict(r) for r in rows]

    def find_backlinks(self, path: str) -> list[dict]:
        """Links that point at ``path`` (by full path or by bare note name)."""
        keys = wikilink_keys_for_path(path)
        if not keys:
            return []
        placeholders = ",".join("?" for _ in keys)
        with self._conn() as conn:
            rows = conn.execute(
                f"""
                SELECT source_path, target_raw, target_key, line
                FROM wikilinks
                WHERE target_key IN ({placeholders}) AND source_path != ?
                ORDER BY source_path, line
                """,
                (*keys, path),
            ).fetchall()
            return [dict(r) for r in rows]

    def all_wikilinks(self) -> list[dict]:
        """Every stored wikilink (used by the graph)."""
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT source_path, target_raw, target_key, line
                FROM wikilinks ORDER BY source_path, line
                """
            ).fetchall()
            return [dict(r) for r in rows]

    # =========================================================================
    # Knowledge Snapshots (for `memora diff`)
    # =========================================================================

    def get_snapshot(self) -> Optional[dict]:
        """Last stored knowledge snapshot (JSON), or None."""
        raw = self.get_meta("knowledge_snapshot")
        if not raw:
            return None
        try:
            return json.loads(raw)
        except (ValueError, TypeError):
            return None

    def save_snapshot(self, snapshot: dict) -> None:
        """Persist a knowledge snapshot (JSON) under index_meta."""
        self.set_meta("knowledge_snapshot", json.dumps(snapshot, ensure_ascii=False))
        self.set_meta("knowledge_snapshot_at", str(int(time.time() * 1000)))

    def keyword_search_with_filters(self, query: str, k: int = 10,
                                    file_paths: Optional[list[str]] = None,
                                    tags: Optional[list[str]] = None) -> list[dict]:
        """Keyword search with optional filters (file_paths, tags via join)."""
        # For now, basic implementation - tags would need a tags table
        return self.keyword_search(query, k)

    # =========================================================================
    # Index Metadata
    # =========================================================================

    def set_meta(self, key: str, value: str) -> None:
        """Set index metadata."""
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO index_meta (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """, (key, value))

    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Get index metadata."""
        with self._conn() as conn:
            row = conn.execute("SELECT value FROM index_meta WHERE key = ?", (key,)).fetchone()
            return row[0] if row else default

    def get_index_stats(self) -> dict:
        """Get index statistics."""
        with self._conn() as conn:
            stats = {}
            stats["total_files"] = conn.execute("SELECT COUNT(*) FROM files WHERE status != 'deleted'").fetchone()[0]
            stats["total_chunks"] = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            stats["indexed_files"] = conn.execute("SELECT COUNT(*) FROM files WHERE status = 'indexed'").fetchone()[0]
            stats["modified_files"] = conn.execute("SELECT COUNT(*) FROM files WHERE status = 'modified'").fetchone()[0]
            stats["deleted_files"] = conn.execute("SELECT COUNT(*) FROM files WHERE status = 'deleted'").fetchone()[0]
            stats["embedding_model"] = self.get_meta("embedding_model", "unknown")
            stats["embedding_dimensions"] = int(self.get_meta("embedding_dimensions", "0"))
            stats["last_indexed"] = self.get_meta("last_indexed", "never")
            return stats


# =========================================================================
# Utility Functions
# =========================================================================

def _escape_fts5_query(query: str) -> str:
    """Escape FTS5 special characters to prevent syntax errors.

    FTS5 treats these as operators: " * - : ^ ( ) & | < > /
    Passing raw user input to MATCH can cause syntax errors or
    unexpected column references (e.g. "Capture" treated as column name).
    """
    if not query or not query.strip():
        return ""
    # Escape double quotes (FTS5 escape: double them)
    escaped = query.replace('"', '""')
    # Replace FTS5 operator characters with spaces to prevent syntax errors
    for ch in ['*', '-', ':', '^', '(', ')', '&', '|', '<', '>', '/', '\\']:
        escaped = escaped.replace(ch, ' ')
    # Collapse whitespace
    escaped = ' '.join(escaped.split())
    return escaped


def wikilink_keys_for_path(path: str) -> list[str]:
    """Matching keys for a note path: full path key plus bare stem key.

    ``"Projects/Threat Model.md"`` -> ``["projects/threat model", "threat model"]``
    """
    p = str(path).strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    if p.lower().endswith(".md"):
        p = p[:-3]
    p = p.strip().lower()
    if not p:
        return []
    keys = [p]
    stem = p.rsplit("/", 1)[-1]
    if stem and stem not in keys:
        keys.append(stem)
    return keys


def compute_hash(content: str) -> str:
    """Compute SHA256 hash of content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def generate_chunk_id(file_path: str, chunk_index: int) -> str:
    """Generate deterministic chunk ID."""
    return compute_hash(f"{file_path}:{chunk_index}")[:16]