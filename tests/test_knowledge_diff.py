"""
Tests for Knowledge Diff (snapshots, time windows, sightings history).
"""

import time

import pytest

from memora.knowledge_diff import (
    DiffReport,
    KnowledgeDiffEngine,
    parse_duration,
)
from memora.storage.metadata_store import MetadataStore


@pytest.fixture
def store(temp_dir):
    return MetadataStore(db_path=temp_dir / "diff.db")


@pytest.fixture
def seeded_store(store):
    """Store with two files indexed and one supersession."""
    from memora.storage.metadata_store import FileRecord

    now = int(time.time() * 1000)
    for path, content in [("a.md", "hash-a"), ("b.md", "hash-b")]:
        chunks_n = 2 if path == "a.md" else 1
        store.upsert_file(FileRecord(
            path=path, mtime=now, size=100,
            frontmatter_hash="f", content_hash=content,
            indexed_at=now, status="indexed"))
        for i in range(chunks_n):
            store.upsert_fts(f"{path}#{i}", f"content {i}", "", path)
            store.batch_upsert_chunks([type("C", (), {
                "id": f"{path}#{i}", "file_path": path, "chunk_index": i,
                "heading_path": "", "start_char": 0, "end_char": 10,
                "token_count": 5, "chunk_hash": f"h{i}",
                "vector_id": f"{path}#{i}", "created_at": now,
            })()])
    store.add_supersession("a.md", "b.md", reason="updated")
    return store


class TestParseDuration:
    def test_units(self):
        assert parse_duration("30s") == 30_000
        assert parse_duration("12m") == 720_000
        assert parse_duration("2h") == 7_200_000
        assert parse_duration("7d") == 604_800_000
        assert parse_duration("2w") == 1_209_600_000

    def test_case_insensitive(self):
        assert parse_duration("3D") == 259_200_000

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            parse_duration("2x")
        with pytest.raises(ValueError):
            parse_duration("")
        with pytest.raises(ValueError):
            parse_duration("week")


class TestSightings:
    def test_record_and_query(self, store):
        store.record_sightings([
            {"pair_key": "k1", "file_a": "a.md", "file_b": "b.md", "confidence": 0.7},
        ])
        assert len(store.all_sightings()) == 1
        assert store.sightings_since(0)[0]["pair_key"] == "k1"

    def test_first_seen_preserved_on_resight(self, store):
        now = int(time.time() * 1000)
        store.record_sightings(
            [{"pair_key": "k1", "file_a": "a", "file_b": "b", "confidence": 0.5}],
            now_ms=now)
        later = now + 5000
        store.record_sightings(
            [{"pair_key": "k1", "file_a": "a", "file_b": "b", "confidence": 0.9}],
            now_ms=later)
        rows = store.all_sightings()
        assert rows[0]["first_seen"] == now
        assert rows[0]["last_seen"] == later
        assert rows[0]["confidence"] == 0.9

    def test_sightings_since_filters(self, store):
        old = int(time.time() * 1000) - 1_000_000
        now = int(time.time() * 1000)
        store.record_sightings(
            [{"pair_key": "old", "file_a": "a", "file_b": "b", "confidence": 1}],
            now_ms=old)
        store.record_sightings(
            [{"pair_key": "new", "file_a": "c", "file_b": "d", "confidence": 1}],
            now_ms=now)
        keys = {r["pair_key"] for r in store.sightings_since(now - 10_000)}
        assert keys == {"new"}


class TestSnapshotDiff:
    def test_first_run_creates_baseline(self, seeded_store):
        engine = KnowledgeDiffEngine(metadata_store=seeded_store)
        report = engine.diff_against_snapshot(update=True)
        assert report.is_baseline is True
        assert seeded_store.get_snapshot() is not None

    def test_no_changes_after_baseline(self, seeded_store):
        engine = KnowledgeDiffEngine(metadata_store=seeded_store)
        engine.diff_against_snapshot(update=True)
        report = engine.diff_against_snapshot(update=False)
        assert report.is_baseline is False
        assert report.total_changes == 0

    def test_new_and_changed_and_vanished(self, seeded_store):
        from memora.storage.metadata_store import FileRecord

        engine = KnowledgeDiffEngine(metadata_store=seeded_store)
        engine.diff_against_snapshot(update=True)

        now = int(time.time() * 1000)
        # new file
        seeded_store.upsert_file(FileRecord(
            path="new.md", mtime=now, size=10, frontmatter_hash="f",
            content_hash="hash-new", indexed_at=now, status="indexed"))
        seeded_store.upsert_fts("new.md#0", "brand new", "", "new.md")
        # changed file
        seeded_store.upsert_file(FileRecord(
            path="a.md", mtime=now, size=10, frontmatter_hash="f",
            content_hash="hash-a-CHANGED", indexed_at=now, status="indexed"))
        # vanished file: remove b.md record
        seeded_store.delete_file_record("b.md")

        report = engine.diff_against_snapshot(update=False)
        assert report.new_files == ["new.md"]
        assert report.changed_files == ["a.md"]
        assert report.vanished_files == ["b.md"]
        assert report.total_changes == 3

    def test_new_supersession_detected(self, seeded_store):
        engine = KnowledgeDiffEngine(metadata_store=seeded_store)
        engine.diff_against_snapshot(update=True)
        seeded_store.add_supersession("c.md", "a.md", reason="rewrite")
        report = engine.diff_against_snapshot(update=False)
        assert any(s["new_path"] == "c.md" and s["old_path"] == "a.md"
                   for s in report.new_supersessions)

    def test_new_contradiction_detected(self, seeded_store):
        engine = KnowledgeDiffEngine(metadata_store=seeded_store)
        engine.diff_against_snapshot(update=True)
        seeded_store.record_sightings([
            {"pair_key": "fresh::pair", "file_a": "a.md", "file_b": "b.md",
             "confidence": 0.8},
        ])
        report = engine.diff_against_snapshot(update=False)
        assert any(c.get("pair_key") == "fresh::pair"
                   for c in report.new_contradictions)


class TestWindowDiff:
    def test_window_reports_recent_chunks(self, seeded_store):
        engine = KnowledgeDiffEngine(metadata_store=seeded_store)
        report = engine.diff_since("1w")
        assert report.mode == "window"
        # Both files were just created, so they appear as new knowledge
        assert set(report.new_files) == {"a.md", "b.md"}
        assert report.chunks_touched == 3

    def test_window_reports_supersessions(self, seeded_store):
        engine = KnowledgeDiffEngine(metadata_store=seeded_store)
        report = engine.diff_since("1w")
        assert any(s["new_path"] == "a.md" for s in report.new_supersessions)

    def test_window_reports_resolutions(self, seeded_store):
        seeded_store.add_resolution("p1", "a_over_b")
        engine = KnowledgeDiffEngine(metadata_store=seeded_store)
        report = engine.diff_since("1w")
        assert any(r["pair_key"] == "p1" for r in report.resolved_contradictions)

    def test_old_activity_excluded(self, seeded_store):
        # Re-write supersession with an ancient timestamp
        with seeded_store._conn() as conn:
            conn.execute("DELETE FROM supersessions")
            conn.execute(
                "INSERT INTO supersessions (new_path, old_path, reason, created_at)"
                " VALUES ('a.md', 'b.md', 'old', ?)",
                (int(time.time() * 1000) - 90 * 86400 * 1000,))
        engine = KnowledgeDiffEngine(metadata_store=seeded_store)
        report = engine.diff_since("2w")
        assert report.new_supersessions == []


class TestReportHelpers:
    def test_summary_line(self):
        r = DiffReport()
        r.new_files = ["a.md"]
        r.new_contradictions = [{"pair_key": "x"}]
        assert "1 new" in r.summary_line()
        assert "1 new contradictions" in r.summary_line()

    def test_to_dict(self):
        r = DiffReport()
        d = r.to_dict()
        assert {"mode", "new_files", "new_contradictions"} <= set(d.keys())
