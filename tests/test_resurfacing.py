"""
Tests for Memory Resurfacing (decay scoring, stale ranking, MCP tool).
"""

import time

import pytest

from memora.memory.resurfacing import ResurfacingEngine, ResurfacedMemory
from memora.storage.metadata_store import FileRecord, MetadataStore

DAY_MS = 86_400_000


def _seed(store: MetadataStore, files: dict):
    """files: {path: (age_days, chunk_count)}"""
    now = int(time.time() * 1000)
    for path, (age_days, chunk_count) in files.items():
        ts = now - int(age_days * DAY_MS)
        store.upsert_file(FileRecord(
            path=path, mtime=ts, size=100, frontmatter_hash="f",
            content_hash=f"hash-{path}", indexed_at=ts, status="indexed"))
        records = []
        for i in range(chunk_count):
            heading = f"H{i}" if i == 0 else ""
            store.upsert_fts(f"{path}#{i}", f"content {i}", heading, path)
            records.append(type("C", (), {
                "id": f"{path}#{i}", "file_path": path, "chunk_index": i,
                "heading_path": heading, "start_char": 0, "end_char": 10,
                "token_count": 5, "chunk_hash": f"h{i}",
                "vector_id": f"{path}#{i}", "created_at": ts,
            })())
        store.batch_upsert_chunks(records)


class TestDecay:
    def test_strength_half_life(self):
        engine = ResurfacingEngine(half_life_days=90, now_ms=int(time.time() * 1000))
        now = int(time.time() * 1000)
        assert engine.strength(now) == 1.0
        assert abs(engine.strength(now - 90 * DAY_MS) - 0.5) < 0.01
        assert abs(engine.strength(now - 180 * DAY_MS) - 0.25) < 0.01

    def test_older_is_weaker(self):
        engine = ResurfacingEngine(now_ms=int(time.time() * 1000))
        now = int(time.time() * 1000)
        assert engine.strength(now - 10 * DAY_MS) > engine.strength(now - 300 * DAY_MS)


class TestResurface:
    @pytest.fixture
    def store(self, temp_dir):
        s = MetadataStore(db_path=temp_dir / "resurf.db")
        _seed(s, {
            "fresh.md": (5, 1),        # recent — excluded by min_age
            "old-big.md": (200, 5),    # stale + big — top candidate
            "old-small.md": (200, 1),  # stale + small — lower rank
            "ancient.md": (400, 2),    # very stale — near-zero strength
        })
        return s

    def test_excludes_fresh_notes(self, store):
        engine = ResurfacingEngine(metadata_store=store)
        paths = [i.path for i in engine.resurface(min_age_days=60)]
        assert "fresh.md" not in paths
        assert {"old-big.md", "old-small.md", "ancient.md"} == set(paths)

    def test_ranks_by_stale_score(self, store):
        engine = ResurfacingEngine(metadata_store=store)
        items = engine.resurface(min_age_days=60)
        # ancient (oldest) or old-big (most important) lead; fresh never
        assert items[0].path in ("ancient.md", "old-big.md")
        # big stale note outranks small stale note of same age
        big_rank = next(i for i, x in enumerate(items) if x.path == "old-big.md")
        small_rank = next(i for i, x in enumerate(items) if x.path == "old-small.md")
        assert big_rank < small_rank

    def test_strength_bounds_and_fields(self, store):
        engine = ResurfacingEngine(metadata_store=store)
        items = engine.resurface(min_age_days=60)
        for item in items:
            assert 0.0 < item.strength < 1.0
            assert item.chunk_count >= 1
            assert 0.0 <= item.importance <= 1.0
            assert item.stale_score == pytest.approx(
                item.importance * (1 - item.strength), abs=1e-6)

    def test_superseded_notes_excluded(self, store):
        store.add_supersession("new-version.md", "old-big.md", reason="rewritten")
        _seed(store, {"new-version.md": (2, 1)})
        engine = ResurfacingEngine(metadata_store=store)
        paths = [i.path for i in engine.resurface(min_age_days=60)]
        assert "old-big.md" not in paths
        assert "old-big.md" in [i.path for i in engine.resurface(
            min_age_days=60, include_superseded=True)]

    def test_limit(self, store):
        engine = ResurfacingEngine(metadata_store=store)
        assert len(engine.resurface(limit=2, min_age_days=60)) == 2

    def test_min_age_filter(self, store):
        engine = ResurfacingEngine(metadata_store=store)
        paths = [i.path for i in engine.resurface(min_age_days=300)]
        assert paths == ["ancient.md"]


class TestMCPSurface:
    def test_resurface_tool_registered(self):
        import asyncio
        from memora.mcp.server import MemoraMCPServer

        async def main():
            srv = MemoraMCPServer()
            tools = await srv.server.list_tools()
            return [t.name for t in tools]

        names = asyncio.run(main())
        assert "resurface_memories" in names
