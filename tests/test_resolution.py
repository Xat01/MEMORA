"""
Tests for contradiction resolution workflow: store, detector integration,
supersession linking, MCP tool registration.
"""

import pytest

from memora.storage.metadata_store import MetadataStore
from memora.retrieval.keyword_search import KeywordSearch
from memora.memory.contradiction import (
    ContradictionDetector, ContradictionPair, pair_key, analyze_pair,
)


@pytest.fixture
def setup(temp_dir):
    store = MetadataStore(db_path=temp_dir / "res.db")
    store.upsert_fts("chunk1", "The sync API blocks the caller until complete.", "", "a.md")
    store.upsert_fts("chunk2", "Use the async API, it never blocks the caller.", "", "b.md")
    ks = KeywordSearch(metadata_store=store)
    detector = ContradictionDetector(vector_search=None, keyword_search=ks, store=store)
    return store, detector


def _make_pair(id_a="chunk1", id_b="chunk2"):
    return ContradictionPair(
        chunk_id_a=id_a, chunk_id_b=id_b,
        file_path_a="a.md", file_path_b="b.md",
        content_a="The sync API blocks.", content_b="The async API never blocks.",
        signals=["test"], confidence=0.9,
    )


class TestPairKey:
    def test_order_independent(self):
        assert pair_key("a", "b") == pair_key("b", "a")

    def test_distinct_pairs(self):
        assert pair_key("a", "b") != pair_key("a", "c")


class TestResolutionStore:
    def test_add_and_get(self, setup):
        store, _ = setup
        key = pair_key("chunk1", "chunk2")
        assert store.add_resolution(key, "a_over_b")
        assert store.get_resolution(key) == "a_over_b"
        assert store.resolved_pair_keys() == {key}

    def test_invalid_resolution_rejected(self, setup):
        store, _ = setup
        assert store.add_resolution("k", "whatever") is False

    def test_re_resolve_overwrites(self, setup):
        store, _ = setup
        key = pair_key("x", "y")
        store.add_resolution(key, "dismiss")
        store.add_resolution(key, "a_over_b")
        assert store.get_resolution(key) == "a_over_b"

    def test_remove(self, setup):
        store, _ = setup
        key = pair_key("x", "y")
        store.add_resolution(key, "dismiss")
        assert store.remove_resolution(key) is True
        assert store.get_resolution(key) is None


class TestDetectorResolution:
    def test_resolved_pairs_excluded(self, setup):
        store, detector = setup
        pairs = detector.detect()
        assert len(pairs) >= 1
        detector.resolve(pairs[0], "dismiss")
        # Re-detect: the resolved pair must not reappear
        assert detector.detect() == []

    def test_a_over_b_creates_supersession(self, setup):
        store, detector = setup
        pair = _make_pair()
        detector.resolve(pair, "a_over_b")
        links = store.get_supersessions()
        assert len(links) == 1
        assert links[0]["new_path"] == "a.md"
        assert links[0]["old_path"] == "b.md"
        assert "contradiction resolved" in links[0]["reason"]

    def test_b_over_a_creates_reverse_supersession(self, setup):
        store, detector = setup
        detector.resolve(_make_pair(), "b_over_a")
        link = store.get_supersessions()[0]
        assert link["new_path"] == "b.md"
        assert link["old_path"] == "a.md"

    def test_dismiss_creates_no_supersession(self, setup):
        store, detector = setup
        detector.resolve(_make_pair(), "dismiss")
        assert store.get_supersessions() == []
        assert store.resolved_pair_keys() == {pair_key("chunk1", "chunk2")}

    def test_invalid_resolution_noop(self, setup):
        store, detector = setup
        assert detector.resolve(_make_pair(), "banana") is False
        assert store.get_supersessions() == []

    def test_exclude_resolved_flag(self, setup):
        store, detector = setup
        pairs = detector.detect()
        detector.resolve(pairs[0], "dismiss")
        # With exclude_resolved=False the pair comes back
        detector2 = ContradictionDetector(vector_search=None,
                                          keyword_search=detector.keyword_search,
                                          store=store, exclude_resolved=False)
        assert len(detector2.detect()) == len(pairs)


class TestMCPResolveTool:
    def test_resolve_contradiction_registered(self):
        import asyncio
        from memora.mcp.server import MemoraMCPServer

        async def main():
            srv = MemoraMCPServer()
            tools = await srv.server.list_tools()
            return [t.name for t in tools]

        names = asyncio.run(main())
        assert "resolve_contradiction" in names

    def test_get_chunks_by_id(self, setup):
        store, _ = setup
        rows = store.get_chunks_by_id("chunk1")
        assert len(rows) == 1
        assert rows[0]["file_path"] == "a.md"
        assert store.get_chunks_by_id("missing") == []
