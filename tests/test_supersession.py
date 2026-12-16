"""
Tests for temporal supersession: store, search demotion/lineage, CLI, MCP.
"""

import pytest

from memora.storage.metadata_store import MetadataStore
from memora.retrieval.hybrid_search import HybridSearch, SearchResult
from memora.retrieval.keyword_search import KeywordSearch


@pytest.fixture
def store(temp_dir):
    s = MetadataStore(db_path=temp_dir / "ss.db")
    s.upsert_fts("c1", "Docker networking uses bridge mode by default", "Net", "notes/old-setup.md")
    s.upsert_fts("c2", "Docker networking now uses host mode after the redesign", "Net", "notes/new-setup.md")
    s.upsert_fts("c3", "Unrelated gardening content about tomatoes", "", "life/garden.md")
    s.upsert_file.__self__  # noqa — ensure fixture binds
    return s


def _track_file(store: MetadataStore, path: str, status: str = "indexed"):
    """Mark a file as indexed so supersession joins apply."""
    import hashlib, time as _t
    from memora.storage.metadata_store import FileRecord
    store.upsert_file(FileRecord(
        path=path, mtime=0, size=10,
        frontmatter_hash=hashlib.sha256(b"f").hexdigest(),
        content_hash=hashlib.sha256(b"c").hexdigest(),
        indexed_at=int(_t.time() * 1000), status=status,
    ))


def _set_status(store: MetadataStore, path: str, status: str):
    """Re-upsert a file record with a different status."""
    import hashlib, time as _t
    from memora.storage.metadata_store import FileRecord
    store.upsert_file(FileRecord(
        path=path, mtime=0, size=10,
        frontmatter_hash=hashlib.sha256(b"f").hexdigest(),
        content_hash=hashlib.sha256(b"c").hexdigest(),
        indexed_at=int(_t.time() * 1000), status=status,
    ))


class TestSupersessionStore:
    def test_add_and_get(self, store):
        assert store.add_supersession("notes/new-setup.md", "notes/old-setup.md", reason="redesign")
        rows = store.get_supersessions()
        assert len(rows) == 1
        assert rows[0]["new_path"] == "notes/new-setup.md"
        assert rows[0]["reason"] == "redesign"

    def test_no_self_reference(self, store):
        assert store.add_supersession("a.md", "a.md") is False

    def test_duplicate_is_noop(self, store):
        store.add_supersession("b.md", "a.md")
        assert store.add_supersession("b.md", "a.md") is False
        assert len(store.get_supersessions()) == 1

    def test_directional_queries(self, store):
        store.add_supersession("new.md", "old.md")
        assert store.get_supersedes("new.md")[0]["old_path"] == "old.md"
        assert store.get_superseded_by("old.md")[0]["new_path"] == "new.md"
        assert store.get_superseded_by("new.md") == []
        assert store.get_supersedes("old.md") == []

    def test_is_superseded_requires_indexed_successor(self, store):
        store.add_supersession("new.md", "old.md")
        # Successor not indexed yet -> old file is NOT considered superseded
        assert store.is_superseded("old.md") is False
        _track_file(store, "new.md")
        assert store.is_superseded("old.md") is True
        # Successor deleted -> no longer supersedes
        _set_status(store, "new.md", "deleted")
        assert store.is_superseded("old.md") is False

    def test_remove(self, store):
        store.add_supersession("b.md", "a.md")
        assert store.remove_supersession("b.md", "a.md") is True
        assert store.remove_supersession("b.md", "a.md") is False
        assert store.get_supersessions() == []

    def test_superseded_file_map(self, store):
        store.add_supersession("new.md", "old.md")
        _track_file(store, "new.md")
        m = store.superseded_file_map()
        assert m == {"old.md": ["new.md"]}
        # Deleted successor drops out of the map
        _set_status(store, "new.md", "deleted")
        assert store.superseded_file_map() == {}


class TestSearchIntegration:
    def _search(self, store):
        return HybridSearch(keyword_search=KeywordSearch(metadata_store=store),
                            vector_search=None)

    def test_superseded_demoted_and_annotated(self, store):
        store.add_supersession("notes/new-setup.md", "notes/old-setup.md")
        _track_file(store, "notes/new-setup.md")

        results = self._search(store).search("docker networking", k=5)
        by_file = {r.file_path: r for r in results}
        old, new = by_file["notes/old-setup.md"], by_file["notes/new-setup.md"]

        assert old.superseded_by == ["notes/new-setup.md"]
        assert old.is_current is False
        assert new.superseded_by is None
        assert new.is_current is True
        # Current truth ranks above stale note
        assert results.index(new) < results.index(old)

    def test_disable_supersession(self, store):
        store.add_supersession("notes/new-setup.md", "notes/old-setup.md")
        _track_file(store, "notes/new-setup.md")
        results = self._search(store).search("docker networking", k=5,
                                             respect_supersession=False)
        by_file = {r.file_path: r for r in results}
        assert by_file["notes/old-setup.md"].superseded_by is None

    def test_no_links_no_annotation(self, store):
        results = self._search(store).search("docker networking", k=5)
        assert all(r.superseded_by is None for r in results)

    def test_result_dict_includes_lineage(self, store):
        store.add_supersession("notes/new-setup.md", "notes/old-setup.md")
        _track_file(store, "notes/new-setup.md")
        results = self._search(store).search("docker networking", k=5)
        old = next(r for r in results if "old-setup" in r.file_path)
        d = old.to_dict()
        assert d["superseded_by"] == ["notes/new-setup.md"]


class TestMCPTools:
    def test_supersede_and_list_tools_registered(self):
        import asyncio
        from memora.mcp.server import MemoraMCPServer

        async def main():
            srv = MemoraMCPServer()
            tools = await srv.server.list_tools()
            return [t.name for t in tools]

        names = asyncio.run(main())
        assert "supersede_note" in names
        assert "list_supersessions" in names
