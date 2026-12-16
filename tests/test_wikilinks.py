"""Tests for Obsidian wikilink parsing, storage, and backlink queries."""

from types import SimpleNamespace
from pathlib import Path
from unittest.mock import MagicMock

from memora.ingestion.wikilinks import (
    extract_wikilinks,
    link_index,
    normalize_target,
    target_key,
)
from memora.ingestion.vault_reader import VaultReader
from memora.ingestion.indexer import Indexer
from memora.storage.metadata_store import (
    MetadataStore,
    wikilink_keys_for_path,
)


class TestParsing:
    def test_simple_link(self) -> None:
        links = extract_wikilinks("See [[Threat Model]] for details.")
        assert len(links) == 1
        assert links[0].target == "Threat Model"
        assert links[0].key == "threat model"
        assert links[0].line == 1
        assert links[0].raw == "[[Threat Model]]"

    def test_alias_and_heading(self) -> None:
        text = "[[Threat Model|TM]]\n[[Threat Model#Mitigations]]"
        links = extract_wikilinks(text)
        assert [l.target for l in links] == ["Threat Model", "Threat Model"]

    def test_folder_and_extension(self) -> None:
        links = extract_wikilinks("[[Projects/Threat Model.md]]")
        assert links[0].target == "Projects/Threat Model"
        assert links[0].key == "projects/threat model"

    def test_embed(self) -> None:
        links = extract_wikilinks("![[Architecture Diagram]]")
        assert links[0].target == "Architecture Diagram"

    def test_intra_note_heading_ignored(self) -> None:
        assert extract_wikilinks("[[#Local Heading]]") == []

    def test_same_target_different_lines(self) -> None:
        links = extract_wikilinks("[[Note]]\ntext\n[[Note]]")
        assert [l.line for l in links] == [1, 3]

    def test_duplicate_on_same_line_deduped(self) -> None:
        links = extract_wikilinks("[[Note]] and [[Note]]")
        assert len(links) == 1

    def test_multiple_links(self) -> None:
        links = extract_wikilinks("[[A]] then [[B|bee]] then [[C#head]]")
        assert [l.target for l in links] == ["A", "B", "C"]

    def test_normalize_and_key(self) -> None:
        assert normalize_target("./Projects/Note.md") == "Projects/Note"
        assert target_key("Projects\\Note.md") == "projects/note"

    def test_link_index_counts(self) -> None:
        links = extract_wikilinks("[[A]]\n[[A]]\n[[B]]")
        counts = link_index(links)
        assert counts["a"] == 2
        assert counts["b"] == 1


class TestPathKeys:
    def test_full_and_stem(self) -> None:
        assert wikilink_keys_for_path("Projects/Threat Model.md") == [
            "projects/threat model", "threat model",
        ]

    def test_bare_name(self) -> None:
        assert wikilink_keys_for_path("Note") == ["note"]

    def test_empty(self) -> None:
        assert wikilink_keys_for_path("") == []


class TestStore:
    def _store(self, tmp_path: Path) -> MetadataStore:
        return MetadataStore(db_path=tmp_path / "memora.db")

    def test_replace_and_get(self, tmp_path: Path) -> None:
        store = self._store(tmp_path)
        store.replace_wikilinks("A.md", [("[[B]]", "b", 1), ("[[C|see]]", "c", 4)])

        links = store.get_wikilinks("A.md")
        assert [(l["target_key"], l["line"]) for l in links] == [("b", 1), ("c", 4)]

    def test_replace_clears_previous(self, tmp_path: Path) -> None:
        store = self._store(tmp_path)
        store.replace_wikilinks("A.md", [("[[B]]", "b", 1)])
        store.replace_wikilinks("A.md", [])
        assert store.get_wikilinks("A.md") == []

    def test_backlinks_by_path_and_stem(self, tmp_path: Path) -> None:
        store = self._store(tmp_path)
        store.replace_wikilinks("A.md", [("[[Projects/B]]", "projects/b", 1)])
        store.replace_wikilinks("C.md", [("[[B]]", "b", 2)])

        # A full-path query matches both qualified and bare-name links.
        by_path = store.find_backlinks("Projects/B.md")
        assert {r["source_path"] for r in by_path} == {"A.md", "C.md"}

        # A bare-name query matches only bare-name links (unqualified).
        by_stem = store.find_backlinks("B")
        assert {r["source_path"] for r in by_stem} == {"C.md"}

    def test_backlinks_exclude_self(self, tmp_path: Path) -> None:
        store = self._store(tmp_path)
        store.replace_wikilinks("B.md", [("[[B]]", "b", 1)])
        assert store.find_backlinks("B.md") == []

    def test_delete_for_source(self, tmp_path: Path) -> None:
        store = self._store(tmp_path)
        store.replace_wikilinks("A.md", [("[[B]]", "b", 1)])
        store.delete_wikilinks_for_source("A.md")
        assert store.all_wikilinks() == []
        assert store.find_backlinks("B.md") == []


class _FakeProvider:
    model_name = "test"
    dimensions = 3

    def generate_embeddings(self, texts):
        return SimpleNamespace(embeddings=[[0.0, 0.0, 0.0] for _ in texts])


class TestIndexerIntegration:
    def _indexer(self, tmp_path: Path) -> tuple[Indexer, MetadataStore]:
        vault = tmp_path / "vault"
        vault.mkdir()
        (vault / "A.md").write_text(
            "# A\n\nSee [[B]] and [[Projects/C|C-note]].\n", encoding="utf-8"
        )
        (vault / "B.md").write_text("# B\n\nNo links.\n", encoding="utf-8")
        (vault / "Projects").mkdir()
        (vault / "Projects" / "C.md").write_text("# C\n\nBack to [[A]].\n", encoding="utf-8")

        store = MetadataStore(db_path=tmp_path / "memora.db")
        indexer = Indexer(
            metadata_store=store,
            vector_store=MagicMock(),
            embedding_provider=_FakeProvider(),
            vault_reader=VaultReader(vault_path=vault),
        )
        return indexer, store

    def test_index_captures_links(self, tmp_path: Path) -> None:
        indexer, store = self._indexer(tmp_path)
        stats = indexer.index()
        assert stats.errors == []

        links = store.get_wikilinks("A.md")
        assert {l["target_key"] for l in links} == {"b", "projects/c"}

        backlinks = store.find_backlinks("B.md")
        assert [b["source_path"] for b in backlinks] == ["A.md"]

        # C links back to A
        a_backlinks = store.find_backlinks("A.md")
        assert [b["source_path"] for b in a_backlinks] == ["Projects/C.md"]

    def test_delete_removes_links(self, tmp_path: Path) -> None:
        indexer, store = self._indexer(tmp_path)
        indexer.index()
        assert store.find_backlinks("B.md")

        (tmp_path / "vault" / "A.md").unlink()
        indexer.index()

        assert store.get_wikilinks("A.md") == []
        assert store.find_backlinks("B.md") == []
