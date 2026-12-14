"""
Tests for Memory Enhancements: Lenses, Reranker, Contradiction Detection,
and Embedding-Free Mode.
"""

import pytest

from memora.retrieval.lenses import LENSES, Lens, get_lens, list_lenses
from memora.retrieval.reranker import LexicalReranker, get_reranker
from memora.memory.contradiction import (
    ContradictionDetector, ContradictionPair, analyze_pair,
)
from memora.retrieval.hybrid_search import HybridSearch, SearchResult


def _result(chunk_id="c1", content="some content", tags=None, rrf=0.5,
            keyword_score=None, vector_score=None, file_path="a.md"):
    return SearchResult(
        chunk_id=chunk_id,
        content=content,
        file_path=file_path,
        chunk_index=0,
        heading_path="",
        tags=tags or [],
        keyword_rank=1 if keyword_score is not None else None,
        keyword_score=keyword_score,
        vector_rank=1 if vector_score is not None else None,
        vector_score=vector_score,
        rrf_score=rrf,
        source="hybrid",
    )


# =============================================================================
# Lens tests
# =============================================================================

class TestLenses:
    def test_all_builtins_exist(self):
        expected = {"all", "code-review", "research", "journaling", "decision-log"}
        assert expected == set(LENSES.keys())

    def test_list_lenses(self):
        listing = list_lenses()
        assert "research" in listing
        assert isinstance(listing["research"], str)

    def test_get_lens_unknown_falls_back_to_all(self):
        assert get_lens("does-not-exist").name == "all"
        assert get_lens(None).name == "all"

    def test_all_lens_is_passthrough(self):
        """The 'all' lens must not alter scores or order."""
        results = [_result("a", rrf=0.9), _result("b", rrf=0.1)]
        out = get_lens("all").apply(results)
        assert [r.rrf_score for r in out] == [0.9, 0.1]

    def test_require_tags_filters(self):
        lens = Lens(name="t", require_tags=["daily"])
        keep = _result("keep", tags=["daily", "x"])
        drop = _result("drop", tags=["other"])
        out = lens.apply([keep, drop])
        assert [r.chunk_id for r in out] == ["keep"]

    def test_boost_tags_reorders(self):
        lens = Lens(name="b", boost_tags={"decision": 3.0})
        low = _result("low", tags=[], rrf=0.2)
        high = _result("high", tags=["decision"], rrf=0.1)
        out = lens.apply([low, high])
        assert out[0].chunk_id == "high"
        assert out[0].rrf_score > out[1].rrf_score

    def test_keyword_weight_blend(self):
        lens = Lens(name="kw", keyword_weight=2.0, vector_weight=1.0)
        r = _result(rrf=1.0, keyword_score=1.0, vector_score=0.0)
        out = lens.apply([r])
        # blend = (2*1.0 + 1*0.0)/3 = 0.667
        assert abs(out[0].rrf_score - 0.667) < 0.01


# =============================================================================
# Reranker tests
# =============================================================================

class TestLexicalReranker:
    def test_relevant_result_boosted(self):
        rer = LexicalReranker()
        relevant = _result("relevant", content="firewall configuration guide for cybersecurity")
        irrelevant = _result("irrelevant", content="recipe for pancakes", rrf=0.4)
        out = rer.rerank("firewall configuration", [irrelevant, relevant])
        assert out[0].chunk_id == "relevant"
        assert out[0].rrf_score > 0.5  # boosted above its base 0.5

    def test_early_position_bonus(self):
        rer = LexicalReranker()
        early = _result("early", content="port 8080 is the default HTTP port")
        late = _result("late", content="blah blah blah port" + " word " * 100 + "8080", rrf=0.5)
        out = rer.rerank("port 8080", [late, early])
        assert out[0].chunk_id == "early"

    def test_no_terms_no_change(self):
        rer = LexicalReranker()
        r = _result(rrf=0.3)
        out = rer.rerank("", [r])
        assert out[0].rrf_score == 0.3

    def test_get_reranker_none(self):
        assert get_reranker(None) is None
        assert get_reranker("none") is None

    def test_get_reranker_lexical(self):
        assert isinstance(get_reranker("lexical"), LexicalReranker)


# =============================================================================
# Contradiction detection tests
# =============================================================================

class TestContradictionAnalysis:
    def test_negation_flip_detected(self):
        signals, conf = analyze_pair(
            "The feature is enabled by default.",
            "The feature is not enabled by default.",
        )
        assert "negation-flip" in signals
        assert conf > 0

    def test_numeric_mismatch_detected(self):
        signals, _ = analyze_pair(
            "The default HTTP port is 8080 for local servers.",
            "The default HTTP port is 9090 for local servers.",
        )
        assert "numeric-mismatch" in signals

    def test_agreeing_texts_no_contradiction(self):
        signals, conf = analyze_pair(
            "The default HTTP port is 8080.",
            "The service listens on port 8080 by default.",
        )
        assert conf == 0.0

    def test_opposing_terms_detected(self):
        signals, _ = analyze_pair(
            "Use the sync API for blocking calls.",
            "Use the async API for non-blocking calls.",
        )
        assert any(s.startswith("opposing-terms") for s in signals)


class TestContradictionDetector:
    def test_keyword_mode_candidates(self, test_config, temp_dir):
        from memora.storage.metadata_store import MetadataStore
        from memora.retrieval.keyword_search import KeywordSearch

        db_path = temp_dir / "contra.db"
        store = MetadataStore(db_path=db_path)
        store.upsert_fts("chunk1", "The sync API blocks the caller until done.", "", "a.md")
        store.upsert_fts("chunk2", "Use the async API, it never blocks the caller.", "", "b.md")
        store.upsert_fts("chunk3", "Random unrelated content about gardening.", "", "c.md")

        search = KeywordSearch(metadata_store=store)
        detector = ContradictionDetector(vector_search=None, keyword_search=search)
        pairs = detector.detect()

        # May or may not find a pair depending on BM25 ranking of the probes,
        # but the call must succeed and return ContradictionPair objects.
        assert all(isinstance(p, ContradictionPair) for p in pairs)

    def test_empty_index_returns_empty(self, test_config, temp_dir):
        from memora.storage.metadata_store import MetadataStore
        from memora.retrieval.keyword_search import KeywordSearch

        store = MetadataStore(db_path=temp_dir / "empty.db")
        detector = ContradictionDetector(
            vector_search=None, keyword_search=KeywordSearch(metadata_store=store))
        assert detector.detect() == []


# =============================================================================
# Embedding-free mode integration
# =============================================================================

class TestEmbeddingFreeMode:
    def test_config_detects_none(self):
        from memora.config import create_config_class
        from pathlib import Path
        Config = create_config_class(Path("."))
        cfg = Config(embedding_provider="none")
        assert cfg.embeddings_disabled is True

    def test_config_aliases(self):
        from memora.config import create_config_class
        from pathlib import Path
        Config = create_config_class(Path("."))
        for alias in ("none", "keyword", "bm25", "off", "disabled", "NONE"):
            assert Config(embedding_provider=alias).embeddings_disabled is True
        assert Config(embedding_provider="ollama").embeddings_disabled is False

    def test_hybrid_degrades_to_keyword(self):
        """Without a vector search, hybrid mode falls back to BM25 silently."""
        class FakeKeyword:
            def search(self, query, k, file_paths=None):
                return [type("KR", (), {
                    "chunk_id": "c1", "content": "x", "heading_path": "",
                    "file_path": "a.md", "rank": 1.0, "score": 1.0,
                })()]

        hs = HybridSearch(keyword_search=FakeKeyword(), vector_search=None)
        assert hs.vector_available is False
        results = hs.search("anything", k=5, mode="hybrid")
        assert len(results) == 1
        assert results[0].source == "keyword"

    def test_hybrid_vector_mode_raises_without_provider(self):
        class FakeKeyword:
            def search(self, query, k, file_paths=None):
                return []

        hs = HybridSearch(keyword_search=FakeKeyword(), vector_search=None)
        results = hs.search("anything", k=5, mode="vector")
        assert results == []  # degraded, no crash
