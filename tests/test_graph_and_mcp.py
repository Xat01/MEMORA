"""
Tests for Semantic Graph, MCP tool exposure, and chunker Rust accelerator.
"""

import inspect
import json
import pytest

from memora.retrieval.graph import GraphBuilder, SemanticGraph, GraphEdge, render_html
from memora.retrieval.keyword_search import KeywordSearch
from memora.storage.metadata_store import MetadataStore


@pytest.fixture
def graph_store(temp_dir):
    """Metadata store seeded with themed chunks."""
    store = MetadataStore(db_path=temp_dir / "graph.db")
    docs = [
        ("c1", "Docker deployment configuration with compose files and volumes", "", "ops/deploy.md"),
        ("c2", "Docker compose setup for the deployment pipeline volumes", "", "ops/pipeline.md"),
        ("c3", "Gardening tips for tomatoes and peppers in summer", "", "life/garden.md"),
        ("c4", "Machine learning training pipeline configuration", "", "ai/training.md"),
        ("c5", "Neural network training and hyperparameter tuning setup", "", "ai/nn.md"),
    ]
    for cid, content, hp, fp in docs:
        store.upsert_fts(cid, content, hp, fp)
    return store


class TestGraphBuilder:
    def test_build_keyword_mode_all_nodes(self, graph_store):
        ks = KeywordSearch(metadata_store=graph_store)
        g = GraphBuilder(vector_search=None, keyword_search=ks).build()
        assert len(g.nodes) == 5

    def test_groups_by_top_folder(self, graph_store):
        ks = KeywordSearch(metadata_store=graph_store)
        g = GraphBuilder(vector_search=None, keyword_search=ks).build()
        groups = {n["id"]: n["group"] for n in g.nodes}
        assert groups["c1"] == "ops"
        assert groups["c3"] == "life"

    def test_related_chunks_get_edges(self, graph_store):
        ks = KeywordSearch(metadata_store=graph_store)
        g = GraphBuilder(vector_search=None, keyword_search=ks).build()
        edge_pairs = {frozenset((e.source, e.target)) for e in g.edges}
        # c1/c2 share docker, compose, volumes, deployment -> edge expected
        assert frozenset(("c1", "c2")) in edge_pairs

    def test_unrelated_chunk_isolated(self, graph_store):
        ks = KeywordSearch(metadata_store=graph_store)
        g = GraphBuilder(vector_search=None, keyword_search=ks).build()
        isolated = [e for e in g.edges if "c3" in (e.source, e.target)]
        assert isolated == []  # gardening has nothing in common

    def test_edges_capped_per_node(self, graph_store):
        ks = KeywordSearch(metadata_store=graph_store)
        g = GraphBuilder(vector_search=None, keyword_search=ks).build()
        count = {}
        for e in g.edges:
            count[e.source] = count.get(e.source, 0) + 1
            count[e.target] = count.get(e.target, 0) + 1
        assert all(v <= 6 for v in count.values())

    def test_diverse_sample_respects_limit(self, graph_store):
        ks = KeywordSearch(metadata_store=graph_store)
        g = GraphBuilder(vector_search=None, keyword_search=ks, max_nodes=3).build()
        assert len(g.nodes) <= 3

    def test_render_html_self_contained(self, graph_store):
        ks = KeywordSearch(metadata_store=graph_store)
        g = GraphBuilder(vector_search=None, keyword_search=ks).build()
        html = render_html(g)
        assert "cytoscape" in html
        assert "__DATA__" not in html  # placeholder replaced
        # Data payload is valid JSON embedded in the page
        start = html.index("const DATA = ") + len("const DATA = ")
        end = html.index(";\n", start)
        payload = json.loads(html[start:end])
        assert payload["nodes"] and payload["edges"]

    def test_stats(self, graph_store):
        ks = KeywordSearch(metadata_store=graph_store)
        g = GraphBuilder(vector_search=None, keyword_search=ks).build()
        s = g.stats
        assert s["nodes"] == 5
        assert s["files"] == 5
        assert "ops" in s["groups"]

    def test_vector_mode_falls_back_on_error(self, graph_store):
        """Broken vector search -> silent fallback to keyword graph."""
        class BrokenVector:
            def search(self, *a, **kw):
                raise RuntimeError("no provider")

        ks = KeywordSearch(metadata_store=graph_store)
        g = GraphBuilder(vector_search=BrokenVector(), keyword_search=ks).build()
        assert len(g.nodes) == 5  # keyword graph still built

    def test_l2_distances_produce_edges(self):
        """Regression: L2 metric with unnormalized embeddings yields large
        distances (23+). `1 - d` would go negative and reject every edge; the
        builder must use the bounded 1/(1+d) conversion instead."""
        from memora.retrieval.vector_search import VectorResult

        class FakeVector:
            """Mimics the real vault: L2 neighbor distances 23 / 199 / 225."""

            def search(self, *a, **kw):
                return [
                    VectorResult("n1", "content one", "a.md", 0, "", "",
                                 distance=0.5, similarity=0.5, score=0.5),
                    VectorResult("n2", "content two", "b.md", 0, "", "",
                                 distance=0.6, similarity=0.4, score=0.4),
                    VectorResult("n3", "content three", "c.md", 0, "", "",
                                 distance=0.7, similarity=0.3, score=0.3),
                ]

            def get_similar_chunks(self, chunk_id, k=5):
                # Every node sees the same ranked neighbors
                return [
                    VectorResult("n1", "content one", "a.md", 0, "", "",
                                 distance=23.0, similarity=-22.0, score=-22.0),
                    VectorResult("n2", "content two", "b.md", 0, "", "",
                                 distance=199.0, similarity=-198.0, score=-198.0),
                    VectorResult("n3", "content three", "c.md", 0, "", "",
                                 distance=225.0, similarity=-224.0, score=-224.0),
                ]

        class FakeKeyword:
            def search(self, *a, **kw):
                return []

        g = GraphBuilder(vector_search=FakeVector(), keyword_search=FakeKeyword(),
                         neighbors_per_node=3).build()
        # Weights: 1/24=0.042, 1/200=0.005, 1/226=0.0044.
        # Adaptive cutoff per node = 0.75 * 0.042 = 0.031 -> only the d=23
        # neighbor survives; the 199/225 ones are correctly rejected.
        pairs = {frozenset((e.source, e.target)) for e in g.edges}
        assert len(g.edges) >= 1
        for pair in pairs:
            ids = set(pair)
            assert "n2" not in ids or "n3" not in ids, \
                "edge between the two farthest nodes should not exist"

    def test_numpy_embeddings_dont_crash(self):
        """Regression: newer ChromaDB returns numpy arrays from collection.get;
        `not ndarray` raises ValueError. get_similar_chunks must handle it."""
        import numpy as np
        from unittest.mock import MagicMock
        from memora.retrieval.vector_search import VectorSearch

        mock_store = MagicMock()
        mock_store.get.return_value = {
            "ids": ["c1"],
            "embeddings": np.array([[0.1, 0.2, 0.3]]),
        }

        vs = VectorSearch(vector_store=mock_store)
        mock_store.query.return_value = {"ids": [[]], "documents": [[]],
                                         "metadatas": [[]], "distances": [[]]}
        # Must not raise; returns [] because query found nothing
        assert vs.get_similar_chunks("c1", k=3) == []


class TestGetAllFtsChunks:
    def test_returns_all_without_query(self, graph_store):
        rows = graph_store.get_all_fts_chunks()
        assert len(rows) == 5
        assert {"chunk_id", "content", "heading_path", "file_path"} <= set(rows[0].keys())

    def test_respects_limit(self, graph_store):
        assert len(graph_store.get_all_fts_chunks(limit=2)) == 2


class TestMCPExposure:
    def test_memory_manager_search_accepts_lens_rerank(self):
        from memora.memory.manager import MemoryManager
        sig = inspect.signature(MemoryManager.search)
        assert "lens" in sig.parameters
        assert "rerank" in sig.parameters

    def test_memory_manager_get_context_accepts_lens_rerank(self):
        from memora.memory.manager import MemoryManager
        sig = inspect.signature(MemoryManager.get_context)
        assert "lens" in sig.parameters
        assert "rerank" in sig.parameters

    def test_mcp_server_registers_new_tools(self):
        import asyncio
        from memora.mcp.server import MemoraMCPServer

        async def main():
            srv = MemoraMCPServer()
            tools = await srv.server.list_tools()
            return [t.name for t in tools]

        names = asyncio.run(main())
        for expected in ("memorize", "search_memory", "get_context", "list_sources",
                         "reindex", "list_lenses", "find_contradictions"):
            assert expected in names, f"{expected} not registered"

    def test_mcp_search_exposes_lens_rerank_params(self):
        import asyncio
        from memora.mcp.server import MemoraMCPServer

        async def main():
            srv = MemoraMCPServer()
            tools = await srv.server.list_tools()
            sm = next(t for t in tools if t.name == "search_memory")
            gc = next(t for t in tools if t.name == "get_context")
            return sm.input_schema["properties"], gc.input_schema["properties"]

        sm_props, gc_props = asyncio.run(main())
        assert "lens" in sm_props and "rerank" in sm_props
        assert "lens" in gc_props and "rerank" in gc_props

    def test_list_lenses_tool_returns_descriptions(self):
        import asyncio
        from memora.mcp.server import MemoraMCPServer

        async def main():
            srv = MemoraMCPServer()
            tools = await srv.server.list_tools()
            ll = next(t for t in tools if t.name == "list_lenses")
            return ll

        tool = asyncio.run(main())
        assert "lens" in tool.description.lower()


class TestChunkerRustAccelerator:
    def test_rust_available_check(self):
        from memora.ingestion.chunker import _rust_chunker_available
        # Returns a bool either way; True when wheel installed, False otherwise
        assert isinstance(_rust_chunker_available(), bool)

    def test_chunker_has_no_rust_flag(self):
        from memora.ingestion.chunker import Chunker
        c = Chunker()
        assert c._no_rust is False

    def test_fallback_outputs_match(self, temp_dir):
        """Rust and Python paths must produce identical chunk texts."""
        import os
        from memora.ingestion.chunker import chunk_vault_file, Chunker
        from memora.ingestion.vault_reader import VaultFile
        import importlib

        md = "# Doc\n\n" + ("Paragraph with sentences. More content here for chunking. " * 40)
        vf = VaultFile(path="x.md", name="x.md", stem="x", content=md,
                       frontmatter={}, tags=[], size=len(md), mtime=0)

        with_rust = chunk_vault_file(vf)

        # Python-only path
        c = Chunker()
        c._no_rust = True
        python_only = chunk_vault_file(vf, c)

        assert [x.text for x in with_rust] == [x.text for x in python_only]
        assert [x.chunk_hash for x in with_rust] == [x.chunk_hash for x in python_only]
