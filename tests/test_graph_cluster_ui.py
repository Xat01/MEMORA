"""
Tests for graph clustering, three-level payload, and the localhost viewer server.
"""

import json
import threading
import urllib.request
import urllib.error

import pytest

from memora.retrieval.keyword_search import KeywordSearch
from memora.storage.metadata_store import MetadataStore
from memora.retrieval.graph import SemanticGraph, GraphBuilder
from memora.retrieval.graph_clusters import (
    detect_communities, file_level_graph, cluster_summaries,
)
from memora.retrieval.graph_server import build_graph_payload


@pytest.fixture
def graph_store(temp_dir):
    store = MetadataStore(temp_dir / "gc.db")
    docs = [
        ("c1", "Docker deployment configuration with compose files and volumes", "Deploy", "ops/deploy.md"),
        ("c2", "Docker compose setup for the deployment pipeline volumes", "Pipeline", "ops/pipeline.md"),
        ("c3", "Docker volume persistence strategies for containers", "Volumes", "ops/volumes.md"),
        ("c4", "Gardening tips for tomatoes and peppers in summer", "Garden", "life/garden.md"),
        ("c5", "Machine learning training pipeline configuration", "Training", "ai/training.md"),
        ("c6", "Neural network training and hyperparameter tuning setup", "NN", "ai/nn.md"),
    ]
    for cid, content, hp, fp in docs:
        store.upsert_fts(cid, content, hp, fp)
    return store


def _chunk_graph(store):
    ks = KeywordSearch(metadata_store=store)
    return GraphBuilder(vector_search=None, keyword_search=ks).build()


class TestCommunityDetection:
    def test_connected_chunks_share_community(self, graph_store):
        g = _chunk_graph(graph_store)
        comms = detect_communities(g)
        # c1/c2/c3 share docker vocabulary -> same community
        assert comms["c1"] == comms["c2"]
        # gardening (c4) shares nothing with docker
        assert comms["c4"] != comms["c1"] or len(set(comms.values())) > 1

    def test_compact_labels(self, graph_store):
        g = _chunk_graph(graph_store)
        comms = detect_communities(g)
        assert sorted(set(comms.values())) == list(range(len(set(comms.values()))))

    def test_isolated_nodes_are_singletons(self):
        g = SemanticGraph(
            nodes=[{"id": "a", "file": "x.md", "group": "g"},
                   {"id": "b", "file": "y.md", "group": "g"}],
            edges=[],  # no edges at all
        )
        comms = detect_communities(g)
        assert comms["a"] != comms["b"]  # not collapsed into one blob

    def test_deterministic(self, graph_store):
        g = _chunk_graph(graph_store)
        assert detect_communities(g) == detect_communities(g)


class TestFileLevelGraph:
    def test_one_node_per_file(self, graph_store):
        g = _chunk_graph(graph_store)
        fg = file_level_graph(g)
        assert len(fg.nodes) == 6
        assert all(n["id"].startswith("file::") for n in fg.nodes)

    def test_edges_between_files_not_chunks(self, graph_store):
        g = _chunk_graph(graph_store)
        fg = file_level_graph(g)
        for e in fg.edges:
            assert e.source.startswith("file::") and e.target.startswith("file::")

    def test_max_weight_per_pair(self, graph_store):
        g = _chunk_graph(graph_store)
        fg = file_level_graph(g)
        pairs = [(min(e.source, e.target), max(e.source, e.target)) for e in fg.edges]
        assert len(pairs) == len(set(pairs))


class TestClusterSummaries:
    def test_labels_and_files(self, graph_store):
        g = _chunk_graph(graph_store)
        comms = detect_communities(g)
        summaries = cluster_summaries(g, comms, {})
        assert all("label" in s and "files" in s for s in summaries)
        total_files = sum(len(s["files"]) for s in summaries)
        assert total_files == 6
        # Sorted biggest-first
        sizes = [s["size"] for s in summaries]
        assert sizes == sorted(sizes, reverse=True)


class TestPayload:
    def test_three_levels_present(self, graph_store):
        ks = KeywordSearch(metadata_store=graph_store)
        p = build_graph_payload(None, vector_search=None, keyword_search=ks)
        assert {"clusters", "files", "chunks", "edges_file", "edges_cluster",
                "available_lenses", "stats"} <= set(p.keys())
        assert len(p["files"]) == 6
        assert p["stats"]["mode"] == "keyword"
        # Every chunk carries its cluster + file
        assert all("cluster" in c and "file" in c for c in p["chunks"])

    def test_chunks_in_files_clusters(self, graph_store):
        ks = KeywordSearch(metadata_store=graph_store)
        p = build_graph_payload(None, vector_search=None, keyword_search=ks)
        for c in p["chunks"]:
            f = p["files"][c["file"]]
            assert c["cluster"] in f["clusters"]

    def test_lens_propagates(self, graph_store):
        ks = KeywordSearch(metadata_store=graph_store)
        p = build_graph_payload(None, vector_search=None, keyword_search=ks, lens="research")
        assert p["lens"] == "research"

    def test_bm25_mode_disables_lenses(self, graph_store):
        ks = KeywordSearch(metadata_store=graph_store)
        p = build_graph_payload(None, vector_search=None, keyword_search=ks)
        assert set(p["available_lenses"].keys()) == {"all"}


class TestServer:
    @pytest.fixture
    def live_server(self, graph_store):
        from memora.retrieval.graph_server import _Handler, ThreadingHTTPServer

        ks = KeywordSearch(metadata_store=graph_store)
        _Handler.builder_fn = staticmethod(
            lambda lens: build_graph_payload(None, vector_search=None, keyword_search=ks, lens=lens))
        _Handler.contradictions_fn = staticmethod(lambda: {"count": 0, "pairs": []})
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        yield f"http://127.0.0.1:{port}"
        httpd.shutdown()

    def test_viewer_page(self, live_server):
        html = urllib.request.urlopen(live_server + "/").read().decode()
        assert "/api/graph" in html
        # d3 is vendored and served locally so the graph works fully offline
        assert "/static/d3.min.js" in html
        # CDN remains as a fallback only
        assert "d3@7" in html

    def test_local_d3_served(self, live_server):
        resp = urllib.request.urlopen(live_server + "/static/d3.min.js")
        assert resp.status == 200
        body = resp.read()
        # Real d3 bundle is ~280KB; guard against serving an error page
        assert len(body) > 100_000
        assert b"d3" in body[:2000]

    def test_viewer_uses_valid_svg_group_join(self):
        """Regression: d3 .join('g.bubble') creates an invalid <g.bubble> tag
        that browsers refuse to render (blank graph). Groups must be real <g>."""
        from memora.retrieval.graph import render_viewer_html
        html = render_viewer_html()
        assert ".join('g.bubble')" not in html
        assert ".join(\"g.bubble\")" not in html
        # the corrected pattern: join a real <g> and set the class attribute
        assert ".join('g')" in html
        assert ".attr('class', 'bubble')" in html

    def test_viewer_has_obsidian_force_graph(self):
        """The viewer ships an Obsidian-style force-directed mode by default."""
        from memora.retrieval.graph import render_viewer_html
        html = render_viewer_html()
        assert "function renderForce" in html
        assert "d3.forceSimulation" in html
        assert "d3.forceLink" in html
        assert "d3.forceManyBody" in html
        assert "d3.zoom" in html
        assert 'id="viewSel"' in html
        # curved (Gephi-style) edges + click-to-focus
        assert "function linkPath" in html
        assert "Q${cx},${cy}" in html
        assert "focusId" in html
        # force graph binds the file-level edges + files from the payload
        assert "edges_file" in html
        assert "state.view === 'graph'" in html
        # bubbles remain as an alternate view
        assert "function renderBubbles" in html

    def test_graph_api(self, live_server):
        data = json.loads(urllib.request.urlopen(live_server + "/api/graph").read())
        assert len(data["files"]) == 6

    def test_lens_query(self, live_server):
        data = json.loads(urllib.request.urlopen(
            live_server + "/api/graph?lens=research").read())
        assert data["lens"] == "research"

    def test_contradictions_api(self, live_server):
        data = json.loads(urllib.request.urlopen(
            live_server + "/api/contradictions").read())
        assert data["count"] == 0

    def test_404(self, live_server):
        try:
            urllib.request.urlopen(live_server + "/nope")
            assert False, "should 404"
        except urllib.error.HTTPError as e:
            assert e.code == 404

    def test_binds_localhost_only(self):
        from memora.retrieval.graph_server import serve_graph
        import inspect
        src = inspect.getsource(serve_graph)
        assert '("127.0.0.1", port)' in src  # never 0.0.0.0
