"""
MEMORA Graph Viewer Server

A tiny read-only localhost server that renders the vault's semantic graph as
an interactive bubble map with drill-down (clusters -> files -> chunks), live
lens switching, and an inline contradiction panel.

Endpoints (all GET, all read-only, bound to 127.0.0.1):
    /                     -> viewer page
    /api/graph?lens=X     -> full three-level graph payload (rebuilt per lens)
    /api/contradictions   -> contradiction pairs

No stdlib server hardening beyond bind-address + read-only handlers: this is
a local single-user diagnostic view, not a network service.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Callable, Dict, Any
from urllib.parse import urlparse, parse_qs

from memora.retrieval.graph import GraphBuilder, SemanticGraph
from memora.retrieval.graph_clusters import (
    detect_communities, file_level_graph, cluster_summaries,
)


# =============================================================================
# Payload builder
# =============================================================================

def _preview(text: str, length: int = 180) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text[:length] + "…" if len(text) > length else text


def build_graph_payload(config,
                        vector_search=None,
                        keyword_search=None,
                        lens: Optional[str] = None,
                        search_fn: Optional[Callable] = None,
                        max_nodes: int = 300) -> Dict[str, Any]:
    """
    Build the complete viewer payload: chunk graph -> communities -> file
    aggregation -> cluster aggregation -> contradiction pairs.
    """
    builder = GraphBuilder(vector_search=vector_search,
                           keyword_search=keyword_search,
                           search_fn=search_fn,
                           max_nodes=max_nodes)
    chunk_graph = builder.build()
    mode = "vector" if vector_search is not None else "keyword"

    communities = detect_communities(chunk_graph)
    clusters = cluster_summaries(chunk_graph, communities, {})

    # Chunk nodes annotated with cluster + preview
    chunks = []
    chunk_cluster: Dict[str, int] = {}
    for n in chunk_graph.nodes:
        cid = communities.get(n["id"], 0)
        chunk_cluster[n["id"]] = cid
        chunks.append({
            "id": n["id"],
            "file": n.get("file", ""),
            "label": n.get("label", ""),
            "group": n.get("group", "(root)"),
            "cluster": cid,
        })

    # File-level aggregation
    file_graph = file_level_graph(chunk_graph)
    chunk_file = {n["id"]: n.get("file", "") for n in chunk_graph.nodes}

    files: Dict[str, Dict] = {}
    for fnode in file_graph.nodes:
        fname = fnode["file"]
        member_chunks = [n for n in chunk_graph.nodes if n.get("file") == fname]
        clusters_of_file = sorted({chunk_cluster.get(c["id"], 0) for c in member_chunks})
        files[fname] = {
            "group": fnode.get("group", "(root)"),
            "chunks": len(member_chunks),
            "clusters": clusters_of_file,
            "label": fnode.get("label", fname),
        }

    edges_file = [e.to_dict() for e in file_graph.edges]

    # Cluster-level edges: strongest file edge bridging two clusters
    cluster_edge_best: Dict[tuple, float] = {}
    for e in file_graph.edges:
        fa, fb = e.source.replace("file::", ""), e.target.replace("file::", "")
        ca = min(files.get(fa, {}).get("clusters", [0]))
        cb = min(files.get(fb, {}).get("clusters", [0]))
        if ca == cb:
            continue
        key = (min(ca, cb), max(ca, cb))
        cluster_edge_best[key] = max(cluster_edge_best.get(key, 0.0), e.weight)
    edges_cluster = [{"source": a, "target": b, "weight": round(w, 4)}
                     for (a, b), w in cluster_edge_best.items()]

    # Lenses (vector mode only — BM25 chunks carry no tags)
    from memora.retrieval.lenses import list_lenses
    available = list_lenses() if mode == "vector" else {"all": "BM25 mode: lens weighting unavailable (no tags on keyword index)"}

    return {
        "lens": lens or "all",
        "mode": mode,
        "available_lenses": available,
        "clusters": clusters,
        "files": files,
        "chunks": chunks,
        "edges_file": edges_file,
        "edges_cluster": edges_cluster,
        "stats": {**chunk_graph.stats, "mode": mode},
    }


def build_contradictions_payload(config, vector_search, keyword_search) -> Dict[str, Any]:
    """Contradiction pairs mapped to files so the UI can place them on the graph."""
    from memora.memory.contradiction import ContradictionDetector

    detector = ContradictionDetector(vector_search=vector_search,
                                     keyword_search=keyword_search)
    pairs = detector.detect()
    return {
        "count": len(pairs),
        "pairs": [p.to_dict() for p in pairs[:50]],
    }


# =============================================================================
# HTTP server
# =============================================================================

class _Handler(BaseHTTPRequestHandler):
    server_version = "MemoraGraph/1.0"

    # Injected by serve_graph()
    builder_fn: Callable[[Optional[str]], Dict[str, Any]] = None
    contradictions_fn: Callable[[], Dict[str, Any]] = None

    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/":
                from memora.retrieval.graph import render_viewer_html
                html = render_viewer_html()
                self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            elif parsed.path == "/static/d3.min.js":
                # Vendored d3 — served locally so the graph works fully offline
                import memora.retrieval as _ret
                d3_path = _ret.__path__[0] + "/static/d3.min.js"
                try:
                    with open(d3_path, "rb") as f:
                        self._send(200, f.read(), "application/javascript; charset=utf-8")
                except OSError:
                    self._send(404, b"d3 not vendored", "text/plain")
            elif parsed.path == "/api/graph":
                qs = parse_qs(parsed.query)
                lens = (qs.get("lens") or ["all"])[0]
                payload = self.builder_fn(lens)
                self._send(200, json.dumps(payload).encode("utf-8"),
                           "application/json")
            elif parsed.path == "/api/contradictions":
                payload = self.contradictions_fn()
                self._send(200, json.dumps(payload).encode("utf-8"),
                           "application/json")
            else:
                self._send(404, b"not found", "text/plain")
        except Exception as e:  # keep the server alive on handler errors
            msg = json.dumps({"error": str(e)}).encode("utf-8")
            self._send(500, msg, "application/json")


def serve_graph(config,
                vector_search=None,
                keyword_search=None,
                port: int = 8619,
                open_browser: bool = True) -> ThreadingHTTPServer:
    """
    Start the read-only graph viewer server. Blocks until interrupted —
    run it in a thread or use the CLI, which handles lifecycle.
    """
    def build(lens: Optional[str]) -> Dict[str, Any]:
        return build_graph_payload(config, vector_search, keyword_search, lens=lens)

    def contradictions() -> Dict[str, Any]:
        return build_contradictions_payload(config, vector_search, keyword_search)

    _Handler.builder_fn = staticmethod(build)
    _Handler.contradictions_fn = staticmethod(contradictions)

    httpd = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    url = f"http://127.0.0.1:{port}"
    if open_browser:
        import webbrowser
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    return httpd
