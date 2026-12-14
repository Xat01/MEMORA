"""
MEMORA Semantic Graph

Builds a knowledge graph over the indexed vault where nodes are chunks/files
and edges are *semantic similarity* — not Obsidian [[wikilinks]]. Edges are
computed via approximate nearest-neighbor queries (ChromaDB HNSW, Rust-backed)
so cost is O(N * k * log N), never O(N^2).

Embedding-free mode: falls back to shared-keyword edges derived from FTS5.

Rendering: a self-contained HTML file (cytoscape.js from CDN) that can be
opened in any browser.
"""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

_WORD_RE = re.compile(r"[a-z0-9]{4,}")

_STOPWORDS = {
    "this", "that", "with", "from", "have", "will", "your", "what", "when",
    "which", "their", "there", "about", "would", "these", "other", "into",
    "more", "some", "them", "than", "then", "over", "also", "been", "were",
}


@dataclass
class GraphEdge:
    """An edge between two graph nodes."""
    source: str
    target: str
    weight: float          # 0-1 similarity (vector) or 0-1 keyword overlap
    kind: str = "semantic"  # "semantic" or "keyword"

    def to_dict(self) -> Dict[str, Any]:
        return {"source": self.source, "target": self.target,
                "weight": round(self.weight, 4), "kind": self.kind}


@dataclass
class SemanticGraph:
    """A graph over indexed chunks."""
    nodes: List[Dict[str, Any]] = field(default_factory=list)  # {id, label, file, group}
    edges: List[GraphEdge] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": self.nodes,
            "edges": [e.to_dict() for e in self.edges],
        }

    @property
    def stats(self) -> Dict[str, Any]:
        files = {n.get("file") for n in self.nodes}
        groups = Counter(n.get("group", "?") for n in self.nodes)
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "files": len(files),
            "groups": dict(groups.most_common(10)),
        }


class GraphBuilder:
    """
    Builds a semantic similarity graph over indexed chunks.

    Args:
        vector_search: VectorSearch instance (embedding mode). When provided,
            edges come from ANN queries — each chunk's top-k neighbors.
        keyword_search: KeywordSearch instance (BM25 fallback / embedding-free).
        max_nodes: Cap the number of nodes (largest vaults are truncated by
            picking a diverse sample across files).
        neighbors_per_node: How many nearest neighbors to link per node.
        similarity_threshold: Minimum similarity for an edge (vector mode).
        min_shared_keywords: Minimum shared keywords for an edge (keyword mode).
    """

    def __init__(self,
                 vector_search=None,
                 keyword_search=None,
                 max_nodes: int = 300,
                 neighbors_per_node: int = 3,
                 similarity_threshold: Optional[float] = None,
                 min_shared_keywords: int = 2):
        """
        Args:
            similarity_threshold: Absolute minimum similarity for an edge.
                None (default) = adaptive: per node, keep neighbors scoring at
                least 75% of that node's strongest neighbor (floor 0.15).
                Embedding models differ wildly in absolute cosine scale, so an
                adaptive cutoff generalizes across models and vaults.
        """
        self.vector_search = vector_search
        self.keyword_search = keyword_search
        self.max_nodes = max_nodes
        self.neighbors_per_node = neighbors_per_node
        self.similarity_threshold = similarity_threshold
        self.min_shared_keywords = min_shared_keywords

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self) -> SemanticGraph:
        """Build the graph using the best available backend."""
        if self.vector_search is not None:
            try:
                return self._build_vector_graph()
            except Exception:
                pass  # fall through to keyword graph
        return self._build_keyword_graph()

    # ------------------------------------------------------------------
    # Vector (embedding) mode
    # ------------------------------------------------------------------

    def _build_vector_graph(self) -> SemanticGraph:
        graph = SemanticGraph()

        # Seed nodes: probe diverse topics so the sample spans the vault
        probe_queries = [
            "configuration", "architecture", "decisions", "setup",
            "problems and bugs", "ideas", "notes", "summary",
            "meeting", "research",
        ]
        seen: Dict[str, Dict[str, Any]] = {}

        for q in probe_queries:
            try:
                results = self.vector_search.search(q, k=self.max_nodes // len(probe_queries) + 5)
            except Exception:
                continue
            for r in results:
                if r.chunk_id not in seen:
                    seen[r.chunk_id] = {
                        "id": r.chunk_id,
                        "label": self._short_label(r.heading_path or r.file_path),
                        "file": r.file_path,
                        "group": self._group_of(r.file_path),
                        "content": r.content,
                    }

        # Cap nodes, keeping spread across files
        nodes = self._diverse_sample(list(seen.values()), self.max_nodes)
        if not nodes:
            # Vector backend produced nothing (broken provider, empty index) —
            # signal the caller to fall back to the keyword graph.
            raise RuntimeError("vector graph produced no nodes")

        graph.nodes = [{k: v for k, v in n.items() if k != "content"} for n in nodes]
        id_set = {n["id"] for n in nodes}
        id_to_node = {n["id"]: n for n in nodes}

        edge_map: Dict[Tuple[str, str], GraphEdge] = {}

        def _weight_from_distance(distance: float) -> float:
            """Metric-agnostic distance → 0-1 weight.

            ChromaDB collections may use L2 (default) or cosine. L2 distances
            are unbounded (and embeddings may be unnormalized), so
            `1 - distance` (VectorSearch's cosine assumption) goes negative.
            `1 / (1 + d)` is monotonic and bounded for any metric.
            """
            return 1.0 / (1.0 + max(float(distance), 0.0))

        for node in nodes:
            try:
                neighbors = self.vector_search.get_similar_chunks(
                    node["id"], k=self.neighbors_per_node + 1)
            except Exception:
                continue
            if not neighbors:
                continue
            # Adaptive cutoff on the bounded weight scale, relative to this
            # node's strongest neighbor. Floor 0.01 only rejects near-zero
            # weights (pure noise), regardless of metric scale.
            weights = [_weight_from_distance(nb.distance) for nb in neighbors]
            if self.similarity_threshold is not None:
                cutoff = self.similarity_threshold
            else:
                cutoff = max(0.01, 0.75 * max(weights))
            for nb, w in zip(neighbors, weights):
                if nb.chunk_id not in id_set or nb.chunk_id == node["id"]:
                    continue
                if w < cutoff:
                    continue
                key = (min(node["id"], nb.chunk_id), max(node["id"], nb.chunk_id))
                edge_map.setdefault(key, GraphEdge(
                    source=key[0], target=key[1],
                    weight=w, kind="semantic"))

        graph.edges = self._cap_edges(edge_map, id_to_node)
        return graph

    # ------------------------------------------------------------------
    # Keyword (embedding-free) mode
    # ------------------------------------------------------------------

    def _build_keyword_graph(self) -> SemanticGraph:
        graph = SemanticGraph()

        # Pull all indexed chunks directly — no probe vocabulary needed
        store = getattr(self.keyword_search, "metadata_store", None)
        seen: Dict[str, Dict[str, Any]] = {}
        if store is not None:
            try:
                for row in store.get_all_fts_chunks(limit=self.max_nodes * 3):
                    seen[row["chunk_id"]] = {
                        "id": row["chunk_id"],
                        "label": self._short_label(row["heading_path"] or row["file_path"]),
                        "file": row["file_path"],
                        "group": self._group_of(row["file_path"]),
                        "content": row["content"],
                    }
            except Exception:
                seen = {}

        # Fallback: derive candidates from keyword probes if direct read failed
        if not seen:
            for q in ["configuration", "architecture", "decision", "setup",
                      "problem", "idea", "note", "summary", "meeting", "research"]:
                try:
                    results = self.keyword_search.search(q, k=30)
                except Exception:
                    continue
                for r in results:
                    if r.chunk_id not in seen:
                        seen[r.chunk_id] = {
                            "id": r.chunk_id,
                            "label": self._short_label(r.heading_path or r.file_path),
                            "file": r.file_path,
                            "group": self._group_of(r.file_path),
                            "content": r.content,
                        }

        nodes = self._diverse_sample(list(seen.values()), self.max_nodes)
        graph.nodes = [{k: v for k, v in n.items() if k != "content"} for n in nodes]

        # Edges from shared-keyword overlap (Jaccard on content keywords)
        keyword_sets = {n["id"]: self._keywords(n["content"]) for n in nodes}

        edge_map: Dict[Tuple[str, str], GraphEdge] = {}
        node_list = nodes
        for i in range(len(node_list)):
            for j in range(i + 1, len(node_list)):
                a, b = node_list[i], node_list[j]
                ka, kb = keyword_sets[a["id"]], keyword_sets[b["id"]]
                if not ka or not kb:
                    continue
                shared = ka & kb
                if len(shared) < self.min_shared_keywords:
                    continue
                weight = len(shared) / len(ka | kb)  # Jaccard
                key = (min(a["id"], b["id"]), max(a["id"], b["id"]))
                edge_map[key] = GraphEdge(source=key[0], target=key[1],
                                          weight=weight, kind="keyword")

        graph.edges = self._cap_edges(edge_map, {n["id"]: n for n in nodes})
        return graph

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cap_edges(edge_map: Dict[Tuple[str, str], GraphEdge],
                   id_to_node: Dict[str, Dict[str, Any]],
                   max_edges_per_node: int = 6) -> List[GraphEdge]:
        """Cap edges so no single node dominates the visualization."""
        count: Counter = Counter()
        edges = sorted(edge_map.values(), key=lambda e: e.weight, reverse=True)
        kept = []
        for e in edges:
            if count[e.source] >= max_edges_per_node or count[e.target] >= max_edges_per_node:
                continue
            kept.append(e)
            count[e.source] += 1
            count[e.target] += 1
        return kept

    @staticmethod
    def _diverse_sample(nodes: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
        """Sample up to `limit` nodes, spread across distinct files first."""
        if len(nodes) <= limit:
            return nodes
        by_file: Dict[str, List[Dict[str, Any]]] = {}
        for n in nodes:
            by_file.setdefault(n["file"], []).append(n)
        result: List[Dict[str, Any]] = []
        # Round-robin across files for diversity
        file_lists = list(by_file.values())
        idx = 0
        while len(result) < limit and any(file_lists):
            lst = file_lists[idx % len(file_lists)]
            if lst:
                result.append(lst.pop(0))
            idx += 1
        return result

    @staticmethod
    def _short_label(text: str, max_len: int = 40) -> str:
        label = (text or "").replace("::", " / ").strip()
        if len(label) > max_len:
            label = label[: max_len - 1] + "…"
        return label or "(untitled)"

    @staticmethod
    def _group_of(file_path: str) -> str:
        """Group nodes by top-level folder (or file root)."""
        parts = (file_path or "").replace("\\", "/").split("/")
        return parts[0] if len(parts) > 1 else "(root)"

    @staticmethod
    def _keywords(content: str) -> set:
        words = _WORD_RE.findall((content or "").lower())
        return {w for w in words if w not in _STOPWORDS}


# =============================================================================
# HTML rendering (self-contained, cytoscape.js from CDN)
# =============================================================================

_HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>MEMORA Semantic Graph</title>
<script src="https://unpkg.com/cytoscape@3.28.1/dist/cytoscape.min.js"></script>
<style>
  body { margin: 0; font-family: -apple-system, 'Segoe UI', sans-serif; background: #10141a; color: #dde3ea; }
  #bar { padding: 10px 16px; background: #161b24; border-bottom: 1px solid #232a36; font-size: 13px; }
  #bar b { color: #7ab8ff; }
  #cy { width: 100vw; height: calc(100vh - 42px); }
  #legend { position: fixed; right: 12px; top: 52px; background: #161b24e0; padding: 10px 14px;
            border-radius: 8px; font-size: 12px; max-height: 60vh; overflow: auto; }
  .legend-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }
</style>
</head>
<body>
<div id="bar"><b>MEMORA</b> semantic graph — __NODES__ nodes / __EDGES__ edges (similarity edges, not wikilinks)</div>
<div id="cy"></div>
<div id="legend"></div>
<script>
const DATA = __DATA__;
const PALETTE = ['#5b8def','#4fc08d','#e6a23c','#e57373','#9b6fd6','#4ec9d4','#d4874e','#8bc34a','#f06292','#78909c'];
const groups = [...new Set(DATA.nodes.map(n => n.group))].sort();
const colorOf = g => PALETTE[groups.indexOf(g) % PALETTE.length];

const legend = document.getElementById('legend');
legend.innerHTML = groups.map(g => `<div><span class="legend-dot" style="background:${colorOf(g)}"></span>${g}</div>`).join('');

cytoscape({
  container: document.getElementById('cy'),
  elements: [
    ...DATA.nodes.map(n => ({ data: { id: n.id, label: n.label, group: n.group, file: n.file } })),
    ...DATA.edges.map(e => ({ data: { id: e.source + '-' + e.target, source: e.source, target: e.target, weight: e.weight } })),
  ],
  style: [
    { selector: 'node', style: {
        'background-color': ele => colorOf(ele.data('group')),
        label: 'data(label)', 'font-size': 9, color: '#c9d4e0',
        'text-valign': 'bottom', 'text-margin-y': 4,
        width: 16, height: 16, 'border-width': 0 } },
    { selector: 'edge', style: {
        width: ele => Math.max(0.5, ele.data('weight') * 3),
        'line-color': '#33415580', 'curve-style': 'haystack', 'haystack-radius': 0.4 } },
    { selector: 'node:selected', style: { 'border-width': 2, 'border-color': '#fff' } },
  ],
  layout: { name: 'cose', animate: false, randomize: true, idealEdgeLength: 90 },
});
cytoscape.use; // noop
</script>
</body>
</html>
"""


def render_html(graph: SemanticGraph) -> str:
    """Render the graph as a self-contained HTML page."""
    payload = json.dumps(graph.to_dict(), ensure_ascii=False)
    html = _HTML_TEMPLATE.replace("__DATA__", payload)
    html = html.replace("__NODES__", str(len(graph.nodes)))
    html = html.replace("__EDGES__", str(len(graph.edges)))
    return html
