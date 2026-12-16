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
from typing import Dict, List, Optional, Tuple, Any, Callable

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
                 min_shared_keywords: int = 2,
                 search_fn: Optional[Callable] = None):
        """
        Args:
            similarity_threshold: Absolute minimum similarity for an edge.
                None (default) = adaptive: per node, keep neighbors scoring at
                least 75% of that node's strongest neighbor (floor 0.15).
                Embedding models differ wildly in absolute cosine scale, so an
                adaptive cutoff generalizes across models and vaults.
            search_fn: Optional callable(query, k) -> list of SearchResult-like
                objects used for probe seeding in vector mode. Inject a
                lens-aware search here to build the graph through a Memory
                Lens (see memora.retrieval.lenses).
        """
        self.vector_search = vector_search
        self.keyword_search = keyword_search
        self.max_nodes = max_nodes
        self.neighbors_per_node = neighbors_per_node
        self.similarity_threshold = similarity_threshold
        self.min_shared_keywords = min_shared_keywords
        self.search_fn = search_fn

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
                if self.search_fn is not None:
                    results = self.search_fn(q, self.max_nodes // len(probe_queries) + 5)
                else:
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


# =============================================================================
# Interactive viewer page (served by graph_server; fetches /api/graph itself)
# =============================================================================

_VIEWER_TEMPLATE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>MEMORA — Knowledge Graph</title>
<script src="/static/d3.min.js"></script>
<script>
// Fallback to CDN only if the vendored local copy failed to load
if (typeof d3 === 'undefined') {
  var s = document.createElement('script');
  s.src = 'https://unpkg.com/d3@7/dist/d3.min.js';
  s.onload = function(){ if (window.__memoraBoot) window.__memoraBoot(); };
  document.head.appendChild(s);
}
</script>
<style>
:root { --bg:#0d1117; --panel:#161b22; --line:#232a36; --text:#dbe4ee; --dim:#8b98a8; --accent:#5b8def; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font-family:-apple-system,'Segoe UI',Roboto,sans-serif; display:flex; flex-direction:column; height:100vh; }
header { display:flex; align-items:center; gap:14px; padding:10px 18px; background:var(--panel); border-bottom:1px solid var(--line); flex-wrap:wrap; }
header .brand { font-weight:700; color:var(--accent); letter-spacing:.4px; }
header .muted { color:var(--dim); font-size:12px; }
select,button { background:#0d1117; color:var(--text); border:1px solid var(--line); border-radius:6px; padding:5px 10px; font-size:13px; cursor:pointer; }
#crumb { font-size:13px; color:var(--dim); } #crumb b { color:var(--text); }
#crumb a { color:var(--accent); cursor:pointer; text-decoration:none; }
main { flex:1; display:flex; min-height:0; }
#viz { flex:1; position:relative; }
#panel { width:360px; background:var(--panel); border-left:1px solid var(--line); overflow-y:auto; padding:14px; font-size:13px; }
#panel h3 { margin:0 0 8px; font-size:14px; color:var(--accent); }
#panel .card { background:#0d1117; border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin-bottom:10px; cursor:pointer; }
#panel .card:hover { border-color:var(--accent); }
#panel .card .f { color:var(--dim); font-size:11px; }
#panel .card .warn { color:#e6a23c; font-size:11px; margin-top:4px; }
#panel .pairA,#panel .pairB { padding:6px 8px; border-left:3px solid #5b8def; background:#0d1117; margin:4px 0; border-radius:0 6px 6px 0; }
#panel .pairB { border-left-color:#e57373; }
#panel .signals { color:#e6a23c; font-size:11px; margin-top:4px; }
#legend { display:flex; gap:12px; flex-wrap:wrap; padding:6px 18px; font-size:11px; color:var(--dim); background:var(--panel); border-top:1px solid var(--line); }
.legend-dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; }
.tip { position:fixed; pointer-events:none; background:#1c2430; border:1px solid var(--line); padding:6px 9px; border-radius:6px; font-size:12px; max-width:320px; z-index:10; display:none; }
.badge { background:#e6a23c; color:#111; font-size:11px; border-radius:10px; padding:1px 7px; margin-left:6px; }
.empty { color:var(--dim); font-style:italic; }
/* Obsidian-style force graph */
#viz svg .link { stroke:#5b7fb0; stroke-opacity:.28; fill:none; stroke-linecap:round; }
#viz svg .link.strong { stroke-opacity:.7; }
#viz svg g.node { cursor:pointer; }
#viz svg g.node circle { stroke:#0d1117; stroke-width:1.5; transition:stroke .12s; }
#viz svg g.node text { pointer-events:none; fill:#c9d4e0; font-size:9px;
  paint-order:stroke; stroke:#0d1117; stroke-width:2.5px; stroke-linejoin:round; }
#viz svg g.node.dim, #viz svg .link.dim { opacity:.1; }
#viz svg g.node.highlight circle { stroke:#ffffff; }
#viz svg g.node.contra circle { stroke:#e6a23c; stroke-width:2.5px; }
</style>
</head>
<body>
<header>
  <span class="brand">MEMORA</span>
  <span class="muted">semantic knowledge graph</span>
  <select id="lensSel"></select>
  <select id="viewSel" title="View mode">
    <option value="graph">🕸 Graph</option>
    <option value="bubbles">🔵 Bubbles</option>
  </select>
  <span id="crumb"></span>
  <span style="flex:1"></span>
  <span class="muted" id="stats"></span>
  <button id="upBtn" style="display:none">↑ up</button>
  <span id="contraBadge" class="badge" style="display:none"></span>
</header>
<main>
  <div id="viz"></div>
  <div id="panel"><h3>Details</h3><div class="empty">Click a bubble to drill down.</div></div>
</main>
<div id="legend"></div>
<div class="tip" id="tip"></div>
<script>
const PALETTE = ['#5b8def','#4fc08d','#e6a23c','#e57373','#9b6fd6','#4ec9d4','#d4874e','#8bc34a','#f06292','#78909c','#6ea8fe','#c3a6ff'];
const state = { data:null, level:'clusters', cluster:null, file:null, contradictions:[], view:'graph' };
const tip = document.getElementById('tip');
const colorOf = g => PALETTE[[...new Set(Object.values(state.data.files).map(f=>f.group))].sort().indexOf(g) % PALETTE.length] || '#5b8def';
const esc = s => (s||'').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

let _booted = false;
let _sim = null;
async function boot(){
  if (_booted) return;
  _booted = true;
  try {
    const res = await fetch('/api/graph');
    if (!res.ok) throw new Error('graph API returned ' + res.status);
    state.data = await res.json();
    initLens();
    initView();
    fetchContradictions();
    render();
  } catch (e) {
    document.getElementById('viz').innerHTML =
      '<div class="empty" style="padding:40px;color:#e57373">Failed to load graph: ' +
      esc(e.message || String(e)) + '</div>';
    console.error('MEMORA graph boot error:', e);
  }
}
function initLens(){
  const sel = document.getElementById('lensSel');
  sel.innerHTML = '';
  for (const [name, desc] of Object.entries(state.data.available_lenses)) {
    const o = document.createElement('option'); o.value = name; o.textContent = '🔎 ' + name; sel.appendChild(o);
  }
  sel.value = state.data.lens || 'all';
  sel.title = Object.entries(state.data.available_lenses).map(([k,v])=>k+': '+v).join('\n');
  sel.onchange = async () => {
    const res = await fetch('/api/graph?lens=' + encodeURIComponent(sel.value));
    state.data = await res.json();
    state.level='clusters'; state.cluster=null; state.file=null;
    render();
  };
}
function initView(){
  const sel = document.getElementById('viewSel');
  sel.value = state.view;
  sel.onchange = () => {
    state.view = sel.value;
    state.level = 'clusters'; state.cluster = null; state.file = null;
    render();
  };
}
async function fetchContradictions(){
  try {
    const res = await fetch('/api/contradictions');
    const j = await res.json();
    state.contradictions = j.pairs || [];
    const b = document.getElementById('contraBadge');
    if (state.contradictions.length){ b.style.display='inline'; b.textContent = '⚠ ' + state.contradictions.length + ' contradictions'; }
    markContradictionNodes();
  } catch(e){}
}
function clustersWithFiles(){
  return state.data.clusters.map(c => ({
    ...c,
    files: c.files.filter(f => state.data.files[f]),
  })).filter(c => c.files.length);
}
function render(){
  if (_sim) { _sim.stop(); _sim = null; }
  if (state.view === 'graph') { renderForce(); }
  else { renderBubbles(); }
}
function renderBubbles(){
  const viz = document.getElementById('viz');
  viz.innerHTML = '';
  const W = viz.clientWidth, H = viz.clientHeight;
  const svg = d3.select(viz).append('svg').attr('width',W).attr('height',H);
  const stats = state.data.stats;
  document.getElementById('stats').textContent =
    `${stats.nodes} chunks · ${Object.keys(state.data.files).length} files · ${state.data.mode} mode · lens: ${state.data.lens}`;
  const up = document.getElementById('upBtn');
  up.style.display = state.level!=='clusters' ? 'inline' : 'none';
  up.onclick = () => { if(state.level==='file'){state.level='clusters';state.file=null;} else if(state.level==='clustersOf'){state.level='clusters';state.cluster=null;} render(); };
  renderCrumb(); renderLegend();

  let nodes = [];
  if (state.level==='clusters'){
    nodes = clustersWithFiles().map(c => ({ key:'c'+c.id, name:c.label, value:c.size, color:PALETTE[c.id % PALETTE.length], kind:'cluster', ref:c }));
  } else if (state.level==='clustersOf'){
    const c = state.data.clusters.find(x=>x.id===state.cluster);
    nodes = (c?c.files:[]).filter(f=>state.data.files[f]).map(f => ({
      key:f, name:f.split('/').pop(), value:state.data.files[f].chunks,
      color:colorOf(state.data.files[f].group), kind:'file', ref:f }));
  } else if (state.level==='file'){
    const chunks = state.data.chunks.filter(ch => ch.file===state.file);
    nodes = chunks.map(ch => ({ key:ch.id, name:ch.label||'(untitled)', value:1, color:colorOf(ch.group), kind:'chunk', ref:ch }));
  }
  if (!nodes.length){ viz.innerHTML = '<div class="empty" style="padding:40px">Nothing to show here.</div>'; return; }

  const root = d3.hierarchy({children:nodes}).sum(d=>d.value||1);
  d3.pack().size([W-8,H-8]).padding(6)(root);

  const g = svg.append('g');
  const leaves = root.leaves();
  const maxR = d3.max(leaves, d=>d.r) || 40;
  g.selectAll('g.bubble').data(leaves).join('g')
    .attr('class', 'bubble')
    .attr('transform', d=>`translate(${d.x},${d.y})`)
    .each(function(d){
      const n = d.data;
      const el = d3.select(this);
      const circ = el.append('circle').attr('r',0)
        .attr('fill',n.color).attr('fill-opacity', state.level==='file' ? 0.9 : 0.55)
        .attr('stroke','#0d1117').attr('stroke-width',2);
      circ.transition().duration(450).attr('r', d.r)
        .style('filter', state.level!=='file' ? 'drop-shadow(0 0 6px '+n.color+'55)' : 'none');
      if (d.r > 16){
        el.append('text').attr('text-anchor','middle').attr('y',4)
          .attr('fill','#e8eef5').attr('font-size', Math.min(13, d.r/3.2))
          .attr('pointer-events','none')
          .text(n.name.length > d.r/4.2 ? n.name.slice(0, Math.floor(d.r/4.2))+'…' : n.name);
        if (state.level!=='file' && d.r > 30)
          el.append('text').attr('text-anchor','middle').attr('y',18).attr('fill','#8b98a8')
            .attr('font-size',10).attr('pointer-events','none').text(n.value + (n.kind==='cluster'?' notes':' chunks'));
      }
      el.style('cursor','pointer')
        .on('mousemove',(ev)=>{
          tip.style.display='block';
          tip.style.left=(ev.clientX+14)+'px'; tip.style.top=(ev.clientY+14)+'px';
          tip.innerHTML = '<b>'+esc(n.name)+'</b>' + (n.kind==='chunk' ? '<br><span style="color:#8b98a8">'+esc(state.data.chunks.find(c=>c.id===n.key)?.file||'')+'</span>' : '');
        })
        .on('mouseleave',()=>tip.style.display='none')
        .on('click',()=>clickNode(n));
    });
  renderPanel();
}
function renderForce(){
  const viz = document.getElementById('viz');
  viz.innerHTML = '';
  const W = viz.clientWidth || 900, H = viz.clientHeight || 620;
  const svg = d3.select(viz).append('svg').attr('width', W).attr('height', H);
  const stats = state.data.stats;
  document.getElementById('stats').textContent =
    `${Object.keys(state.data.files).length} notes · ${state.data.mode} mode · graph`;
  document.getElementById('upBtn').style.display = 'none';
  document.getElementById('crumb').innerHTML = '<b>All notes</b>';
  document.getElementById('panel').innerHTML =
    '<h3>Details</h3><div class="empty">Click a note to inspect it. Drag a node to pin it, scroll to zoom.</div>';
  renderLegend();

  const files = state.data.files;
  const nodes = Object.keys(files).map(f => ({
    id: f, full: f,
    name: (files[f].label || f).split('/').pop(),
    group: files[f].group,
    chunks: files[f].chunks || 1,
  }));
  const nodeById = new Map(nodes.map(n => [n.id, n]));
  const links = (state.data.edges_file || [])
    .map((e, i) => ({
      source: e.source.replace('file::',''), target: e.target.replace('file::',''),
      weight: e.weight || 0.3,
      curve: ((i % 2) ? 1 : -1) * 0.07,
    }))
    .filter(e => nodeById.has(e.source) && nodeById.has(e.target));

  // degree + adjacency, then size nodes by content + connectivity
  const adj = new Map(nodes.map(n => [n.id, new Set()]));
  const deg = new Map(nodes.map(n => [n.id, 0]));
  for (const l of links){
    adj.get(l.source).add(l.target); adj.get(l.target).add(l.source);
    deg.set(l.source, deg.get(l.source)+1); deg.set(l.target, deg.get(l.target)+1);
  }
  for (const n of nodes){
    n.deg = deg.get(n.id) || 0;
    n.r = Math.min(32, 5 + Math.sqrt(n.chunks) * 2.1 + Math.sqrt(n.deg) * 1.9);
  }

  const container = svg.append('g');

  // curved edges (Gephi-style)
  const linkSel = container.append('g')
    .selectAll('path').data(links).join('path')
    .attr('class', d => 'link' + (d.weight >= 0.55 ? ' strong' : ''))
    .attr('fill', 'none')
    .attr('stroke-width', d => Math.max(0.6, Math.min(4.5, d.weight * 5)));

  const nodeSel = container.append('g')
    .selectAll('g.node').data(nodes).join('g').attr('class', 'node');

  nodeSel.append('circle')
    .attr('r', d => d.r)
    .attr('fill', d => colorOf(d.group))
    .attr('fill-opacity', .9)
    .style('filter', d => d.deg >= 4 ? 'drop-shadow(0 0 5px '+colorOf(d.group)+'aa)' : 'none');

  const labelSel = nodeSel.append('text')
    .attr('x', d => d.r + 3).attr('y', 4)
    .attr('opacity', .9)
    .text(d => d.name.length > 26 ? d.name.slice(0,25)+'…' : d.name);

  // focus / hover highlighting (click a node to pin focus, click background to clear)
  let focusId = null;
  function applyFocus(id){
    if (!id){ nodeSel.classed('dim', false).classed('highlight', false);
              linkSel.classed('dim', false); return; }
    const nb = adj.get(id) || new Set();
    nodeSel.classed('dim', n => n.id !== id && !nb.has(n.id));
    nodeSel.classed('highlight', n => n.id === id || nb.has(n.id));
    linkSel.classed('dim', l => !(l.source.id === id || l.target.id === id));
  }

  nodeSel
    .on('mouseenter', (ev, d) => {
      applyFocus(d.id);
      tip.style.display = 'block';
      tip.innerHTML = '<b>'+esc(d.name)+'</b><br><span style="color:#8b98a8">'+esc(d.full)+'</span><br>'
        + d.chunks+' chunks · '+d.deg+' links · '+esc(d.group);
    })
    .on('mousemove', ev => { tip.style.left=(ev.clientX+14)+'px'; tip.style.top=(ev.clientY+14)+'px'; })
    .on('mouseleave', () => { applyFocus(focusId); tip.style.display = 'none'; })
    .on('click', (ev, d) => { ev.stopPropagation(); focusId = d.id; applyFocus(focusId); selectFile(d.full); });

  svg.on('click', () => { focusId = null; applyFocus(null); });

  let sim;
  const drag = d3.drag()
    .on('start', (ev, d) => { if(!ev.active) sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; })
    .on('drag', (ev, d) => { d.fx = ev.x; d.fy = ev.y; })
    .on('end', (ev, d) => { if(!ev.active) sim.alphaTarget(0); d.fx = ev.x; d.fy = ev.y; });
  nodeSel.call(drag);

  function linkPath(d){
    const dx = d.target.x - d.source.x, dy = d.target.y - d.source.y;
    const dist = Math.sqrt(dx*dx + dy*dy) || 1;
    const bend = d.curve * dist;
    const cx = (d.source.x + d.target.x)/2 - (dy/dist) * bend;
    const cy = (d.source.y + d.target.y)/2 + (dx/dist) * bend;
    return `M${d.source.x},${d.source.y}Q${cx},${cy} ${d.target.x},${d.target.y}`;
  }

  sim = d3.forceSimulation(nodes)
    .force('link', d3.forceLink(links).id(d => d.id)
      .distance(l => 45 + 80 * (1 - l.weight))
      .strength(l => 0.08 + l.weight * 0.45))
    .force('charge', d3.forceManyBody().strength(-230).distanceMax(700))
    .force('center', d3.forceCenter(W/2, H/2))
    .force('collide', d3.forceCollide().radius(d => d.r + 8))
    .force('x', d3.forceX(W/2).strength(0.03))
    .force('y', d3.forceY(H/2).strength(0.03))
    .on('tick', () => {
      linkSel.attr('d', linkPath);
      nodeSel.attr('transform', d => `translate(${d.x},${d.y})`);
    });
  _sim = sim;

  // zoom / pan with zoom-adaptive label opacity (Obsidian/Gephi feel)
  svg.call(d3.zoom().scaleExtent([0.15, 5]).on('zoom', ev => {
    container.attr('transform', ev.transform);
    const k = ev.transform.k;
    labelSel.attr('opacity', k < 0.55 ? 0.12 : (k < 0.85 ? 0.55 : 0.9));
  }));

  markContradictionNodes();
}
function markContradictionNodes(){
  if (state.view !== 'graph') return;
  const cf = new Set();
  for (const p of state.contradictions){ cf.add(p.file_path_a); cf.add(p.file_path_b); }
  d3.selectAll('#viz svg g.node').each(function(d){ d3.select(this).classed('contra', cf.has(d.full)); });
}
function selectFile(fname){
  state.file = fname;
  const fi = state.data.files[fname] || {};
  const p = document.getElementById('panel');
  const cons = contradictionsFor(new Set([fname]));
  const chunks = state.data.chunks.filter(ch => ch.file === fname);
  let html = '<h3>'+esc(fname)+'</h3>'
    + '<div class="empty">'+(fi.chunks||0)+' chunks · '+esc(fi.group||'')+'</div>';
  if (cons.length){
    html += '<div style="margin:8px 0"><b style="color:#e6a23c">⚠ Contradictions</b>';
    for (const c of cons) html += pairHTML(c, fname);
    html += '</div>';
  }
  for (const ch of chunks){
    html += '<div class="card" style="cursor:default;margin-top:6px"><div><b>'+esc(ch.label||'(untitled)')+'</b></div>'
      + '<div class="f">'+esc(ch.file)+'</div></div>';
  }
  p.innerHTML = html;
}
function clickNode(n){
  if (n.kind==='cluster'){ state.level='clustersOf'; state.cluster=n.ref.id; state.file=null; }
  else if (n.kind==='file'){ state.level='file'; state.file=n.ref; }
  else { showChunk(n.ref); return; }
  render();
}
function renderCrumb(){
  const c = document.getElementById('crumb');
  let h = '<a onclick="state.level=\'clusters\';state.cluster=null;state.file=null;render()">All clusters</a>';
  if (state.level!=='clusters'){
    const cl = state.data.clusters.find(x=>x.id===state.cluster);
    h += ' › <a onclick="state.level=\'clustersOf\';state.file=null;render()"><b>'+esc(cl?cl.label:'?')+'</b></a>';
  }
  if (state.level==='file') h += ' › <b>'+esc(state.file)+'</b>';
  c.innerHTML = h;
}
function renderLegend(){
  const groups = [...new Set(Object.values(state.data.files).map(f=>f.group))].sort();
  document.getElementById('legend').innerHTML =
    groups.map(g=>`<span><span class="legend-dot" style="background:${colorOf(g)}"></span>${esc(g)}</span>`).join('');
}
function contradictionsFor(files){
  return state.contradictions.filter(p => files.has(p.file_path_a) || files.has(p.file_path_b));
}
function renderPanel(){
  const p = document.getElementById('panel');
  let html = '', scopeFiles = new Set();
  if (state.level==='clusters'){
    const cw = clustersWithFiles();
    html += '<h3>'+cw.length+' clusters</h3><div class="empty">Click a bubble to open its files. Bubble size = note count.</div>';
  } else if (state.level==='clustersOf'){
    const c = state.data.clusters.find(x=>x.id===state.cluster);
    scopeFiles = new Set(c.files.filter(f=>state.data.files[f]));
    html += '<h3>'+esc(c.label)+'</h3><div class="empty">'+scopeFiles.size+' files — click one to read its chunks.</div>';
    for (const f of [...scopeFiles].sort()){
      const fi = state.data.files[f];
      const cons = contradictionsFor(new Set([f]));
      html += `<div class="card" onclick="state.level='file';state.file='${esc(f)}';render()">
        <div><b>${esc(f.split('/').pop())}</b> <span class="f">(${fi.chunks} chunks)</span></div>
        <div class="f">${esc(f)}</div>${cons.length?'<div class="warn">⚠ '+cons.length+' contradiction(s)</div>':''}</div>`;
    }
  } else if (state.level==='file'){
    const chunks = state.data.chunks.filter(ch=>ch.file===state.file);
    const cons = contradictionsFor(new Set([state.file]));
    html += '<h3>'+esc(state.file)+'</h3>';
    if (cons.length){
      html += '<div style="margin-bottom:10px"><b style="color:#e6a23c">⚠ Contradictions in this file</b>';
      for (const p of cons){ html += pairHTML(p, state.file); }
      html += '</div>';
    }
    html += '<div class="empty">'+chunks.length+' chunks — hover the bubbles for previews.</div>';
  }
  p.innerHTML = html;
}
function pairHTML(p, focusFile){
  const other = p.file_path_a===focusFile ? p.file_path_b : p.file_path_a;
  const mine = p.file_path_a===focusFile ? p.content_a : p.content_b;
  const theirs = p.file_path_a===focusFile ? p.content_b : p.content_a;
  return `<div style="margin:6px 0"><div class="pairA">${esc(mine.slice(0,120))}…</div>
    <div class="pairB" title="${esc(other)}">vs ${esc(other.split('/').pop())}: ${esc(theirs.slice(0,100))}…</div>
    <div class="signals">${p.confidence!==undefined ? Math.round(p.confidence*100)+'% · ' : ''}${esc((p.signals||[]).join(', '))}</div></div>`;
}
function showChunk(ch){
  const p = document.getElementById('panel');
  const cons = contradictionsFor(new Set([ch.file]));
  p.innerHTML = '<h3>'+esc(ch.label||'(untitled)')+'</h3><div class="f">'+esc(ch.file)+'</div>'
    + (cons.length ? cons.map(x=>pairHTML(x, ch.file)).join('') : '')
    + '<div class="card" style="cursor:default;margin-top:10px">Full text is in your vault — open it in Obsidian for the source note.</div>';
}
window.addEventListener('resize', ()=>render());
window.__memoraBoot = boot;
// Boot now if d3 loaded (local vendored copy); otherwise the CDN fallback
// in <head> calls __memoraBoot() once it finishes loading.
if (typeof d3 !== 'undefined') { boot(); }
else {
  document.getElementById('viz').innerHTML =
    '<div class="empty" style="padding:40px">Loading d3…</div>';
}
</script>
</body>
</html>
"""


def render_viewer_html() -> str:
    """Static viewer page (fetches everything from /api/graph)."""
    return _VIEWER_TEMPLATE
