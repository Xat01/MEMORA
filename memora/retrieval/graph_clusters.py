"""
MEMORA Graph Clustering

Community detection over the semantic similarity graph so the vault can be
rendered as a small set of understandable cluster bubbles instead of a
hairball of chunks.

Label propagation (Raghavan et al. 2007) — no external dependencies:
- Every node starts in its own community.
- Repeatedly, each node adopts the community most of its neighbors belong to
  (ties broken by highest edge weight, then by id for determinism).
- Converges in a handful of passes on graph sizes we handle (< 2000 nodes).

Works identically on chunk-level and file-level graphs.
"""

import random
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from memora.retrieval.graph import SemanticGraph


def detect_communities(graph: SemanticGraph,
                       max_iterations: int = 20,
                       seed: int = 42) -> Dict[str, int]:
    """
    Partition graph nodes into communities via label propagation.

    Args:
        graph: SemanticGraph with nodes and edges.
        max_iterations: Propagation passes (converges long before this).
        seed: RNG seed for deterministic tie-breaking.

    Returns:
        {node_id: community_index}
    """
    nodes = [n["id"] for n in graph.nodes]
    if not nodes:
        return {}

    # Adjacency: node -> list of (neighbor, weight)
    adjacency: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    for e in graph.edges:
        adjacency[e.source].append((e.target, e.weight))
        adjacency[e.target].append((e.source, e.weight))

    rng = random.Random(seed)

    # Isolated nodes (no edges) are their own singleton communities from the
    # start — they would otherwise all collapse into one meaningless blob.
    labels: Dict[str, int] = {}
    connected = [n for n in nodes if adjacency.get(n)]
    isolated = [n for n in nodes if not adjacency.get(n)]

    next_label = 0
    for n in isolated:
        labels[n] = next_label
        next_label += 1
    for n in connected:
        labels[n] = next_label
        next_label += 1

    order = list(connected)
    for _ in range(max_iterations):
        changed = False
        rng.shuffle(order)
        for node in order:
            if not adjacency.get(node):
                continue
            # Weighted vote among neighbors' current labels
            votes: Dict[int, float] = defaultdict(float)
            for nb, w in adjacency[node]:
                votes[labels[nb]] += w
            if not votes:
                continue
            # Highest weight wins; deterministic tie-break by label index
            best = max(votes.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            if best != labels[node]:
                labels[node] = best
                changed = True
        if not changed:
            break

    # Relabel to compact 0..k-1 (preserving first-seen order for stability)
    remap: Dict[int, int] = {}
    compact: Dict[str, int] = {}
    for n in nodes:
        old = labels[n]
        if old not in remap:
            remap[old] = len(remap)
        compact[n] = remap[old]
    return compact


def file_level_graph(graph: SemanticGraph) -> SemanticGraph:
    """
    Aggregate a chunk-level graph into a file-level graph.

    Nodes: one per distinct file (label = shortest heading in the file's
    chunks — usually the file title). Edges: max chunk-chunk weight between
    the two files (the strongest connection wins), merged and deduped.
    """
    files: Dict[str, Dict] = {}
    chunk_to_file: Dict[str, str] = {}
    for n in graph.nodes:
        f = n.get("file") or "(unknown)"
        chunk_to_file[n["id"]] = f
        if f not in files:
            files[f] = {
                "id": f"file::{f}",
                "label": f,
                "file": f,
                "group": n.get("group", "(root)"),
                "chunks": 0,
            }
        files[f]["chunks"] += 1

    # Strongest chunk-chunk edge per file pair
    best: Dict[Tuple[str, str], float] = {}
    for e in graph.edges:
        fa = chunk_to_file.get(e.source)
        fb = chunk_to_file.get(e.target)
        if not fa or not fb or fa == fb:
            continue
        key = (fa, fb) if fa < fb else (fb, fa)
        if key not in best or e.weight > best[key]:
            best[key] = e.weight

    nodes = list(files.values())
    edges = [GraphEdgeShim(source=f"file::{a}", target=f"file::{b}",
                           weight=w, kind="semantic")
             for (a, b), w in best.items()]
    return SemanticGraph(nodes=nodes, edges=edges)


class GraphEdgeShim:
    """Lightweight edge stand-in for aggregated graphs (same attrs as GraphEdge)."""

    def __init__(self, source: str, target: str, weight: float, kind: str = "semantic"):
        self.source = source
        self.target = target
        self.weight = weight
        self.kind = kind

    def to_dict(self) -> dict:
        return {"source": self.source, "target": self.target,
                "weight": round(self.weight, 4), "kind": self.kind}


def cluster_summaries(graph: SemanticGraph,
                      communities: Dict[str, int],
                      node_lookup: Dict[str, dict]) -> List[dict]:
    """
    Summarize each community: id, member count, dominant folder(s), title
    candidates (most common file basenames).
    """
    by_community: Dict[int, List[dict]] = defaultdict(list)
    for node in graph.nodes:
        cid = communities.get(node["id"], 0)
        by_community[cid].append(node)

    summaries = []
    for cid in sorted(by_community):
        members = by_community[cid]
        groups = Counter(m.get("group", "(root)") for m in members)
        files = sorted({m.get("file", "") for m in members if m.get("file")})
        name_parts = []
        for f in files[:3]:
            base = f.replace("\\", "/").split("/")[-1]
            name_parts.append(base[:-3] if base.endswith(".md") else base)
        label = ", ".join(name_parts) if name_parts else f"Cluster {cid}"
        if len(files) > 3:
            label += f" +{len(files) - 3}"
        summaries.append({
            "id": cid,
            "size": len(members),
            "label": label,
            "dominant_group": groups.most_common(1)[0][0] if groups else "(root)",
            "files": files,
        })
    # Biggest clusters first (render order)
    summaries.sort(key=lambda s: s["size"], reverse=True)
    return summaries
