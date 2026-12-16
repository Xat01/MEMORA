"""
MEMORA Contradiction Detection

Finds notes that likely contradict each other. Works in two stages:

1. Candidate generation — vector similarity finds topically-related chunk pairs
   (fast, uses existing embeddings; falls back to shared keywords in
   embedding-free mode).
2. Contradiction signal analysis — lightweight lexical heuristics detect
   negation flips, opposing polarity terms, and numeric mismatches between
   the candidate pair.

No new ML dependencies: if an embedding provider is available it is used for
candidate generation, otherwise keyword overlap is used. Zero deps beyond
stdlib in embedding-free mode.
"""

import itertools
import re
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple

# Negation pairs: (positive_form, negated_form)
_NEGATION_PAIRS = [
    ("is ", "is not "), ("are ", "are not "),
    ("can ", "cannot "), ("can ", "can't "),
    ("will ", "will not "), ("will ", "won't "),
    ("should ", "should not "), ("should ", "shouldn't "),
    ("does ", "does not "), ("does ", "doesn't "),
    ("supports ", "does not support "), ("support ", "do not support "),
    ("always ", "never "), ("all ", "no "),
    ("enabled", "disabled"), ("true", "false"),
    ("required", "optional"), ("must ", "must not "),
]

# Opposing polarity words that appearing together hint at a contradiction
_OPPOSING_TERMS = [
    ("increase", "decrease"), ("faster", "slower"), ("better", "worse"),
    ("enabled", "disabled"), ("deprecated", "recommended"),
    ("sync", "async"), ("local", "remote"), ("free", "paid"),
    ("required", "optional"), ("before", "after"), ("add", "remove"),
]

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")


@dataclass
class ContradictionPair:
    """A pair of chunks that likely contradict each other."""
    chunk_id_a: str
    chunk_id_b: str
    file_path_a: str
    file_path_b: str
    content_a: str
    content_b: str
    similarity: float = 0.0          # Vector similarity (0 if keyword-mode)
    signals: List[str] = field(default_factory=list)
    confidence: float = 0.0          # 0-1 heuristic confidence

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id_a": self.chunk_id_a,
            "chunk_id_b": self.chunk_id_b,
            "file_path_a": self.file_path_a,
            "file_path_b": self.file_path_b,
            "content_a": self.content_a,
            "content_b": self.content_b,
            "similarity": self.similarity,
            "signals": self.signals,
            "confidence": self.confidence,
        }


def pair_key(id_a: str, id_b: str) -> str:
    """Stable key for a contradiction pair (order-independent)."""
    lo, hi = sorted([id_a, id_b])
    return f"{lo}::{hi}"


def _sentences(text: str) -> List[str]:
    """Split text into lowercase sentences."""
    parts = re.split(r"[.!?\n]+", text)
    return [p.strip().lower() for p in parts if p.strip()]


def _has_negation_flip(sent_a: str, sent_b: str) -> bool:
    """Detect that one sentence asserts what the other negates."""
    for pos, neg in _NEGATION_PAIRS:
        if pos in sent_a and neg in sent_b:
            return True
        if neg in sent_a and pos in sent_b:
            return True
    return False


def _has_opposing_terms(sent_a: str, sent_b: str) -> Optional[str]:
    """Find opposing polarity terms across the two sentences."""
    for pos, neg in _OPPOSING_TERMS:
        if pos in sent_a and neg in sent_b:
            return f"{pos} vs {neg}"
        if neg in sent_a and pos in sent_b:
            return f"{neg} vs {pos}"
    return None


def _numbers_differ(sent_a: str, sent_b: str) -> bool:
    """Same context, different key numbers (e.g. 'port 8080' vs 'port 9090')."""
    nums_a, nums_b = set(_NUMBER_RE.findall(sent_a)), set(_NUMBER_RE.findall(sent_b))
    if not nums_a or not nums_b:
        return False
    overlap = nums_a & nums_b
    if overlap:
        return False  # share a number -> probably same config
    # Only counts if the sentences share meaningful non-numeric words
    words_a = set(re.findall(r"[a-z]{4,}", sent_a))
    words_b = set(re.findall(r"[a-z]{4,}", sent_b))
    return len(words_a & words_b) >= 2


def analyze_pair(content_a: str, content_b: str) -> Tuple[List[str], float]:
    """
    Analyze two chunk texts for contradiction signals.

    Returns (signals, confidence) where confidence is a 0-1 heuristic score.
    """
    signals: List[str] = []

    sents_a = _sentences(content_a)
    sents_b = _sentences(content_b)

    negation_found = False
    for sa, sb in itertools.product(sents_a[:10], sents_b[:10]):
        if _has_negation_flip(sa, sb):
            negation_found = True
            break
    if negation_found:
        signals.append("negation-flip")

    opposing = None
    for sa, sb in itertools.product(sents_a[:10], sents_b[:10]):
        opposing = _has_opposing_terms(sa, sb)
        if opposing:
            break
    if opposing:
        signals.append(f"opposing-terms: {opposing}")

    for sa, sb in itertools.product(sents_a[:10], sents_b[:10]):
        if _numbers_differ(sa, sb):
            signals.append("numeric-mismatch")
            break

    # Confidence heuristic
    confidence = 0.0
    if "negation-flip" in signals:
        confidence += 0.5
    if any(s.startswith("opposing-terms") for s in signals):
        confidence += 0.3
    if "numeric-mismatch" in signals:
        confidence += 0.2
    return signals, min(confidence, 1.0)


class ContradictionDetector:
    """
    Detects contradicting chunks across the indexed vault.

    Candidate generation:
    - With embeddings: nearest-neighbor pairs above `similarity_threshold`.
    - Without embeddings (BM25 mode): pairs sharing 3+ rare keywords.
    """

    def __init__(self,
                 vector_search=None,
                 keyword_search=None,
                 similarity_threshold: float = 0.72,
                 max_candidates: int = 200,
                 store=None,
                 exclude_resolved: bool = True):
        """
        Args:
            store: MetadataStore — enables resolution awareness. Resolved pairs
                (user decisions) are excluded from results when
                `exclude_resolved` is True.
            exclude_resolved: Skip pairs the user already resolved/dismissed.
        """
        self.vector_search = vector_search
        self.keyword_search = keyword_search
        self.similarity_threshold = similarity_threshold
        self.max_candidates = max_candidates
        self.store = store
        self.exclude_resolved = exclude_resolved

    def detect(self, sample_queries: Optional[List[str]] = None,
               k_per_query: int = 20) -> List[ContradictionPair]:
        """
        Scan the index for contradictions.

        Args:
            sample_queries: Optional queries to drive candidate generation.
                Defaults to broad queries when embeddings are available.
            k_per_query: How many neighbors to fetch per query.

        Returns:
            List of ContradictionPair sorted by confidence (desc).
        """
        resolved: set = set()
        if self.exclude_resolved and self.store is not None:
            try:
                resolved = self.store.resolved_pair_keys()
            except Exception:
                resolved = set()

        pairs: Dict[Tuple[str, str], ContradictionPair] = {}

        if self.vector_search is not None:
            queries = sample_queries or [
                "configuration settings", "decisions and tradeoffs",
                "how it works", "requirements", "performance", "setup steps",
            ]
            seen_chunks: Dict[str, Any] = {}
            candidates: List[Tuple[str, str, float]] = []

            for q in queries:
                try:
                    results = self.vector_search.search(q, k=k_per_query)
                except Exception:
                    continue
                for r in results:
                    seen_chunks[r.chunk_id] = r
                # Within one query's result list, high-similarity pairs are
                # topically close -> candidates.
                for i in range(len(results)):
                    for j in range(i + 1, len(results)):
                        a, b = results[i], results[j]
                        if a.file_path == b.file_path and a.chunk_index == b.chunk_index:
                            continue
                        sim = min(a.similarity, b.similarity)
                        if sim >= self.similarity_threshold:
                            candidates.append((a.chunk_id, b.chunk_id, sim))

            candidates = candidates[: self.max_candidates]
            for id_a, id_b, sim in candidates:
                ra, rb = seen_chunks.get(id_a), seen_chunks.get(id_b)
                if not ra or not rb:
                    continue
                self._score_pair(pairs, id_a, id_b, ra.file_path, rb.file_path,
                                 ra.content, rb.content, sim)
        elif self.keyword_search is not None:
            # Embedding-free mode: derive candidates from keyword co-occurrence
            candidates = self._keyword_candidates()
            for (id_a, id_b, ra, rb) in candidates[: self.max_candidates]:
                self._score_pair(pairs, id_a, id_b, ra["file_path"], rb["file_path"],
                                 ra["content"], rb["content"], 0.0)

        results = sorted(pairs.values(), key=lambda p: p.confidence, reverse=True)
        if resolved:
            results = [p for p in results
                       if pair_key(p.chunk_id_a, p.chunk_id_b) not in resolved]
        return [p for p in results if p.confidence > 0]

    def resolve(self, pair: "ContradictionPair", resolution: str) -> bool:
        """
        Apply a user decision to a pair.

        - 'a_over_b': record A supersedes B (via supersession lineage)
        - 'b_over_a': record B supersedes A
        - 'dismiss':  mark as reviewed, don't link anything

        Returns True when the decision was recorded.
        """
        if resolution not in ("a_over_b", "b_over_a", "dismiss"):
            return False

        key = pair_key(pair.chunk_id_a, pair.chunk_id_b)
        if self.store is not None:
            self.store.add_resolution(key, resolution)

        if resolution in ("a_over_b", "b_over_a") and self.store is not None:
            winner = pair.file_path_a if resolution == "a_over_b" else pair.file_path_b
            loser = pair.file_path_b if resolution == "a_over_b" else pair.file_path_a
            reason = f"contradiction resolved ({', '.join(pair.signals)})"
            self.store.add_supersession(winner, loser, reason=reason)
        return True

    def _keyword_candidates(self) -> List[Tuple[str, str, dict, dict]]:
        """Generate candidate pairs for BM25 mode.

        Primary: read ALL indexed chunks directly from the FTS store (no probe
        vocabulary needed). Fallback: keyword-search probes when direct read
        is unavailable.
        """
        candidates: List[Tuple[str, str, dict, dict]] = []

        store = getattr(self.keyword_search, "metadata_store", None)
        if store is not None:
            try:
                rows = store.get_all_fts_chunks(limit=self.max_candidates * 2)
                items = [{"chunk_id": r["chunk_id"], "file_path": r["file_path"],
                          "content": r["content"]} for r in rows]
                for i in range(len(items)):
                    for j in range(i + 1, len(items)):
                        a, b = items[i], items[j]
                        if a["chunk_id"] == b["chunk_id"]:
                            continue
                        candidates.append((a["chunk_id"], b["chunk_id"], a, b))
                if candidates:
                    return candidates
            except Exception:
                pass

        # Fallback: probe vocabulary
        probes = ["configuration", "decision", "requirements", "setup",
                  "performance", "architecture"]
        by_probe: List[List[dict]] = []
        for q in probes:
            try:
                by_probe.append([r for r in self.keyword_search.search(q, k=15)
                                 if hasattr(r, "content")])
            except Exception:
                continue

        for results in by_probe:
            items = [{
                "chunk_id": r.chunk_id,
                "file_path": r.file_path,
                "content": r.content,
            } for r in results]
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    a, b = items[i], items[j]
                    if a["file_path"] == b["file_path"] and a["chunk_id"] == b["chunk_id"]:
                        continue
                    candidates.append((a["chunk_id"], b["chunk_id"], a, b))
        return candidates

    def _score_pair(self, pairs: Dict, id_a: str, id_b: str,
                    path_a: str, path_b: str, content_a: str, content_b: str,
                    similarity: float) -> None:
        """Analyze a candidate pair and record it if signals exist."""
        key = (min(id_a, id_b), max(id_a, id_b))
        if key in pairs:
            return
        signals, confidence = analyze_pair(content_a, content_b)
        if not signals:
            return
        pairs[key] = ContradictionPair(
            chunk_id_a=id_a,
            chunk_id_b=id_b,
            file_path_a=path_a,
            file_path_b=path_b,
            content_a=content_a,
            content_b=content_b,
            similarity=similarity,
            signals=signals,
            confidence=confidence,
        )
