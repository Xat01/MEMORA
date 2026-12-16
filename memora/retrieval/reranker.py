"""
MEMORA Reranker

Query-aware re-scoring of search results. The default lexical reranker is
zero-dependency: it rewards results whose content actually contains the
query terms (exact, prefix, and bigram matches) and penalizes results that
only matched loosely.

Optionally, if `sentence_transformers` is installed with a cross-encoder
model, it is used for true neural reranking — entirely optional, MEMORA
works without it.
"""

import re
from typing import List, Optional, Any

_WORD_RE = re.compile(r"[a-z0-9]+")


class LexicalReranker:
    """
    Zero-dependency reranker.

    score = rrf_score * (1 + boost) where boost comes from query-term
    coverage in the chunk content:
      - exact term match:            +0.10 each (capped)
      - term in first 200 chars:     +0.05 each (early-position bonus)
      - multi-word phrase match:     +0.25 (capped)
    """

    def __init__(self,
                 term_bonus: float = 0.10,
                 early_bonus: float = 0.05,
                 phrase_bonus: float = 0.25,
                 max_boost: float = 0.6):
        self.term_bonus = term_bonus
        self.early_bonus = early_bonus
        self.phrase_bonus = phrase_bonus
        self.max_boost = max_boost

    def rerank(self, query: str, results: List[Any]) -> List[Any]:
        """Re-score and sort results by query-aware relevance."""
        if not results:
            return results

        terms = set(_WORD_RE.findall(query.lower()))
        if not terms:
            return results

        # Multi-word phrases (2+ words) for phrase matching
        words_in_order = _WORD_RE.findall(query.lower())
        phrases = set()
        for n in (3, 2):
            for i in range(len(words_in_order) - n + 1):
                phrases.add(" ".join(words_in_order[i:i + n]))

        for r in results:
            content = (r.content or "").lower()
            content_words = set(_WORD_RE.findall(content))
            head = content[:200]

            boost = 0.0

            # Exact term coverage
            matched = terms & content_words
            boost += self.term_bonus * min(len(matched), 4)

            # Early-position bonus
            early = sum(1 for t in matched if t in head)
            boost += self.early_bonus * min(early, 3)

            # Phrase matches (strongest signal)
            phrase_hits = sum(1 for p in phrases if p in content)
            boost += self.phrase_bonus * min(phrase_hits, 2)

            r.rrf_score = r.rrf_score * (1.0 + min(boost, self.max_boost))

        results.sort(key=lambda r: r.rrf_score, reverse=True)
        return results


def get_reranker(name: Optional[str] = None):
    """
    Get a reranker by name.

    - "lexical" (default): zero-dependency lexical reranker
    - "cross-encoder": neural reranker if sentence-transformers is installed,
      otherwise falls back to lexical.
    - None/other: no reranking (identity).
    """
    if name is None or name == "none":
        return None
    if name == "lexical":
        return LexicalReranker()
    if name == "cross-encoder":
        try:
            from sentence_transformers import CrossEncoder  # noqa
            from memora.retrieval.neural_reranker import NeuralReranker
            return NeuralReranker()
        except Exception:
            return LexicalReranker()
    return None
