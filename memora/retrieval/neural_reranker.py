"""
MEMORA Neural Reranker (optional)

Cross-encoder reranking via sentence-transformers. Only loaded when the
package is installed; otherwise the lexical reranker is used instead.
"""

from typing import List

from memora.retrieval.hybrid_search import SearchResult


class NeuralReranker:
    """Cross-encoder reranker using a local CrossEncoder model."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 batch_size: int = 16):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)
        self.batch_size = batch_size

    def rerank(self, query: str, results: List[SearchResult]) -> List[SearchResult]:
        """Re-score results with a cross-encoder and sort by relevance."""
        if not results:
            return results

        pairs = [(query, r.content or "") for r in results]
        scores = self.model.predict(pairs, batch_size=self.batch_size)

        for r, s in zip(results, scores):
            # Blend neural score (0-1) with existing RRF score
            neural = float(max(0.0, min(1.0, (s + 1.0) / 2.0)))  # map [-1,1] -> [0,1]
            r.rrf_score = 0.5 * r.rrf_score + 0.5 * neural

        results.sort(key=lambda r: r.rrf_score, reverse=True)
        return results
