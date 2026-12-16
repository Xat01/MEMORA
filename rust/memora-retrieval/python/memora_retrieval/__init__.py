"""
MEMORA Retrieval - Hybrid Search Python bindings

This module provides Python bindings for the Rust implementation of hybrid search
combining keyword (BM25) and vector (semantic) search via Reciprocal Rank Fusion (RRF).
"""

try:
    from .memora_retrieval import (
        SearchResult,
        KeywordResult,
        VectorResult,
        SearchMode,
        KeywordSearch,
        VectorSearch,
        HybridSearch,
    )
except ImportError:
    # Fallback for development without compiled extension
    SearchResult = None
    KeywordResult = None
    VectorResult = None
    SearchMode = None
    KeywordSearch = None
    VectorSearch = None
    HybridSearch = None

__version__ = "0.1.0"
__all__ = [
    "SearchResult",
    "KeywordResult",
    "VectorResult",
    "SearchMode",
    "KeywordSearch",
    "VectorSearch",
    "HybridSearch",
]