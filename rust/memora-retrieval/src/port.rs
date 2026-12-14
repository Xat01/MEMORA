//! The Rust port of `memora/retrieval/`.
//!
//! Replace each `unimplemented!` with the port of the source function. Return `Err` where
//! the source throws or raises: the caller gets an error there too. After changing a
//! signature, run `rust-anything refresh` to regenerate the bindings. `rust-anything diff` checks
//! behavior against what the source recorded.

#![forbid(unsafe_code)]

use crate::error::Result;
use crate::types::{KeywordResult, SearchMode, SearchResult, VectorResult};

/// Port of `HybridSearch.__init__` (`memora/retrieval/hybrid_search.py:60`).
pub fn hybrid_search_new(
    keyword_search: Option<crate::keyword::KeywordSearch>,
    vector_search: Option<crate::vector::VectorSearch>,
    rrf_k: Option<i64>,
) -> Result<crate::hybrid::HybridSearch> {
    let hs = match (keyword_search, vector_search) {
        (Some(ks), Some(vs)) => crate::hybrid::HybridSearch::with_stores(ks, vs, rrf_k),
        (None, None) => crate::hybrid::HybridSearch::new()?,
        _ => return Err(crate::error::MemoraError::invalid_arg(
            "Both keyword_search and vector_search must be provided together or both omitted"
        )),
    };
    Ok(hs)
}

/// Port of `HybridSearch.search` (`memora/retrieval/hybrid_search.py:68`).
pub fn hybrid_search_search(
    hs: &crate::hybrid::HybridSearch,
    query: String,
    k: i64,
    mode: SearchMode,
    file_paths: Option<Vec<String>>,
    tags: Option<Vec<String>>,
) -> Result<Vec<SearchResult>> {
    hs.search(&query, k, mode, file_paths.as_deref(), tags.as_deref())
}

/// Port of `HybridSearch.search_with_context` (`memora/retrieval/hybrid_search.py:209`).
pub fn hybrid_search_search_with_context(
    hs: &crate::hybrid::HybridSearch,
    query: String,
    k: i64,
    mode: SearchMode,
    context_chars: i64,
) -> Result<Vec<SearchResult>> {
    hs.search_with_context(&query, k, mode, context_chars)
}

/// Port of `HybridSearch.get_chunk_by_id` (`memora/retrieval/hybrid_search.py:220`).
pub fn hybrid_search_get_chunk_by_id(
    hs: &crate::hybrid::HybridSearch,
    chunk_id: String,
) -> Result<Option<SearchResult>> {
    hs.get_chunk_by_id(&chunk_id)
}

/// Port of `KeywordSearch.__init__` (`memora/retrieval/keyword_search.py:30`).
pub fn keyword_search_new() -> Result<crate::keyword::KeywordSearch> {
    crate::keyword::KeywordSearch::new()
}

/// Port of `KeywordSearch.search` (`memora/retrieval/keyword_search.py:33`).
pub fn keyword_search_search(
    ks: &crate::keyword::KeywordSearch,
    query: String,
    k: i64,
    file_paths: Option<Vec<String>>,
) -> Result<Vec<KeywordResult>> {
    ks.search(&query, k, file_paths.as_deref())
}

/// Port of `KeywordSearch.search_with_context` (`memora/retrieval/keyword_search.py:113`).
pub fn keyword_search_search_with_context(
    ks: &crate::keyword::KeywordSearch,
    query: String,
    k: i64,
    context_chars: i64,
) -> Result<Vec<KeywordResult>> {
    ks.search_with_context(&query, k, context_chars)
}

/// Port of `VectorSearch.__init__` (`memora/retrieval/vector_search.py:35`).
pub fn vector_search_new() -> Result<crate::vector::VectorSearch> {
    crate::vector::VectorSearch::new()
}

/// Port of `VectorSearch.search` (`memora/retrieval/vector_search.py:52`).
pub fn vector_search_search(
    vs: &crate::vector::VectorSearch,
    query: String,
    k: i64,
    file_paths: Option<Vec<String>>,
    tags: Option<Vec<String>>,
) -> Result<Vec<VectorResult>> {
    vs.search(&query, k, file_paths.as_deref(), tags.as_deref())
}

/// Port of `VectorSearch.search_by_embedding` (`memora/retrieval/vector_search.py:116`).
pub fn vector_search_search_by_embedding(
    vs: &crate::vector::VectorSearch,
    embedding: Vec<f32>,
    k: i64,
    file_paths: Option<Vec<String>>,
) -> Result<Vec<VectorResult>> {
    vs.search_by_embedding(&embedding, k, file_paths.as_deref())
}

/// Port of `VectorSearch.get_similar_chunks` (`memora/retrieval/vector_search.py:161`).
pub fn vector_search_get_similar_chunks(
    vs: &crate::vector::VectorSearch,
    chunk_id: String,
    k: i64,
) -> Result<Vec<VectorResult>> {
    vs.get_similar_chunks(&chunk_id, k)
}