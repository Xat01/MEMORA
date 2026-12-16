//! Hybrid Search - Combines keyword and vector search via RRF

use crate::error::{MemoraError, Result};
use crate::keyword::KeywordSearch;
use crate::types::{compute_rrf_score, KeywordResult, SearchMode, SearchResult, VectorResult};
use crate::vector::VectorSearch;
use std::collections::HashMap;

/// Hybrid search combining keyword and vector search via Reciprocal Rank Fusion
pub struct HybridSearch {
    keyword_search: KeywordSearch,
    vector_search: VectorSearch,
    rrf_k: i64,
}

impl HybridSearch {
    /// Create a new HybridSearch with default stores
    pub fn new() -> Result<Self> {
        let keyword_search = KeywordSearch::new()?;
        let vector_search = VectorSearch::new()?;
        let config = crate::config::get_config()?;
        let rrf_k = config.hybrid_rrf_k.unwrap_or(60);
        Ok(Self {
            keyword_search,
            vector_search,
            rrf_k,
        })
    }

    /// Create a new HybridSearch with custom stores
    pub fn with_stores(
        keyword_search: KeywordSearch,
        vector_search: VectorSearch,
        rrf_k: Option<i64>,
    ) -> Self {
        let config = crate::config::get_config().ok();
        let rrf_k = rrf_k.or_else(|| config.as_ref().and_then(|c| c.hybrid_rrf_k)).unwrap_or(60);
        Self {
            keyword_search,
            vector_search,
            rrf_k,
        }
    }

    /// Create with custom RRF constant
    pub fn with_rrf_k(mut self, rrf_k: i64) -> Self {
        self.rrf_k = rrf_k;
        self
    }

    /// Perform hybrid search
    pub fn search(
        &self,
        query: &str,
        k: i64,
        mode: SearchMode,
        file_paths: Option<&[String]>,
        tags: Option<&[String]>,
    ) -> Result<Vec<SearchResult>> {
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }

        match mode {
            SearchMode::Keyword => self.keyword_only(query, k, file_paths),
            SearchMode::Vector => self.vector_only(query, k, file_paths, tags),
            SearchMode::Hybrid => self.hybrid(query, k, file_paths, tags),
        }
    }

    /// Search with context snippets
    pub fn search_with_context(
        &self,
        query: &str,
        k: i64,
        mode: SearchMode,
        _context_chars: i64,
    ) -> Result<Vec<SearchResult>> {
        // For now, just delegate to regular search
        // Could be extended to extract snippets around matches
        self.search(query, k, mode, None, None)
    }

    /// Get a specific chunk by ID
    pub fn get_chunk_by_id(&self, _chunk_id: &str) -> Result<Option<SearchResult>> {
        // Try vector store first (has full metadata)
        // This would need a method on VectorSearch to get by ID
        // For now, return None
        Ok(None)
    }

    /// Keyword-only search
    fn keyword_only(
        &self,
        query: &str,
        k: i64,
        file_paths: Option<&[String]>,
    ) -> Result<Vec<SearchResult>> {
        let kw_results = self.keyword_search.search(query, k, file_paths)?;

        let results = kw_results
            .into_iter()
            .enumerate()
            .map(|(rank, kr)| {
                SearchResult::from_keyword(
                    kr.chunk_id,
                    kr.content,
                    kr.file_path,
                    kr.heading_path,
                    (rank + 1) as i64,
                    kr.score,
                )
            })
            .collect();

        Ok(results)
    }

    /// Vector-only search
    fn vector_only(
        &self,
        query: &str,
        k: i64,
        file_paths: Option<&[String]>,
        tags: Option<&[String]>,
    ) -> Result<Vec<SearchResult>> {
        let vec_results = self.vector_search.search(query, k, file_paths, tags)?;

        let results = vec_results
            .into_iter()
            .enumerate()
            .map(|(rank, vr)| {
                let tags_list = vr.parse_tags();
                SearchResult::from_vector(
                    vr.chunk_id,
                    vr.content,
                    vr.file_path,
                    vr.chunk_index,
                    vr.heading_path,
                    tags_list,
                    (rank + 1) as i64,
                    vr.similarity,
                )
            })
            .collect();

        Ok(results)
    }

    /// Full hybrid search with RRF fusion
    fn hybrid(
        &self,
        query: &str,
        k: i64,
        file_paths: Option<&[String]>,
        tags: Option<&[String]>,
    ) -> Result<Vec<SearchResult>> {
        // Get more results from each for better fusion
        let fetch_k = k * 3;

        let kw_results = self.keyword_search.search(query, fetch_k, file_paths)?;
        let vec_results = self.vector_search.search(query, fetch_k, file_paths, tags)?;

        // Build rank maps
        let kw_ranks: HashMap<_, _> = kw_results
            .iter()
            .enumerate()
            .map(|(i, r)| (r.chunk_id.clone(), (i + 1) as i64))
            .collect();

        let vec_ranks: HashMap<_, _> = vec_results
            .iter()
            .enumerate()
            .map(|(i, r)| (r.chunk_id.clone(), (i + 1) as i64))
            .collect();

        // Get all unique chunk IDs
        let mut all_chunk_ids: Vec<String> = kw_ranks.keys().cloned().collect();
        for id in vec_ranks.keys() {
            if !kw_ranks.contains_key(id) {
                all_chunk_ids.push(id.clone());
            }
        }

        // Compute RRF scores and build results
        let mut scored_results = Vec::new();

        for chunk_id in all_chunk_ids {
            let kw_rank = kw_ranks.get(&chunk_id).copied();
            let vec_rank = vec_ranks.get(&chunk_id).copied();

            // RRF formula: 1/(k + rank)
            let rrf_score = compute_rrf_score(kw_rank, vec_rank, self.rrf_k);

            // Get content from whichever result has it (prefer vector for richer metadata)
            let (content, file_path, chunk_index, heading_path, tags_list) = if let Some(vec_rank_val) = vec_rank {
                let vr = &vec_results[(vec_rank_val - 1) as usize];
                (
                    vr.content.clone(),
                    vr.file_path.clone(),
                    vr.chunk_index,
                    vr.heading_path.clone(),
                    vr.parse_tags(),
                )
            } else if let Some(kw_rank_val) = kw_rank {
                let kr = &kw_results[(kw_rank_val - 1) as usize];
                (
                    kr.content.clone(),
                    kr.file_path.clone(),
                    0,
                    kr.heading_path.clone(),
                    Vec::new(),
                )
            } else {
                continue; // Should not happen
            };

            let kw_score = kw_rank.and_then(|r| {
                kw_results.get((r - 1) as usize).map(|kr| kr.score)
            });

            let vec_score = vec_rank.and_then(|r| {
                vec_results.get((r - 1) as usize).map(|vr| vr.similarity)
            });

            scored_results.push(SearchResult::from_hybrid(
                chunk_id,
                content,
                file_path,
                chunk_index,
                heading_path,
                tags_list,
                kw_rank,
                kw_score,
                vec_rank,
                vec_score,
                rrf_score,
            ));
        }

        // Sort by RRF score descending
        scored_results.sort_by(|a, b| b.rrf_score.partial_cmp(&a.rrf_score).unwrap_or(std::cmp::Ordering::Equal));

        // Return top k
        scored_results.truncate(k as usize);

        Ok(scored_results)
    }
}

impl Default for HybridSearch {
    fn default() -> Self {
        Self::new().expect("Failed to create default HybridSearch")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keyword::KeywordSearch;
    use crate::vector::VectorSearch;

    #[test]
    fn test_hybrid_search_creation() {
        let ks = KeywordSearch::with_db_path(":memory:");
        let vs = VectorSearch::with_config(":memory:", "test".into(), None);
        let hs = HybridSearch::with_stores(ks, vs, Some(60));
        assert_eq!(hs.rrf_k, 60);
    }

    #[test]
    fn test_compute_rrf_score() {
        // Both rank 1
        let score = compute_rrf_score(Some(1), Some(1), 60);
        assert!((score - 2.0/61.0).abs() < 0.001);

        // Only keyword rank 1
        let score = compute_rrf_score(Some(1), None, 60);
        assert!((score - 1.0/61.0).abs() < 0.001);

        // Only vector rank 1
        let score = compute_rrf_score(None, Some(1), 60);
        assert!((score - 1.0/61.0).abs() < 0.001);

        // Neither
        let score = compute_rrf_score(None, None, 60);
        assert_eq!(score, 0.0);

        // Different ranks
        let score = compute_rrf_score(Some(1), Some(10), 60);
        assert!((score - (1.0/61.0 + 1.0/70.0)).abs() < 0.001);
    }

    #[test]
    fn test_hybrid_search_modes() {
        // This would need actual stores to test properly
        // For now, just verify the structure compiles
    }
}