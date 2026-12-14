//! MEMORA Retrieval - Hybrid Search with FFI bindings
//!
//! This crate provides the Rust implementation of hybrid search combining
//! keyword (BM25) and vector (semantic) search via Reciprocal Rank Fusion (RRF).

#![warn(missing_docs)]
// Note: unsafe code is allowed in ffi module for C bindings

pub mod config;
pub mod error;
pub mod ffi;
pub mod hybrid;
pub mod keyword;
pub mod port;
pub mod vector;
pub mod types;

#[cfg(feature = "python")]
pub mod python;

use std::sync::Arc;

pub use config::{Config, get_config};
pub use error::{MemoraError, MemoraErrorCode, Result};
pub use hybrid::HybridSearch;
pub use keyword::KeywordSearch;
pub use port::*;
pub use types::{KeywordResult, SearchMode, SearchResult, VectorResult};
pub use vector::VectorSearch;

/// Version of the crate
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default RRF constant
pub const DEFAULT_RRF_K: i64 = 60;

/// Configuration for HybridSearch
#[derive(Debug, Clone)]
pub struct HybridSearchConfig {
    /// RRF constant (k in 1/(k + rank))
    pub rrf_k: i64,
    /// Default number of results
    pub default_k: i64,
}

impl Default for HybridSearchConfig {
    fn default() -> Self {
        Self {
            rrf_k: DEFAULT_RRF_K,
            default_k: 10,
        }
    }
}

/// High-level search builder for fluent API
pub struct SearchBuilder<'a> {
    hs: &'a HybridSearch,
    query: String,
    k: i64,
    mode: SearchMode,
    file_paths: Option<Vec<String>>,
    tags: Option<Vec<String>>,
    context_chars: Option<i64>,
}

impl<'a> SearchBuilder<'a> {
    pub fn new(hs: &'a HybridSearch, query: impl Into<String>) -> Self {
        Self {
            hs,
            query: query.into(),
            k: 10,
            mode: SearchMode::Hybrid,
            file_paths: None,
            tags: None,
            context_chars: None,
        }
    }

    pub fn k(mut self, k: i64) -> Self {
        self.k = k;
        self
    }

    pub fn mode(mut self, mode: SearchMode) -> Self {
        self.mode = mode;
        self
    }

    pub fn file_paths(mut self, paths: Vec<String>) -> Self {
        self.file_paths = Some(paths);
        self
    }

    pub fn tags(mut self, tags: Vec<String>) -> Self {
        self.tags = Some(tags);
        self
    }

    pub fn context_chars(mut self, chars: i64) -> Self {
        self.context_chars = Some(chars);
        self
    }

    pub fn execute(self) -> Result<Vec<SearchResult>> {
        if let Some(ctx) = self.context_chars {
            self.hs.search_with_context(&self.query, self.k, self.mode, ctx)
        } else {
            self.hs.search(&self.query, self.k, self.mode, self.file_paths.as_deref(), self.tags.as_deref())
        }
    }
}

/// Extension trait for easier searching
pub trait HybridSearchExt {
    fn search_builder(&self, query: impl Into<String>) -> SearchBuilder<'_>;
}

impl HybridSearchExt for HybridSearch {
    fn search_builder(&self, query: impl Into<String>) -> SearchBuilder<'_> {
        SearchBuilder::new(self, query)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = HybridSearchConfig::default();
        assert_eq!(config.rrf_k, 60);
        assert_eq!(config.default_k, 10);
    }

    #[test]
    fn test_search_mode_from_str() {
        assert_eq!("hybrid".parse::<SearchMode>().unwrap(), SearchMode::Hybrid);
        assert_eq!("keyword".parse::<SearchMode>().unwrap(), SearchMode::Keyword);
        assert_eq!("vector".parse::<SearchMode>().unwrap(), SearchMode::Vector);
        assert!("invalid".parse::<SearchMode>().is_err());
    }
}