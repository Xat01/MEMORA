//! Core types for MEMORA Retrieval

use serde::{Deserialize, Serialize};
use std::fmt;

/// Search mode for hybrid search
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchMode {
    Hybrid,
    Keyword,
    Vector,
}

impl fmt::Display for SearchMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hybrid => write!(f, "hybrid"),
            Self::Keyword => write!(f, "keyword"),
            Self::Vector => write!(f, "vector"),
        }
    }
}

impl std::str::FromStr for SearchMode {
    type Err = crate::error::MemoraError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "hybrid" => Ok(Self::Hybrid),
            "keyword" => Ok(Self::Keyword),
            "vector" => Ok(Self::Vector),
            _ => Err(crate::error::MemoraError::invalid_arg(format!(
                "Invalid search mode: {}. Must be one of: hybrid, keyword, vector",
                s
            ))),
        }
    }
}

/// Unified search result from hybrid search
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    /// Unique chunk identifier
    pub chunk_id: String,
    /// Full content of the chunk
    pub content: String,
    /// Source file path
    pub file_path: String,
    /// Index of chunk within the file
    pub chunk_index: i64,
    /// Heading path (e.g., "## Section ### Subsection")
    pub heading_path: String,
    /// Tags associated with the chunk
    pub tags: Vec<String>,
    /// Rank in keyword results (1-based), None if not in keyword results
    pub keyword_rank: Option<i64>,
    /// Normalized keyword score (0-1), None if not available
    pub keyword_score: Option<f64>,
    /// Rank in vector results (1-based), None if not in vector results
    pub vector_rank: Option<i64>,
    /// Cosine similarity (0-1), None if not available
    pub vector_score: Option<f64>,
    /// Combined RRF score
    pub rrf_score: f64,
    /// Source of result: "hybrid", "keyword", "vector", "direct"
    pub source: String,
}

impl SearchResult {
    /// Create a new SearchResult for keyword-only results
    pub fn from_keyword(
        chunk_id: String,
        content: String,
        file_path: String,
        heading_path: String,
        rank: i64,
        score: f64,
    ) -> Self {
        Self {
            chunk_id,
            content,
            file_path,
            chunk_index: 0,
            heading_path,
            tags: Vec::new(),
            keyword_rank: Some(rank),
            keyword_score: Some(score),
            vector_rank: None,
            vector_score: None,
            rrf_score: score,
            source: "keyword".to_string(),
        }
    }

    /// Create a new SearchResult for vector-only results
    pub fn from_vector(
        chunk_id: String,
        content: String,
        file_path: String,
        chunk_index: i64,
        heading_path: String,
        tags: Vec<String>,
        rank: i64,
        similarity: f64,
    ) -> Self {
        Self {
            chunk_id,
            content,
            file_path,
            chunk_index,
            heading_path,
            tags,
            keyword_rank: None,
            keyword_score: None,
            vector_rank: Some(rank),
            vector_score: Some(similarity),
            rrf_score: similarity,
            source: "vector".to_string(),
        }
    }

    /// Create a new SearchResult for hybrid results
    pub fn from_hybrid(
        chunk_id: String,
        content: String,
        file_path: String,
        chunk_index: i64,
        heading_path: String,
        tags: Vec<String>,
        keyword_rank: Option<i64>,
        keyword_score: Option<f64>,
        vector_rank: Option<i64>,
        vector_score: Option<f64>,
        rrf_score: f64,
    ) -> Self {
        Self {
            chunk_id,
            content,
            file_path,
            chunk_index,
            heading_path,
            tags,
            keyword_rank,
            keyword_score,
            vector_rank,
            vector_score,
            rrf_score,
            source: "hybrid".to_string(),
        }
    }

    /// Create a new SearchResult for direct lookup
    pub fn from_direct(
        chunk_id: String,
        content: String,
        file_path: String,
        chunk_index: i64,
        heading_path: String,
        tags: Vec<String>,
    ) -> Self {
        Self {
            chunk_id,
            content,
            file_path,
            chunk_index,
            heading_path,
            tags,
            keyword_rank: None,
            keyword_score: None,
            vector_rank: None,
            vector_score: None,
            rrf_score: 1.0,
            source: "direct".to_string(),
        }
    }

    /// Convert to dictionary-like representation (for Python compatibility)
    pub fn to_dict(&self) -> serde_json::Value {
        serde_json::json!({
            "chunk_id": self.chunk_id,
            "content": self.content,
            "file_path": self.file_path,
            "chunk_index": self.chunk_index,
            "heading_path": self.heading_path,
            "tags": self.tags,
            "keyword_rank": self.keyword_rank,
            "keyword_score": self.keyword_score,
            "vector_rank": self.vector_rank,
            "vector_score": self.vector_score,
            "rrf_score": self.rrf_score,
            "source": self.source,
        })
    }
}

/// Keyword search result (BM25)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeywordResult {
    pub chunk_id: String,
    pub content: String,
    pub heading_path: String,
    pub file_path: String,
    /// BM25 rank (lower = better)
    pub rank: f64,
    /// Normalized score (0-1, higher = better)
    pub score: f64,
}

/// Vector search result (semantic)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorResult {
    pub chunk_id: String,
    pub content: String,
    pub file_path: String,
    pub chunk_index: i64,
    pub heading_path: String,
    /// Comma-separated tags string
    pub tags: String,
    /// Cosine distance (0 = identical, 2 = opposite)
    pub distance: f64,
    /// Cosine similarity (1 = identical, 0 = orthogonal, -1 = opposite)
    pub similarity: f64,
    /// Normalized score (0-1)
    pub score: f64,
}

impl VectorResult {
    /// Parse tags string into vector
    pub fn parse_tags(&self) -> Vec<String> {
        if self.tags.is_empty() {
            Vec::new()
        } else {
            self.tags
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        }
    }
}

/// Configuration for RRF fusion
#[derive(Debug, Clone)]
pub struct RrfConfig {
    /// RRF constant k (typically 60)
    pub k: i64,
}

impl Default for RrfConfig {
    fn default() -> Self {
        Self { k: 60 }
    }
}

/// Compute RRF score from ranks
pub fn compute_rrf_score(keyword_rank: Option<i64>, vector_rank: Option<i64>, k: i64) -> f64 {
    let kw_score = keyword_rank.map(|r| 1.0 / (k as f64 + r as f64)).unwrap_or(0.0);
    let vec_score = vector_rank.map(|r| 1.0 / (k as f64 + r as f64)).unwrap_or(0.0);
    kw_score + vec_score
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_search_mode_parsing() {
        assert_eq!("hybrid".parse::<SearchMode>().unwrap(), SearchMode::Hybrid);
        assert_eq!("KEYWORD".parse::<SearchMode>().unwrap(), SearchMode::Keyword);
        assert_eq!("Vector".parse::<SearchMode>().unwrap(), SearchMode::Vector);
        assert!("invalid".parse::<SearchMode>().is_err());
    }

    #[test]
    fn test_rrf_scoring() {
        // Both present
        let score = compute_rrf_score(Some(1), Some(1), 60);
        assert!((score - (1.0/61.0 + 1.0/61.0)).abs() < 0.001);

        // Only keyword
        let score = compute_rrf_score(Some(1), None, 60);
        assert!((score - 1.0/61.0).abs() < 0.001);

        // Only vector
        let score = compute_rrf_score(None, Some(1), 60);
        assert!((score - 1.0/61.0).abs() < 0.001);

        // Neither
        let score = compute_rrf_score(None, None, 60);
        assert_eq!(score, 0.0);
    }

    #[test]
    fn test_search_result_from_keyword() {
        let result = SearchResult::from_keyword(
            "chunk1".to_string(),
            "content".to_string(),
            "file.md".to_string(),
            "heading".to_string(),
            1,
            0.95,
        );
        assert_eq!(result.source, "keyword");
        assert_eq!(result.keyword_rank, Some(1));
        assert_eq!(result.keyword_score, Some(0.95));
        assert_eq!(result.vector_rank, None);
    }

    #[test]
    fn test_vector_result_parse_tags() {
        let vr = VectorResult {
            chunk_id: "1".to_string(),
            content: "".to_string(),
            file_path: "".to_string(),
            chunk_index: 0,
            heading_path: "".to_string(),
            tags: "tag1, tag2,tag3".to_string(),
            distance: 0.0,
            similarity: 1.0,
            score: 1.0,
        };
        let tags = vr.parse_tags();
        assert_eq!(tags, vec!["tag1", "tag2", "tag3"]);

        let vr_empty = VectorResult {
            tags: "".to_string(),
            ..vr.clone()
        };
        assert!(vr_empty.parse_tags().is_empty());
    }
}