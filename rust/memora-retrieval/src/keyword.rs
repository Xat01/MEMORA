//! Keyword Search (BM25) implementation

use crate::error::{MemoraError, Result};
use crate::types::KeywordResult;
use std::collections::HashSet;

/// Keyword search using SQLite FTS5 BM25 ranking
pub struct KeywordSearch {
    /// Path to SQLite database
    db_path: std::path::PathBuf,
}

impl KeywordSearch {
    /// Create a new KeywordSearch with default database path
    pub fn new() -> Result<Self> {
        let config = crate::config::get_config()?;
        let db_path = config.sqlite_path.clone();
        Ok(Self { db_path })
    }

    /// Create a new KeywordSearch with custom database path
    pub fn with_db_path(db_path: impl Into<std::path::PathBuf>) -> Self {
        Self {
            db_path: db_path.into(),
        }
    }

    /// Search for query terms in indexed chunks
    pub fn search(
        &self,
        query: &str,
        k: i64,
        file_paths: Option<&[String]>,
    ) -> Result<Vec<KeywordResult>> {
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }

        // Prepare FTS5 query
        let fts_query = self.prepare_query(query);

        // Execute search via storage layer
        let raw_results = self.execute_search(&fts_query, k * 2)?;

        // Filter by file_paths if provided
        let mut filtered = raw_results;
        if let Some(paths) = file_paths {
            let path_set: HashSet<_> = paths.iter().collect();
            filtered.retain(|r| path_set.contains(&r.file_path));
        }

        // Limit results
        filtered.truncate(k as usize);

        // Convert to KeywordResult with normalized scores
        let results = self.normalize_scores(filtered);

        Ok(results)
    }

    /// Search with context snippets (currently returns full content)
    pub fn search_with_context(
        &self,
        query: &str,
        k: i64,
        _context_chars: i64,
    ) -> Result<Vec<KeywordResult>> {
        self.search(query, k, None)
    }

    /// Prepare query for FTS5
    fn prepare_query(&self, query: &str) -> String {
        let terms: Vec<&str> = query.trim().split_whitespace().collect();
        if terms.is_empty() {
            return String::new();
        }

        // Check for FTS5 operators
        let fts_operators = ["AND", "OR", "NOT", "*", "\"", ":", "-"];
        if fts_operators.iter().any(|op| query.contains(op)) {
            return query.to_string();
        }

        // Create OR query with prefix matching
        terms.iter().map(|t| format!("{}*", t)).collect::<Vec<_>>().join(" OR ")
    }

    /// Execute the search against the database
    fn execute_search(&self, fts_query: &str, k: i64) -> Result<Vec<RawKeywordResult>> {
        use rusqlite::{Connection, params};

        let conn = Connection::open(&self.db_path)
            .map_err(|e| MemoraError::storage(format!("Failed to open database: {}", e)))?;

        let sql = r#"
            SELECT chunk_id, content, heading_path, file_path, rank
            FROM chunks_fts
            WHERE chunks_fts MATCH ?
            ORDER BY rank
            LIMIT ?
        "#;

        let mut stmt = conn.prepare(sql)
            .map_err(|e| MemoraError::storage(format!("Failed to prepare statement: {}", e)))?;

        let rows = stmt.query_map(params![fts_query, k], |row| {
            Ok(RawKeywordResult {
                chunk_id: row.get(0)?,
                content: row.get(1)?,
                heading_path: row.get::<_, Option<String>>(2)?.unwrap_or_default(),
                file_path: row.get(3)?,
                rank: row.get(4)?,
            })
        }).map_err(|e| MemoraError::storage(format!("Failed to execute query: {}", e)))?;

        let mut results = Vec::new();
        for row in rows {
            results.push(row.map_err(|e| MemoraError::storage(format!("Failed to read row: {}", e)))?);
        }

        Ok(results)
    }

    /// Normalize BM25 scores to 0-1 range
    fn normalize_scores(&self, raw_results: Vec<RawKeywordResult>) -> Vec<KeywordResult> {
        if raw_results.is_empty() {
            return Vec::new();
        }

        let max_rank = raw_results.iter().map(|r| r.rank).fold(f64::NEG_INFINITY, f64::max);
        let min_rank = raw_results.iter().map(|r| r.rank).fold(f64::INFINITY, f64::min);
        let rank_range = if max_rank != min_rank { max_rank - min_rank } else { 1.0 };

        raw_results
            .into_iter()
            .map(|r| {
                let normalized_score = 1.0 - ((r.rank - min_rank) / rank_range);
                KeywordResult {
                    chunk_id: r.chunk_id,
                    content: r.content,
                    heading_path: r.heading_path,
                    file_path: r.file_path,
                    rank: r.rank,
                    score: normalized_score,
                }
            })
            .collect()
    }
}

impl Default for KeywordSearch {
    fn default() -> Self {
        Self::new().expect("Failed to create default KeywordSearch")
    }
}

/// Raw result from database query
#[derive(Debug)]
struct RawKeywordResult {
    chunk_id: String,
    content: String,
    heading_path: String,
    file_path: String,
    rank: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prepare_query_simple() {
        let ks = KeywordSearch::with_db_path(":memory:");
        let query = ks.prepare_query("test query");
        assert_eq!(query, "test* OR query*");
    }

    #[test]
    fn test_prepare_query_with_operators() {
        let ks = KeywordSearch::with_db_path(":memory:");
        let query = ks.prepare_query("test AND query");
        assert_eq!(query, "test AND query");
    }

    #[test]
    fn test_prepare_query_empty() {
        let ks = KeywordSearch::with_db_path(":memory:");
        let query = ks.prepare_query("");
        assert_eq!(query, "");
    }

    #[test]
    fn test_normalize_scores() {
        let ks = KeywordSearch::with_db_path(":memory:");
        let raw = vec![
            RawKeywordResult { chunk_id: "1".into(), content: "a".into(), heading_path: "".into(), file_path: "f1".into(), rank: 10.0 },
            RawKeywordResult { chunk_id: "2".into(), content: "b".into(), heading_path: "".into(), file_path: "f2".into(), rank: 20.0 },
            RawKeywordResult { chunk_id: "3".into(), content: "c".into(), heading_path: "".into(), file_path: "f3".into(), rank: 30.0 },
        ];
        let normalized = ks.normalize_scores(raw);
        assert_eq!(normalized.len(), 3);
        // Best rank (10) should get score 1.0
        assert!((normalized[0].score - 1.0).abs() < 0.001);
        // Worst rank (30) should get score 0.0
        assert!((normalized[2].score - 0.0).abs() < 0.001);
    }
}