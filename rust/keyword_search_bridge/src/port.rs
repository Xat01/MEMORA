//! The Rust port of `memora/retrieval/keyword_search.py`.
//!
//! Replace each `unimplemented!` with the port of the source function. Return `Err` where
//! the source throws or raises: the caller gets an error there too. After changing a
//! signature, run `rust-anything refresh` to regenerate the bindings. `rust-anything diff` checks
//! behavior against what the source recorded.

#![allow(unsafe_code)] // Required for handle-based FFI pattern

use rusqlite::{Connection, OpenFlags};
use std::path::Path;

/// Port of `KeywordSearch.__init__` (`memora/retrieval/keyword_search.py:30`).
/// Creates a new KeywordSearch instance with the given database path.
pub fn keyword_search_new(db_path: String) -> Result<u64, String> {
    let path = Path::new(&db_path);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }

    let conn = Connection::open_with_flags(
        &db_path,
        OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_URI,
    ).map_err(|e| e.to_string())?;

    // Enable WAL mode for better concurrency
    conn.execute("PRAGMA journal_mode = WAL;", [])
        .map_err(|e| e.to_string())?;
    conn.execute("PRAGMA synchronous = NORMAL;", [])
        .map_err(|e| e.to_string())?;

    // Store connection in a global registry (using Box::leak for simplicity)
    // In production, use a proper handle registry
    let handle = Box::into_raw(Box::new(conn)) as u64;
    Ok(handle)
}

/// Port of `KeywordSearch._prepare_query` (`memora/retrieval/keyword_search.py:86`).
pub fn keyword_search_prepare_query(query: String) -> Result<String, String> {
    let query = query.trim();
    if query.is_empty() {
        return Ok(String::new());
    }

    // Check if query already contains FTS5 operators
    let fts_operators = ["AND", "OR", "NOT", "*", "\"", ":", "-"];
    if fts_operators.iter().any(|op| query.contains(op)) {
        return Ok(query.to_string());
    }

    // Split on whitespace, add prefix wildcard for better recall
    let terms: Vec<&str> = query.split_whitespace().collect();
    if terms.is_empty() {
        return Ok(String::new());
    }

    let fts_terms: Vec<String> = terms.iter().map(|t| format!("{}*", t)).collect();
    Ok(fts_terms.join(" OR "))
}

/// Port of `KeywordSearch.search` (`memora/retrieval/keyword_search.py:33`).
pub fn keyword_search_search(
    handle: u64,
    query: String,
    k: i64,
    file_paths: Option<Vec<String>>,
) -> Result<String, String> {
    let conn = unsafe { &mut *(handle as *mut Connection) };

    if query.trim().is_empty() {
        return Ok(serde_json::to_string(&Vec::<KeywordResult>::new()).map_err(|e| e.to_string())?);
    }

    let fts_query = keyword_search_prepare_query(query)?;

    let mut sql = String::from(
        "SELECT chunk_id, content, heading_path, file_path, bm25(chunks_fts) as rank
         FROM chunks_fts
         WHERE chunks_fts MATCH ?
    ");

    let mut params_vec: Vec<Box<dyn rusqlite::ToSql>> = vec![Box::new(fts_query.clone())];

    // Add file path filter if provided
    if let Some(paths) = file_paths.as_ref() {
        if !paths.is_empty() {
            let placeholders: Vec<String> = (0..paths.len()).map(|_| "?".to_string()).collect();
            sql.push_str(&format!(" AND file_path IN ({})", placeholders.join(",")));
            for path in paths {
                params_vec.push(Box::new(path.clone()));
            }
        }
    }

    let limit = if k <= 0 { 10 } else { k as usize };
    sql.push_str(" ORDER BY rank LIMIT ?");
    params_vec.push(Box::new(limit as i64));

    let mut stmt = conn.prepare(&sql).map_err(|e| e.to_string())?;

    let rows = stmt.query_map(rusqlite::params_from_iter(params_vec.iter()), |row| {
        Ok(KeywordResultEntry {
            chunk_id: row.get(0)?,
            content: row.get(1)?,
            heading_path: row.get::<_, Option<String>>(2)?.unwrap_or_default(),
            file_path: row.get(3)?,
            rank: row.get(4)?,
            score: 0.0, // Will be calculated after normalization
        })
    }).map_err(|e| e.to_string())?;

    let mut results = Vec::new();
    for row in rows {
        results.push(row.map_err(|e| e.to_string())?);
    }

    // Normalize scores (0-1, higher is better)
    if !results.is_empty() {
        let max_rank = results.iter().map(|r| r.rank).fold(f64::NEG_INFINITY, f64::max);
        let min_rank = results.iter().map(|r| r.rank).fold(f64::INFINITY, f64::min);
        let rank_range = if max_rank != min_rank { max_rank - min_rank } else { 1.0 };

        for r in &mut results {
            r.score = 1.0 - ((r.rank - min_rank) / rank_range);
        }
    }

    let output: Vec<KeywordResult> = results.into_iter().map(|r| KeywordResult {
        chunk_id: r.chunk_id,
        content: r.content,
        heading_path: r.heading_path,
        file_path: r.file_path,
        rank: r.rank,
        score: r.score,
    }).collect();

    serde_json::to_string(&output).map_err(|e| e.to_string())
}

/// Port of `KeywordSearch.search_with_context` (`memora/retrieval/keyword_search.py:113`).
/// Currently same as search - FTS5 doesn't directly return match positions.
pub fn keyword_search_search_with_context(
    handle: u64,
    query: String,
    k: i64,
    _context_chars: i64,
) -> Result<String, String> {
    // For now, same as search
    keyword_search_search(handle, query, k, None)
}

/// Port of `KeywordSearch.free` - free the connection handle.
pub fn keyword_search_free(handle: u64) -> Result<(), String> {
    if handle != 0 {
        let _ = unsafe { Box::from_raw(handle as *mut Connection) };
    }
    Ok(())
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct KeywordResult {
    pub chunk_id: String,
    pub content: String,
    pub heading_path: String,
    pub file_path: String,
    pub rank: f64,
    pub score: f64,
}

struct KeywordResultEntry {
    chunk_id: String,
    content: String,
    heading_path: String,
    file_path: String,
    rank: f64,
    score: f64,
}