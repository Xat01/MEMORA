//! C-compatible FFI for memora.retrieval.keyword_search
//!
//! Provides C-callable functions for SQLite FTS5-based keyword search.
//! All functions use Result-based error handling (no panics across FFI boundary).

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use rusqlite::{Connection, OpenFlags};
// use serde::Serialize; // Not directly used in lib.rs, re-exported from port
use thiserror::Error;

// Public port module
pub mod port;

/// Opaque handle for KeywordSearch instance
pub type KeywordSearchHandle = *mut c_void;

/// Opaque handle for KeywordResults
pub type KeywordResultsHandle = *mut c_void;

/// Error codes for FFI
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeywordSearchErrorCode {
    Success = 0,
    InvalidArgument = 1,
    NotInitialized = 2,
    DatabaseError = 3,
    SerializationError = 4,
    OutOfMemory = 5,
    InvalidHandle = 6,
    InvalidUtf8 = 7,
    EmptyQuery = 8,
}

impl From<KeywordSearchError> for KeywordSearchErrorCode {
    fn from(err: KeywordSearchError) -> Self {
        match err {
            KeywordSearchError::InvalidArgument(_) => KeywordSearchErrorCode::InvalidArgument,
            KeywordSearchError::NotInitialized => KeywordSearchErrorCode::NotInitialized,
            KeywordSearchError::Database(_) => KeywordSearchErrorCode::DatabaseError,
            KeywordSearchError::Serialization(_) => KeywordSearchErrorCode::SerializationError,
            KeywordSearchError::OutOfMemory => KeywordSearchErrorCode::OutOfMemory,
            KeywordSearchError::InvalidHandle => KeywordSearchErrorCode::InvalidHandle,
            KeywordSearchError::InvalidUtf8(_) => KeywordSearchErrorCode::InvalidUtf8,
            KeywordSearchError::EmptyQuery => KeywordSearchErrorCode::EmptyQuery,
        }
    }
}

/// Internal error type
#[derive(Error, Debug)]
pub enum KeywordSearchError {
    #[error("Invalid argument: {0}")]
    InvalidArgument(String),
    #[error("Search not initialized")]
    NotInitialized,
    #[error("Database error: {0}")]
    Database(String),
    #[error("Serialization error: {0}")]
    Serialization(String),
    #[error("Out of memory")]
    OutOfMemory,
    #[error("Invalid handle")]
    InvalidHandle,
    #[error("Invalid UTF-8: {0}")]
    InvalidUtf8(String),
    #[error("Empty query")]
    EmptyQuery,
}

/// Result type for FFI functions
#[repr(C)]
pub struct KeywordSearchResult {
    pub code: KeywordSearchErrorCode,
    pub message: *mut c_char, // Null on success, allocated error message on failure
}

/// Configuration for creating a KeywordSearch
#[repr(C)]
pub struct KeywordSearchConfig {
    pub db_path: *const c_char,             // Required: path to SQLite database
    pub default_k: c_int,                   // Optional: default number of results (default: 10)
}

/// Keyword search result entry (matches Python KeywordResult)
#[repr(C)]
pub struct KeywordResult {
    pub chunk_id: *mut c_char,
    pub content: *mut c_char,
    pub heading_path: *mut c_char,
    pub file_path: *mut c_char,
    pub rank: f64,      // BM25 score (lower is better)
    pub score: f64,     // Normalized score (0-1, higher is better)
}

/// Array of keyword search results
#[repr(C)]
pub struct KeywordResults {
    pub results: *const KeywordResult,
    pub count: usize,
}

/// Query parameters for search
#[repr(C)]
pub struct KeywordSearchParams {
    pub query: *const c_char,           // Search query (FTS5 syntax)
    pub k: c_int,                       // Maximum number of results
    pub file_paths: *const *const c_char, // Optional: array of file paths to filter
    pub file_paths_count: usize,        // Number of file paths in array
}

/// Global store registry (thread-safe)
static SEARCH_REGISTRY: OnceLock<Mutex<Vec<Option<Arc<KeywordSearchInner>>>>> = OnceLock::new();

/// Inner KeywordSearch implementation
struct KeywordSearchInner {
    conn: Mutex<Connection>,
    default_k: usize,
}

impl KeywordSearchInner {
    fn new(config: &KeywordSearchConfig) -> Result<Self, KeywordSearchError> {
        let db_path = unsafe { cstr_to_string(config.db_path)? };

        if db_path.is_empty() {
            return Err(KeywordSearchError::InvalidArgument("Database path is empty".to_string()));
        }

        let conn = Connection::open_with_flags(
            &db_path,
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_NO_MUTEX
                | OpenFlags::SQLITE_OPEN_URI,
        ).map_err(|e| KeywordSearchError::Database(e.to_string()))?;

        // Enable WAL mode for better concurrency
        conn.execute("PRAGMA journal_mode = WAL;", [])
            .map_err(|e| KeywordSearchError::Database(e.to_string()))?;
        conn.execute("PRAGMA synchronous = NORMAL;", [])
            .map_err(|e| KeywordSearchError::Database(e.to_string()))?;

        let default_k = if config.default_k <= 0 { 10 } else { config.default_k as usize };

        Ok(Self {
            conn: Mutex::new(conn),
            default_k,
        })
    }

    fn search(&self, query: &str, k: usize, file_paths: Option<&[String]>) -> Result<Vec<KeywordResultEntry>, KeywordSearchError> {
        if query.trim().is_empty() {
            return Ok(Vec::new());
        }

        let fts_query = prepare_fts_query(query);

        // Build the SQL query
        let mut sql = String::from(
            "SELECT chunk_id, content, heading_path, file_path, bm25(chunks_fts) as rank
             FROM chunks_fts
             WHERE chunks_fts MATCH ?
        ");

        let mut params_vec: Vec<Box<dyn rusqlite::ToSql>> = vec![Box::new(fts_query.clone())];

        // Add file path filter if provided
        if let Some(paths) = file_paths {
            if !paths.is_empty() {
                let placeholders: Vec<String> = (0..paths.len()).map(|_| "?".to_string()).collect();
                sql.push_str(&format!(" AND file_path IN ({})", placeholders.join(",")));
                for path in paths {
                    params_vec.push(Box::new(path.clone()));
                }
            }
        }

        sql.push_str(" ORDER BY rank LIMIT ?");
        params_vec.push(Box::new(k as i64));

        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(&sql)
            .map_err(|e| KeywordSearchError::Database(e.to_string()))?;

        let rows = stmt.query_map(rusqlite::params_from_iter(params_vec.iter()), |row| {
            Ok(KeywordResultEntry {
                chunk_id: row.get(0)?,
                content: row.get(1)?,
                heading_path: row.get::<_, Option<String>>(2)?.unwrap_or_default(),
                file_path: row.get(3)?,
                rank: row.get(4)?,
                score: 0.0, // Will be calculated after normalization
            })
        }).map_err(|e| KeywordSearchError::Database(e.to_string()))?;

        let mut results = Vec::new();
        for row in rows {
            results.push(row.map_err(|e| KeywordSearchError::Database(e.to_string()))?);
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

        Ok(results)
    }

    fn search_with_context(&self, query: &str, k: usize, _context_chars: usize) -> Result<Vec<KeywordResultEntry>, KeywordSearchError> {
        // For now, same as search - FTS5 doesn't directly return match positions
        // Could be extended to extract snippets around matches
        self.search(query, k, None)
    }
}

/// Internal result entry (owned strings)
#[derive(Debug)]
struct KeywordResultEntry {
    chunk_id: String,
    content: String,
    heading_path: String,
    file_path: String,
    rank: f64,
    score: f64,
}

/// Convert C string to Rust String
unsafe fn cstr_to_string(ptr: *const c_char) -> Result<String, KeywordSearchError> {
    if ptr.is_null() {
        return Err(KeywordSearchError::InvalidArgument("Null pointer".to_string()));
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(|s| s.to_string())
        .map_err(|e| KeywordSearchError::InvalidUtf8(e.to_string()))
}

/// Convert Rust String to allocated C string
fn string_to_cstr(s: String) -> *mut c_char {
    match CString::new(s) {
        Ok(cstr) => cstr.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

/// Prepare FTS5 query from user input
fn prepare_fts_query(query: &str) -> String {
    let query = query.trim();
    if query.is_empty() {
        return String::new();
    }

    // Check if query already contains FTS5 operators
    let fts_operators = ["AND", "OR", "NOT", "*", "\"", ":", "-"];
    if fts_operators.iter().any(|op| query.contains(op)) {
        return query.to_string();
    }

    // Split on whitespace, add prefix wildcard for better recall
    let terms: Vec<&str> = query.split_whitespace().collect();
    if terms.is_empty() {
        return String::new();
    }

    let fts_terms: Vec<String> = terms.iter().map(|t| format!("{}*", t)).collect();
    fts_terms.join(" OR ")
}

/// Allocate and set error message in result
fn set_error_result(result: &mut KeywordSearchResult, code: KeywordSearchErrorCode, msg: String) {
    result.code = code;
    result.message = string_to_cstr(msg);
}

/// Clear result to success
fn clear_result(result: &mut KeywordSearchResult) {
    result.code = KeywordSearchErrorCode::Success;
    result.message = ptr::null_mut();
}

/// Get registry, initializing if needed
fn get_registry() -> &'static Mutex<Vec<Option<Arc<KeywordSearchInner>>>> {
    SEARCH_REGISTRY.get_or_init(|| Mutex::new(Vec::new()))
}

/// Register a new search instance and return handle
fn register_search(search: Arc<KeywordSearchInner>) -> KeywordSearchHandle {
    let mut registry = get_registry().lock().unwrap();
    let handle = registry.len();
    registry.push(Some(search));
    handle as KeywordSearchHandle
}

/// Get search instance by handle
fn get_search(handle: KeywordSearchHandle) -> Result<Arc<KeywordSearchInner>, KeywordSearchError> {
    if handle.is_null() {
        return Err(KeywordSearchError::InvalidHandle);
    }
    let idx = handle as usize;
    let registry = get_registry().lock().unwrap();
    registry.get(idx)
        .and_then(|opt| opt.as_ref())
        .cloned()
        .ok_or(KeywordSearchError::InvalidHandle)
}

/// Remove search instance from registry
fn unregister_search(handle: KeywordSearchHandle) -> Result<(), KeywordSearchError> {
    if handle.is_null() {
        return Err(KeywordSearchError::InvalidHandle);
    }
    let idx = handle as usize;
    let mut registry = get_registry().lock().unwrap();
    if idx >= registry.len() || registry[idx].is_none() {
        return Err(KeywordSearchError::InvalidHandle);
    }
    registry[idx] = None;
    Ok(())
}

/// Convert internal results to FFI-compatible KeywordResults
fn results_to_ffi(results: Vec<KeywordResultEntry>) -> Box<KeywordResultsInner> {
    let count = results.len();
    let mut ffi_results = Vec::with_capacity(count);

    for entry in results {
        ffi_results.push(KeywordResult {
            chunk_id: string_to_cstr(entry.chunk_id),
            content: string_to_cstr(entry.content),
            heading_path: string_to_cstr(entry.heading_path),
            file_path: string_to_cstr(entry.file_path),
            rank: entry.rank,
            score: entry.score,
        });
    }

    Box::new(KeywordResultsInner { results: ffi_results })
}

/// Inner KeywordResults for FFI (owned memory)
struct KeywordResultsInner {
    results: Vec<KeywordResult>,
}

// ============================================================================
// FFI Functions
// ============================================================================

/// Create a new KeywordSearch instance
///
/// # Safety
/// - `config` must be a valid pointer to KeywordSearchConfig
/// - `result` must be a valid pointer to KeywordSearchResult
/// - Caller must call `keyword_search_free` on returned handle
#[no_mangle]
pub unsafe extern "C" fn keyword_search_create(
    config: *const KeywordSearchConfig,
    result: *mut KeywordSearchResult,
) -> KeywordSearchHandle {
    let result = &mut *result;
    clear_result(result);

    if config.is_null() {
        set_error_result(result, KeywordSearchErrorCode::InvalidArgument, "Config is null".to_string());
        return ptr::null_mut();
    }

    let config_ref = &*config;
    match KeywordSearchInner::new(config_ref) {
        Ok(search) => {
            let handle = register_search(Arc::new(search));
            handle
        }
        Err(e) => {
            let msg = e.to_string();
            set_error_result(result, e.into(), msg);
            ptr::null_mut()
        }
    }
}

/// Free a KeywordSearch instance
///
/// # Safety
/// - `handle` must be a valid handle returned by `keyword_search_create`
/// - After calling, handle is invalid and must not be used again
#[no_mangle]
pub unsafe extern "C" fn keyword_search_free(
    handle: KeywordSearchHandle,
    result: *mut KeywordSearchResult,
) {
    let result = &mut *result;
    clear_result(result);

    if let Err(e) = unregister_search(handle) {
        let msg = e.to_string();
        set_error_result(result, e.into(), msg);
    }
}

/// Perform keyword search
///
/// # Safety
/// - `handle` must be valid
/// - `params` must be valid
/// - `results` must be a valid pointer to KeywordResultsHandle (output)
/// - Caller must call `keyword_search_results_free` on returned handle
#[no_mangle]
pub unsafe extern "C" fn keyword_search_execute(
    handle: KeywordSearchHandle,
    params: *const KeywordSearchParams,
    results: *mut KeywordResultsHandle,
    result: *mut KeywordSearchResult,
) {
    let result = &mut *result;
    clear_result(result);

    if params.is_null() || results.is_null() {
        set_error_result(result, KeywordSearchErrorCode::InvalidArgument, "Null params or results".to_string());
        return;
    }

    let search = match get_search(handle) {
        Ok(s) => s,
        Err(e) => {
            let msg = e.to_string();
            set_error_result(result, e.into(), msg);
            return;
        }
    };

    let params_ref = &*params;

    // Convert query
    let query = match cstr_to_string(params_ref.query) {
        Ok(q) => q,
        Err(e) => {
            let msg = e.to_string();
            set_error_result(result, e.into(), msg);
            return;
        }
    };

    if query.trim().is_empty() {
        // Return empty results for empty query
        let empty_results = Box::new(KeywordResultsInner { results: Vec::new() });
        *results = Box::into_raw(empty_results) as KeywordResultsHandle;
        return;
    }

    // Convert file_paths if provided
    let file_paths = if params_ref.file_paths.is_null() || params_ref.file_paths_count == 0 {
        None
    } else {
        let mut paths = Vec::with_capacity(params_ref.file_paths_count);
        for i in 0..params_ref.file_paths_count {
            let path_ptr = *params_ref.file_paths.add(i);
            if path_ptr.is_null() {
                set_error_result(result, KeywordSearchErrorCode::InvalidArgument, format!("Null file path at index {}", i));
                return;
            }
            match cstr_to_string(path_ptr) {
                Ok(p) => paths.push(p),
                Err(e) => {
                    let msg = e.to_string();
                    set_error_result(result, e.into(), msg);
                    return;
                }
            }
        }
        Some(paths)
    };

    let k = if params_ref.k <= 0 { search.default_k } else { params_ref.k as usize };

    match search.search(&query, k, file_paths.as_deref()) {
        Ok(internal_results) => {
            let ffi_results = results_to_ffi(internal_results);
            *results = Box::into_raw(ffi_results) as KeywordResultsHandle;
        }
        Err(e) => {
            let msg = e.to_string();
            set_error_result(result, e.into(), msg);
        }
    }
}

/// Perform keyword search with context snippets
///
/// # Safety
/// - `handle` must be valid
/// - `params` must be valid
/// - `context_chars` number of characters for context (currently unused, returns full content)
/// - `results` must be a valid pointer to KeywordResultsHandle (output)
/// - Caller must call `keyword_search_results_free` on returned handle
#[no_mangle]
pub unsafe extern "C" fn keyword_search_execute_with_context(
    handle: KeywordSearchHandle,
    params: *const KeywordSearchParams,
    context_chars: c_int,
    results: *mut KeywordResultsHandle,
    result: *mut KeywordSearchResult,
) {
    let result = &mut *result;
    clear_result(result);

    if params.is_null() || results.is_null() {
        set_error_result(result, KeywordSearchErrorCode::InvalidArgument, "Null params or results".to_string());
        return;
    }

    let search = match get_search(handle) {
        Ok(s) => s,
        Err(e) => {
            let msg = e.to_string();
            set_error_result(result, e.into(), msg);
            return;
        }
    };

    let params_ref = &*params;

    let query = match cstr_to_string(params_ref.query) {
        Ok(q) => q,
        Err(e) => {
            let msg = e.to_string();
            set_error_result(result, e.into(), msg);
            return;
        }
    };

    if query.trim().is_empty() {
        let empty_results = Box::new(KeywordResultsInner { results: Vec::new() });
        *results = Box::into_raw(empty_results) as KeywordResultsHandle;
        return;
    }

    let k = if params_ref.k <= 0 { search.default_k } else { params_ref.k as usize };
    let context = if context_chars <= 0 { 200 } else { context_chars as usize };

    match search.search_with_context(&query, k, context) {
        Ok(internal_results) => {
            let ffi_results = results_to_ffi(internal_results);
            *results = Box::into_raw(ffi_results) as KeywordResultsHandle;
        }
        Err(e) => {
            let msg = e.to_string();
            set_error_result(result, e.into(), msg);
        }
    }
}

/// Free keyword search results
///
/// # Safety
/// - `handle` must be a valid handle returned by `keyword_search_execute` or `keyword_search_execute_with_context`
#[no_mangle]
pub unsafe extern "C" fn keyword_search_results_free(
    handle: KeywordResultsHandle,
) {
    if !handle.is_null() {
        let results_box = Box::from_raw(handle as *mut KeywordResultsInner);
        // Free all C strings
        for r in results_box.results {
            if !r.chunk_id.is_null() { let _ = CString::from_raw(r.chunk_id); }
            if !r.content.is_null() { let _ = CString::from_raw(r.content); }
            if !r.heading_path.is_null() { let _ = CString::from_raw(r.heading_path); }
            if !r.file_path.is_null() { let _ = CString::from_raw(r.file_path); }
        }
    }
}

/// Get number of results
#[no_mangle]
pub extern "C" fn keyword_search_results_count(
    handle: KeywordResultsHandle,
) -> usize {
    if handle.is_null() {
        return 0;
    }
    let results = unsafe { &*(handle as *const KeywordResultsInner) };
    results.results.len()
}

/// Get result at index
///
/// # Safety
/// - `handle` must be valid
/// - `index` must be < count
/// - Returned pointer is valid until `keyword_search_results_free` is called
#[no_mangle]
pub unsafe extern "C" fn keyword_search_results_get(
    handle: KeywordResultsHandle,
    index: usize,
) -> *const KeywordResult {
    if handle.is_null() {
        return ptr::null();
    }
    let results = &*(handle as *const KeywordResultsInner);
    if index >= results.results.len() {
        return ptr::null();
    }
    &results.results[index]
}

/// Free a C string allocated by this library
#[no_mangle]
pub unsafe extern "C" fn keyword_search_free_string(s: *mut c_char) {
    if !s.is_null() {
        let _ = CString::from_raw(s);
    }
}

/// Get last error message (call after a function returns error code)
///
/// # Safety
/// - `result` must be a valid pointer to KeywordSearchResult
/// - Returned string must be freed with `keyword_search_free_string`
#[no_mangle]
pub unsafe extern "C" fn keyword_search_get_error(
    result: *const KeywordSearchResult,
) -> *const c_char {
    if result.is_null() || (*result).message.is_null() {
        return ptr::null();
    }
    (*result).message
}

// Python bindings module (enabled with "python" feature)
#[cfg(feature = "python")]
pub mod python_bindings {
    use pyo3::prelude::*;
    // use pyo3::types::{PyDict, PyList, PyString}; // Unused
    // use std::ffi::CString; // Unused
    // use std::ptr; // Unused

    /// Python-facing KeywordResult
    #[pyclass]
    #[derive(Debug, Clone)]
    pub struct PyKeywordResult {
        #[pyo3(get)]
        pub chunk_id: String,
        #[pyo3(get)]
        pub content: String,
        #[pyo3(get)]
        pub heading_path: String,
        #[pyo3(get)]
        pub file_path: String,
        #[pyo3(get)]
        pub rank: f64,
        #[pyo3(get)]
        pub score: f64,
    }

    #[pymethods]
    impl PyKeywordResult {
        fn __repr__(&self) -> String {
            format!(
                "KeywordResult(chunk_id={}, file_path={}, rank={:.4}, score={:.4})",
                self.chunk_id, self.file_path, self.rank, self.score
            )
        }
    }

    /// Python-facing KeywordSearch
    #[pyclass]
    pub struct PyKeywordSearch {
        handle: u64,
    }

    #[pymethods]
    impl PyKeywordSearch {
        #[new]
        fn new(db_path: String) -> PyResult<Self> {
            let handle = crate::port::keyword_search_new(db_path).map_err(|e| {
                PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Failed to create KeywordSearch: {}", e))
            })?;
            Ok(Self { handle })
        }

        /// Search for query terms
        fn search(&self, query: String, k: Option<i64>, file_paths: Option<Vec<String>>) -> PyResult<Vec<PyKeywordResult>> {
            let results_json = crate::port::keyword_search_search(
                self.handle,
                query,
                k.unwrap_or(10),
                file_paths,
            ).map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Search failed: {}", e)))?;

            let results: Vec<crate::port::KeywordResult> = serde_json::from_str(&results_json)
                .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Failed to parse results: {}", e)))?;

            Ok(results.into_iter().map(|r| PyKeywordResult {
                chunk_id: r.chunk_id,
                content: r.content,
                heading_path: r.heading_path,
                file_path: r.file_path,
                rank: r.rank,
                score: r.score,
            }).collect())
        }

        /// Search with context snippets (currently same as search)
        fn search_with_context(&self, query: String, k: Option<i64>, context_chars: Option<i64>) -> PyResult<Vec<PyKeywordResult>> {
            let results_json = crate::port::keyword_search_search_with_context(
                self.handle,
                query,
                k.unwrap_or(10),
                context_chars.unwrap_or(200),
            ).map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Search with context failed: {}", e)))?;

            let results: Vec<crate::port::KeywordResult> = serde_json::from_str(&results_json)
                .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Failed to parse results: {}", e)))?;

            Ok(results.into_iter().map(|r| PyKeywordResult {
                chunk_id: r.chunk_id,
                content: r.content,
                heading_path: r.heading_path,
                file_path: r.file_path,
                rank: r.rank,
                score: r.score,
            }).collect())
        }

        fn __del__(&mut self) {
            let _ = crate::port::keyword_search_free(self.handle);
        }
    }

    /// Module definition
    #[pymodule]
    fn keyword_search_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PyKeywordResult>()?;
        m.add_class::<PyKeywordSearch>()?;
        Ok(())
    }
}

// Re-export for cbindgen
#[cfg(feature = "headers")]
mod ffi_exports {
    use super::*;
}