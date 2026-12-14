# Rust Bridge Specification: memora.retrieval.vector_search

> **Status**: Ready for implementation
> **Unit**: `memora/retrieval/vector_search.py`
> **Bridge Type**: C-compatible FFI (PyO3 + cbindgen)
> **End State**: Bindings (Python keeps `VectorResult` dataclass; Rust provides core search logic + embedding generation)

---

## 1. Public API Surface (Python → Rust)

| Python Export | Rust Port Strategy |
|---------------|-------------------|
| `VectorResult` (dataclass) | **Keep in Python** — `@dataclass` with computed properties (`score` = `similarity`), mutable fields |
| `VectorSearch` (class) | **Port to Rust** — Core logic: `search`, `search_by_embedding`, `get_similar_chunks` |
| `VectorSearch.__init__` (DI) | **Keep in Python** — Dependency injection (VectorStore, EmbeddingProvider); Rust receives pre-configured handles |
| `EmbeddingProvider` (ABC) | **Port to Rust** — Core trait + FFI for `generate_embeddings`, `health_check`; Python keeps provider registry |

---

## 2. C-Compatible FFI Signatures

```rust
// ============================================================================
// Opaque Handles (owned by Rust, borrowed by Python via PyO3)
// ============================================================================

/// Opaque handle to a VectorSearch instance.
/// Managed by Rust; Python holds a `*mut VectorSearchHandle` via PyCapsule.
pub struct VectorSearchHandle {
    vector_store: VectorStoreHandle,
    embedding_provider: EmbeddingProviderHandle,
}

/// Opaque handle to a VectorStore instance.
/// Wraps ChromaDB client/collection; owned by Rust.
pub struct VectorStoreHandle {
    client: chromadb::PersistentClient,
    collection: chromadb::Collection,
}

/// Opaque handle to an EmbeddingProvider instance.
/// Abstracts Ollama, OpenAI, etc.; owned by Rust.
pub struct EmbeddingProviderHandle {
    inner: Box<dyn EmbeddingProvider + Send + Sync>,
}

/// Serializable VectorResult data (matches Python VectorResult fields 1:1).
#[repr(C)]
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct VectorResultData {
    pub chunk_id: *const c_char,      // UTF-8, NUL-terminated
    pub content: *const c_char,       // UTF-8, NUL-terminated
    pub file_path: *const c_char,     // UTF-8, NUL-terminated
    pub chunk_index: u32,
    pub heading_path: *const c_char,  // UTF-8, NUL-terminated
    pub tags: *const c_char,          // UTF-8, NUL-terminated (comma-separated)
    pub distance: f64,                // Cosine distance (0=identical, 2=opposite)
    pub similarity: f64,              // Cosine similarity (1=identical, 0=orthogonal, -1=opposite)
    pub score: f64,                   // Normalized score (0-1, higher is better)
}

/// FFI input for search parameters.
#[repr(C)]
pub struct SearchParams {
    pub query: *const c_char,           // UTF-8, NUL-terminated (NULL for search_by_embedding)
    pub embedding: *const f32,          // Pre-computed embedding (NULL for search)
    pub embedding_len: usize,           // Length of embedding array
    pub k: u32,                         // Max results
    pub file_paths_json: *const c_char, // JSON array of strings or NULL
    pub tags_json: *const c_char,       // JSON array of strings or NULL
}

/// Output: JSON array of VectorResultData.
/// Returned via `out_results_json` (caller must free with `vector_string_free`).
#[repr(C)]
pub struct SearchResults {
    pub results_json: *const c_char,    // JSON array of VectorResultData
    pub count: usize,                   // Number of results
}

// ============================================================================
// Error Handling: Result<T, VectorErrorCode> → int (0=OK, <0=error code)
// ============================================================================

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorErrorCode {
    Ok = 0,
    /// No embedding provider available (Ollama not running)
    NoEmbeddingProvider = -1,
    /// Invalid query (empty, too long, etc.)
    InvalidQuery = -2,
    /// Invalid embedding (wrong dimensions, NaN, etc.)
    InvalidEmbedding = -3,
    /// Vector store error (ChromaDB connection, query failed)
    VectorStoreError = -4,
    /// Embedding generation failed
    EmbeddingError = -5,
    /// JSON serialization/deserialization error
    JsonError = -6,
    /// Null pointer passed where required
    NullPointer = -7,
    /// UTF-8 decode error
    Utf8Error = -8,
    /// Internal logic error (bug)
    InternalError = -100,
}

/// FFI error type — passed by pointer to capture details.
#[repr(C)]
pub struct VectorError {
    pub code: VectorErrorCode,
    pub message: *const c_char,  // UTF-8, NUL-terminated, owned by Rust (freed on next call)
}

// ============================================================================
// Lifecycle
// ============================================================================

/// Create a new VectorSearch with pre-configured VectorStore and EmbeddingProvider.
/// Returns 0 on success, error code on failure.
/// `out_handle` must be non-null.
#[no_mangle]
pub extern "C" fn vector_search_new(
    vector_store_handle: *mut VectorStoreHandle,
    embedding_provider_handle: *mut EmbeddingProviderHandle,
    out_handle: *mut *mut VectorSearchHandle,
    out_error: *mut VectorError,
) -> i32;

/// Destroy a VectorSearch and free all associated memory.
#[no_mangle]
pub extern "C" fn vector_search_free(handle: *mut VectorSearchHandle);

// ============================================================================
// VectorStore FFI (for DI from Python)
// ============================================================================

/// Create VectorStore from path and collection name.
#[no_mangle]
pub extern "C" fn vector_store_new(
    persist_path: *const c_char,        // UTF-8, NUL-terminated
    collection_name: *const c_char,     // UTF-8, NUL-terminated
    out_handle: *mut *mut VectorStoreHandle,
    out_error: *mut VectorError,
) -> i32;

/// Destroy VectorStore.
#[no_mangle]
pub extern "C" fn vector_store_free(handle: *mut VectorStoreHandle);

// ============================================================================
// EmbeddingProvider FFI (for DI from Python)
// ============================================================================

/// Create EmbeddingProvider (Ollama).
/// `model_name`: UTF-8, NUL-terminated (e.g., "nomic-embed-text")
/// `host`: UTF-8, NUL-terminated (e.g., "http://localhost:11434")
#[no_mangle]
pub extern "C" fn embedding_provider_ollama_new(
    model_name: *const c_char,
    host: *const c_char,
    out_handle: *mut *mut EmbeddingProviderHandle,
    out_error: *mut VectorError,
) -> i32;

/// Create EmbeddingProvider (OpenAI-compatible).
/// `model_name`: UTF-8, NUL-terminated
/// `api_key`: UTF-8, NUL-terminated (optional, NULL = from env)
/// `api_base`: UTF-8, NUL-terminated (optional, NULL = default)
#[no_mangle]
pub extern "C" fn embedding_provider_openai_new(
    model_name: *const c_char,
    api_key: *const c_char,
    api_base: *const c_char,
    out_handle: *mut *mut EmbeddingProviderHandle,
    out_error: *mut VectorError,
) -> i32;

/// Destroy EmbeddingProvider.
#[no_mangle]
pub extern "C" fn embedding_provider_free(handle: *mut EmbeddingProviderHandle);

// ============================================================================
// Core Search Operations
// ============================================================================

/// Search using a natural language query.
/// Generates embedding internally via the configured provider.
/// Returns JSON array of VectorResultData via `out_results_json`.
#[no_mangle]
pub extern "C" fn vector_search_search(
    handle: *mut VectorSearchHandle,
    params: *const SearchParams,
    out_results_json: *mut *const c_char,
    out_count: *mut usize,
    out_error: *mut VectorError,
) -> i32;

/// Search using a pre-computed embedding vector.
/// `params.embedding` must be non-NULL with correct `embedding_len`.
#[no_mangle]
pub extern "C" fn vector_search_search_by_embedding(
    handle: *mut VectorSearchHandle,
    params: *const SearchParams,
    out_results_json: *mut *const c_char,
    out_count: *mut usize,
    out_error: *mut VectorError,
) -> i32;

/// Find chunks similar to a given chunk ID.
/// Returns JSON array of VectorResultData (excluding reference chunk).
#[no_mangle]
pub extern "C" fn vector_search_get_similar_chunks(
    handle: *mut VectorSearchHandle,
    chunk_id: *const c_char,            // UTF-8, NUL-terminated
    k: u32,
    out_results_json: *mut *const c_char,
    out_count: *mut usize,
    out_error: *mut VectorError,
) -> i32;

// ============================================================================
// Embedding Generation (Direct Access)
// ============================================================================

/// Generate embeddings for a list of texts.
/// `texts_json`: JSON array of strings.
/// Returns JSON object: {"embeddings": [[f32], ...], "model": "...", "dimensions": N, "token_count": N, "provider": "..."}
#[no_mangle]
pub extern "C" fn embedding_provider_generate(
    handle: *mut EmbeddingProviderHandle,
    texts_json: *const c_char,          // JSON array of strings
    out_result_json: *mut *const c_char,
    out_error: *mut VectorError,
) -> i32;

/// Check if provider is healthy/available.
/// Returns 0 (healthy) or error code (unhealthy).
#[no_mangle]
pub extern "C" fn embedding_provider_health_check(
    handle: *mut EmbeddingProviderHandle,
    out_error: *mut VectorError,
) -> i32;

/// Get provider metadata.
/// Returns JSON: {"provider_name": "...", "model_name": "...", "dimensions": N}
#[no_mangle]
pub extern "C" fn embedding_provider_get_info(
    handle: *mut EmbeddingProviderHandle,
    out_info_json: *mut *const c_char,
    out_error: *mut VectorError,
) -> i32;

// ============================================================================
// Memory Management (Rust-owned strings)
// ============================================================================

/// Free a string returned by any `*_json` output parameter.
/// Safe to call with NULL.
#[no_mangle]
pub extern "C" fn vector_string_free(s: *const c_char);

/// Free a VectorError.message (if non-NULL).
/// Called automatically on next FFI call; explicit call optional.
#[no_mangle]
pub extern "C" fn vector_error_free(err: *mut VectorError);
```

---

## 3. Type Mappings (Python → Rust)

| Python Type | Rust FFI Type | Ownership | Notes |
|-------------|---------------|-----------|-------|
| `str` (query, path) | `*const c_char` (UTF-8, NUL-term) | Borrowed (Python → Rust) | Python ensures lifetime ≥ call |
| `Optional[str]` | `*const c_char` | Borrowed | NULL = None |
| `List[str]` | `*const c_char` (JSON) | Borrowed | `json.dumps()` in Python |
| `List[float]` (embedding) | `*const f32` + `usize` len | Borrowed | Contiguous array; Python `array.array('f')` or `numpy` |
| `VectorResult` | JSON string (`*const c_char`) | Owned by Rust | Python deserializes via `json.loads()` |
| `List[VectorResult]` | JSON string (`*const c_char`) | Owned by Rust | Python deserializes via `json.loads()` |
| `int` (k, chunk_index) | `u32` / `u64` | By value | |
| `float` (distance, similarity) | `f64` | By value | IEEE 754 double precision |
| `None` / `Optional[T]` | NULL pointer / error code | — | `NoEmbeddingProvider` → `-1` |
| `Exception` | `VectorError` (out param) | Owned by Rust | Never panics across FFI |
| `EmbeddingProvider` (ABC) | `*mut EmbeddingProviderHandle` | Owned by Rust | Python creates via factory, passes to Rust |

---

## 4. Ownership & Borrowing Rules

### 4.1 Handle Ownership
```
Python                          Rust
─────────────────────────────────────────────────────────────────
vector_store_new()  ────────►  allocates VectorStoreHandle, returns *mut
                              │
embedding_provider_*_new() ──►  allocates EmbeddingProviderHandle
                              │
vector_search_new()  ────────►  borrows both handles, allocates VectorSearchHandle
                              │
                              ▼ (Python stores all in PyCapsule)
vector_search_search() ──────►  borrows handle (immutable)
                              │
                              ▼ returns JSON string (Rust-owned)
vector_string_free() ────────►  frees JSON string
                              │
vector_search_free() ────────►  drops VectorSearchHandle
embedding_provider_free() ───►  drops EmbeddingProviderHandle
vector_store_free() ─────────►  drops VectorStoreHandle
```

- **VectorSearchHandle**: Owned by Rust. Python holds opaque pointer via `PyCapsule` with destructor calling `vector_search_free`.
- **VectorStoreHandle / EmbeddingProviderHandle**: Owned by Rust. Python creates via factories, passes to `vector_search_new`, then frees after `vector_search_free` (or keeps for reuse).
- **JSON strings** (`*const c_char` outputs): Owned by Rust, valid until next FFI call on same handle OR until `vector_string_free()` called. Python must copy if it needs longer lifetime.

### 4.2 String Lifetime Rules
```rust
// Rust side: all output strings are allocated in a per-handle arena
// (or thread-local bump allocator) and freed on:
//
//  1. Next FFI call on the same handle (implicit recycle)
//  2. Explicit vector_string_free()
//  3. vector_search_free() (frees entire arena)
//
// Python side: treat as "borrowed until next call" — copy immediately if needed.
```

### 4.3 No Shared Mutable State
- `VectorSearchHandle` is **immutable** after creation (stores borrowed handles).
- No interior mutability; all methods take `&self`.
- Thread-safe: `VectorSearchHandle: Send + Sync` (read-only access to stores).

---

## 5. Error Handling Strategy: Result vs Panic

### 5.1 Guiding Principle
> **Never panic across FFI.** All fallible operations return `VectorErrorCode` via return value and populate `out_error` (if non-NULL).

### 5.2 Error Classification

| Category | Python Behavior | Rust FFI Behavior |
|----------|-----------------|-------------------|
| **Expected failures** (no provider, invalid query, ChromaDB unavailable) | Raises `RuntimeError` / returns `[]` | Returns error code (`NoEmbeddingProvider`, `InvalidQuery`, `VectorStoreError`), `out_error` populated |
| **Programming errors** (null pointer, invalid JSON from Python, wrong embedding dims) | `TypeError` / `ValueError` | Returns `NullPointer` / `JsonError` / `InvalidEmbedding`, `out_error` populated |
| **Bugs** (index OOB, unwrap on None) | Crashes with traceback | **Assert in debug; return `InternalError` in release** — never panic |

### 5.3 Implementation Pattern

```rust
// Every FFI function follows this pattern:
#[no_mangle]
pub extern "C" fn vector_search_search(
    handle: *mut VectorSearchHandle,
    params: *const SearchParams,
    out_results_json: *mut *const c_char,
    out_count: *mut usize,
    out_error: *mut VectorError,
) -> i32 {
    // 1. Validate non-null inputs
    if handle.is_null() || params.is_null() || out_results_json.is_null() || out_count.is_null() {
        set_error(out_error, VectorErrorCode::NullPointer, "null pointer argument");
        return VectorErrorCode::NullPointer as i32;
    }

    // 2. Safe conversion (UTF-8 check for query)
    let query_str = if (*params).query.is_null() {
        None
    } else {
        match cstr_to_str((*params).query) {
            Ok(s) => Some(s),
            Err(e) => {
                set_error(out_error, VectorErrorCode::Utf8Error, &e);
                return VectorErrorCode::Utf8Error as i32;
            }
        }
    };

    // 3. Borrow handle (immutable)
    let searcher = unsafe { &*handle };

    // 4. Core logic — returns Result<Vec<VectorResultData>, VectorErrorCode>
    match searcher.search_internal(query_str, params) {
        Ok(results) => {
            // 5. Serialize to JSON (infallible with serde_json for known types)
            let json = serde_json::to_string(&results).expect("VectorResultData always serializable");
            // 6. Allocate in arena, return pointer
            *out_results_json = searcher.arena.alloc_str(&json);
            *out_count = results.len();
            set_error(out_error, VectorErrorCode::Ok, "");
            VectorErrorCode::Ok as i32
        }
        Err(code) => {
            set_error(out_error, code, &code.default_message());
            code as i32
        }
    }
}

// Helper: never panics
fn set_error(out_error: *mut VectorError, code: VectorErrorCode, msg: &str) {
    if !out_error.is_null() {
        unsafe {
            (*out_error).code = code;
            (*out_error).message = alloc_cstr(msg); // arena-allocated
        }
    }
}
```

### 5.4 Panic Safety
- **`#[no_mangle] extern "C"` functions**: Wrapped in `std::panic::catch_unwind` at the FFI boundary (via a macro).
- **Internal code**: Uses `Result<T, VectorErrorCode>` everywhere; `unwrap()`/`expect()` only on:
  - `serde_json::to_string` for known-serializable types
  - Arena allocation (OOM = abort, not panic)
- **Debug builds**: `debug_assert!` for internal invariants.
- **Release builds**: `InternalError` returned for logic bugs.

---

## 6. Rust Implementation Sketch

```rust
// src/lib.rs
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use bumpalo::Bump; // Arena allocator for output strings
use chromadb::{Client, Collection, PersistentClient};
use reqwest::Client as HttpClient;

// ============================================================================
// Types
// ============================================================================

#[repr(C)]
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct VectorResultData {
    pub chunk_id: String,
    pub content: String,
    pub file_path: String,
    pub chunk_index: u32,
    pub heading_path: String,
    pub tags: String,  // comma-separated
    pub distance: f64,
    pub similarity: f64,
    pub score: f64,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct EmbeddingResultData {
    pub embeddings: Vec<Vec<f32>>,
    pub model: String,
    pub dimensions: usize,
    pub token_count: usize,
    pub provider: String,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct ProviderInfoData {
    pub provider_name: String,
    pub model_name: String,
    pub dimensions: usize,
}

pub struct VectorSearchHandle {
    vector_store: Arc<VectorStoreHandle>,
    embedding_provider: Arc<EmbeddingProviderHandle>,
    arena: Bump, // Per-handle arena for output strings
}

pub struct VectorStoreHandle {
    client: PersistentClient,
    collection: Collection,
}

pub trait EmbeddingProvider: Send + Sync {
    fn generate_embeddings(&self, texts: &[&str]) -> Result<EmbeddingResultData, VectorErrorCode>;
    fn health_check(&self) -> Result<(), VectorErrorCode>;
    fn get_info(&self) -> ProviderInfoData;
}

pub struct OllamaProvider {
    client: HttpClient,
    host: String,
    model: String,
    dimensions: usize,
}

pub struct OpenAIProvider {
    client: HttpClient,
    api_key: String,
    api_base: String,
    model: String,
    dimensions: usize,
}

pub struct EmbeddingProviderHandle {
    inner: Box<dyn EmbeddingProvider>,
}

// ============================================================================
// Error handling
// ============================================================================

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorErrorCode { /* as above */ }

impl VectorErrorCode {
    fn default_message(&self) -> &'static str {
        match self {
            VectorErrorCode::Ok => "success",
            VectorErrorCode::NoEmbeddingProvider => "no embedding provider available",
            VectorErrorCode::InvalidQuery => "invalid query",
            VectorErrorCode::InvalidEmbedding => "invalid embedding vector",
            VectorErrorCode::VectorStoreError => "vector store error",
            VectorErrorCode::EmbeddingError => "embedding generation failed",
            VectorErrorCode::JsonError => "JSON serialization error",
            VectorErrorCode::NullPointer => "null pointer argument",
            VectorErrorCode::Utf8Error => "invalid UTF-8",
            VectorErrorCode::InternalError => "internal error",
        }
    }
}

// ============================================================================
// Core logic (pure Rust, no FFI)
// ============================================================================

impl VectorSearchHandle {
    fn search_internal(
        &self,
        query: Option<&str>,
        params: &SearchParams,
    ) -> Result<Vec<VectorResultData>, VectorErrorCode> {
        // Generate or use embedding
        let embedding = if let Some(q) = query {
            if q.trim().is_empty() {
                return Err(VectorErrorCode::InvalidQuery);
            }
            let result = self.embedding_provider.inner.generate_embeddings(&[q])
                .map_err(|_| VectorErrorCode::EmbeddingError)?;
            result.embeddings.into_iter().next().ok_or(VectorErrorCode::EmbeddingError)?
        } else {
            // Use pre-computed embedding from params
            let emb_ptr = params.embedding;
            let emb_len = params.embedding_len;
            if emb_ptr.is_null() || emb_len == 0 {
                return Err(VectorErrorCode::InvalidEmbedding);
            }
            let slice = unsafe { std::slice::from_raw_parts(emb_ptr, emb_len) };
            slice.to_vec()
        };

        // Validate dimensions
        let expected_dims = self.embedding_provider.inner.get_info().dimensions;
        if embedding.len() != expected_dims {
            return Err(VectorErrorCode::InvalidEmbedding);
        }

        // Build where clause
        let where_clause = if !params.file_paths_json.is_null() {
            let json_str = unsafe { CStr::from_ptr(params.file_paths_json).to_str()
                .map_err(|_| VectorErrorCode::JsonError)? };
            let paths: Vec<String> = serde_json::from_str(json_str)
                .map_err(|_| VectorErrorCode::JsonError)?;
            Some(serde_json::json!({ "file_path": { "$in": paths } }))
        } else {
            None
        };

        // Query vector store
        let k = params.k as usize;
        let fetch_k = if params.tags_json.is_null() { k } else { k * 2 };
        
        let raw_results = self.vector_store.query(&embedding, fetch_k, where_clause.as_ref())
            .map_err(|_| VectorErrorCode::VectorStoreError)?;

        // Format results
        let mut results = Vec::new();
        if let Some(ids) = raw_results.ids.first() {
            for (i, chunk_id) in ids.iter().enumerate() {
                let metadata = &raw_results.metadatas[0][i];
                let distance = raw_results.distances[0][i];
                let similarity = 1.0 - distance;

                // Post-filter by tags if needed
                if !params.tags_json.is_null() {
                    let tags_json = unsafe { CStr::from_ptr(params.tags_json).to_str()
                        .map_err(|_| VectorErrorCode::JsonError)? };
                    let filter_tags: Vec<String> = serde_json::from_str(tags_json)
                        .map_err(|_| VectorErrorCode::JsonError)?;
                    
                    let chunk_tags: Vec<String> = metadata.get("tags")
                        .and_then(|t| t.as_str())
                        .map(|s| s.split(',').map(str::to_string).collect())
                        .unwrap_or_default();
                    
                    if !filter_tags.iter().any(|t| chunk_tags.contains(t)) {
                        continue;
                    }
                }

                results.push(VectorResultData {
                    chunk_id: chunk_id.clone(),
                    content: raw_results.documents[0][i].clone(),
                    file_path: metadata.get("file_path").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    chunk_index: metadata.get("chunk_index").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                    heading_path: metadata.get("heading_path").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    tags: metadata.get("tags").and_then(|v| v.as_str()).unwrap_or("").to_string(),
                    distance,
                    similarity,
                    score: similarity,
                });
            }
        }

        // Sort by similarity descending
        results.sort_by(|a, b| b.similarity.partial_cmp(&a.similarity).unwrap());
        results.truncate(k);
        
        Ok(results)
    }

    fn get_similar_chunks_internal(
        &self,
        chunk_id: &str,
        k: u32,
    ) -> Result<Vec<VectorResultData>, VectorErrorCode> {
        // Get the chunk's embedding
        let chunk_data = self.vector_store.get(vec![chunk_id.to_string()])
            .map_err(|_| VectorErrorCode::VectorStoreError)?;

        let embeddings = chunk_data.embeddings.ok_or(VectorErrorCode::VectorStoreError)?;
        let embedding = embeddings.first().ok_or(VectorErrorCode::VectorStoreError)?;

        // Search for similar
        let params = SearchParams {
            query: std::ptr::null(),
            embedding: embedding.as_ptr(),
            embedding_len: embedding.len(),
            k: k + 1,
            file_paths_json: std::ptr::null(),
            tags_json: std::ptr::null(),
        };

        let mut results = self.search_internal(None, &params)?;

        // Filter out the reference chunk
        results.retain(|r| r.chunk_id != chunk_id);
        results.truncate(k as usize);
        
        Ok(results)
    }
}

impl VectorStoreHandle {
    fn query(
        &self,
        embedding: &[f32],
        k: usize,
        where_clause: Option<&serde_json::Value>,
    ) -> Result<QueryResult, VectorErrorCode> {
        let mut query_args = chromadb::QueryArgs::default()
            .with_query_embeddings(vec![embedding.to_vec()])
            .with_n_results(k)
            .with_include(vec!["metadatas", "documents", "distances"]);

        if let Some(where_json) = where_clause {
            // Convert serde_json::Value to chromadb WhereClause
            query_args = query_args.with_where(where_json.clone());
        }

        let result = self.collection.query(query_args)
            .map_err(|_| VectorErrorCode::VectorStoreError)?;
        
        Ok(result.into())
    }

    fn get(&self, ids: Vec<String>) -> Result<GetResult, VectorErrorCode> {
        let result = self.collection.get(ids)
            .with_include(vec!["metadatas", "documents", "embeddings"])
            .map_err(|_| VectorErrorCode::VectorStoreError)?;
        
        Ok(result.into())
    }
}

// ============================================================================
// Embedding Providers
// ============================================================================

impl EmbeddingProvider for OllamaProvider {
    fn generate_embeddings(&self, texts: &[&str]) -> Result<EmbeddingResultData, VectorErrorCode> {
        let url = format!("{}/api/embeddings", self.host);
        let payload = serde_json::json!({
            "model": self.model,
            "prompt": texts,
        });

        let resp = self.client.post(&url)
            .json(&payload)
            .send()
            .map_err(|_| VectorErrorCode::EmbeddingError)?;

        if !resp.status().is_success() {
            return Err(VectorErrorCode::EmbeddingError);
        }

        let data: serde_json::Value = resp.json()
            .map_err(|_| VectorErrorCode::JsonError)?;

        let embeddings = data["embedding"].as_array()
            .ok_or(VectorErrorCode::JsonError)?
            .iter()
            .map(|v| v.as_f64().unwrap_or(0.0) as f32)
            .collect::<Vec<_>>()
            .chunks(self.dimensions)
            .map(|c| c.to_vec())
            .collect::<Vec<_>>();

        Ok(EmbeddingResultData {
            embeddings,
            model: self.model.clone(),
            dimensions: self.dimensions,
            token_count: texts.iter().map(|t| t.len() / 4).sum(), // rough estimate
            provider: "ollama".to_string(),
        })
    }

    fn health_check(&self) -> Result<(), VectorErrorCode> {
        let url = format!("{}/api/tags", self.host);
        self.client.get(&url).send()
            .map_err(|_| VectorErrorCode::EmbeddingError)?
            .status()
            .is_success()
            .then_some(())
            .ok_or(VectorErrorCode::EmbeddingError)
    }

    fn get_info(&self) -> ProviderInfoData {
        ProviderInfoData {
            provider_name: "ollama".to_string(),
            model_name: self.model.clone(),
            dimensions: self.dimensions,
        }
    }
}

impl EmbeddingProvider for OpenAIProvider {
    // Similar implementation for OpenAI-compatible APIs
    // ...
}

// ============================================================================
// FFI Shims (panic-safe)
// ============================================================================

macro_rules! ffi_fn {
    ($fn_name:ident, $body:expr) => {
        #[no_mangle]
        pub extern "C" fn $fn_name(
            handle: *mut VectorSearchHandle,
            params: *const SearchParams,
            out_results_json: *mut *const c_char,
            out_count: *mut usize,
            out_error: *mut VectorError,
        ) -> c_int {
            // Panic barrier
            let result = std::panic::catch_unwind(|| 
                $body(handle, params, out_results_json, out_count, out_error)
            );
            match result {
                Ok(code) => code,
                Err(_) => {
                    set_error(out_error, VectorErrorCode::InternalError, "panic in FFI");
                    VectorErrorCode::InternalError as c_int
                }
            }
        };
    };
}

ffi_fn!(vector_search_search, |handle, params, out_json, out_count, out_error| {
    let searcher = unsafe { &*handle };
    match searcher.search_internal(
        if (*params).query.is_null() { None } else { 
            Some(unsafe { CStr::from_ptr((*params).query).to_str().unwrap() }) 
        },
        unsafe { &*params },
    ) {
        Ok(results) => {
            let json = serde_json::to_string(&results).unwrap();
            *out_json = searcher.arena.alloc_str(&json);
            *out_count = results.len();
            set_error(out_error, VectorErrorCode::Ok, "");
            VectorErrorCode::Ok as i32
        }
        Err(code) => {
            set_error(out_error, code, &code.default_message());
            code as i32
        }
    }
});

// Similar for search_by_embedding, get_similar_chunks...

// ============================================================================
// Python Bindings (PyO3)
// ============================================================================

#[pymodule]
fn memora_vector_search_ffi(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<PyVectorSearch>()?;
    m.add_class::<PyVectorStore>()?;
    m.add_class::<PyEmbeddingProvider>()?;
    m.add_class::<PyVectorResult>()?;
    Ok(())
}

#[pyclass]
struct PyVectorSearch {
    handle: *mut VectorSearchHandle,
}

#[pymethods]
impl PyVectorSearch {
    #[new]
    fn new(
        vector_store: &PyVectorStore,
        embedding_provider: &PyEmbeddingProvider,
    ) -> PyResult<Self> {
        let mut handle: *mut VectorSearchHandle = std::ptr::null_mut();
        let mut err = VectorError::default();
        let code = unsafe { 
            vector_search_new(vector_store.handle, embedding_provider.handle, &mut handle, &mut err) 
        };
        
        if code != 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                unsafe { CStr::from_ptr(err.message).to_string_lossy() }
            ));
        }
        
        Ok(Self { handle })
    }

    fn search(&self, query: String, k: usize, file_paths: Option<Vec<String>>, tags: Option<Vec<String>>) 
        -> PyResult<Vec<PyVectorResult>> 
    {
        let params = SearchParams {
            query: CString::new(query)?.into_raw(),
            embedding: std::ptr::null(),
            embedding_len: 0,
            k: k as u32,
            file_paths_json: file_paths.map(|f| CString::new(serde_json::to_string(&f).unwrap()).unwrap().into_raw()).unwrap_or(std::ptr::null_mut()),
            tags_json: tags.map(|t| CString::new(serde_json::to_string(&t).unwrap()).unwrap().into_raw()).unwrap_or(std::ptr::null_mut()),
        };
        
        let mut json_ptr: *const c_char = std::ptr::null();
        let mut count: usize = 0;
        let mut err = VectorError::default();
        
        let code = unsafe { 
            vector_search_search(self.handle, &params, &mut json_ptr, &mut count, &mut err) 
        };
        
        // Cleanup param CStrings
        unsafe { 
            if !params.query.is_null() { CString::from_raw(params.query as *mut c_char); }
            if !params.file_paths_json.is_null() { CString::from_raw(params.file_paths_json as *mut c_char); }
            if !params.tags_json.is_null() { CString::from_raw(params.tags_json as *mut c_char); }
        }

        match code {
            0 => {
                let json_str = unsafe { CStr::from_ptr(json_ptr).to_string_lossy() };
                let data: Vec<VectorResultData> = serde_json::from_str(&json_str)?;
                unsafe { vector_string_free(json_ptr) };
                Ok(data.into_iter().map(PyVectorResult::from).collect())
            }
            -1 => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>("no embedding provider available")),
            _ => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                unsafe { CStr::from_ptr(err.message).to_string_lossy() }
            )),
        }
    }

    fn search_by_embedding(&self, embedding: Vec<f32>, k: usize, file_paths: Option<Vec<String>>) 
        -> PyResult<Vec<PyVectorResult>> 
    {
        // Similar implementation
        unimplemented!()
    }

    fn get_similar_chunks(&self, chunk_id: String, k: usize) -> PyResult<Vec<PyVectorResult>> {
        // Similar implementation
        unimplemented!()
    }
}

impl Drop for PyVectorSearch {
    fn drop(&mut self) {
        unsafe { vector_search_free(self.handle) };
    }
}

#[pyclass]
struct PyVectorResult {
    data: VectorResultData,
}

impl From<VectorResultData> for PyVectorResult {
    fn from(data: VectorResultData) -> Self {
        Self { data }
    }
}

#[pymethods]
impl PyVectorResult {
    #[getter] fn chunk_id(&self) -> String { self.data.chunk_id.clone() }
    #[getter] fn content(&self) -> String { self.data.content.clone() }
    #[getter] fn file_path(&self) -> String { self.data.file_path.clone() }
    #[getter] fn chunk_index(&self) -> u32 { self.data.chunk_index }
    #[getter] fn heading_path(&self) -> String { self.data.heading_path.clone() }
    #[getter] fn tags(&self) -> String { self.data.tags.clone() }
    #[getter] fn distance(&self) -> f64 { self.data.distance }
    #[getter] fn similarity(&self) -> f64 { self.data.similarity }
    #[getter] fn score(&self) -> f64 { self.data.score }
    
    #[property]
    fn tags_list(&self) -> Vec<String> {
        self.data.tags.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect()
    }
}

// PyVectorStore, PyEmbeddingProvider wrappers similar...
```

---

## 7. Cargo.toml Dependencies

```toml
[package]
name = "memora-vector-search"
version = "0.1.0"
edition = "2021"
description = "Rust core for MEMORA vector search (FFI + PyO3)"

[lib]
name = "memora_vector_search"
crate-type = ["cdylib", "rlib"]  # cdylib for FFI, rlib for PyO3

[dependencies]
# FFI / C API
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
thiserror = "1.0"
bumpalo = "3"  # Arena allocator for FFI strings

# Vector store
chromadb = "0.3"  # Or use raw HTTP to ChromaDB

# HTTP client for embedding providers
reqwest = { version = "0.12", features = ["json", "rustls-tls", "blocking"] }

# Python bindings
pyo3 = { version = "0.22", features = ["extension-module", "abi3-py38"] }

# Testing
[dev-dependencies]
tempfile = "3"
mockito = "1.0"  # HTTP mocking for embedding provider tests
```

---

## 8. Build & Integration

### 8.1 Build Commands
```bash
# Build FFI library (cdylib)
cargo build --release

# Build Python wheel (via maturin)
maturin develop --release
```

### 8.2 Python Integration (memora/retrieval/vector_search.py)

```python
# Replace VectorSearch core with FFI calls; keep VectorResult dataclass
try:
    from memora_vector_search_ffi import (
        VectorSearch as RustVectorSearch,
        VectorStore as RustVectorStore,
        EmbeddingProvider as RustEmbeddingProvider,
        VectorResult as RustVectorResult,
    )
    _HAS_RUST = True
except ImportError:
    _HAS_RUST = False

class VectorSearch:
    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedding_provider: Optional[EmbeddingProvider] = None,
    ):
        # Keep DI pattern for Python-side flexibility
        self._vector_store = vector_store
        self._embedding_provider = embedding_provider
        
        if _HAS_RUST and not embedding_provider:
            # Use Rust for core search when no custom provider injected
            # Python resolves config, creates Rust handles
            from memora.config import get_config
            config = get_config()
            
            # Create Rust VectorStore
            self._rust_vector_store = RustVectorStore(
                str(config.chroma_path),
                "memora_vault",
            )
            
            # Create Rust EmbeddingProvider (Ollama by default)
            if config.embedding_provider == "ollama":
                self._rust_embedding_provider = RustEmbeddingProvider.ollama(
                    config.embedding_model,
                    config.ollama_host,
                )
            elif config.embedding_provider == "openai":
                self._rust_embedding_provider = RustEmbeddingProvider.openai(
                    config.embedding_model,
                    config.embedding_api_key,
                    config.embedding_api_base,
                )
            else:
                self._rust_embedding_provider = None
            
            if self._rust_embedding_provider and self._rust_embedding_provider.health_check():
                self._rust_search = RustVectorSearch(
                    self._rust_vector_store,
                    self._rust_embedding_provider,
                )
            else:
                self._rust_search = None
        else:
            self._rust_search = None

    def search(self, query: str, k: int = 10,
               file_paths: Optional[List[str]] = None,
               tags: Optional[List[str]] = None) -> List[VectorResult]:
        if self._rust_search:
            rust_results = self._rust_search.search(query, k, file_paths, tags)
            return [
                VectorResult(
                    chunk_id=r.chunk_id,
                    content=r.content,
                    file_path=r.file_path,
                    chunk_index=r.chunk_index,
                    heading_path=r.heading_path,
                    tags=r.tags,
                    distance=r.distance,
                    similarity=r.similarity,
                    score=r.score,
                )
                for r in rust_results
            ]
        
        # Fallback to pure Python implementation
        return self._search_python(query, k, file_paths, tags)

    def search_by_embedding(self, embedding: List[float], k: int = 10,
                           file_paths: Optional[List[str]] = None) -> List[VectorResult]:
        if self._rust_search:
            rust_results = self._rust_search.search_by_embedding(embedding, k, file_paths)
            return [
                VectorResult(
                    chunk_id=r.chunk_id,
                    content=r.content,
                    file_path=r.file_path,
                    chunk_index=r.chunk_index,
                    heading_path=r.heading_path,
                    tags=r.tags,
                    distance=r.distance,
                    similarity=r.similarity,
                    score=r.score,
                )
                for r in rust_results
            ]
        return self._search_by_embedding_python(embedding, k, file_paths)

    def get_similar_chunks(self, chunk_id: str, k: int = 5) -> List[VectorResult]:
        if self._rust_search:
            rust_results = self._rust_search.get_similar_chunks(chunk_id, k)
            return [
                VectorResult(
                    chunk_id=r.chunk_id,
                    content=r.content,
                    file_path=r.file_path,
                    chunk_index=r.chunk_index,
                    heading_path=r.heading_path,
                    tags=r.tags,
                    distance=r.distance,
                    similarity=r.similarity,
                    score=r.score,
                )
                for r in rust_results
            ]
        return self._get_similar_chunks_python(chunk_id, k)
```

---

## 9. Testing Strategy

| Test Layer | Tool | Scope |
|------------|------|-------|
| Unit (Rust) | `cargo test` | `search_internal`, `get_similar_chunks_internal`, embedding providers, JSON serialization |
| FFI Contract | `cbindgen` + custom test harness | Null pointers, error codes, memory lifetimes, string ownership |
| Integration (Python) | `pytest` | `VectorSearch` via PyO3 bindings, parity with pure-Python implementation |
| Property | `proptest` | Round-trip: Python → FFI → Python preserves all fields; embedding dimensions match |

---

## 10. Security Considerations

1. **Embedding Dimensions Validation**: Rust validates embedding length matches provider's declared dimensions before querying ChromaDB.
2. **UTF-8 Validation**: All C strings validated via `CStr::from_ptr` + `to_str()` before use.
3. **No Arbitrary Code Execution**: No `eval`, no dynamic imports, no shell commands.
4. **Resource Limits**: Arena allocator bounds total FFI string memory per handle.
5. **No Panics Across FFI**: Catch-unwind barrier on every `extern "C"` function.
6. **SQL Injection**: Not applicable (ChromaDB uses parameterized queries via its client).
7. **Path Traversal**: Not applicable (ChromaDB manages its own storage paths).

---

## 11. Migration Checklist

- [ ] Create `memora-vector-search` crate with FFI + PyO3
- [ ] Implement `VectorResultData`, `VectorSearchHandle`, `VectorStoreHandle`, `EmbeddingProviderHandle`, error types
- [ ] Port `search`, `search_by_embedding`, `get_similar_chunks` to pure Rust
- [ ] Implement `OllamaProvider` and `OpenAIProvider` embedding providers
- [ ] Add ChromaDB client integration (or raw HTTP)
- [ ] Write FFI shims with panic barriers
- [ ] Write PyO3 bindings (`PyVectorSearch`, `PyVectorStore`, `PyEmbeddingProvider`, `PyVectorResult`)
- [ ] Generate C header with `cbindgen`
- [ ] Add `maturin` config for wheel building
- [ ] Update Python `VectorSearch` to use Rust backend when available
- [ ] Run parity tests (Python vs Rust output identical)
- [ ] Benchmark: target 2-5x speedup on `search` + `search_by_embedding` batch

---

## 12. What Was Skipped / Risks

| Item | Reason | Risk |
|------|--------|------|
| `VectorResult` dataclass ported to Rust | Has computed `score` property, mutable fields | Python keeps it; Rust returns JSON that reconstructs it |
| Dependency injection (`__init__` params) | Python-side config resolution (Pydantic) complex | Python resolves config, passes pre-created handles to Rust |
| Custom `EmbeddingProvider` subclasses | Open-ended; only Ollama/OpenAI common | Rust provides factories for known providers; Python can wrap custom |
| Tag filtering in `search` | Post-filter in Python (ChromaDB `$in` doesn't support array tags) | Slight over-fetch (k*2) then filter; acceptable |
| `health_check` in constructor | Python already does this for fallback logic | Rust `health_check` available for Python to call explicitly |
| `EmbeddingResult` dataclass | Only used internally for embedding generation | Rust returns JSON; Python deserializes if needed |

**Primary risk**: ChromaDB client API stability (Rust `chromadb` crate is young). Mitigate by using raw HTTP to ChromaDB REST API if crate breaks, or pinning ChromaDB version.