# Rust Bridge Specification: memora.memory.capture

> **Status**: Ready for implementation
> **Unit**: `memora/memory/capture.py`
> **Bridge Type**: C-compatible FFI (PyO3 + cbindgen)
> **End State**: Bindings (Python keeps `CaptureResult` dataclass & `MemoryCapture` class; Rust provides core logic: chunking, embedding generation, storage writes)

---

## 1. Public API Surface (Python → Rust)

| Python Export | Rust Port Strategy |
|---------------|-------------------|
| `CaptureResult` (dataclass) | **Keep in Python** — `@dataclass` with `success`, `chunk_ids`, `message`, `chunk_count` |
| `MemoryCapture` (class) | **Port core logic to Rust** — `memorize`, `memorize_structured`, `capture_conversation`, `_chunk_content` |
| `MemoryCapture.__init__` | **Keep in Python** — Dependency injection (metadata_store, vector_store, embedding_provider, chunker) |
| `Chunker` / `TextChunk` | **Use existing `chunker-rs` crate** — Already ported |
| `MetadataStore` / `ChunkRecord` / `FileRecord` | **Use existing `memora-storage` crate** — Already ported |
| `VectorStore` | **Use existing `vector_store_ffi` crate** — Already ported |
| `EmbeddingProvider` / `EmbeddingResult` | **Port to Rust** — Abstract base class → trait + implementations |

**Key Insight**: `MemoryCapture` is a *orchestrator* — it wires together already-ported components (chunker, metadata_store, vector_store). The Rust bridge should provide a `MemoryCaptureCore` that takes pre-initialized Rust handles for each dependency.

---

## 2. C-Compatible FFI Signatures

```rust
// ============================================================================
// Opaque Handles (owned by Rust, borrowed by Python via PyO3)
// ============================================================================

/// Opaque handle to a MemoryCaptureCore instance.
/// Managed by Rust; Python holds a `*mut MemoryCaptureHandle` via PyCapsule.
pub struct MemoryCaptureHandle {
    chunker_handle: *mut ChunkerHandle,           // From chunker-rs
    metadata_store_handle: *mut MetadataStoreHandle, // From memora-storage
    vector_store_handle: *mut VectorStoreHandle,    // From vector_store_ffi
    embedding_handle: *mut EmbeddingHandle,        // New: embedding provider
}

/// Opaque handle to a parsed EmbeddingResult (owned by Rust, returned as JSON string).
pub struct EmbeddingHandle {
    // Provider-specific state (Ollama, OpenAI, etc.)
}

/// Serializable CaptureResult data (matches Python CaptureResult fields 1:1).
#[repr(C)]
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct CaptureResultData {
    pub success: bool,
    pub chunk_ids_json: *const c_char,   // JSON array of strings (NUL-terminated)
    pub message: *const c_char,          // UTF-8, NUL-terminated
    pub chunk_count: u32,
}

/// Serializable EmbeddingResult data.
#[repr(C)]
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct EmbeddingResultData {
    pub embeddings_json: *const c_char,  // JSON array of arrays of floats
    pub model: *const c_char,            // Model name
    pub dimensions: u32,
    pub token_count: u32,
    pub provider: *const c_char,         // Provider name
}

// ============================================================================
// Error Handling: Result<T, CaptureError> → int (0=OK, <0=error code)
// ============================================================================

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureErrorCode {
    Ok = 0,
    /// Empty content provided
    EmptyContent = -1,
    /// No chunks generated from content
    NoChunksGenerated = -2,
    /// Embedding generation failed
    EmbeddingError = -3,
    /// Metadata store write failed
    MetadataStoreError = -4,
    /// Vector store write failed
    VectorStoreError = -5,
    /// Chunking failed
    ChunkingError = -6,
    /// Invalid UTF-8 in input
    Utf8Error = -7,
    /// JSON serialization error
    JsonError = -8,
    /// Null pointer passed where required
    NullPointer = -9,
    /// Dependency handle not initialized
    UninitializedDependency = -10,
    /// Internal logic error (bug)
    InternalError = -100,
}

/// FFI error type — passed by pointer to capture details.
#[repr(C)]
pub struct CaptureError {
    pub code: CaptureErrorCode,
    pub message: *const c_char,  // UTF-8, NUL-terminated, owned by Rust (freed on next call)
}

// ============================================================================
// Lifecycle
// ============================================================================

/// Create a new MemoryCaptureCore.
/// All dependency handles must be pre-initialized (non-null).
/// Returns 0 on success, error code on failure.
/// `out_handle` must be non-null.
#[no_mangle]
pub extern "C" fn memory_capture_new(
    chunker_handle: *mut ChunkerHandle,
    metadata_store_handle: *mut MetadataStoreHandle,
    vector_store_handle: *mut VectorStoreHandle,
    embedding_handle: *mut EmbeddingHandle,
    out_handle: *mut *mut MemoryCaptureHandle,
    out_error: *mut CaptureError,
) -> i32;

/// Destroy a MemoryCaptureCore and free all associated memory.
#[no_mangle]
pub extern "C" fn memory_capture_free(handle: *mut MemoryCaptureHandle);

// ============================================================================
// Core Operations
// ============================================================================

/// Capture knowledge into memory (main entry point).
/// Returns JSON-serialized CaptureResultData via `out_result_json` (caller must free with `capture_string_free`).
/// Returns 0 on success, error code on failure.
#[no_mangle]
pub extern "C" fn memory_capture_memorize(
    handle: *mut MemoryCaptureHandle,
    content: *const c_char,              // UTF-8, NUL-terminated
    tags_json: *const c_char,            // JSON array of strings or NULL
    source: *const c_char,               // UTF-8, NUL-terminated or NULL
    heading_path: *const c_char,         // UTF-8, NUL-terminated or NULL (default: "Captured Knowledge")
    out_result_json: *mut *const c_char,
    out_error: *mut CaptureError,
) -> i32;

/// Capture structured knowledge with title.
/// Convenience: wraps content as `# {title}\n\n{content}`.
#[no_mangle]
pub extern "C" fn memory_capture_memorize_structured(
    handle: *mut MemoryCaptureHandle,
    title: *const c_char,                // UTF-8, NUL-terminated
    content: *const c_char,              // UTF-8, NUL-terminated
    tags_json: *const c_char,            // JSON array of strings or NULL
    source: *const c_char,               // UTF-8, NUL-terminated or NULL
    out_result_json: *mut *const c_char,
    out_error: *mut CaptureError,
) -> i32;

/// Capture a conversation (list of role/content messages).
/// `messages_json`: JSON array of objects `[{"role": "user|assistant", "content": "..."}, ...]`
#[no_mangle]
pub extern "C" fn memory_capture_capture_conversation(
    handle: *mut MemoryCaptureHandle,
    messages_json: *const c_char,        // JSON array (required)
    tags_json: *const c_char,            // JSON array of strings or NULL
    session_id: *const c_char,           // UTF-8, NUL-terminated or NULL
    out_result_json: *mut *const c_char,
    out_error: *mut CaptureError,
) -> i32;

/// Chunk content only (no embedding/storage) — for testing/debugging.
/// Returns JSON array of TextChunkData via `out_chunks_json`.
#[no_mangle]
pub extern "C" fn memory_capture_chunk_content(
    handle: *mut MemoryCaptureHandle,
    content: *const c_char,              // UTF-8, NUL-terminated
    heading_path: *const c_char,         // UTF-8, NUL-terminated or NULL
    out_chunks_json: *mut *const c_char,
    out_error: *mut CaptureError,
) -> i32;

// ============================================================================
// Embedding Provider Operations
// ============================================================================

/// Generate embeddings for a list of texts.
/// `texts_json`: JSON array of strings.
/// Returns JSON-serialized EmbeddingResultData via `out_result_json`.
#[no_mangle]
pub extern "C" fn embedding_generate(
    handle: *mut EmbeddingHandle,
    texts_json: *const c_char,           // JSON array of strings
    out_result_json: *mut *const c_char,
    out_error: *mut CaptureError,
) -> i32;

/// Get embedding model info.
#[no_mangle]
pub extern "C" fn embedding_get_model_info(
    handle: *mut EmbeddingHandle,
    out_info_json: *mut *const c_char,
    out_error: *mut CaptureError,
) -> i32;

/// Health check for embedding provider.
#[no_mangle]
pub extern "C" fn embedding_health_check(
    handle: *mut EmbeddingHandle,
    out_error: *mut CaptureError,
) -> i32;  // Returns 1 for healthy, 0 for unhealthy, <0 for error

// ============================================================================
// Memory Management (Rust-owned strings)
// ============================================================================

/// Free a string returned by any `*_json` output parameter.
/// Safe to call with NULL.
#[no_mangle]
pub extern "C" fn capture_string_free(s: *const c_char);

/// Free a CaptureError.message (if non-NULL).
/// Called automatically on next FFI call; explicit call optional.
#[no_mangle]
pub extern "C" fn capture_error_free(err: *mut CaptureError);
```

---

## 3. Type Mappings (Python → Rust)

| Python Type | Rust FFI Type | Ownership | Notes |
|-------------|---------------|-----------|-------|
| `str` (content, source, heading_path, title, session_id) | `*const c_char` (UTF-8, NUL-term) | Borrowed (Python → Rust) | Python ensures lifetime ≥ call |
| `Optional[str]` | `*const c_char` | Borrowed | NULL = None |
| `list[str]` (tags) | `*const c_char` (JSON array) | Borrowed | `json.dumps()` in Python; NULL = empty list |
| `list[dict]` (messages) | `*const c_char` (JSON array) | Borrowed | `json.dumps()` in Python |
| `CaptureResult` | JSON string (`*const c_char`) | Owned by Rust | Python deserializes via `json.loads()` |
| `list[TextChunk]` | JSON string (`*const c_char`) | Owned by Rust | Python deserializes via `json.loads()` |
| `EmbeddingResult` | JSON string (`*const c_char`) | Owned by Rust | Python deserializes via `json.loads()` |
| `int` (chunk_count, dimensions, token_count) | `u32` | By value | |
| `bool` (success) | `bool` (C `_Bool`) | By value | |
| `None` / `Optional[T]` | NULL pointer / error code | — | `EmptyContent` → error code `-1` |
| `Exception` | `CaptureError` (out param) | Owned by Rust | Never panics across FFI |
| `Chunker` instance | `*mut ChunkerHandle` | Borrowed | From `chunker-rs` crate |
| `MetadataStore` instance | `*mut MetadataStoreHandle` | Borrowed | From `memora-storage` crate |
| `VectorStore` instance | `*mut VectorStoreHandle` | Borrowed | From `vector_store_ffi` crate |
| `EmbeddingProvider` instance | `*mut EmbeddingHandle` | Borrowed | New: embedding provider handle |

---

## 4. Ownership & Borrowing Rules

### 4.1 Handle Ownership

```
Python                          Rust
─────────────────────────────────────────────────────────────────
memory_capture_new() ──────►  allocates MemoryCaptureHandle, returns *mut
                              │
                              ▼ (Python stores in PyCapsule)
memory_capture_memorize() ──►  borrows handle (immutable)
                              │
                              ▼ returns JSON string (Rust-owned)
capture_string_free() ──────►  frees JSON string
                              │
memory_capture_free() ──────►  drops MemoryCaptureHandle, frees all
```

- **MemoryCaptureHandle**: Owned by Rust. Python holds opaque pointer via `PyCapsule` with destructor calling `memory_capture_free`.
- **Dependency handles** (`ChunkerHandle`, `MetadataStoreHandle`, `VectorStoreHandle`, `EmbeddingHandle`): Owned by their respective crates. `MemoryCaptureHandle` holds *borrowed* pointers (no ownership transfer).
- **JSON strings** (`*const c_char` outputs): Owned by Rust, valid until next FFI call on same handle OR until `capture_string_free()` called. Python must copy if it needs longer lifetime.

### 4.2 String Lifetime Rules

```rust
// Rust side: all output strings are allocated in a per-handle arena
// (or thread-local bump allocator) and freed on:
//
//  1. Next FFI call on the same handle (implicit recycle)
//  2. Explicit capture_string_free()
//  3. memory_capture_free() (frees entire arena)
//
// Python side: treat as "borrowed until next call" — copy immediately if needed.
```

### 4.3 No Shared Mutable State

- `MemoryCaptureHandle` is **immutable** after creation (dependency handles fixed).
- No interior mutability; all methods take `&self`.
- Thread-safe: `MemoryCaptureHandle: Send + Sync` (all deps are `Send + Sync`).

---

## 5. Error Handling Strategy: Result vs Panic

### 5.1 Guiding Principle

> **Never panic across FFI.** All fallible operations return `CaptureErrorCode` via return value and populate `out_error` (if non-NULL).

### 5.2 Error Classification

| Category | Python Behavior | Rust FFI Behavior |
|----------|-----------------|-------------------|
| **Expected failures** (empty content, embedding unavailable, DB write fail) | Returns `CaptureResult(success=False, ...)` | Returns error code (`EmptyContent`, `EmbeddingError`, etc.), `out_error` populated |
| **Programming errors** (null pointer, invalid JSON from Python) | `TypeError` / `ValueError` | Returns `NullPointer` / `JsonError`, `out_error` populated |
| **Bugs** (index OOB, unwrap on None) | Crashes with traceback | **Assert in debug; return `InternalError` in release** — never panic |

### 5.3 Implementation Pattern

```rust
// Every FFI function follows this pattern:
#[no_mangle]
pub extern "C" fn memory_capture_memorize(
    handle: *mut MemoryCaptureHandle,
    content: *const c_char,
    tags_json: *const c_char,
    source: *const c_char,
    heading_path: *const c_char,
    out_json: *mut *const c_char,
    out_error: *mut CaptureError,
) -> i32 {
    // 1. Validate non-null inputs
    if handle.is_null() || content.is_null() || out_json.is_null() {
        set_error(out_error, CaptureErrorCode::NullPointer, "null pointer argument");
        return CaptureErrorCode::NullPointer as i32;
    }

    // 2. Safe conversion (UTF-8 check)
    let content_str = match cstr_to_str(content) {
        Ok(s) => s,
        Err(e) => {
            set_error(out_error, CaptureErrorCode::Utf8Error, &e);
            return CaptureErrorCode::Utf8Error as i32;
        }
    };

    // 3. Check empty content
    if content_str.trim().is_empty() {
        let result = CaptureResultData {
            success: false,
            chunk_ids_json: std::ptr::null(),
            message: alloc_cstr("Empty content provided"),
            chunk_count: 0,
        };
        *out_json = serialize_and_alloc(&result);
        set_error(out_error, CaptureErrorCode::EmptyContent, "empty content");
        return CaptureErrorCode::EmptyContent as i32;
    }

    // 4. Borrow handle (immutable)
    let capture = unsafe { &*handle };

    // 5. Core logic — returns Result<CaptureResultData, CaptureErrorCode>
    match capture.memorize_internal(content_str, tags_json, source, heading_path) {
        Ok(result_data) => {
            // 6. Serialize to JSON (infallible with serde_json)
            let json = serde_json::to_string(&result_data).expect("CaptureResultData always serializable");
            // 7. Allocate in arena, return pointer
            *out_json = capture.arena.alloc_str(&json);
            set_error(out_error, CaptureErrorCode::Ok, "");
            CaptureErrorCode::Ok as i32
        }
        Err(code) => {
            set_error(out_error, code, &code.default_message());
            code as i32
        }
    }
}

// Helper: never panics
fn set_error(out_error: *mut CaptureError, code: CaptureErrorCode, msg: &str) {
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
- **Internal code**: Uses `Result<T, CaptureErrorCode>` everywhere; `unwrap()`/`expect()` only on:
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
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use bumpalo::Bump; // Arena allocator for output strings

// ============================================================================
// Types
// ============================================================================

#[repr(C)]
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct CaptureResultData {
    pub success: bool,
    pub chunk_ids: Vec<String>,      // Serialized to JSON array
    pub message: String,
    pub chunk_count: u32,
}

#[repr(C)]
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct EmbeddingResultData {
    pub embeddings: Vec<Vec<f32>>,   // Serialized to JSON array of arrays
    pub model: String,
    pub dimensions: u32,
    pub token_count: u32,
    pub provider: String,
}

// TextChunkData from chunker-rs (re-exported or shared)
#[repr(C)]
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct TextChunkData {
    pub text: String,
    pub chunk_index: u32,
    pub heading_path: String,
    pub start_char: u32,
    pub end_char: u32,
    pub token_count: u32,
    pub chunk_hash: String,
}

pub struct MemoryCaptureHandle {
    chunker_handle: *mut ChunkerHandle,
    metadata_store_handle: *mut MetadataStoreHandle,
    vector_store_handle: *mut VectorStoreHandle,
    embedding_handle: *mut EmbeddingHandle,
    arena: Bump, // Per-handle arena for output strings
}

// ============================================================================
// Error handling
// ============================================================================

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureErrorCode { /* as above */ }

impl CaptureErrorCode {
    fn default_message(&self) -> &'static str {
        match self {
            CaptureErrorCode::Ok => "success",
            CaptureErrorCode::EmptyContent => "empty content provided",
            CaptureErrorCode::NoChunksGenerated => "no chunks generated from content",
            CaptureErrorCode::EmbeddingError => "embedding generation failed",
            CaptureErrorCode::MetadataStoreError => "metadata store write failed",
            CaptureErrorCode::VectorStoreError => "vector store write failed",
            CaptureErrorCode::ChunkingError => "chunking failed",
            CaptureErrorCode::Utf8Error => "invalid UTF-8",
            CaptureErrorCode::JsonError => "JSON error",
            CaptureErrorCode::NullPointer => "null pointer argument",
            CaptureErrorCode::UninitializedDependency => "dependency handle not initialized",
            CaptureErrorCode::InternalError => "internal error",
        }
    }
}

// ============================================================================
// Core logic (pure Rust, no FFI)
// ============================================================================

impl MemoryCaptureHandle {
    fn memorize_internal(
        &self,
        content: &str,
        tags_json: *const c_char,
        source: *const c_char,
        heading_path: *const c_char,
    ) -> Result<CaptureResultData, CaptureErrorCode> {
        // 1. Parse optional parameters
        let tags: Vec<String> = if tags_json.is_null() {
            Vec::new()
        } else {
            let tags_str = unsafe { CStr::from_ptr(tags_json).to_str().map_err(|_| CaptureErrorCode::JsonError)? };
            serde_json::from_str(tags_str).map_err(|_| CaptureErrorCode::JsonError)?
        };
        let source_str = if source.is_null() { None } else {
            Some(unsafe { CStr::from_ptr(source).to_str().map_err(|_| CaptureErrorCode::Utf8Error)? }.to_string())
        };
        let heading_path_str = if heading_path.is_null() { 
            "Captured Knowledge".to_string() 
        } else {
            unsafe { CStr::from_ptr(heading_path).to_str().map_err(|_| CaptureErrorCode::Utf8Error)? }.to_string()
        };

        // 2. Chunk content using chunker-rs
        let chunks = self.chunk_content_internal(content, &heading_path_str)?;

        if chunks.is_empty() {
            return Err(CaptureErrorCode::NoChunksGenerated);
        }

        // 3. Generate embeddings
        let chunk_texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
        let embedding_result = self.generate_embeddings_internal(&chunk_texts)?;

        // 4. Store in metadata store + vector store
        let chunk_ids = self.store_chunks_internal(&chunks, &embedding_result, &tags, &source_str, &heading_path_str)?;

        // 5. Return result
        Ok(CaptureResultData {
            success: true,
            chunk_ids,
            message: format!("Captured {} chunks", chunks.len()),
            chunk_count: chunks.len() as u32,
        })
    }

    fn chunk_content_internal(&self, content: &str, heading_path: &str) -> Result<Vec<TextChunkData>, CaptureErrorCode> {
        // Delegate to chunker-rs via FFI
        // This would call chunker_chunk_text from chunker-rs
        unimplemented!("Call chunker-rs FFI")
    }

    fn generate_embeddings_internal(&self, texts: &[String]) -> Result<EmbeddingResultData, CaptureErrorCode> {
        // Delegate to embedding_handle via FFI
        unimplemented!("Call embedding FFI")
    }

    fn store_chunks_internal(
        &self,
        chunks: &[TextChunkData],
        embedding_result: &EmbeddingResultData,
        tags: &[String],
        source: &Option<String>,
        heading_path: &str,
    ) -> Result<Vec<String>, CaptureErrorCode> {
        // Generate virtual file path
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        let virtual_path = format!("_captured/{}/{}.md", source.as_deref().unwrap_or("manual"), timestamp);

        // Store in metadata store (via memora-storage FFI)
        // Store in vector store (via vector_store_ffi FFI)
        unimplemented!("Call memora-storage + vector_store_ffi FFI")
    }

    fn memorize_structured_internal(
        &self,
        title: &str,
        content: &str,
        tags_json: *const c_char,
        source: *const c_char,
    ) -> Result<CaptureResultData, CaptureErrorCode> {
        let full_content = format!("# {}\n\n{}", title, content);
        self.memorize_internal(&full_content, tags_json, source, title)
    }

    fn capture_conversation_internal(
        &self,
        messages_json: *const c_char,
        tags_json: *const c_char,
        session_id: *const c_char,
    ) -> Result<CaptureResultData, CaptureErrorCode> {
        // Parse messages JSON
        let messages_str = unsafe { CStr::from_ptr(messages_json).to_str().map_err(|_| CaptureErrorCode::JsonError)? };
        let messages: Vec<serde_json::Value> = serde_json::from_str(messages_str).map_err(|_| CaptureErrorCode::JsonError)?;

        // Format conversation
        let mut formatted = Vec::new();
        for msg in messages {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("unknown");
            let content = msg.get("content").and_then(|v| v.as_str()).unwrap_or("");
            formatted.push(format!("**{}**: {}", role.capitalize(), content));
        }
        let full_content = formatted.join("\n\n---\n\n");
        let source_str = session_id.map_or("conversation".to_string(), |id| format!("conversation:{}", id));

        self.memorize_internal(&full_content, tags_json, Some(source_str), "Conversation")
    }
}

// ============================================================================
// FFI Shims (panic-safe)
// ============================================================================

macro_rules! ffi_fn {
    ($fn_name:ident, $body:expr) => {
        #[no_mangle]
        pub extern "C" fn $fn_name(
            handle: *mut MemoryCaptureHandle,
            arg1: *const c_char,
            arg2: *const c_char,
            arg3: *const c_char,
            arg4: *const c_char,
            out_json: *mut *const c_char,
            out_error: *mut CaptureError,
        ) -> c_int {
            // Panic barrier
            let result = std::panic::catch_unwind(|| $body(handle, arg1, arg2, arg3, arg4, out_json, out_error));
            match result {
                Ok(code) => code,
                Err(_) => {
                    set_error(out_error, CaptureErrorCode::InternalError, "panic in FFI");
                    CaptureErrorCode::InternalError as c_int
                }
            }
        }
    };
}

// ============================================================================
// Python Bindings (PyO3)
// ============================================================================

#[pymodule]
fn memora_memory_capture_ffi(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<PyMemoryCapture>()?;
    m.add_class::<PyCaptureResult>()?;
    m.add_class::<PyEmbeddingProvider>()?;
    Ok(())
}

#[pyclass]
struct PyMemoryCapture {
    handle: *mut MemoryCaptureHandle,
}

#[pymethods]
impl PyMemoryCapture {
    #[new]
    fn new(
        chunker: PyObject,           // PyChunker from chunker-rs
        metadata_store: PyObject,    // PyMetadataStore from memora-storage
        vector_store: PyObject,      // PyVectorStore from vector_store_ffi
        embedding_provider: PyObject, // PyEmbeddingProvider from this crate
    ) -> PyResult<Self> {
        // Extract handles from Python objects
        let chunker_handle = extract_handle(&chunker, "chunker")?;
        let metadata_store_handle = extract_handle(&metadata_store, "metadata_store")?;
        let vector_store_handle = extract_handle(&vector_store, "vector_store")?;
        let embedding_handle = extract_handle(&embedding_provider, "embedding")?;

        let mut handle: *mut MemoryCaptureHandle = std::ptr::null_mut();
        let mut err = CaptureError::default();
        let code = unsafe { 
            memory_capture_new(
                chunker_handle, 
                metadata_store_handle, 
                vector_store_handle, 
                embedding_handle,
                &mut handle, 
                &mut err
            )
        };
        
        if code != 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                unsafe { CStr::from_ptr(err.message).to_string_lossy() }
            ));
        }
        
        Ok(Self { handle })
    }

    fn memorize(&self, content: String, tags: Option<Vec<String>>, source: Option<String>, heading_path: Option<String>) -> PyResult<PyCaptureResult> {
        let tags_json = tags.map(|t| serde_json::to_string(&t).unwrap());
        let tags_cstr = tags_json.map(|s| CString::new(s).unwrap());
        let source_cstr = source.map(|s| CString::new(s).unwrap());
        let heading_cstr = heading_path.map(|s| CString::new(s).unwrap());

        let tags_ptr = tags_cstr.as_ref().map(|c| c.as_ptr()).unwrap_or(std::ptr::null());
        let source_ptr = source_cstr.as_ref().map(|c| c.as_ptr()).unwrap_or(std::ptr::null());
        let heading_ptr = heading_cstr.as_ref().map(|c| c.as_ptr()).unwrap_or(std::ptr::null());

        let mut json_ptr: *const c_char = std::ptr::null();
        let mut err = CaptureError::default();
        
        let code = unsafe { 
            memory_capture_memorize(
                self.handle, 
                CString::new(content)?.as_ptr(), 
                tags_ptr, 
                source_ptr, 
                heading_ptr,
                &mut json_ptr, 
                &mut err
            )
        };
        
        match code {
            0 => {
                let json_str = unsafe { CStr::from_ptr(json_ptr).to_string_lossy() };
                let data: CaptureResultData = serde_json::from_str(&json_str)?;
                unsafe { capture_string_free(json_ptr) };
                Ok(PyCaptureResult { data })
            }
            _ => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                unsafe { CStr::from_ptr(err.message).to_string_lossy() }
            )),
        }
    }

    fn memorize_structured(&self, title: String, content: String, tags: Option<Vec<String>>, source: Option<String>) -> PyResult<PyCaptureResult> {
        // Similar pattern...
        unimplemented!()
    }

    fn capture_conversation(&self, messages: Vec<serde_json::Value>, tags: Option<Vec<String>>, session_id: Option<String>) -> PyResult<PyCaptureResult> {
        // Similar pattern...
        unimplemented!()
    }
}

impl Drop for PyMemoryCapture {
    fn drop(&mut self) {
        unsafe { memory_capture_free(self.handle) };
    }
}

#[pyclass]
struct PyCaptureResult {
    data: CaptureResultData,
}

#[pymethods]
impl PyCaptureResult {
    #[getter] fn success(&self) -> bool { self.data.success }
    #[getter] fn chunk_ids(&self) -> Vec<String> { self.data.chunk_ids.clone() }
    #[getter] fn message(&self) -> String { self.data.message.clone() }
    #[getter] fn chunk_count(&self) -> u32 { self.data.chunk_count }
}
```

---

## 7. Cargo.toml Dependencies

```toml
[package]
name = "memora-memory-capture"
version = "0.1.0"
edition = "2021"
description = "Rust core for MEMORA memory capture (FFI + PyO3)"

[lib]
name = "memora_memory_capture"
crate-type = ["cdylib", "rlib"]  # cdylib for FFI, rlib for PyO3

[dependencies]
# FFI / C API
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
thiserror = "1.0"
bumpalo = "3"  # Arena allocator for FFI strings

# Python bindings
pyo3 = { version = "0.22", features = ["extension-module", "abi3-py38"] }

# Internal dependencies (path deps from workspace)
chunker-rs = { path = "../chunker-rs" }
memora-storage = { path = "../memora-storage" }
vector-store-ffi = { path = "../vector_store_ffi" }
memora-config-rs = { path = "../memora-config-rs" }

# Embedding providers
# One of these (or a trait-based abstraction):
# ollama-rs = "0.12"  # For Ollama provider
# openai-rs = "0.1"   # For OpenAI-compatible provider

# Testing
[dev-dependencies]
tempfile = "3"
serial_test = "3"  # For tests that need isolated DB state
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

### 8.2 Python Integration (memora/memory/capture.py)

```python
# Replace MemoryCapture core with FFI calls; keep CaptureResult dataclass
try:
    from memora_memory_capture_ffi import (
        MemoryCapture as RustMemoryCapture,
        CaptureResult as RustCaptureResult,
        EmbeddingProvider as RustEmbeddingProvider,
        create_ollama_embedding,
        create_openai_embedding,
    )
    _HAS_RUST = True
except ImportError:
    _HAS_RUST = False

class MemoryCapture:
    def __init__(self,
                 metadata_store: Optional[MetadataStore] = None,
                 vector_store: Optional[VectorStore] = None,
                 embedding_provider: Optional[EmbeddingProvider] = None,
                 chunker: Optional[Chunker] = None):
        
        # Store Python fallbacks
        self._metadata_store = metadata_store
        self._vector_store = vector_store
        self._embedding_provider = embedding_provider
        self._chunker = chunker
        
        # Initialize Rust backend if available and all deps are local (no MCP injection)
        self._rust_capture = None
        if _HAS_RUST and not embedding_provider and not metadata_store and not vector_store and not chunker:
            # All deps are default → can use fully Rust backend
            self._rust_capture = RustMemoryCapture(
                chunker=chunker or Chunker(),
                metadata_store=metadata_store or MetadataStore(),
                vector_store=vector_store or VectorStore(),
                embedding_provider=embedding_provider or get_default_provider(),
            )

    def memorize(self, content: str, tags: Optional[List[str]] = None,
                 source: Optional[str] = None,
                 heading_path: str = "Captured Knowledge") -> CaptureResult:
        
        if self._rust_capture:
            rust_result = self._rust_capture.memorize(content, tags, source, heading_path)
            return CaptureResult(
                success=rust_result.success,
                chunk_ids=list(rust_result.chunk_ids),
                message=rust_result.message,
                chunk_count=rust_result.chunk_count,
            )
        
        # Fallback to pure Python implementation
        return self._memorize_python(content, tags, source, heading_path)
    
    def _memorize_python(self, content: str, tags: Optional[List[str]] = None,
                         source: Optional[str] = None,
                         heading_path: str = "Captured Knowledge") -> CaptureResult:
        # ... existing pure Python implementation ...
        pass
```

---

## 9. Testing Strategy

| Test Layer | Tool | Scope |
|------------|------|-------|
| Unit (Rust) | `cargo test` | `memorize_internal`, `chunk_content_internal`, `store_chunks_internal`, embedding providers |
| FFI Contract | `cbindgen` + custom test harness | Null pointers, error codes, memory lifetimes, string ownership |
| Integration (Python) | `pytest` | `MemoryCapture` via PyO3 bindings, parity with pure-Python implementation |
| Property | `proptest` | Round-trip: Python → FFI → Python preserves all fields |
| Shadow | `rust-anything shadow` | Compare Rust output vs Python output on real inputs |

---

## 10. Security Considerations

1. **Path Traversal**: Virtual paths generated internally (`_captured/...`) — no user-controlled filesystem paths.
2. **UTF-8 Validation**: All C strings validated via `CStr::from_ptr` + `to_str()` before use.
3. **No Arbitrary Code Execution**: No `eval`, no dynamic imports, no shell commands.
4. **Resource Limits**: Arena allocator bounds total FFI string memory per handle.
5. **No Panics Across FFI**: Catch-unwind barrier on every `extern "C"` function.
6. **SQL Injection**: Not applicable — uses parameterized queries in `memora-storage`.
7. **Embedding Provider Secrets**: API keys handled in Python config, passed to Rust provider init only (not in FFI calls).

---

## 11. Migration Checklist

- [ ] Create `memora-memory-capture` crate with FFI + PyO3
- [ ] Implement `CaptureResultData`, `MemoryCaptureHandle`, `EmbeddingHandle`, error types
- [ ] Port `memorize`, `memorize_structured`, `capture_conversation`, `_chunk_content` to pure Rust
- [ ] Integrate with `chunker-rs` for chunking
- [ ] Integrate with `memora-storage` for metadata store operations
- [ ] Integrate with `vector_store_ffi` for vector store operations
- [ ] Implement embedding provider trait + Ollama/OpenAI implementations
- [ ] Write FFI shims with panic barriers
- [ ] Write PyO3 bindings (`PyMemoryCapture`, `PyCaptureResult`, `PyEmbeddingProvider`)
- [ ] Generate C header with `cbindgen`
- [ ] Add `maturin` config for wheel building
- [ ] Update Python `MemoryCapture` to use Rust backend when available
- [ ] Run parity tests (Python vs Rust output identical)
- [ ] Benchmark: target 2-5x speedup on `memorize` batch operations

---

## 12. What Was Skipped / Risks

| Item | Reason | Risk |
|------|--------|------|
| `CaptureResult` dataclass ported to Rust | Simple data carrier; Python keeps it | Low — JSON round-trip is lossless |
| `MemoryCapture.__init__` dependency injection | Complex (config, optional deps, MCP) | Python keeps constructor; Rust receives pre-initialized handles |
| `EmbeddingProvider` ABC | Multiple implementations (Ollama, OpenAI, local) | Port as trait + concrete impls in Rust; Python selects at init |
| Auto-config from `memora.config` | Pydantic, complex, env-dependent | Python resolves config, passes params to Rust |
| `get_default_provider()` | Depends on config/environment | Python calls it, passes provider to Rust |

**Primary risk**: Embedding provider parity (Ollama vs OpenAI vs local). Mitigate with trait-based abstraction and property tests against each Python provider's output.

---

## 13. rust-anything.json for This Unit

```json
{
  "schema": "rust-anything/bridge@1",
  "root": "C:\\Users\\sa595\\Desktop\\MEMORA",
  "unit": "memora/memory/capture.py",
  "language": "python",
  "kind": "pyo3",
  "crate_name": "memora-memory-capture",
  "exports": [
    {
      "name": "MemoryCapture.memorize",
      "file": "memora/memory/capture.py",
      "line": 52,
      "params": [
        { "name": "self", "ts_type": "MemoryCapture", "optional": false, "rest": false },
        { "name": "content", "ts_type": "string", "optional": false, "rest": false },
        { "name": "tags", "ts_type": "string[] | undefined", "optional": true, "rest": false, "default": "None" },
        { "name": "source", "ts_type": "string | undefined", "optional": true, "rest": false, "default": "None" },
        { "name": "heading_path", "ts_type": "string", "optional": false, "rest": false, "default": "\"Captured Knowledge\"" }
      ],
      "returns": "CaptureResult",
      "is_async": false,
      "is_generator": false,
      "type_params": [],
      "uses_instanceof": false
    },
    {
      "name": "MemoryCapture.memorize_structured",
      "file": "memora/memory/capture.py",
      "line": 183,
      "params": [
        { "name": "self", "ts_type": "MemoryCapture", "optional": false, "rest": false },
        { "name": "title", "ts_type": "string", "optional": false, "rest": false },
        { "name": "content", "ts_type": "string", "optional": false, "rest": false },
        { "name": "tags", "ts_type": "string[] | undefined", "optional": true, "rest": false, "default": "None" },
        { "name": "source", "ts_type": "string | undefined", "optional": true, "rest": false, "default": "None" }
      ],
      "returns": "CaptureResult",
      "is_async": false,
      "is_generator": false,
      "type_params": [],
      "uses_instanceof": false
    },
    {
      "name": "MemoryCapture.capture_conversation",
      "file": "memora/memory/capture.py",
      "line": 201,
      "params": [
        { "name": "self", "ts_type": "MemoryCapture", "optional": false, "rest": false },
        { "name": "messages", "ts_type": "{role: string, content: string}[]", "optional": false, "rest": false },
        { "name": "tags", "ts_type": "string[] | undefined", "optional": true, "rest": false, "default": "None" },
        { "name": "session_id", "ts_type": "string | undefined", "optional": true, "rest": false, "default": "None" }
      ],
      "returns": "CaptureResult",
      "is_async": false,
      "is_generator": false,
      "type_params": [],
      "uses_instanceof": false
    }
  ],
  "classes": [],
  "js_only": [
    {
      "name": "CaptureResult",
      "file": "memora/memory/capture.py",
      "line": 21,
      "reason": "class: decorated with `@dataclass`, public class attribute `chunk_count`, public class attribute `chunk_ids`, public class attribute `message`, public class attribute `success`"
    },
    {
      "name": "MemoryCapture",
      "file": "memora/memory/capture.py",
      "line": 30,
      "reason": "class: public attribute `chunker`, public attribute `config`, public attribute `embedding_provider`, public attribute `metadata_store`, public attribute `vector_store`"
    }
  ]
}
```