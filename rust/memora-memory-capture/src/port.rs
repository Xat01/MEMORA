//! The Rust port of `memora/memory/capture.py`.
//!
//! Replace each `unimplemented!` with the port of the source function. Return `Err` where
//! the source throws or raises: the caller gets an error there too. After changing a
//! signature, run `rust-anything refresh` to regenerate the bindings. `rust-anything diff` checks
//! behavior against what the source recorded.

#![forbid(unsafe_code)]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{ffi_fn, error::{CaptureError, CaptureErrorCode, set_error, cstr_to_str, cstr_to_opt_string, cstr_to_json, cstr_to_opt_json, clear_arena}};

// ============================================================================
// Types
// ============================================================================

/// Serializable CaptureResult data (matches Python CaptureResult fields 1:1).
#[repr(C)]
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct CaptureResultData {
    pub success: bool,
    pub chunk_ids: Vec<String>,
    pub message: String,
    pub chunk_count: u32,
}

/// Serializable EmbeddingResult data.
#[repr(C)]
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct EmbeddingResultData {
    pub embeddings: Vec<Vec<f32>>,
    pub model: String,
    pub dimensions: u32,
    pub token_count: u32,
    pub provider: String,
}

/// TextChunk data (from chunker-rs).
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

/// Opaque handle to a MemoryCaptureCore instance.
/// Managed by Rust; Python holds a `*mut MemoryCaptureHandle` via PyCapsule.
pub struct MemoryCaptureHandle {
    chunker_handle: *mut ChunkerHandle,
    metadata_store_handle: *mut MetadataStoreHandle,
    vector_store_handle: *mut VectorStoreHandle,
    embedding_handle: *mut EmbeddingHandle,
}

/// Opaque handle to a Chunker (from chunker-rs).
pub struct ChunkerHandle {
    inner: chunker_rs::Chunker,
}

/// Opaque handle to a MetadataStore (from memora-storage).
pub struct MetadataStoreHandle {
    inner: memora_storage::MetadataStore,
}

/// Opaque handle to a VectorStore (from vector_store_ffi).
pub struct VectorStoreHandle {
    inner: vector_store_ffi::VectorStore,
}

/// Opaque handle to an EmbeddingProvider.
pub struct EmbeddingHandle {
    inner: Box<dyn EmbeddingProvider + Send + Sync>,
}

// ============================================================================
// Embedding Provider Trait
// ============================================================================

/// Trait for embedding providers (port of Python's EmbeddingProvider ABC).
pub trait EmbeddingProvider: Send + Sync {
    fn provider_name(&self) -> &str;
    fn model_name(&self) -> &str;
    fn dimensions(&self) -> u32;
    fn generate_embeddings(&self, texts: &[String]) -> Result<EmbeddingResultData, CaptureErrorCode>;
    fn get_model_info(&self) -> Value;
    fn health_check(&self) -> bool;
}

// ============================================================================
// Helper: Serialize result to JSON and allocate in arena
// ============================================================================

fn serialize_and_alloc<T: Serialize>(value: &T) -> *const c_char {
    let json = serde_json::to_string(value).expect("Serialization should never fail for our types");
    crate::error::alloc_cstr(&json)
}

// ============================================================================
// Core Logic (pure Rust, no FFI)
// ============================================================================

impl MemoryCaptureHandle {
    /// Internal implementation of memorize.
    fn memorize_internal(
        &self,
        content: &str,
        tags: Option<Vec<String>>,
        source: Option<String>,
        heading_path: String,
    ) -> Result<CaptureResultData, CaptureErrorCode> {
        if content.trim().is_empty() {
            return Err(CaptureErrorCode::EmptyContent);
        }

        // 1. Chunk content using chunker-rs
        let chunks = self.chunk_content_internal(content, &heading_path)?;

        if chunks.is_empty() {
            return Err(CaptureErrorCode::NoChunksGenerated);
        }

        // 2. Generate embeddings
        let chunk_texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
        let embedding_result = self.generate_embeddings_internal(&chunk_texts)?;

        // 3. Store in metadata store + vector store
        let chunk_ids = self.store_chunks_internal(&chunks, &embedding_result, tags.as_deref().unwrap_or(&[]), &source, &heading_path)?;

        // 4. Return result
        Ok(CaptureResultData {
            success: true,
            chunk_ids,
            message: format!("Captured {} chunks", chunks.len()),
            chunk_count: chunks.len() as u32,
        })
    }

    /// Chunk content using chunker-rs.
    fn chunk_content_internal(&self, content: &str, heading_path: &str) -> Result<Vec<TextChunkData>, CaptureErrorCode> {
        // Validate chunker handle
        let chunker = unsafe { self.chunker_handle.as_ref() }
            .ok_or(CaptureErrorCode::UninitializedDependency)?;

        // Call chunker-rs FFI (placeholder - actual implementation depends on chunker-rs API)
        // For now, we use the chunker directly since it's a path dep
        let chunks = chunker.inner.chunk_text(content, "_captured");

        // Update heading_path for all chunks
        let mut result = Vec::new();
        for (i, chunk) in chunks.into_iter().enumerate() {
            result.push(TextChunkData {
                text: chunk.text,
                chunk_index: i as u32,
                heading_path: heading_path.to_string(),
                start_char: chunk.start_char as u32,
                end_char: chunk.end_char as u32,
                token_count: chunk.token_count as u32,
                chunk_hash: chunk.chunk_hash,
            });
        }

        Ok(result)
    }

    /// Generate embeddings using the embedding provider.
    fn generate_embeddings_internal(&self, texts: &[String]) -> Result<EmbeddingResultData, CaptureErrorCode> {
        let embedding = unsafe { self.embedding_handle.as_ref() }
            .ok_or(CaptureErrorCode::UninitializedDependency)?;

        embedding.inner.generate_embeddings(texts)
    }

    /// Store chunks in metadata store and vector store.
    fn store_chunks_internal(
        &self,
        chunks: &[TextChunkData],
        embedding_result: &EmbeddingResultData,
        tags: &[String],
        source: &Option<String>,
        heading_path: &str,
    ) -> Result<Vec<String>, CaptureErrorCode> {
        use std::time::{SystemTime, UNIX_EPOCH};

        // Generate virtual file path
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        let virtual_path = format!("_captured/{}/{}.md", source.as_deref().unwrap_or("manual"), timestamp);

        let metadata_store = unsafe { self.metadata_store_handle.as_ref() }
            .ok_or(CaptureErrorCode::UninitializedDependency)?;

        let vector_store = unsafe { self.vector_store_handle.as_ref() }
            .ok_or(CaptureErrorCode::UninitializedDependency)?;

        // Prepare chunk records for metadata store
        let mut chunk_records = Vec::new();
        let mut vector_ids = Vec::new();
        let mut embeddings = Vec::new();
        let mut metadatas = Vec::new();
        let mut documents = Vec::new();

        let tag_str = tags.join(",");

        for (i, chunk) in chunks.iter().enumerate() {
            let vector_id = format!("{}:{}", virtual_path, i);
            vector_ids.push(vector_id.clone());

            // Metadata store record
            chunk_records.push(memora_storage::ChunkRecord {
                id: vector_id.clone(),
                file_path: virtual_path.clone(),
                chunk_index: i as i64,
                heading_path: heading_path.to_string(),
                start_char: chunk.start_char as i64,
                end_char: chunk.end_char as i64,
                token_count: chunk.token_count as i64,
                chunk_hash: chunk.chunk_hash.clone(),
                vector_id: vector_id.clone(),
                created_at: timestamp as i64,
            });

            // Vector store data
            embeddings.push(embedding_result.embeddings[i].clone());
            metadatas.push(serde_json::json!({
                "file_path": virtual_path,
                "chunk_index": i,
                "heading_path": heading_path,
                "token_count": chunk.token_count,
                "tags": tag_str,
                "source": source.as_deref().unwrap_or("manual"),
                "captured_at": timestamp,
            }));
            documents.push(chunk.text.clone());
        }

        // Batch upsert to metadata store
        metadata_store.inner.batch_upsert_chunks(&chunk_records)
            .map_err(|_| CaptureErrorCode::MetadataStoreError)?;

        // Upsert FTS entries
        let fts_entries: Vec<_> = chunk_records.iter().zip(chunks.iter())
            .map(|(cr, chunk)| (cr.id.clone(), chunk.text.clone(), heading_path.to_string(), virtual_path.clone()))
            .collect();
        metadata_store.inner.batch_upsert_fts(&fts_entries)
            .map_err(|_| CaptureErrorCode::MetadataStoreError)?;

        // Add to vector store
        vector_store.inner.add(&vector_ids, &embeddings, &metadatas, &documents)
            .map_err(|_| CaptureErrorCode::VectorStoreError)?;

        // Update file record
        let file_record = memora_storage::FileRecord {
            path: virtual_path.clone(),
            mtime: timestamp as i64,
            size: chunks.iter().map(|c| c.text.len()).sum::<usize>() as i64,
            frontmatter_hash: memora_storage::compute_hash(&serde_json::json!({"tags": tags, "source": source}).to_string()),
            content_hash: memora_storage::compute_hash(&chunks.iter().map(|c| c.text.as_str()).collect::<Vec<_>>().join("")),
            indexed_at: timestamp as i64,
            status: "indexed".to_string(),
        };
        metadata_store.inner.upsert_file(&file_record)
            .map_err(|_| CaptureErrorCode::MetadataStoreError)?;

        Ok(vector_ids)
    }

    /// Structured memorize: wraps content as "# {title}\n\n{content}".
    fn memorize_structured_internal(
        &self,
        title: &str,
        content: &str,
        tags: Option<Vec<String>>,
        source: Option<String>,
    ) -> Result<CaptureResultData, CaptureErrorCode> {
        let full_content = format!("# {}\n\n{}", title, content);
        self.memorize_internal(&full_content, tags, source, title.to_string())
    }

    /// Capture conversation: format messages and memorize.
    fn capture_conversation_internal(
        &self,
        messages: Vec<serde_json::Value>,
        tags: Option<Vec<String>>,
        session_id: Option<String>,
    ) -> Result<CaptureResultData, CaptureErrorCode> {
        let mut formatted = Vec::new();
        for msg in messages {
            let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("unknown");
            let content = msg.get("content").and_then(|v| v.as_str()).unwrap_or("");
            formatted.push(format!("**{}**: {}", role.to_uppercase(), content));
        }
        let full_content = formatted.join("\n\n---\n\n");
        let source_str = session_id.map_or("conversation".to_string(), |id| format!("conversation:{}", id));

        self.memorize_internal(&full_content, tags, Some(source_str), "Conversation".to_string())
    }
}

// ============================================================================
// FFI Shims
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
) -> i32 {
    clear_arena();

    // Validate all handles are non-null
    if chunker_handle.is_null() || metadata_store_handle.is_null() ||
       vector_store_handle.is_null() || embedding_handle.is_null() || out_handle.is_null() {
        set_error(out_error, CaptureErrorCode::NullPointer, "null pointer argument");
        return CaptureErrorCode::NullPointer as i32;
    }

    let handle = Box::new(MemoryCaptureHandle {
        chunker_handle,
        metadata_store_handle,
        vector_store_handle,
        embedding_handle,
    });

    unsafe {
        *out_handle = Box::into_raw(handle);
    }

    set_error(out_error, CaptureErrorCode::Ok, "");
    CaptureErrorCode::Ok as i32
}

/// Destroy a MemoryCaptureCore and free all associated memory.
#[no_mangle]
pub extern "C" fn memory_capture_free(handle: *mut MemoryCaptureHandle) {
    if !handle.is_null() {
        unsafe { drop(Box::from_raw(handle)); }
    }
}

/// Capture knowledge into memory (main entry point).
/// Returns JSON-serialized CaptureResultData via `out_result_json` (caller must free with `capture_string_free`).
/// Returns 0 on success, error code on failure.
#[no_mangle]
pub extern "C" fn memory_capture_memorize(
    handle: *mut MemoryCaptureHandle,
    content: *const c_char,
    tags_json: *const c_char,
    source: *const c_char,
    heading_path: *const c_char,
    out_result_json: *mut *const c_char,
    out_error: *mut CaptureError,
) -> i32 {
    clear_arena();

    // Validate
    if handle.is_null() || content.is_null() || out_result_json.is_null() {
        set_error(out_error, CaptureErrorCode::NullPointer, "null pointer argument");
        return CaptureErrorCode::NullPointer as i32;
    }

    // Convert inputs
    let content_str = match cstr_to_str(content) {
        Ok(s) => s,
        Err(e) => {
            set_error(out_error, e, e.default_message());
            return e as i32;
        }
    };

    let tags: Option<Vec<String>> = match cstr_to_opt_json(tags_json) {
        Ok(t) => t,
        Err(e) => {
            set_error(out_error, e, e.default_message());
            return e as i32;
        }
    };

    let source_str: Option<String> = match cstr_to_opt_string(source) {
        Ok(s) => s,
        Err(e) => {
            set_error(out_error, e, e.default_message());
            return e as i32;
        }
    };

    let heading_path_str: String = match cstr_to_opt_string(heading_path) {
        Ok(Some(s)) => s,
        Ok(None) => "Captured Knowledge".to_string(),
        Err(e) => {
            set_error(out_error, e, e.default_message());
            return e as i32;
        }
    };

    // Borrow handle and execute
    let capture = unsafe { &*handle };
    match capture.memorize_internal(content_str, tags, source_str, heading_path_str) {
        Ok(result) => {
            unsafe { *out_result_json = serialize_and_alloc(&result); }
            set_error(out_error, CaptureErrorCode::Ok, "");
            CaptureErrorCode::Ok as i32
        }
        Err(code) => {
            set_error(out_error, code, code.default_message());
            code as i32
        }
    }
}

/// Capture structured knowledge with title.
#[no_mangle]
pub extern "C" fn memory_capture_memorize_structured(
    handle: *mut MemoryCaptureHandle,
    title: *const c_char,
    content: *const c_char,
    tags_json: *const c_char,
    source: *const c_char,
    out_result_json: *mut *const c_char,
    out_error: *mut CaptureError,
) -> i32 {
    clear_arena();

    if handle.is_null() || title.is_null() || content.is_null() || out_result_json.is_null() {
        set_error(out_error, CaptureErrorCode::NullPointer, "null pointer argument");
        return CaptureErrorCode::NullPointer as i32;
    }

    let title_str = match cstr_to_str(title) {
        Ok(s) => s,
        Err(e) => { set_error(out_error, e, e.default_message()); return e as i32; }
    };

    let content_str = match cstr_to_str(content) {
        Ok(s) => s,
        Err(e) => { set_error(out_error, e, e.default_message()); return e as i32; }
    };

    let tags: Option<Vec<String>> = match cstr_to_opt_json(tags_json) {
        Ok(t) => t,
        Err(e) => { set_error(out_error, e, e.default_message()); return e as i32; }
    };

    let source_str: Option<String> = match cstr_to_opt_string(source) {
        Ok(s) => s,
        Err(e) => { set_error(out_error, e, e.default_message()); return e as i32; }
    };

    let capture = unsafe { &*handle };
    match capture.memorize_structured_internal(title_str, content_str, tags, source_str) {
        Ok(result) => {
            unsafe { *out_result_json = serialize_and_alloc(&result); }
            set_error(out_error, CaptureErrorCode::Ok, "");
            CaptureErrorCode::Ok as i32
        }
        Err(code) => {
            set_error(out_error, code, code.default_message());
            code as i32
        }
    }
}

/// Capture a conversation (list of role/content messages).
/// `messages_json`: JSON array of objects `[{"role": "user|assistant", "content": "..."}, ...]`
#[no_mangle]
pub extern "C" fn memory_capture_capture_conversation(
    handle: *mut MemoryCaptureHandle,
    messages_json: *const c_char,
    tags_json: *const c_char,
    session_id: *const c_char,
    out_result_json: *mut *const c_char,
    out_error: *mut CaptureError,
) -> i32 {
    clear_arena();

    if handle.is_null() || messages_json.is_null() || out_result_json.is_null() {
        set_error(out_error, CaptureErrorCode::NullPointer, "null pointer argument");
        return CaptureErrorCode::NullPointer as i32;
    }

    let messages: Vec<Value> = match cstr_to_json(messages_json) {
        Ok(m) => m,
        Err(e) => { set_error(out_error, e, e.default_message()); return e as i32; }
    };

    let tags: Option<Vec<String>> = match cstr_to_opt_json(tags_json) {
        Ok(t) => t,
        Err(e) => { set_error(out_error, e, e.default_message()); return e as i32; }
    };

    let session_id_str: Option<String> = match cstr_to_opt_string(session_id) {
        Ok(s) => s,
        Err(e) => { set_error(out_error, e, e.default_message()); return e as i32; }
    };

    let capture = unsafe { &*handle };
    match capture.capture_conversation_internal(messages, tags, session_id_str) {
        Ok(result) => {
            unsafe { *out_result_json = serialize_and_alloc(&result); }
            set_error(out_error, CaptureErrorCode::Ok, "");
            CaptureErrorCode::Ok as i32
        }
        Err(code) => {
            set_error(out_error, code, code.default_message());
            code as i32
        }
    }
}

/// Chunk content only (no embedding/storage) — for testing/debugging.
/// Returns JSON array of TextChunkData via `out_chunks_json`.
#[no_mangle]
pub extern "C" fn memory_capture_chunk_content(
    handle: *mut MemoryCaptureHandle,
    content: *const c_char,
    heading_path: *const c_char,
    out_chunks_json: *mut *const c_char,
    out_error: *mut CaptureError,
) -> i32 {
    clear_arena();

    if handle.is_null() || content.is_null() || out_chunks_json.is_null() {
        set_error(out_error, CaptureErrorCode::NullPointer, "null pointer argument");
        return CaptureErrorCode::NullPointer as i32;
    }

    let content_str = match cstr_to_str(content) {
        Ok(s) => s,
        Err(e) => { set_error(out_error, e, e.default_message()); return e as i32; }
    };

    let heading_path_str: String = match cstr_to_opt_string(heading_path) {
        Ok(Some(s)) => s,
        Ok(None) => "Captured Knowledge".to_string(),
        Err(e) => { set_error(out_error, e, e.default_message()); return e as i32; }
    };

    let capture = unsafe { &*handle };
    match capture.chunk_content_internal(content_str, &heading_path_str) {
        Ok(chunks) => {
            unsafe { *out_chunks_json = serialize_and_alloc(&chunks); }
            set_error(out_error, CaptureErrorCode::Ok, "");
            CaptureErrorCode::Ok as i32
        }
        Err(code) => {
            set_error(out_error, code, code.default_message());
            code as i32
        }
    }
}