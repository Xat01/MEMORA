//! C-compatible FFI for memora.storage.vector_store
//!
//! Provides C-callable functions for ChromaDB-based vector storage.
//! All functions use Result-based error handling (no panics across FFI boundary).
//!
//! Uses chromadb v0.5.0 which connects to a remote ChromaDB HTTP server.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use chromadb::v1::client::{ChromaClient, ChromaClientOptions};
use chromadb::v1::collection::{
    ChromaCollection, CollectionEntries, GetOptions, GetResult, QueryOptions, QueryResult,
};
// use serde::{Deserialize, Serialize}; // Not directly used in lib.rs
use serde_json::{Value, Map};
use thiserror::Error;

/// Opaque handle for VectorStore instance
pub type VectorStoreHandle = *mut c_void;

/// Opaque handle for QueryResults
pub type QueryResultsHandle = *mut c_void;

/// Error codes for FFI
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorStoreErrorCode {
    Success = 0,
    InvalidArgument = 1,
    NotInitialized = 2,
    ChromaDbError = 3,
    SerializationError = 4,
    OutOfMemory = 5,
    InvalidHandle = 6,
    CollectionNotFound = 7,
    InvalidUtf8 = 8,
}

impl From<VectorStoreError> for VectorStoreErrorCode {
    fn from(err: VectorStoreError) -> Self {
        match err {
            VectorStoreError::InvalidArgument(_) => VectorStoreErrorCode::InvalidArgument,
            VectorStoreError::NotInitialized => VectorStoreErrorCode::NotInitialized,
            VectorStoreError::ChromaDb(_) => VectorStoreErrorCode::ChromaDbError,
            VectorStoreError::Serialization(_) => VectorStoreErrorCode::SerializationError,
            VectorStoreError::OutOfMemory => VectorStoreErrorCode::OutOfMemory,
            VectorStoreError::InvalidHandle => VectorStoreErrorCode::InvalidHandle,
            VectorStoreError::CollectionNotFound(_) => VectorStoreErrorCode::CollectionNotFound,
            VectorStoreError::InvalidUtf8(_) => VectorStoreErrorCode::InvalidUtf8,
        }
    }
}

impl From<&VectorStoreError> for VectorStoreErrorCode {
    fn from(err: &VectorStoreError) -> Self {
        match err {
            VectorStoreError::InvalidArgument(_) => VectorStoreErrorCode::InvalidArgument,
            VectorStoreError::NotInitialized => VectorStoreErrorCode::NotInitialized,
            VectorStoreError::ChromaDb(_) => VectorStoreErrorCode::ChromaDbError,
            VectorStoreError::Serialization(_) => VectorStoreErrorCode::SerializationError,
            VectorStoreError::OutOfMemory => VectorStoreErrorCode::OutOfMemory,
            VectorStoreError::InvalidHandle => VectorStoreErrorCode::InvalidHandle,
            VectorStoreError::CollectionNotFound(_) => VectorStoreErrorCode::CollectionNotFound,
            VectorStoreError::InvalidUtf8(_) => VectorStoreErrorCode::InvalidUtf8,
        }
    }
}

/// Internal error type
#[derive(Error, Debug)]
pub enum VectorStoreError {
    #[error("Invalid argument: {0}")]
    InvalidArgument(String),
    #[error("Store not initialized")]
    NotInitialized,
    #[error("ChromaDB error: {0}")]
    ChromaDb(String),
    #[error("Serialization error: {0}")]
    Serialization(String),
    #[error("Out of memory")]
    OutOfMemory,
    #[error("Invalid handle")]
    InvalidHandle,
    #[error("Collection not found: {0}")]
    CollectionNotFound(String),
    #[error("Invalid UTF-8: {0}")]
    InvalidUtf8(String),
}

/// Result type for FFI functions
#[repr(C)]
pub struct VectorStoreResult {
    pub code: VectorStoreErrorCode,
    pub message: *mut c_char, // Null on success, allocated error message on failure
}

/// Configuration for creating a VectorStore
#[repr(C)]
pub struct VectorStoreConfig {
    pub chroma_url: *const c_char,       // Required: ChromaDB server URL (e.g., "http://localhost:8000")
    pub collection_name: *const c_char,  // Optional: collection name (default: "memora_vault")
    pub embedding_model: *const c_char,  // Optional: embedding model name (default: "nomic-embed-text")
    pub embedding_dimensions: c_int,     // Optional: embedding dimensions (default: 768)
}

/// Query parameters
#[repr(C)]
pub struct QueryParams {
    pub query_embeddings: *const *const f64,  // Array of pointers to embedding arrays
    pub embedding_lengths: *const usize,       // Length of each embedding array
    pub num_queries: usize,                    // Number of query embeddings
    pub k: c_int,                              // Number of results to return
    pub where_filter: *const c_char,           // JSON string for metadata filter (optional)
    pub where_document_filter: *const c_char,  // JSON string for document filter (optional)
}

/// Collection info
#[repr(C)]
pub struct CollectionInfo {
    pub name: *mut c_char,
    pub count: usize,
    pub embedding_model: *mut c_char,
    pub embedding_dimensions: *mut c_char,
    pub description: *mut c_char,
}

/// Global store registry (thread-safe)
static STORE_REGISTRY: OnceLock<Mutex<Vec<Option<Arc<VectorStoreInner>>>>> = OnceLock::new();

/// Inner VectorStore implementation
struct VectorStoreInner {
    client: ChromaClient,
    collection: ChromaCollection,
    collection_name: String,
    chroma_url: String,
    embedding_model: String,
    embedding_dimensions: usize,
}

impl VectorStoreInner {
    fn new(config: &VectorStoreConfig) -> Result<Self, VectorStoreError> {
        let chroma_url = unsafe { cstr_to_string(config.chroma_url)? };
        let collection_name = if config.collection_name.is_null() {
            "memora_vault".to_string()
        } else {
            unsafe { cstr_to_string(config.collection_name)? }
        };
        let embedding_model = if config.embedding_model.is_null() {
            "nomic-embed-text".to_string()
        } else {
            unsafe { cstr_to_string(config.embedding_model)? }
        };
        let embedding_dimensions = if config.embedding_dimensions <= 0 {
            768
        } else {
            config.embedding_dimensions as usize
        };

        let client_options = ChromaClientOptions {
            url: chroma_url.clone(),
            auth: Default::default(),
        };
        let client = ChromaClient::new(client_options);

        let metadata = Some(serde_json::json!({
            "description": "MEMORA vault embeddings",
            "embedding_model": embedding_model,
            "embedding_dimensions": embedding_dimensions.to_string(),
        }).as_object().unwrap().clone());

        let collection = client.get_or_create_collection(&collection_name, metadata)
            .map_err(|e| VectorStoreError::ChromaDb(e.to_string()))?;

        Ok(Self {
            client,
            collection,
            collection_name,
            chroma_url,
            embedding_model,
            embedding_dimensions,
        })
    }
}

/// Convert C string to Rust String
unsafe fn cstr_to_string(ptr: *const c_char) -> Result<String, VectorStoreError> {
    if ptr.is_null() {
        return Err(VectorStoreError::InvalidArgument("Null pointer".to_string()));
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(|s| s.to_string())
        .map_err(|e| VectorStoreError::InvalidUtf8(e.to_string()))
}

/// Convert Rust String to allocated C string
fn string_to_cstr(s: String) -> *mut c_char {
    match CString::new(s) {
        Ok(cstr) => cstr.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

/// Allocate and set error message in result
fn set_error_result(result: &mut VectorStoreResult, code: VectorStoreErrorCode, msg: String) {
    result.code = code;
    result.message = string_to_cstr(msg);
}

/// Clear result to success
fn clear_result(result: &mut VectorStoreResult) {
    result.code = VectorStoreErrorCode::Success;
    result.message = ptr::null_mut();
}

/// Get registry, initializing if needed
fn get_registry() -> &'static Mutex<Vec<Option<Arc<VectorStoreInner>>>> {
    STORE_REGISTRY.get_or_init(|| Mutex::new(Vec::new()))
}

/// Register a new store and return handle
fn register_store(store: Arc<VectorStoreInner>) -> VectorStoreHandle {
    let mut registry = get_registry().lock().unwrap();
    let handle = registry.len();
    registry.push(Some(store));
    handle as VectorStoreHandle
}

/// Get store by handle
fn get_store(handle: VectorStoreHandle) -> Result<Arc<VectorStoreInner>, VectorStoreError> {
    if handle.is_null() {
        return Err(VectorStoreError::InvalidHandle);
    }
    let idx = handle as usize;
    let registry = get_registry().lock().unwrap();
    registry.get(idx)
        .and_then(|opt| opt.as_ref())
        .cloned()
        .ok_or(VectorStoreError::InvalidHandle)
}

/// Remove store from registry
fn unregister_store(handle: VectorStoreHandle) -> Result<(), VectorStoreError> {
    if handle.is_null() {
        return Err(VectorStoreError::InvalidHandle);
    }
    let idx = handle as usize;
    let mut registry = get_registry().lock().unwrap();
    if idx >= registry.len() || registry[idx].is_none() {
        return Err(VectorStoreError::InvalidHandle);
    }
    registry[idx] = None;
    Ok(())
}

/// Convert f64 array to f32 Vec (chromadb uses f32)
fn convert_embeddings(embeddings: &[*const f64], lengths: &[usize]) -> Result<Vec<Vec<f32>>, VectorStoreError> {
    let mut result = Vec::with_capacity(embeddings.len());
    for (emb_ptr, &len) in embeddings.iter().zip(lengths.iter()) {
        if emb_ptr.is_null() {
            return Err(VectorStoreError::InvalidArgument("Null embedding pointer".to_string()));
        }
        let slice = unsafe { std::slice::from_raw_parts(*emb_ptr, len) };
        let f32_vec: Vec<f32> = slice.iter().map(|&x| x as f32).collect();
        result.push(f32_vec);
    }
    Ok(result)
}

// ============================================================================
// FFI Functions
// ============================================================================

/// Create a new VectorStore instance
///
/// # Safety
/// - `config` must be a valid pointer to VectorStoreConfig
/// - `result` must be a valid pointer to VectorStoreResult
/// - Caller must call `vector_store_free` on returned handle
#[no_mangle]
pub unsafe extern "C" fn vector_store_create(
    config: *const VectorStoreConfig,
    result: *mut VectorStoreResult,
) -> VectorStoreHandle {
    let result = &mut *result;
    clear_result(result);

    if config.is_null() {
        set_error_result(result, VectorStoreErrorCode::InvalidArgument, "Config is null".to_string());
        return ptr::null_mut();
    }

    let config_ref = &*config;
    match VectorStoreInner::new(config_ref) {
        Ok(store) => {
            let handle = register_store(Arc::new(store));
            handle
        }
        Err(e) => {
            let msg = e.to_string();
            let code = (&e).into();
            set_error_result(result, code, msg);
            ptr::null_mut()
        }
    }
}

/// Free a VectorStore instance
///
/// # Safety
/// - `handle` must be a valid handle returned by `vector_store_create`
/// - After calling, handle is invalid and must not be used again
#[no_mangle]
pub unsafe extern "C" fn vector_store_free(
    handle: VectorStoreHandle,
    result: *mut VectorStoreResult,
) {
    let result = &mut *result;
    clear_result(result);

    if let Err(e) = unregister_store(handle) {
        let msg = e.to_string();
        let code = (&e).into();
        set_error_result(result, code, msg);
    }
}

/// Add embeddings to the collection
///
/// # Safety
/// - `handle` must be valid
/// - `ids`, `embeddings`, `metadatas`, `documents` must be valid arrays of length `count`
/// - Each embedding array must have length `embedding_dim`
/// - Strings must be valid UTF-8
#[no_mangle]
pub unsafe extern "C" fn vector_store_add(
    handle: VectorStoreHandle,
    ids: *const *const c_char,
    embeddings: *const *const f64,
    embedding_dim: usize,
    metadatas: *const *const c_char,  // JSON strings
    documents: *const *const c_char,
    count: usize,
    result: *mut VectorStoreResult,
) {
    let result = &mut *result;
    clear_result(result);

    let store = match get_store(handle) {
        Ok(s) => s,
        Err(e) => {
            let msg = e.to_string();
            let code = (&e).into();
            set_error_result(result, code, msg);
            return;
        }
    };

    if count == 0 {
        return;
    }

    // Convert IDs
    let mut id_vec = Vec::with_capacity(count);
    for i in 0..count {
        let id_ptr = *ids.add(i);
        if id_ptr.is_null() {
            set_error_result(result, VectorStoreErrorCode::InvalidArgument, format!("Null ID at index {}", i));
            return;
        }
        match cstr_to_string(id_ptr) {
            Ok(s) => id_vec.push(s),
            Err(e) => {
                let msg = e.to_string();
                let code = (&e).into();
                set_error_result(result, code, msg);
                return;
            }
        }
    }

    // Convert embeddings
    let embedding_ptrs: Vec<*const f64> = (0..count).map(|i| *embeddings.add(i)).collect();
    let embedding_lens: Vec<usize> = (0..count).map(|_| embedding_dim).collect();
    let embedding_vec = match convert_embeddings(&embedding_ptrs, &embedding_lens) {
        Ok(v) => v,
        Err(e) => {
            let msg = e.to_string();
            let code = (&e).into();
            set_error_result(result, code, msg);
            return;
        }
    };

    // Convert metadatas (JSON strings) - chromadb expects Vec<Map<String, Value>>
    let mut metadata_vec = Vec::with_capacity(count);
    for i in 0..count {
        let meta_ptr = *metadatas.add(i);
        if meta_ptr.is_null() {
            metadata_vec.push(Map::new());
        } else {
            match cstr_to_string(meta_ptr) {
                Ok(s) => {
                    match serde_json::from_str::<Map<String, Value>>(&s) {
                        Ok(v) => metadata_vec.push(v),
                        Err(e) => {
                            set_error_result(result, VectorStoreErrorCode::SerializationError, format!("Invalid metadata JSON at index {}: {}", i, e));
                            return;
                        }
                    }
                }
                Err(e) => {
                    let msg = e.to_string();
                    let code = (&e).into();
                    set_error_result(result, code, msg);
                    return;
                }
            }
        }
    }

    // Convert documents - chromadb expects Vec<&str>
    let mut doc_vec = Vec::with_capacity(count);
    for i in 0..count {
        let doc_ptr = *documents.add(i);
        if doc_ptr.is_null() {
            set_error_result(result, VectorStoreErrorCode::InvalidArgument, format!("Null document at index {}", i));
            return;
        }
        match cstr_to_string(doc_ptr) {
            Ok(s) => doc_vec.push(s),
            Err(e) => {
                let msg = e.to_string();
                let code = (&e).into();
                set_error_result(result, code, msg);
                return;
            }
        }
    }

    // Build CollectionEntries - need to borrow docs as &str
    let doc_refs: Vec<&str> = doc_vec.iter().map(|s| s.as_str()).collect();
    let entries = CollectionEntries {
        ids: id_vec.iter().map(|s| s.as_str()).collect(),
        embeddings: Some(embedding_vec),
        metadatas: Some(metadata_vec),
        documents: Some(doc_refs),
    };

    // Add to collection
    match store.collection.add(entries, None) {
        Ok(_) => {}
        Err(e) => {
            set_error_result(result, VectorStoreErrorCode::ChromaDbError, e.to_string());
        }
    }
}

/// Query similar vectors
///
/// # Safety
/// - `handle` must be valid
/// - `params` must be valid
/// - `results` must be a valid pointer to QueryResultsHandle (output)
/// - Caller must call `vector_store_query_results_free` on returned handle
#[no_mangle]
pub unsafe extern "C" fn vector_store_query(
    handle: VectorStoreHandle,
    params: *const QueryParams,
    results: *mut QueryResultsHandle,
    result: *mut VectorStoreResult,
) {
    let result = &mut *result;
    clear_result(result);

    if params.is_null() || results.is_null() {
        set_error_result(result, VectorStoreErrorCode::InvalidArgument, "Null params or results".to_string());
        return;
    }

    let store = match get_store(handle) {
        Ok(s) => s,
        Err(e) => {
            let msg = e.to_string();
            let code = (&e).into();
            set_error_result(result, code, msg);
            return;
        }
    };

    let params_ref = &*params;

    if params_ref.num_queries == 0 {
        set_error_result(result, VectorStoreErrorCode::InvalidArgument, "No query embeddings provided".to_string());
        return;
    }

    // Convert query embeddings
    let embedding_ptrs: Vec<*const f64> = (0..params_ref.num_queries).map(|i| *params_ref.query_embeddings.add(i)).collect();
    let embedding_lens: Vec<usize> = (0..params_ref.num_queries).map(|i| *params_ref.embedding_lengths.add(i)).collect();
    let query_embeddings = match convert_embeddings(&embedding_ptrs, &embedding_lens) {
        Ok(v) => v,
        Err(e) => {
            let msg = e.to_string();
            let code = (&e).into();
            set_error_result(result, code, msg);
            return;
        }
    };

    // Parse where filter
    let where_metadata = if params_ref.where_filter.is_null() {
        None
    } else {
        match cstr_to_string(params_ref.where_filter) {
            Ok(s) => match serde_json::from_str(&s) {
                Ok(v) => Some(v),
                Err(e) => {
                    set_error_result(result, VectorStoreErrorCode::SerializationError, format!("Invalid where filter JSON: {}", e));
                    return;
                }
            },
            Err(e) => {
                let msg = e.to_string();
                let code = (&e).into();
                set_error_result(result, code, msg);
                return;
            }
        }
    };

    // Parse where_document filter
    let where_document = if params_ref.where_document_filter.is_null() {
        None
    } else {
        match cstr_to_string(params_ref.where_document_filter) {
            Ok(s) => match serde_json::from_str(&s) {
                Ok(v) => Some(v),
                Err(e) => {
                    set_error_result(result, VectorStoreErrorCode::SerializationError, format!("Invalid where_document filter JSON: {}", e));
                    return;
                }
            },
            Err(e) => {
                let msg = e.to_string();
                let code = (&e).into();
                set_error_result(result, code, msg);
                return;
            }
        }
    };

    // Perform query
    let k = if params_ref.k <= 0 { 10 } else { params_ref.k as usize };

    let query_options = QueryOptions {
        query_embeddings: Some(query_embeddings),
        query_texts: None,
        n_results: Some(k),
        where_metadata,
        where_document,
        include: Some(vec!["metadatas", "documents", "distances"]),
    };

    let query_result = store.collection.query(query_options, None)
        .map_err(|e| VectorStoreError::ChromaDb(e.to_string()));

    match query_result {
        Ok(chroma_result) => {
            let query_results = Box::new(QueryResultsInner::from_chroma_result(chroma_result));
            let handle = Box::into_raw(query_results) as QueryResultsHandle;
            *results = handle;
        }
        Err(e) => {
            let msg = e.to_string();
            let code = (&e).into();
            set_error_result(result, code, msg);
        }
    }
}

/// Free query results
///
/// # Safety
/// - `handle` must be a valid handle returned by `vector_store_query`
#[no_mangle]
pub unsafe extern "C" fn vector_store_query_results_free(
    handle: QueryResultsHandle,
) {
    if !handle.is_null() {
        let _ = Box::from_raw(handle as *mut QueryResultsInner);
    }
}

/// Get vectors by IDs
///
/// # Safety
/// - `handle` must be valid
/// - `ids` must be valid array of length `count`
/// - `results` must be valid pointer to QueryResultsHandle (output)
#[no_mangle]
pub unsafe extern "C" fn vector_store_get(
    handle: VectorStoreHandle,
    ids: *const *const c_char,
    count: usize,
    results: *mut QueryResultsHandle,
    result: *mut VectorStoreResult,
) {
    let result = &mut *result;
    clear_result(result);

    let store = match get_store(handle) {
        Ok(s) => s,
        Err(e) => {
            let msg = e.to_string();
            let code = (&e).into();
            set_error_result(result, code, msg);
            return;
        }
    };

    if count == 0 {
        set_error_result(result, VectorStoreErrorCode::InvalidArgument, "No IDs provided".to_string());
        return;
    }

    // Convert IDs
    let mut id_vec = Vec::with_capacity(count);
    for i in 0..count {
        let id_ptr = *ids.add(i);
        if id_ptr.is_null() {
            set_error_result(result, VectorStoreErrorCode::InvalidArgument, format!("Null ID at index {}", i));
            return;
        }
        match cstr_to_string(id_ptr) {
            Ok(s) => id_vec.push(s),
            Err(e) => {
                let msg = e.to_string();
                let code = (&e).into();
                set_error_result(result, code, msg);
                return;
            }
        }
    }

    let get_options = GetOptions {
        ids: id_vec,
        where_metadata: None,
        limit: None,
        offset: None,
        where_document: None,
        include: Some(vec!["metadatas".to_string(), "documents".to_string(), "embeddings".to_string()]),
    };

    match store.collection.get(get_options) {
        Ok(chroma_result) => {
            let query_results = Box::new(QueryResultsInner::from_chroma_get_result(chroma_result));
            let handle = Box::into_raw(query_results) as QueryResultsHandle;
            *results = handle;
        }
        Err(e) => {
            set_error_result(result, VectorStoreErrorCode::ChromaDbError, e.to_string());
        }
    }
}

/// Delete vectors by IDs
///
/// # Safety
/// - `handle` must be valid
/// - `ids` must be valid array of length `count`
#[no_mangle]
pub unsafe extern "C" fn vector_store_delete(
    handle: VectorStoreHandle,
    ids: *const *const c_char,
    count: usize,
    result: *mut VectorStoreResult,
) {
    let result = &mut *result;
    clear_result(result);

    let store = match get_store(handle) {
        Ok(s) => s,
        Err(e) => {
            let msg = e.to_string();
            let code = (&e).into();
            set_error_result(result, code, msg);
            return;
        }
    };

    if count == 0 {
        return;
    }

    let mut id_vec = Vec::with_capacity(count);
    for i in 0..count {
        let id_ptr = *ids.add(i);
        if id_ptr.is_null() {
            set_error_result(result, VectorStoreErrorCode::InvalidArgument, format!("Null ID at index {}", i));
            return;
        }
        match cstr_to_string(id_ptr) {
            Ok(s) => id_vec.push(s),
            Err(e) => {
                let msg = e.to_string();
                let code = (&e).into();
                set_error_result(result, code, msg);
                return;
            }
        }
    }

    let ids_ref: Vec<&str> = id_vec.iter().map(|s| s.as_str()).collect();

    match store.collection.delete(Some(ids_ref), None, None) {
        Ok(_) => {}
        Err(e) => {
            set_error_result(result, VectorStoreErrorCode::ChromaDbError, e.to_string());
        }
    }
}

/// Delete vectors by metadata filter
///
/// # Safety
/// - `handle` must be valid
/// - `where_filter` must be valid JSON string or null
#[no_mangle]
pub unsafe extern "C" fn vector_store_delete_by_metadata(
    handle: VectorStoreHandle,
    where_filter: *const c_char,
    result: *mut VectorStoreResult,
) {
    let result = &mut *result;
    clear_result(result);

    let store = match get_store(handle) {
        Ok(s) => s,
        Err(e) => {
            let msg = e.to_string();
            let code = (&e).into();
            set_error_result(result, code, msg);
            return;
        }
    };

    let filter = if where_filter.is_null() {
        None
    } else {
        match cstr_to_string(where_filter) {
            Ok(s) => match serde_json::from_str(&s) {
                Ok(v) => Some(v),
                Err(e) => {
                    set_error_result(result, VectorStoreErrorCode::SerializationError, format!("Invalid where filter JSON: {}", e));
                    return;
                }
            },
            Err(e) => {
                let msg = e.to_string();
                let code = (&e).into();
                set_error_result(result, code, msg);
                return;
            }
        }
    };

    match store.collection.delete(None, filter, None) {
        Ok(_) => {}
        Err(e) => {
            set_error_result(result, VectorStoreErrorCode::ChromaDbError, e.to_string());
        }
    }
}

/// Get total vector count
#[no_mangle]
pub extern "C" fn vector_store_count(
    handle: VectorStoreHandle,
    result: *mut VectorStoreResult,
) -> usize {
    let result = unsafe { &mut *result };
    clear_result(result);

    let store = match get_store(handle) {
        Ok(s) => s,
        Err(e) => {
            let msg = e.to_string();
            let code = (&e).into();
            set_error_result(result, code, msg);
            return 0;
        }
    };

    match store.collection.count() {
        Ok(count) => count,
        Err(e) => {
            set_error_result(result, VectorStoreErrorCode::ChromaDbError, e.to_string());
            0
        }
    }
}

/// Peek at first N vectors
///
/// # Safety
/// - `handle` must be valid
/// - `results` must be valid pointer to QueryResultsHandle (output)
#[no_mangle]
pub unsafe extern "C" fn vector_store_peek(
    handle: VectorStoreHandle,
    limit: c_int,
    results: *mut QueryResultsHandle,
    result: *mut VectorStoreResult,
) {
    let result = &mut *result;
    clear_result(result);

    let store = match get_store(handle) {
        Ok(s) => s,
        Err(e) => {
            let msg = e.to_string();
            let code = (&e).into();
            set_error_result(result, code, msg);
            return;
        }
    };

    let limit = if limit <= 0 { 10 } else { limit as usize };

    match store.collection.peek(limit) {
        Ok(chroma_result) => {
            let query_results = Box::new(QueryResultsInner::from_chroma_get_result(chroma_result));
            let handle = Box::into_raw(query_results) as QueryResultsHandle;
            *results = handle;
        }
        Err(e) => {
            set_error_result(result, VectorStoreErrorCode::ChromaDbError, e.to_string());
        }
    }
}

/// Update metadata for existing vectors
///
/// # Safety
/// - `handle` must be valid
/// - `ids` and `metadatas` must be valid arrays of length `count`
#[no_mangle]
pub unsafe extern "C" fn vector_store_update_metadata(
    handle: VectorStoreHandle,
    ids: *const *const c_char,
    metadatas: *const *const c_char,  // JSON strings
    count: usize,
    result: *mut VectorStoreResult,
) {
    let result = &mut *result;
    clear_result(result);

    let store = match get_store(handle) {
        Ok(s) => s,
        Err(e) => {
            let msg = e.to_string();
            let code = (&e).into();
            set_error_result(result, code, msg);
            return;
        }
    };

    if count == 0 {
        return;
    }

    let mut id_vec = Vec::with_capacity(count);
    let mut meta_vec = Vec::with_capacity(count);

    for i in 0..count {
        let id_ptr = *ids.add(i);
        if id_ptr.is_null() {
            set_error_result(result, VectorStoreErrorCode::InvalidArgument, format!("Null ID at index {}", i));
            return;
        }
        match cstr_to_string(id_ptr) {
            Ok(s) => id_vec.push(s),
            Err(e) => {
                let msg = e.to_string();
                let code = (&e).into();
                set_error_result(result, code, msg);
                return;
            }
        }

        let meta_ptr = *metadatas.add(i);
        if meta_ptr.is_null() {
            set_error_result(result, VectorStoreErrorCode::InvalidArgument, format!("Null metadata at index {}", i));
            return;
        }
        match cstr_to_string(meta_ptr) {
            Ok(s) => match serde_json::from_str(&s) {
                Ok(v) => meta_vec.push(v),
                Err(e) => {
                    set_error_result(result, VectorStoreErrorCode::SerializationError, format!("Invalid metadata JSON at index {}: {}", i, e));
                    return;
                }
            },
            Err(e) => {
                let msg = e.to_string();
                let code = (&e).into();
                set_error_result(result, code, msg);
                return;
            }
        }
    }

    let entries = CollectionEntries {
        ids: id_vec.iter().map(|s| s.as_str()).collect(),
        embeddings: None,
        metadatas: Some(meta_vec),
        documents: None,
    };

    match store.collection.update(entries, None) {
        Ok(_) => {}
        Err(e) => {
            set_error_result(result, VectorStoreErrorCode::ChromaDbError, e.to_string());
        }
    }
}

/// Reset (delete and recreate) collection
#[no_mangle]
pub extern "C" fn vector_store_reset(
    handle: VectorStoreHandle,
    result: *mut VectorStoreResult,
) {
    let result = unsafe { &mut *result };
    clear_result(result);

    let store = match get_store(handle) {
        Ok(s) => s,
        Err(e) => {
            let msg = e.to_string();
            let code = (&e).into();
            set_error_result(result, code, msg);
            return;
        }
    };

    // Delete and recreate collection
    match store.client.delete_collection(&store.collection_name) {
        Ok(_) => {}
        Err(e) => {
            set_error_result(result, VectorStoreErrorCode::ChromaDbError, e.to_string());
            return;
        }
    }

    let metadata = Some(serde_json::json!({
        "description": "MEMORA vault embeddings",
        "embedding_model": store.embedding_model,
        "embedding_dimensions": store.embedding_dimensions.to_string(),
    }).as_object().unwrap().clone());

    match store.client.get_or_create_collection(&store.collection_name, metadata) {
        Ok(_) => {}
        Err(e) => {
            set_error_result(result, VectorStoreErrorCode::ChromaDbError, e.to_string());
            return;
        }
    };
}

/// Get collection info
///
/// # Safety
/// - `handle` must be valid
/// - `info` must be valid pointer to CollectionInfo (output)
/// - Caller must free strings in CollectionInfo with `vector_store_free_string`
#[no_mangle]
pub unsafe extern "C" fn vector_store_get_collection_info(
    handle: VectorStoreHandle,
    info: *mut CollectionInfo,
    result: *mut VectorStoreResult,
) {
    let result = &mut *result;
    clear_result(result);

    let store = match get_store(handle) {
        Ok(s) => s,
        Err(e) => {
            let msg = e.to_string();
            let code = (&e).into();
            set_error_result(result, code, msg);
            return;
        }
    };

    let count = match store.collection.count() {
        Ok(c) => c,
        Err(e) => {
            set_error_result(result, VectorStoreErrorCode::ChromaDbError, e.to_string());
            return;
        }
    };

    let metadata = store.collection.metadata();

    (*info).name = string_to_cstr(store.collection_name.clone());
    (*info).count = count;
    (*info).embedding_model = string_to_cstr(store.embedding_model.clone());
    (*info).embedding_dimensions = string_to_cstr(store.embedding_dimensions.to_string());
    (*info).description = string_to_cstr(
        metadata.as_ref()
            .and_then(|m| m.get("description"))
            .and_then(|v| v.as_str())
            .unwrap_or("MEMORA vault embeddings")
            .to_string()
    );
}

/// Free a C string allocated by this library
#[no_mangle]
pub unsafe extern "C" fn vector_store_free_string(s: *mut c_char) {
    if !s.is_null() {
        let _ = CString::from_raw(s);
    }
}

/// Free CollectionInfo strings
#[no_mangle]
pub unsafe extern "C" fn vector_store_free_collection_info(info: *mut CollectionInfo) {
    if info.is_null() {
        return;
    }
    vector_store_free_string((*info).name);
    vector_store_free_string((*info).embedding_model);
    vector_store_free_string((*info).embedding_dimensions);
    vector_store_free_string((*info).description);
}

/// Get last error message (call after a function returns error code)
///
/// # Safety
/// - `result` must be a valid pointer to VectorStoreResult
/// - Returned string must be freed with `vector_store_free_string`
#[no_mangle]
pub unsafe extern "C" fn vector_store_get_error(
    result: *const VectorStoreResult,
) -> *const c_char {
    if result.is_null() || (*result).message.is_null() {
        return ptr::null();
    }
    (*result).message
}

/// Inner QueryResults for FFI
struct QueryResultsInner {
    ids: Vec<Vec<String>>,
    distances: Vec<Vec<f64>>,
    metadatas: Vec<Vec<Value>>,
    documents: Vec<Vec<String>>,
}

impl QueryResultsInner {
    fn from_chroma_result(result: QueryResult) -> Self {
        let num_queries = result.ids.len();
        let mut ids = Vec::with_capacity(num_queries);
        let mut distances = Vec::with_capacity(num_queries);
        let mut metadatas = Vec::with_capacity(num_queries);
        let mut documents = Vec::with_capacity(num_queries);

        for i in 0..num_queries {
            ids.push(result.ids[i].clone());

            // Convert distances from f32 to f64
            let dists = result.distances.as_ref().and_then(|d| d.get(i)).cloned().flatten().unwrap_or_default();
            distances.push(dists.into_iter().map(|d| d as f64).collect());

            // Convert metadatas
            let metas = result.metadatas.as_ref().and_then(|m| m.get(i)).cloned().flatten().unwrap_or_default();
            let meta_vec: Vec<Value> = metas.into_iter().filter_map(|m| m).map(|m| m.into()).collect();
            metadatas.push(meta_vec);

            // Convert documents
            let docs = result.documents.as_ref().and_then(|d| d.get(i)).cloned().flatten().unwrap_or_default();
            let doc_vec: Vec<String> = docs.into_iter().filter_map(|d| d).collect();
            documents.push(doc_vec);
        }

        Self {
            ids,
            distances,
            metadatas,
            documents,
        }
    }

    fn from_chroma_get_result(result: GetResult) -> Self {
        // GetResult has flat vectors, not nested
        let ids = vec![result.ids];

        // metadatas: Option<Vec<Option<Vec<Option<Metadata>>>>> -> Vec<Value>
        let metadatas = result.metadatas.as_ref().map(|m| {
            m.iter()
                .filter_map(|opt| opt.as_ref())
                .flat_map(|vec| vec.iter())
                .filter_map(|opt| opt.as_ref())
                .map(|m| serde_json::to_value(m).unwrap_or(Value::Null))
                .collect::<Vec<Value>>()
        }).unwrap_or_default();

        // documents: Option<Vec<Option<String>>> -> Vec<String>
        let documents = result.documents.as_ref().map(|d| {
            d.iter()
                .filter_map(|opt| opt.as_ref())
                .cloned()
                .collect::<Vec<String>>()
        }).unwrap_or_default();

        // embeddings: Option<Vec<Option<Embedding>>> -> unused
        let _embeddings = result.embeddings.as_ref().map(|e| {
            e.iter()
                .filter_map(|opt| opt.as_ref())
                .cloned()
                .collect::<Vec<Vec<f32>>>()
        }).unwrap_or_default();

        Self {
            ids,
            distances: vec![vec![]], // Get doesn't return distances
            metadatas: vec![metadatas],
            documents: vec![documents],
        }
    }
}

/// Get number of queries in results
#[no_mangle]
pub extern "C" fn vector_store_query_results_num_queries(
    handle: QueryResultsHandle,
) -> usize {
    if handle.is_null() {
        return 0;
    }
    let results = unsafe { &*(handle as *const QueryResultsInner) };
    results.ids.len()
}

/// Get number of results for a specific query
#[no_mangle]
pub extern "C" fn vector_store_query_results_num_results(
    handle: QueryResultsHandle,
    query_idx: usize,
) -> usize {
    if handle.is_null() {
        return 0;
    }
    let results = unsafe { &*(handle as *const QueryResultsInner) };
    if query_idx >= results.ids.len() {
        return 0;
    }
    results.ids[query_idx].len()
}

/// Get IDs for a query (returns array of C strings, caller must not free - points to internal memory)
#[no_mangle]
pub extern "C" fn vector_store_query_results_get_ids(
    handle: QueryResultsHandle,
    query_idx: usize,
    out_ids: *mut *const c_char,
    max_count: usize,
) -> usize {
    if handle.is_null() || out_ids.is_null() {
        return 0;
    }
    let results = unsafe { &*(handle as *const QueryResultsInner) };
    if query_idx >= results.ids.len() {
        return 0;
    }
    let ids = &results.ids[query_idx];
    let count = std::cmp::min(ids.len(), max_count);
    for i in 0..count {
        unsafe {
            *out_ids.add(i) = ids[i].as_ptr() as *const c_char;
        }
    }
    count
}

/// Get distances for a query
#[no_mangle]
pub extern "C" fn vector_store_query_results_get_distances(
    handle: QueryResultsHandle,
    query_idx: usize,
    out_distances: *mut f64,
    max_count: usize,
) -> usize {
    if handle.is_null() || out_distances.is_null() {
        return 0;
    }
    let results = unsafe { &*(handle as *const QueryResultsInner) };
    if query_idx >= results.distances.len() {
        return 0;
    }
    let distances = &results.distances[query_idx];
    let count = std::cmp::min(distances.len(), max_count);
    for i in 0..count {
        unsafe {
            *out_distances.add(i) = distances[i];
        }
    }
    count
}

/// Get metadatas for a query (returns array of JSON C strings - caller must free with vector_store_free_string)
#[no_mangle]
pub extern "C" fn vector_store_query_results_get_metadatas(
    handle: QueryResultsHandle,
    query_idx: usize,
    out_metadatas: *mut *const c_char,
    max_count: usize,
) -> usize {
    if handle.is_null() || out_metadatas.is_null() {
        return 0;
    }
    let results = unsafe { &*(handle as *const QueryResultsInner) };
    if query_idx >= results.metadatas.len() {
        return 0;
    }
    let metadatas = &results.metadatas[query_idx];
    let count = std::cmp::min(metadatas.len(), max_count);
    for i in 0..count {
        let json = serde_json::to_string(&metadatas[i]).unwrap_or_default();
        unsafe {
            *out_metadatas.add(i) = string_to_cstr(json);
        }
    }
    count
}

/// Get documents for a query (returns array of C strings pointing to internal memory)
#[no_mangle]
pub extern "C" fn vector_store_query_results_get_documents(
    handle: QueryResultsHandle,
    query_idx: usize,
    out_documents: *mut *const c_char,
    max_count: usize,
) -> usize {
    if handle.is_null() || out_documents.is_null() {
        return 0;
    }
    let results = unsafe { &*(handle as *const QueryResultsInner) };
    if query_idx >= results.documents.len() {
        return 0;
    }
    let documents = &results.documents[query_idx];
    let count = std::cmp::min(documents.len(), max_count);
    for i in 0..count {
        unsafe {
            *out_documents.add(i) = documents[i].as_ptr() as *const c_char;
        }
    }
    count
}

// Re-export for cbindgen
#[cfg(feature = "headers")]
mod ffi_exports {
    use super::*;
}