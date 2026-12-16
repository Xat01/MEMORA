//! C-compatible FFI bindings for MEMORA Retrieval

#![allow(unsafe_code)]

use crate::error::{FFIError, MemoraError, Result};
use crate::hybrid::HybridSearch;
use crate::keyword::KeywordSearch;
use crate::types::{KeywordResult, SearchMode, SearchResult, VectorResult};
use crate::vector::VectorSearch;
use libc::{c_char, int64_t, size_t};
use std::ffi::{CStr, CString};
use std::ptr;
use std::slice;

// ============================================================================
// Helper functions for FFI
// ============================================================================

/// Convert C string to Rust String
unsafe fn cstr_to_string(ptr: *const c_char) -> Result<String> {
    if ptr.is_null() {
        return Err(MemoraError::invalid_arg("Null pointer for string"));
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(|s| s.to_string())
        .map_err(|e| MemoraError::invalid_arg(format!("Invalid UTF-8: {}", e)))
}

/// Convert optional C string array to Rust Vec<String>
unsafe fn cstr_array_to_vec(ptr: *const *const c_char, len: size_t) -> Result<Option<Vec<String>>> {
    if ptr.is_null() || len == 0 {
        return Ok(None);
    }
    let slice = std::slice::from_raw_parts(ptr, len);
    let mut vec = Vec::with_capacity(len);
    for &p in slice {
        vec.push(cstr_to_string(p)?);
    }
    Ok(Some(vec))
}

/// Convert Rust String to C string (caller must free)
fn string_to_cstr(s: String) -> *mut c_char {
    CString::new(s).unwrap_or_else(|_| CString::new("").unwrap()).into_raw()
}

/// Convert Rust Vec<String> to C string array (caller must free)
fn vec_to_cstr_array(vec: Vec<String>) -> (*mut *mut c_char, size_t) {
    let len = vec.len();
    let mut c_ptrs: Vec<*mut c_char> = vec.into_iter().map(string_to_cstr).collect();
    let ptr = c_ptrs.as_mut_ptr();
    std::mem::forget(c_ptrs);
    (ptr, len)
}

/// Free C string array
unsafe fn free_cstr_array(ptr: *mut *mut c_char, len: size_t) {
    if !ptr.is_null() && len > 0 {
        let slice = std::slice::from_raw_parts_mut(ptr, len);
        for p in slice {
            if !p.is_null() {
                let _ = CString::from_raw(*p);
            }
        }
        let _ = Vec::from_raw_parts(ptr, len, len);
    }
}

// ============================================================================
// SearchResult FFI
// ============================================================================

#[repr(C)]
#[derive(Debug)]
pub struct FfiSearchResult {
    pub chunk_id: *mut c_char,
    pub content: *mut c_char,
    pub file_path: *mut c_char,
    pub chunk_index: int64_t,
    pub heading_path: *mut c_char,
    pub tags: *mut *mut c_char,
    pub tags_len: size_t,
    pub keyword_rank: int64_t,
    pub keyword_score: f64,
    pub vector_rank: int64_t,
    pub vector_score: f64,
    pub rrf_score: f64,
    pub source: *mut c_char,
}

impl FfiSearchResult {
    fn from_search_result(result: SearchResult) -> Self {
        let (tags_ptr, tags_len) = vec_to_cstr_array(result.tags);
        Self {
            chunk_id: string_to_cstr(result.chunk_id),
            content: string_to_cstr(result.content),
            file_path: string_to_cstr(result.file_path),
            chunk_index: result.chunk_index,
            heading_path: string_to_cstr(result.heading_path),
            tags: tags_ptr,
            tags_len,
            keyword_rank: result.keyword_rank.unwrap_or(-1),
            keyword_score: result.keyword_score.unwrap_or(f64::NAN),
            vector_rank: result.vector_rank.unwrap_or(-1),
            vector_score: result.vector_score.unwrap_or(f64::NAN),
            rrf_score: result.rrf_score,
            source: string_to_cstr(result.source),
        }
    }
}

/// Free a single SearchResult
#[no_mangle]
pub unsafe extern "C" fn search_result_free(result: *mut FfiSearchResult) {
    if result.is_null() {
        return;
    }
    let r = &mut *result;
    if !r.chunk_id.is_null() { let _ = CString::from_raw(r.chunk_id); }
    if !r.content.is_null() { let _ = CString::from_raw(r.content); }
    if !r.file_path.is_null() { let _ = CString::from_raw(r.file_path); }
    if !r.heading_path.is_null() { let _ = CString::from_raw(r.heading_path); }
    if !r.source.is_null() { let _ = CString::from_raw(r.source); }
    free_cstr_array(r.tags, r.tags_len);
}

/// Free an array of SearchResults
#[no_mangle]
pub unsafe extern "C" fn search_result_array_free(results: *mut FfiSearchResult, len: size_t) {
    if results.is_null() || len == 0 {
        return;
    }
    let slice = std::slice::from_raw_parts_mut(results, len);
    for r in slice {
        search_result_free(r);
    }
    let _ = Vec::from_raw_parts(results, len, len);
}

// ============================================================================
// KeywordResult FFI
// ============================================================================

#[repr(C)]
#[derive(Debug)]
pub struct FfiKeywordResult {
    pub chunk_id: *mut c_char,
    pub content: *mut c_char,
    pub heading_path: *mut c_char,
    pub file_path: *mut c_char,
    pub rank: f64,
    pub score: f64,
}

impl FfiKeywordResult {
    fn from_keyword_result(result: KeywordResult) -> Self {
        Self {
            chunk_id: string_to_cstr(result.chunk_id),
            content: string_to_cstr(result.content),
            heading_path: string_to_cstr(result.heading_path),
            file_path: string_to_cstr(result.file_path),
            rank: result.rank,
            score: result.score,
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn keyword_result_free(result: *mut FfiKeywordResult) {
    if result.is_null() { return; }
    let r = &mut *result;
    if !r.chunk_id.is_null() { let _ = CString::from_raw(r.chunk_id); }
    if !r.content.is_null() { let _ = CString::from_raw(r.content); }
    if !r.heading_path.is_null() { let _ = CString::from_raw(r.heading_path); }
    if !r.file_path.is_null() { let _ = CString::from_raw(r.file_path); }
}

#[no_mangle]
pub unsafe extern "C" fn keyword_result_array_free(results: *mut FfiKeywordResult, len: size_t) {
    if results.is_null() || len == 0 { return; }
    let slice = std::slice::from_raw_parts_mut(results, len);
    for r in slice { keyword_result_free(r); }
    let _ = Vec::from_raw_parts(results, len, len);
}

// ============================================================================
// VectorResult FFI
// ============================================================================

#[repr(C)]
#[derive(Debug)]
pub struct FfiVectorResult {
    pub chunk_id: *mut c_char,
    pub content: *mut c_char,
    pub file_path: *mut c_char,
    pub chunk_index: int64_t,
    pub heading_path: *mut c_char,
    pub tags: *mut c_char,
    pub distance: f64,
    pub similarity: f64,
    pub score: f64,
}

impl FfiVectorResult {
    fn from_vector_result(result: VectorResult) -> Self {
        Self {
            chunk_id: string_to_cstr(result.chunk_id),
            content: string_to_cstr(result.content),
            file_path: string_to_cstr(result.file_path),
            chunk_index: result.chunk_index,
            heading_path: string_to_cstr(result.heading_path),
            tags: string_to_cstr(result.tags),
            distance: result.distance,
            similarity: result.similarity,
            score: result.score,
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn vector_result_free(result: *mut FfiVectorResult) {
    if result.is_null() { return; }
    let r = &mut *result;
    if !r.chunk_id.is_null() { let _ = CString::from_raw(r.chunk_id); }
    if !r.content.is_null() { let _ = CString::from_raw(r.content); }
    if !r.file_path.is_null() { let _ = CString::from_raw(r.file_path); }
    if !r.heading_path.is_null() { let _ = CString::from_raw(r.heading_path); }
    if !r.tags.is_null() { let _ = CString::from_raw(r.tags); }
}

#[no_mangle]
pub unsafe extern "C" fn vector_result_array_free(results: *mut FfiVectorResult, len: size_t) {
    if results.is_null() || len == 0 { return; }
    let slice = std::slice::from_raw_parts_mut(results, len);
    for r in slice { vector_result_free(r); }
    let _ = Vec::from_raw_parts(results, len, len);
}

// ============================================================================
// HybridSearch FFI
// ============================================================================

/// Opaque handle for HybridSearch
pub struct HybridSearchHandle {
    inner: HybridSearch,
}

/// Opaque handle for KeywordSearch
pub struct KeywordSearchHandle {
    inner: KeywordSearch,
}

/// Opaque handle for VectorSearch
pub struct VectorSearchHandle {
    inner: VectorSearch,
}

/// Create new HybridSearch
#[no_mangle]
pub extern "C" fn hybrid_search_new(out: *mut *mut HybridSearchHandle, rrf_k: int64_t) -> *mut FFIError {
    if out.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null output pointer")
        )));
    }
    match HybridSearch::new() {
        Ok(hs) => {
            let handle = Box::new(HybridSearchHandle { inner: hs });
            unsafe { *out = Box::into_raw(handle); }
            ptr::null_mut()
        }
        Err(e) => Box::into_raw(Box::new(FFIError::from_error(e))),
    }
}

/// Create HybridSearch with custom stores
#[no_mangle]
pub extern "C" fn hybrid_search_new_with_stores(
    out: *mut *mut HybridSearchHandle,
    keyword_search: *mut KeywordSearchHandle,
    vector_search: *mut VectorSearchHandle,
    rrf_k: int64_t,
) -> *mut FFIError {
    if out.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null output pointer")
        )));
    }
    if keyword_search.is_null() || vector_search.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null store pointers")
        )));
    }
    let ks = unsafe { Box::from_raw(keyword_search) }.inner;
    let vs = unsafe { Box::from_raw(vector_search) }.inner;
    let hs = HybridSearch::with_stores(ks, vs, Some(rrf_k));
    let handle = Box::new(HybridSearchHandle { inner: hs });
    unsafe { *out = Box::into_raw(handle); }
    ptr::null_mut()
}

/// Free HybridSearch
#[no_mangle]
pub extern "C" fn hybrid_search_free(hs: *mut HybridSearchHandle) {
    if !hs.is_null() {
        unsafe { let _ = Box::from_raw(hs); }
    }
}

/// Perform hybrid search
#[no_mangle]
pub extern "C" fn hybrid_search_search(
    hs: *mut HybridSearchHandle,
    query: *const c_char,
    k: int64_t,
    mode: *const c_char,
    file_paths: *const *const c_char,
    file_paths_len: size_t,
    tags: *const *const c_char,
    tags_len: size_t,
    out_results: *mut *mut FfiSearchResult,
    out_len: *mut size_t,
) -> *mut FFIError {
    if hs.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null HybridSearch handle")
        )));
    }
    if query.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null query")
        )));
    }
    if out_results.is_null() || out_len.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null output pointers")
        )));
    }

    let hs_ref = unsafe { &mut *hs };
    let query_str = match unsafe { cstr_to_string(query) } {
        Ok(s) => s,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };
    let mode_str = match unsafe { cstr_to_string(mode) } {
        Ok(s) => s,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };
    let mode_enum = match mode_str.parse::<SearchMode>() {
        Ok(m) => m,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };
    let file_paths_vec = match unsafe { cstr_array_to_vec(file_paths, file_paths_len) } {
        Ok(v) => v,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };
    let tags_vec = match unsafe { cstr_array_to_vec(tags, tags_len) } {
        Ok(v) => v,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };

    let results = match hs_ref.inner.search(
        &query_str,
        k,
        mode_enum,
        file_paths_vec.as_deref(),
        tags_vec.as_deref(),
    ) {
        Ok(r) => r,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };

    // Convert to FFI results
    let ffi_results: Vec<FfiSearchResult> = results.into_iter()
        .map(FfiSearchResult::from_search_result)
        .collect();

    let len = ffi_results.len();
    let mut boxed = ffi_results.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);

    unsafe {
        *out_results = ptr;
        *out_len = len;
    }
    ptr::null_mut()
}

/// Search with context
#[no_mangle]
pub extern "C" fn hybrid_search_search_with_context(
    hs: *mut HybridSearchHandle,
    query: *const c_char,
    k: int64_t,
    mode: *const c_char,
    context_chars: int64_t,
    out_results: *mut *mut FfiSearchResult,
    out_len: *mut size_t,
) -> *mut FFIError {
    if hs.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null HybridSearch handle")
        )));
    }
    if query.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null query")
        )));
    }
    if out_results.is_null() || out_len.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null output pointers")
        )));
    }

    let hs_ref = unsafe { &mut *hs };
    let query_str = match unsafe { cstr_to_string(query) } {
        Ok(s) => s,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };
    let mode_str = match unsafe { cstr_to_string(mode) } {
        Ok(s) => s,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };
    let mode_enum = match mode_str.parse::<SearchMode>() {
        Ok(m) => m,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };

    let results = match hs_ref.inner.search_with_context(
        &query_str,
        k,
        mode_enum,
        context_chars,
    ) {
        Ok(r) => r,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };

    let ffi_results: Vec<FfiSearchResult> = results.into_iter()
        .map(FfiSearchResult::from_search_result)
        .collect();

    let len = ffi_results.len();
    let mut boxed = ffi_results.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);

    unsafe {
        *out_results = ptr;
        *out_len = len;
    }
    ptr::null_mut()
}

/// Get chunk by ID
#[no_mangle]
pub extern "C" fn hybrid_search_get_chunk_by_id(
    hs: *mut HybridSearchHandle,
    chunk_id: *const c_char,
    out_result: *mut *mut FfiSearchResult,
) -> *mut FFIError {
    if hs.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null HybridSearch handle")
        )));
    }
    if chunk_id.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null chunk_id")
        )));
    }
    if out_result.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null output pointer")
        )));
    }

    let hs_ref = unsafe { &mut *hs };
    let chunk_id_str = match unsafe { cstr_to_string(chunk_id) } {
        Ok(s) => s,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };

    let result_opt = match hs_ref.inner.get_chunk_by_id(&chunk_id_str) {
        Ok(r) => r,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };

    if let Some(result) = result_opt {
        let ffi_result = FfiSearchResult::from_search_result(result);
        let boxed = Box::new(ffi_result);
        unsafe { *out_result = Box::into_raw(boxed); }
    } else {
        unsafe { *out_result = ptr::null_mut(); }
    }
    ptr::null_mut()
}

// ============================================================================
// KeywordSearch FFI
// ============================================================================

#[no_mangle]
pub extern "C" fn keyword_search_new(out: *mut *mut KeywordSearchHandle) -> *mut FFIError {
    if out.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null output pointer")
        )));
    }
    match KeywordSearch::new() {
        Ok(ks) => {
            let handle = Box::new(KeywordSearchHandle { inner: ks });
            unsafe { *out = Box::into_raw(handle); }
            ptr::null_mut()
        }
        Err(e) => Box::into_raw(Box::new(FFIError::from_error(e))),
    }
}

#[no_mangle]
pub extern "C" fn keyword_search_free(ks: *mut KeywordSearchHandle) {
    if !ks.is_null() {
        unsafe { let _ = Box::from_raw(ks); }
    }
}

#[no_mangle]
pub extern "C" fn keyword_search_search(
    ks: *mut KeywordSearchHandle,
    query: *const c_char,
    k: int64_t,
    file_paths: *const *const c_char,
    file_paths_len: size_t,
    out_results: *mut *mut FfiKeywordResult,
    out_len: *mut size_t,
) -> *mut FFIError {
    if ks.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null KeywordSearch handle")
        )));
    }
    if query.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null query")
        )));
    }
    if out_results.is_null() || out_len.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null output")
        )));
    }

    let ks_ref = unsafe { &mut *ks };
    let query_str = match unsafe { cstr_to_string(query) } {
        Ok(s) => s,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };
    let file_paths_vec = match unsafe { cstr_array_to_vec(file_paths, file_paths_len) } {
        Ok(v) => v,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };

    let results = match ks_ref.inner.search(&query_str, k, file_paths_vec.as_deref()) {
        Ok(r) => r,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };

    let ffi_results: Vec<FfiKeywordResult> = results.into_iter()
        .map(FfiKeywordResult::from_keyword_result)
        .collect();

    let len = ffi_results.len();
    let mut boxed = ffi_results.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);

    unsafe { *out_results = ptr; *out_len = len; }
    ptr::null_mut()
}

// ============================================================================
// VectorSearch FFI
// ============================================================================

#[no_mangle]
pub extern "C" fn vector_search_new(out: *mut *mut VectorSearchHandle) -> *mut FFIError {
    if out.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null output pointer")
        )));
    }
    match VectorSearch::new() {
        Ok(vs) => {
            let handle = Box::new(VectorSearchHandle { inner: vs });
            unsafe { *out = Box::into_raw(handle); }
            ptr::null_mut()
        }
        Err(e) => Box::into_raw(Box::new(FFIError::from_error(e))),
    }
}

#[no_mangle]
pub extern "C" fn vector_search_free(vs: *mut VectorSearchHandle) {
    if !vs.is_null() { unsafe { let _ = Box::from_raw(vs); } }
}

#[no_mangle]
pub extern "C" fn vector_search_search(
    vs: *mut VectorSearchHandle,
    query: *const c_char,
    k: int64_t,
    file_paths: *const *const c_char,
    file_paths_len: size_t,
    tags: *const *const c_char,
    tags_len: size_t,
    out_results: *mut *mut FfiVectorResult,
    out_len: *mut size_t,
) -> *mut FFIError {
    if vs.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null VectorSearch handle")
        )));
    }
    if query.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null query")
        )));
    }
    if out_results.is_null() || out_len.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null output")
        )));
    }

    let vs_ref = unsafe { &mut *vs };
    let query_str = match unsafe { cstr_to_string(query) } {
        Ok(s) => s,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };
    let file_paths_vec = match unsafe { cstr_array_to_vec(file_paths, file_paths_len) } {
        Ok(v) => v,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };
    let tags_vec = match unsafe { cstr_array_to_vec(tags, tags_len) } {
        Ok(v) => v,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };

    let results = match vs_ref.inner.search(&query_str, k, file_paths_vec.as_deref(), tags_vec.as_deref()) {
        Ok(r) => r,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };

    let ffi_results: Vec<FfiVectorResult> = results.into_iter()
        .map(FfiVectorResult::from_vector_result)
        .collect();

    let len = ffi_results.len();
    let mut boxed = ffi_results.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);

    unsafe { *out_results = ptr; *out_len = len; }
    ptr::null_mut()
}

#[no_mangle]
pub extern "C" fn vector_search_search_by_embedding(
    vs: *mut VectorSearchHandle,
    embedding: *const f64,
    embedding_dim: size_t,
    k: int64_t,
    file_paths: *const *const c_char,
    file_paths_len: size_t,
    out_results: *mut *mut FfiVectorResult,
    out_len: *mut size_t,
) -> *mut FFIError {
    if vs.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null VectorSearch handle")
        )));
    }
    if embedding.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null embedding")
        )));
    }
    if out_results.is_null() || out_len.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null output")
        )));
    }

    let vs_ref = unsafe { &mut *vs };
    let embedding_slice = unsafe { slice::from_raw_parts(embedding, embedding_dim) };
    let embedding_f32: Vec<f32> = embedding_slice.iter().map(|&x| x as f32).collect();
    let file_paths_vec = match unsafe { cstr_array_to_vec(file_paths, file_paths_len) } {
        Ok(v) => v,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };

    let results = match vs_ref.inner.search_by_embedding(&embedding_f32, k, file_paths_vec.as_deref()) {
        Ok(r) => r,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };

    let ffi_results: Vec<FfiVectorResult> = results.into_iter()
        .map(FfiVectorResult::from_vector_result)
        .collect();

    let len = ffi_results.len();
    let mut boxed = ffi_results.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);

    unsafe { *out_results = ptr; *out_len = len; }
    ptr::null_mut()
}

#[no_mangle]
pub extern "C" fn vector_search_get_similar_chunks(
    vs: *mut VectorSearchHandle,
    chunk_id: *const c_char,
    k: int64_t,
    out_results: *mut *mut FfiVectorResult,
    out_len: *mut size_t,
) -> *mut FFIError {
    if vs.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null VectorSearch handle")
        )));
    }
    if chunk_id.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null chunk_id")
        )));
    }
    if out_results.is_null() || out_len.is_null() {
        return Box::into_raw(Box::new(FFIError::from_error(
            MemoraError::invalid_arg("Null output")
        )));
    }

    let vs_ref = unsafe { &mut *vs };
    let chunk_id_str = match unsafe { cstr_to_string(chunk_id) } {
        Ok(s) => s,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };

    let results = match vs_ref.inner.get_similar_chunks(&chunk_id_str, k) {
        Ok(r) => r,
        Err(e) => return Box::into_raw(Box::new(FFIError::from_error(e))),
    };

    let ffi_results: Vec<FfiVectorResult> = results.into_iter()
        .map(FfiVectorResult::from_vector_result)
        .collect();

    let len = ffi_results.len();
    let mut boxed = ffi_results.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);

    unsafe { *out_results = ptr; *out_len = len; }
    ptr::null_mut()
}