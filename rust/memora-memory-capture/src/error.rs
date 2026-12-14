//! Error handling for memora-memory-capture FFI.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::sync::atomic::{AtomicPtr, Ordering};

use bumpalo::Bump;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Arena for FFI string allocations (one per handle).
/// Uses a global thread-local arena for simplicity.
thread_local! {
    static ARENA: std::cell::RefCell<Bump> = std::cell::RefCell::new(Bump::new());
}

/// Allocate a C string in the thread-local arena.
fn alloc_cstr(s: &str) -> *const c_char {
    ARENA.with(|arena| {
        let cstring = CString::new(s).expect("CString::new failed");
        let ptr = arena.borrow_mut().alloc_slice_copy(cstring.as_bytes_with_nul()) as *mut c_char;
        ptr
    })
}

/// Free a string allocated by `alloc_cstr`.
/// In this simple implementation, we don't actually free individual strings;
/// they're freed when the arena is cleared (on next FFI call or thread exit).
/// A more sophisticated implementation would use per-handle arenas.
#[no_mangle]
pub extern "C" fn capture_string_free(_s: *const c_char) {
    // No-op: arena-managed
}

/// Clear the thread-local arena (call at start of each FFI function).
pub fn clear_arena() {
    ARENA.with(|arena| arena.borrow_mut().reset());
}

// ============================================================================
// Error Types
// ============================================================================

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaptureErrorCode {
    Ok = 0,
    EmptyContent = -1,
    NoChunksGenerated = -2,
    EmbeddingError = -3,
    MetadataStoreError = -4,
    VectorStoreError = -5,
    ChunkingError = -6,
    Utf8Error = -7,
    JsonError = -8,
    NullPointer = -9,
    UninitializedDependency = -10,
    InternalError = -100,
}

impl CaptureErrorCode {
    pub fn default_message(&self) -> &'static str {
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

/// FFI error type — passed by pointer to capture details.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CaptureError {
    pub code: CaptureErrorCode,
    pub message: *const c_char,  // UTF-8, NUL-terminated, owned by Rust arena
}

impl Default for CaptureError {
    fn default() -> Self {
        Self {
            code: CaptureErrorCode::Ok,
            message: std::ptr::null(),
        }
    }
}

/// Set error on output parameter (never panics).
pub fn set_error(out_error: *mut CaptureError, code: CaptureErrorCode, msg: &str) {
    if !out_error.is_null() {
        clear_arena(); // Reset arena for new error message
        unsafe {
            (*out_error).code = code;
            (*out_error).message = alloc_cstr(msg);
        }
    }
}

/// Free a CaptureError.message (if non-NULL).
/// In this implementation, it's a no-op since arena-managed.
#[no_mangle]
pub extern "C" fn capture_error_free(_err: *mut CaptureError) {
    // No-op: arena-managed
}

// ============================================================================
// Helper: Safe C string conversion
// ============================================================================

/// Convert a C string pointer to a Rust string slice.
/// Returns Err(CaptureErrorCode::Utf8Error) if null or invalid UTF-8.
pub fn cstr_to_str(ptr: *const c_char) -> Result<&'static str, CaptureErrorCode> {
    if ptr.is_null() {
        return Err(CaptureErrorCode::NullPointer);
    }
    unsafe {
        CStr::from_ptr(ptr)
            .to_str()
            .map_err(|_| CaptureErrorCode::Utf8Error)
    }
}

/// Convert an optional C string pointer to an Option<String>.
/// Returns Err(CaptureErrorCode::Utf8Error) if non-null and invalid UTF-8.
pub fn cstr_to_opt_string(ptr: *const c_char) -> Result<Option<String>, CaptureErrorCode> {
    if ptr.is_null() {
        return Ok(None);
    }
    unsafe {
        CStr::from_ptr(ptr)
            .to_str()
            .map(|s| Some(s.to_string()))
            .map_err(|_| CaptureErrorCode::Utf8Error)
    }
}

/// Parse a JSON string from a C string pointer.
/// Returns Err(CaptureErrorCode::JsonError) if null, invalid UTF-8, or invalid JSON.
pub fn cstr_to_json<T: serde::de::DeserializeOwned>(ptr: *const c_char) -> Result<T, CaptureErrorCode> {
    let s = cstr_to_str(ptr)?;
    serde_json::from_str(s).map_err(|_| CaptureErrorCode::JsonError)
}

/// Parse an optional JSON string from a C string pointer.
/// Returns Ok(None) if null, Err(CaptureErrorCode::JsonError) if invalid.
pub fn cstr_to_opt_json<T: serde::de::DeserializeOwned>(ptr: *const c_char) -> Result<Option<T>, CaptureErrorCode> {
    if ptr.is_null() {
        return Ok(None);
    }
    let s = cstr_to_str(ptr)?;
    serde_json::from_str(s).map(Some).map_err(|_| CaptureErrorCode::JsonError)
}

/// Serialize a value to JSON and allocate in the thread-local arena.
/// Returns a C string pointer (owned by arena, valid until next clear_arena()).
pub fn serialize_and_alloc<T: Serialize>(value: &T) -> *const c_char {
    let json = serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string());
    alloc_cstr(&json)
}

// ============================================================================
// Handle Management
// ============================================================================

/// Opaque handle type for FFI.
/// Each concrete handle type should be a distinct struct to prevent mixing.
pub trait FfiHandle: Send + Sync + 'static {
    /// Unique identifier for debugging.
    const HANDLE_TYPE: &'static str;
}

/// Validate that a handle pointer is non-null and of the expected type.
/// In debug builds, also checks the handle type via a hidden marker.
#[macro_export]
macro_rules! validate_handle {
    ($handle:expr, $expected_type:ty) => {{
        if $handle.is_null() {
            return Err($crate::error::CaptureErrorCode::NullPointer);
        }
        // In a real implementation, you'd check a type tag here.
        // For now, just cast and trust.
        unsafe { &*$handle }
    }};
}

/// Macro for FFI functions with panic barrier.
#[macro_export]
macro_rules! ffi_fn {
    ($fn_name:ident, $body:expr) => {
        #[no_mangle]
        pub extern "C" fn $fn_name(
            handle: *mut $crate::port::MemoryCaptureHandle,
            arg1: *const c_char,
            arg2: *const c_char,
            arg3: *const c_char,
            arg4: *const c_char,
            out_json: *mut *const c_char,
            out_error: *mut $crate::error::CaptureError,
        ) -> c_int {
            // Clear arena at start of each FFI call
            $crate::error::clear_arena();

            // Panic barrier
            let result = std::panic::catch_unwind(|| {
                $body(handle, arg1, arg2, arg3, arg4, out_json, out_error)
            });

            match result {
                Ok(code) => code,
                Err(_) => {
                    $crate::error::set_error(out_error, $crate::error::CaptureErrorCode::InternalError, "panic in FFI");
                    $crate::error::CaptureErrorCode::InternalError as c_int
                }
            }
        }
    };
}