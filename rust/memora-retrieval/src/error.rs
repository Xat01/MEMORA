//! Error types for MEMORA Retrieval

use thiserror::Error;

/// Result type alias for MEMORA operations
pub type Result<T> = std::result::Result<T, MemoraError>;

/// Error codes matching the FFI enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum MemoraErrorCode {
    Ok = 0,
    InvalidArg = 1,
    NotFound = 2,
    EmbeddingUnavailable = 3,
    Storage = 4,
    Config = 5,
    Internal = 99,
}

impl MemoraErrorCode {
    /// Convert to raw integer for FFI
    pub fn as_i32(self) -> i32 {
        self as i32
    }

    /// Create from raw integer (for FFI)
    pub fn from_i32(code: i32) -> Self {
        match code {
            0 => Self::Ok,
            1 => Self::InvalidArg,
            2 => Self::NotFound,
            3 => Self::EmbeddingUnavailable,
            4 => Self::Storage,
            5 => Self::Config,
            _ => Self::Internal,
        }
    }
}

/// Main error type for MEMORA Retrieval
#[derive(Error, Debug)]
pub enum MemoraError {
    #[error("Invalid argument: {0}")]
    InvalidArg(String),

    #[error("Not found: {0}")]
    NotFound(String),

    #[error("Embedding provider unavailable: {0}")]
    EmbeddingUnavailable(String),

    #[error("Storage error: {0}")]
    Storage(String),

    #[error("Configuration error: {0}")]
    Config(String),

    #[error("Internal error: {0}")]
    Internal(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    #[error("UTF-8 error: {0}")]
    Utf8(#[from] std::str::Utf8Error),

    #[error("String conversion error: {0}")]
    StringConversion(#[from] std::string::FromUtf8Error),
}

impl MemoraError {
    /// Get the error code
    pub fn code(&self) -> MemoraErrorCode {
        match self {
            Self::InvalidArg(_) => MemoraErrorCode::InvalidArg,
            Self::NotFound(_) => MemoraErrorCode::NotFound,
            Self::EmbeddingUnavailable(_) => MemoraErrorCode::EmbeddingUnavailable,
            Self::Storage(_) => MemoraErrorCode::Storage,
            Self::Config(_) => MemoraErrorCode::Config,
            _ => MemoraErrorCode::Internal,
        }
    }

    /// Create a new InvalidArg error
    pub fn invalid_arg(msg: impl Into<String>) -> Self {
        Self::InvalidArg(msg.into())
    }

    /// Create a new NotFound error
    pub fn not_found(msg: impl Into<String>) -> Self {
        Self::NotFound(msg.into())
    }

    /// Create a new EmbeddingUnavailable error
    pub fn embedding_unavailable(msg: impl Into<String>) -> Self {
        Self::EmbeddingUnavailable(msg.into())
    }

    /// Create a new Storage error
    pub fn storage(msg: impl Into<String>) -> Self {
        Self::Storage(msg.into())
    }

    /// Create a new Config error
    pub fn config(msg: impl Into<String>) -> Self {
        Self::Config(msg.into())
    }

    /// Create a new Internal error
    pub fn internal(msg: impl Into<String>) -> Self {
        Self::Internal(msg.into())
    }
}

/// FFI-compatible error struct
#[repr(C)]
#[derive(Debug)]
pub struct FFIError {
    pub code: i32,
    pub message: *mut std::os::raw::c_char,
}

impl FFIError {
    /// Create a new FFI error from a MemoraError
    pub fn from_error(err: MemoraError) -> Self {
        let msg = err.to_string();
        let c_msg = std::ffi::CString::new(msg).unwrap_or_else(|_| {
            std::ffi::CString::new("Failed to create error message").unwrap()
        });
        Self {
            code: err.code().as_i32(),
            message: c_msg.into_raw(),
        }
    }

    /// Create a success (OK) error
    pub fn ok() -> Self {
        Self {
            code: MemoraErrorCode::Ok.as_i32(),
            message: std::ptr::null_mut(),
        }
    }

    /// Check if this is an error (non-OK)
    pub fn is_err(&self) -> bool {
        self.code != MemoraErrorCode::Ok.as_i32()
    }
}

/// Free an FFI error (called from C)
#[no_mangle]
pub unsafe extern "C" fn memora_error_free(err: *mut FFIError) {
    if !err.is_null() {
        let err = Box::from_raw(err);
        if !err.message.is_null() {
            let _ = std::ffi::CString::from_raw(err.message);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_codes() {
        assert_eq!(MemoraErrorCode::Ok.as_i32(), 0);
        assert_eq!(MemoraErrorCode::InvalidArg.as_i32(), 1);
        assert_eq!(MemoraErrorCode::NotFound.as_i32(), 2);
    }

    #[test]
    fn test_error_from_i32() {
        assert_eq!(MemoraErrorCode::from_i32(0), MemoraErrorCode::Ok);
        assert_eq!(MemoraErrorCode::from_i32(1), MemoraErrorCode::InvalidArg);
        assert_eq!(MemoraErrorCode::from_i32(999), MemoraErrorCode::Internal);
    }

    #[test]
    fn test_error_code_mapping() {
        let err = MemoraError::invalid_arg("test");
        assert_eq!(err.code(), MemoraErrorCode::InvalidArg);

        let err = MemoraError::not_found("test");
        assert_eq!(err.code(), MemoraErrorCode::NotFound);
    }
}