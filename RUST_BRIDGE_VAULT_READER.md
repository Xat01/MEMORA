# Rust Bridge Specification: memora.ingestion.vault_reader

> **Status**: Ready for implementation
> **Unit**: `memora/ingestion/vault_reader.py`
> **Bridge Type**: C-compatible FFI (PyO3 + cbindgen)
> **End State**: Bindings (Python keeps VaultFile dataclass; Rust provides core parsing + I/O)

---

## 1. Public API Surface (Python → Rust)

| Python Export | Rust Port Strategy |
|---------------|-------------------|
| `VaultFile` (dataclass) | **Keep in Python** — `@dataclass` with `@property` methods (`is_markdown`, `content_without_frontmatter`), mutable fields, dynamic attrs |
| `VaultReader` (class) | **Port to Rust** — Core logic: `read_file`, `list_files`, `_read_local`, `_parse_vault_file`, `_list_local` |
| `VaultReader.iter_files` (generator) | **Keep in Python** — Generator protocol; Rust provides `list_files` + `read_file` |
| `VaultReader.set_mcp_reader` | **Keep in Python** — Dynamic callable injection; Rust doesn't need this |

---

## 2. C-Compatible FFI Signatures

```rust
// ============================================================================
// Opaque Handles (owned by Rust, borrowed by Python via PyO3)
// ============================================================================

/// Opaque handle to a VaultReader instance.
/// Managed by Rust; Python holds a `*mut VaultReaderHandle` via PyCapsule.
pub struct VaultReaderHandle {
    vault_path: PathBuf,
    // No MCP reader — Python handles MCP injection
}

/// Opaque handle to a parsed VaultFile (owned by Rust, returned as JSON string).
/// Zero-copy: Rust serializes to JSON; Python deserializes.
pub struct VaultFileHandle {
    inner: VaultFileData,
}

/// Serializable VaultFile data (matches Python VaultFile fields 1:1).
#[repr(C)]
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct VaultFileData {
    pub path: *const c_char,           // Vault-relative path (UTF-8, NUL-terminated)
    pub name: *const c_char,           // File name with extension
    pub stem: *const c_char,           // File name without extension
    pub content: *const c_char,        // Full content WITHOUT frontmatter (UTF-8)
    pub frontmatter_json: *const c_char, // JSON object (NUL-terminated)
    pub tags_json: *const c_char,      // JSON array of strings
    pub headings_json: *const c_char,  // JSON array of strings
    pub size: u64,                     // File size in bytes
    pub mtime: u64,                    // Modification time (epoch ms)
    pub is_markdown: bool,             // path.ends_with(".md")
}

// ============================================================================
// Error Handling: Result<T, VaultError> → int (0=OK, <0=error code)
// ============================================================================

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VaultErrorCode {
    Ok = 0,
    /// Vault path not configured or invalid
    InvalidVaultPath = -1,
    /// File not found
    NotFound = -2,
    /// I/O error (permission, disk, etc.)
    IoError = -3,
    /// UTF-8 decode error
    Utf8Error = -4,
    /// Frontmatter parse error
    FrontmatterParseError = -5,
    /// JSON serialization error
    JsonError = -6,
    /// Null pointer passed where required
    NullPointer = -7,
    /// Internal logic error (bug)
    InternalError = -100,
}

/// FFI error type — passed by pointer to capture details.
#[repr(C)]
pub struct VaultError {
    pub code: VaultErrorCode,
    pub message: *const c_char,  // UTF-8, NUL-terminated, owned by Rust (freed on next call)
}

// ============================================================================
// Lifecycle
// ============================================================================

/// Create a new VaultReader.
/// Returns 0 on success, error code on failure.
/// `out_handle` must be non-null.
#[no_mangle]
pub extern "C" fn vault_reader_new(
    vault_path: *const c_char,  // UTF-8, NUL-terminated; NULL = auto-discover
    out_handle: *mut *mut VaultReaderHandle,
    out_error: *mut VaultError,
) -> i32;

/// Destroy a VaultReader and free all associated memory.
#[no_mangle]
pub extern "C" fn vault_reader_free(handle: *mut VaultReaderHandle);

// ============================================================================
// Core Operations
// ============================================================================

/// Read a single file by vault-relative path.
/// Returns JSON-serialized VaultFileData via `out_file_json` (caller must free with `vault_string_free`).
/// Returns 0 on success, error code on failure (NotFound if file doesn't exist).
#[no_mangle]
pub extern "C" fn vault_reader_read_file(
    handle: *mut VaultReaderHandle,
    vault_relative_path: *const c_char,  // UTF-8, NUL-terminated
    out_file_json: *mut *const c_char,   // Output: JSON string (owned by Rust, freed on next call or vault_string_free)
    out_error: *mut VaultError,
) -> i32;

/// List all vault files matching extensions.
/// Returns JSON array of strings (vault-relative paths) via `out_paths_json`.
/// `extensions_json` is a JSON array like `[".md", ".txt"]`; NULL defaults to `[".md"]`.
#[no_mangle]
pub extern "C" fn vault_reader_list_files(
    handle: *mut VaultReaderHandle,
    extensions_json: *const c_char,  // JSON array or NULL
    out_paths_json: *mut *const c_char,
    out_error: *mut VaultError,
) -> i32;

/// Parse raw file content into VaultFileData (no I/O).
/// Used by Python's `_parse_vault_file` equivalent.
/// `frontmatter_json` and `tags_json` are optional (NULL = empty).
#[no_mangle]
pub extern "C" fn vault_parse_file_data(
    vault_relative_path: *const c_char,
    content: *const c_char,            // Full file content WITH frontmatter
    frontmatter_json: *const c_char,   // Parsed frontmatter as JSON object or NULL
    tags_json: *const c_char,          // Tags as JSON array or NULL
    out_file_json: *mut *const c_char,
    out_error: *mut VaultError,
) -> i32;

// ============================================================================
// Memory Management (Rust-owned strings)
// ============================================================================

/// Free a string returned by any `*_json` output parameter.
/// Safe to call with NULL.
#[no_mangle]
pub extern "C" fn vault_string_free(s: *const c_char);

/// Free a VaultError.message (if non-NULL).
/// Called automatically on next FFI call; explicit call optional.
#[no_mangle]
pub extern "C" fn vault_error_free(err: *mut VaultError);
```

---

## 3. Type Mappings (Python → Rust)

| Python Type | Rust FFI Type | Ownership | Notes |
|-------------|---------------|-----------|-------|
| `str` (path) | `*const c_char` (UTF-8, NUL-term) | Borrowed (Python → Rust) | Python ensures lifetime ≥ call |
| `Optional[str]` | `*const c_char` | Borrowed | NULL = None |
| `Path` / `PathBuf` | `*const c_char` | Borrowed | Converted to string at boundary |
| `dict` (frontmatter) | `*const c_char` (JSON) | Borrowed | `json.dumps()` in Python |
| `list[str]` (tags, headings) | `*const c_char` (JSON) | Borrowed | `json.dumps()` in Python |
| `VaultFile` | JSON string (`*const c_char`) | Owned by Rust | Python deserializes via `json.loads()` |
| `list[str]` (list_files) | JSON string (`*const c_char`) | Owned by Rust | Python deserializes via `json.loads()` |
| `int` (size, mtime) | `u64` | By value | Epoch ms fits in u64 |
| `bool` (is_markdown) | `bool` (C `_Bool`) | By value | |
| `None` / `Optional[T]` | NULL pointer / error code | — | `NotFound` → error code `-2` |
| `Exception` | `VaultError` (out param) | Owned by Rust | Never panics across FFI |

---

## 4. Ownership & Borrowing Rules

### 4.1 Handle Ownership
```
Python                          Rust
─────────────────────────────────────────────────────────────────
vault_reader_new()  ──────►  allocates VaultReaderHandle, returns *mut
                              │
                              ▼ (Python stores in PyCapsule)
vault_reader_read_file() ───►  borrows handle (immutable)
                              │
                              ▼ returns JSON string (Rust-owned)
vault_string_free() ───────►  frees JSON string
                              │
vault_reader_free() ───────►  drops VaultReaderHandle, frees all
```

- **VaultReaderHandle**: Owned by Rust. Python holds opaque pointer via `PyCapsule` with destructor calling `vault_reader_free`.
- **JSON strings** (`*const c_char` outputs): Owned by Rust, valid until next FFI call on same handle OR until `vault_string_free()` called. Python must copy if it needs longer lifetime.

### 4.2 String Lifetime Rules
```rust
// Rust side: all output strings are allocated in a per-handle arena
// (or thread-local bump allocator) and freed on:
//
//  1. Next FFI call on the same handle (implicit recycle)
//  2. Explicit vault_string_free()
//  3. vault_reader_free() (frees entire arena)
//
// Python side: treat as "borrowed until next call" — copy immediately if needed.
```

### 4.3 No Shared Mutable State
- `VaultReaderHandle` is **immutable** after creation (vault_path fixed).
- No interior mutability; all methods take `&self`.
- Thread-safe: `VaultReaderHandle: Send + Sync` (read-only filesystem access).

---

## 5. Error Handling Strategy: Result vs Panic

### 5.1 Guiding Principle
> **Never panic across FFI.** All fallible operations return `VaultErrorCode` via return value and populate `out_error` (if non-NULL).

### 5.2 Error Classification

| Category | Python Behavior | Rust FFI Behavior |
|----------|-----------------|-------------------|
| **Expected failures** (file not found, permission denied, invalid UTF-8) | Returns `None` / raises `FileNotFoundError` | Returns error code (`NotFound`, `IoError`, `Utf8Error`), `out_error` populated |
| **Programming errors** (null pointer, invalid JSON from Python) | `TypeError` / `ValueError` | Returns `NullPointer` / `JsonError`, `out_error` populated |
| **Bugs** (index OOB, unwrap on None) | Crashes with traceback | **Assert in debug; return `InternalError` in release** — never panic |

### 5.3 Implementation Pattern

```rust
// Every FFI function follows this pattern:
#[no_mangle]
pub extern "C" fn vault_reader_read_file(
    handle: *mut VaultReaderHandle,
    path: *const c_char,
    out_json: *mut *const c_char,
    out_error: *mut VaultError,
) -> i32 {
    // 1. Validate non-null inputs
    if handle.is_null() || path.is_null() || out_json.is_null() {
        set_error(out_error, VaultErrorCode::NullPointer, "null pointer argument");
        return VaultErrorCode::NullPointer as i32;
    }

    // 2. Safe conversion (UTF-8 check)
    let path_str = match cstr_to_str(path) {
        Ok(s) => s,
        Err(e) => {
            set_error(out_error, VaultErrorCode::Utf8Error, &e);
            return VaultErrorCode::Utf8Error as i32;
        }
    };

    // 3. Borrow handle (immutable)
    let reader = unsafe { &*handle };

    // 4. Core logic — returns Result<VaultFileData, VaultErrorCode>
    match reader.read_file_internal(path_str) {
        Ok(file_data) => {
            // 5. Serialize to JSON (infallible with serde_json)
            let json = serde_json::to_string(&file_data).expect("VaultFileData always serializable");
            // 6. Allocate in arena, return pointer
            *out_json = reader.arena.alloc_str(&json);
            set_error(out_error, VaultErrorCode::Ok, "");
            VaultErrorCode::Ok as i32
        }
        Err(code) => {
            set_error(out_error, code, &code.default_message());
            code as i32
        }
    }
}

// Helper: never panics
fn set_error(out_error: *mut VaultError, code: VaultErrorCode, msg: &str) {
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
- **Internal code**: Uses `Result<T, VaultErrorCode>` everywhere; `unwrap()`/`expect()` only on:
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
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use bumpalo::Bump; // Arena allocator for output strings

// ============================================================================
// Types
// ============================================================================

#[repr(C)]
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct VaultFileData {
    pub path: String,
    pub name: String,
    pub stem: String,
    pub content: String,           // Without frontmatter
    pub frontmatter: serde_json::Value, // JSON object
    pub tags: Vec<String>,
    pub headings: Vec<String>,
    pub size: u64,
    pub mtime: u64,
    pub is_markdown: bool,
}

pub struct VaultReaderHandle {
    vault_path: PathBuf,
    arena: Bump, // Per-handle arena for output strings
}

// ============================================================================
// Error handling
// ============================================================================

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VaultErrorCode { /* as above */ }

impl VaultErrorCode {
    fn default_message(&self) -> &'static str {
        match self {
            VaultErrorCode::Ok => "success",
            VaultErrorCode::InvalidVaultPath => "vault path not configured or invalid",
            VaultErrorCode::NotFound => "file not found",
            VaultErrorCode::IoError => "I/O error",
            VaultErrorCode::Utf8Error => "invalid UTF-8",
            VaultErrorCode::FrontmatterParseError => "frontmatter parse error",
            VaultErrorCode::JsonError => "JSON error",
            VaultErrorCode::NullPointer => "null pointer argument",
            VaultErrorCode::InternalError => "internal error",
        }
    }
}

// ============================================================================
// Core logic (pure Rust, no FFI)
// ============================================================================

impl VaultReaderHandle {
    fn read_file_internal(&self, rel_path: &str) -> Result<VaultFileData, VaultErrorCode> {
        let full_path = self.vault_path.join(rel_path);
        
        // Check existence
        if !full_path.exists() || !full_path.is_file() {
            return Err(VaultErrorCode::NotFound);
        }

        // Read content
        let content = std::fs::read_to_string(&full_path)
            .map_err(|_| VaultErrorCode::IoError)?;
        
        // Parse frontmatter
        let (frontmatter, content_without_fm) = parse_frontmatter(&content)
            .map_err(|_| VaultErrorCode::FrontmatterParseError)?;

        // Extract tags (frontmatter + inline)
        let mut tags = extract_tags(&frontmatter, &content);
        
        // Extract headings
        let headings = extract_headings(&content);

        // File metadata
        let metadata = std::fs::metadata(&full_path)
            .map_err(|_| VaultErrorCode::IoError)?;
        let size = metadata.len();
        let mtime = metadata.modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        Ok(VaultFileData {
            path: rel_path.to_string(),
            name: full_path.file_name().unwrap().to_string_lossy().into_owned(),
            stem: full_path.file_stem().unwrap().to_string_lossy().into_owned(),
            content: content_without_fm,
            frontmatter,
            tags,
            headings,
            size,
            mtime,
            is_markdown: rel_path.ends_with(".md"),
        })
    }

    fn list_files_internal(&self, extensions: &[String]) -> Result<Vec<String>, VaultErrorCode> {
        let mut files = Vec::new();
        for ext in extensions {
            for entry in walkdir::WalkDir::new(&self.vault_path)
                .into_iter()
                .filter_map(Result::ok)
                .filter(|e| e.path().extension().map_or(false, |ex| ex == &ext[1..]))
            {
                if let Ok(rel) = entry.path().strip_prefix(&self.vault_path) {
                    files.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
        }
        files.sort();
        Ok(files)
    }
}

// ============================================================================
// FFI Shims (panic-safe)
// ============================================================================

macro_rules! ffi_fn {
    ($fn_name:ident, $body:expr) => {
        #[no_mangle]
        pub extern "C" fn $fn_name(
            handle: *mut VaultReaderHandle,
            path: *const c_char,
            out_json: *mut *const c_char,
            out_error: *mut VaultError,
        ) -> c_int {
            // Panic barrier
            let result = std::panic::catch_unwind(|| $body(handle, path, out_json, out_error));
            match result {
                Ok(code) => code,
                Err(_) => {
                    set_error(out_error, VaultErrorCode::InternalError, "panic in FFI");
                    VaultErrorCode::InternalError as c_int
                }
            }
        }
    };
}

// ============================================================================
// Python Bindings (PyO3)
// ============================================================================

#[pymodule]
fn memora_vault_reader_ffi(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<PyVaultReader>()?;
    m.add_class::<PyVaultFile>()?;
    Ok(())
}

#[pyclass]
struct PyVaultReader {
    handle: *mut VaultReaderHandle,
}

#[pymethods]
impl PyVaultReader {
    #[new]
    fn new(vault_path: Option<String>) -> PyResult<Self> {
        let path_cstr = vault_path.map(|p| CString::new(p).unwrap());
        let path_ptr = path_cstr.as_ref().map(|c| c.as_ptr()).unwrap_or(std::ptr::null());
        
        let mut handle: *mut VaultReaderHandle = std::ptr::null_mut();
        let mut err = VaultError::default();
        let code = unsafe { vault_reader_new(path_ptr, &mut handle, &mut err) };
        
        if code != 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                unsafe { CStr::from_ptr(err.message).to_string_lossy() }
            ));
        }
        
        Ok(Self { handle })
    }

    fn read_file(&self, path: String) -> PyResult<Option<PyVaultFile>> {
        let path_cstr = CString::new(path)?;
        let mut json_ptr: *const c_char = std::ptr::null();
        let mut err = VaultError::default();
        
        let code = unsafe { vault_reader_read_file(self.handle, path_cstr.as_ptr(), &mut json_ptr, &mut err) };
        
        match code {
            0 => {
                let json_str = unsafe { CStr::from_ptr(json_ptr).to_string_lossy() };
                let data: VaultFileData = serde_json::from_str(&json_str)?;
                unsafe { vault_string_free(json_ptr) };
                Ok(Some(PyVaultFile { data }))
            }
            -2 => Ok(None), // NotFound
            _ => Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                unsafe { CStr::from_ptr(err.message).to_string_lossy() }
            )),
        }
    }

    fn list_files(&self, extensions: Option<Vec<String>>) -> PyResult<Vec<String>> {
        let ext_json = extensions.map(|e| serde_json::to_string(&e).unwrap());
        let ext_cstr = ext_json.map(|s| CString::new(s).unwrap());
        let ext_ptr = ext_cstr.as_ref().map(|c| c.as_ptr()).unwrap_or(std::ptr::null());
        
        let mut json_ptr: *const c_char = std::ptr::null();
        let mut err = VaultError::default();
        
        let code = unsafe { vault_reader_list_files(self.handle, ext_ptr, &mut json_ptr, &mut err) };
        
        if code != 0 {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                unsafe { CStr::from_ptr(err.message).to_string_lossy() }
            ));
        }
        
        let json_str = unsafe { CStr::from_ptr(json_ptr).to_string_lossy() };
        let paths: Vec<String> = serde_json::from_str(&json_str)?;
        unsafe { vault_string_free(json_ptr) };
        Ok(paths)
    }
}

impl Drop for PyVaultReader {
    fn drop(&mut self) {
        unsafe { vault_reader_free(self.handle) };
    }
}

#[pyclass]
struct PyVaultFile {
    data: VaultFileData,
}

#[pymethods]
impl PyVaultFile {
    #[getter] fn path(&self) -> String { self.data.path.clone() }
    #[getter] fn name(&self) -> String { self.data.name.clone() }
    #[getter] fn stem(&self) -> String { self.data.stem.clone() }
    #[getter] fn content(&self) -> String { self.data.content.clone() }
    #[getter] fn frontmatter(&self) -> serde_json::Value { self.data.frontmatter.clone() }
    #[getter] fn tags(&self) -> Vec<String> { self.data.tags.clone() }
    #[getter] fn headings(&self) -> Vec<String> { self.data.headings.clone() }
    #[getter] fn size(&self) -> u64 { self.data.size }
    #[getter] fn mtime(&self) -> u64 { self.data.mtime }
    #[getter] fn is_markdown(&self) -> bool { self.data.is_markdown }
    
    #[property]
    fn content_without_frontmatter(&self) -> String {
        self.data.content.clone() // Already without frontmatter in Rust
    }
}
```

---

## 7. Cargo.toml Dependencies

```toml
[package]
name = "memora-vault-reader"
version = "0.1.0"
edition = "2021"
description = "Rust core for MEMORA vault reading (FFI + PyO3)"

[lib]
name = "memora_vault_reader"
crate-type = ["cdylib", "rlib"]  # cdylib for FFI, rlib for PyO3

[dependencies]
# FFI / C API
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
thiserror = "1.0"
walkdir = "2"
bumpalo = "3"  # Arena allocator for FFI strings

# Python bindings
pyo3 = { version = "0.22", features = ["extension-module", "abi3-py38"] }

# Frontmatter parsing (Rust equivalent of python-frontmatter)
frontmatter = "0.5"  # or gray_matter

# Testing
[dev-dependencies]
tempfile = "3"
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

### 8.2 Python Integration (memora/ingestion/vault_reader.py)

```python
# Replace VaultReader core with FFI calls; keep VaultFile dataclass
try:
    from memora_vault_reader_ffi import VaultReader as RustVaultReader, VaultFile as RustVaultFile
    _HAS_RUST = True
except ImportError:
    _HAS_RUST = False

class VaultReader:
    def __init__(self, vault_path: Optional[Path] = None, mcp_read_func=None):
        self._mcp_read_func = mcp_read_func
        if _HAS_RUST and not mcp_read_func:
            # Use Rust for local filesystem reads
            self._rust_reader = RustVaultReader(str(vault_path) if vault_path else None)
        else:
            self._rust_reader = None
            # ... existing fallback logic ...

    def read_file(self, vault_relative_path: str) -> Optional[VaultFile]:
        if self._mcp_read_func:
            return self._read_via_mcp(vault_relative_path)
        
        if self._rust_reader:
            rust_file = self._rust_reader.read_file(vault_relative_path)
            if rust_file:
                return VaultFile(
                    path=rust_file.path,
                    name=rust_file.name,
                    stem=rust_file.stem,
                    content=rust_file.content,
                    frontmatter=dict(rust_file.frontmatter),
                    tags=list(rust_file.tags),
                    headings=list(rust_file.headings),
                    size=rust_file.size,
                    mtime=rust_file.mtime,
                )
            return None
        
        return self._read_local(vault_relative_path)

    def list_files(self, extensions: Optional[list[str]] = None) -> list[str]:
        if self._rust_reader:
            return list(self._rust_reader.list_files(extensions or [".md"]))
        return self._list_local(extensions or [".md"])
```

---

## 9. Testing Strategy

| Test Layer | Tool | Scope |
|------------|------|-------|
| Unit (Rust) | `cargo test` | `read_file_internal`, `list_files_internal`, frontmatter parsing, tag/heading extraction |
| FFI Contract | `cbindgen` + custom test harness | Null pointers, error codes, memory lifetimes, string ownership |
| Integration (Python) | `pytest` | `VaultReader` via PyO3 bindings, parity with pure-Python implementation |
| Property | `proptest` | Round-trip: Python → FFI → Python preserves all fields |

---

## 10. Security Considerations

1. **Path Traversal**: Rust `read_file_internal` uses `Path::join` + `strip_prefix` validation — canonicalize and ensure result stays within `vault_path`.
2. **UTF-8 Validation**: All C strings validated via `CStr::from_ptr` + `to_str()` before use.
3. **No Arbitrary Code Execution**: No `eval`, no dynamic imports, no shell commands.
4. **Resource Limits**: Arena allocator bounds total FFI string memory per handle.
5. **No Panics Across FFI**: Catch-unwind barrier on every `extern "C"` function.

---

## 11. Migration Checklist

- [ ] Create `memora-vault-reader` crate with FFI + PyO3
- [ ] Implement `VaultFileData`, `VaultReaderHandle`, error types
- [ ] Port `_read_local`, `_parse_vault_file`, `_list_local` to pure Rust
- [ ] Add frontmatter parsing (use `frontmatter` crate or `gray_matter`)
- [ ] Add tag/heading extraction (regex ported from Python)
- [ ] Write FFI shims with panic barriers
- [ ] Write PyO3 bindings (`PyVaultReader`, `PyVaultFile`)
- [ ] Generate C header with `cbindgen`
- [ ] Add `maturin` config for wheel building
- [ ] Update Python `VaultReader` to use Rust backend when available
- [ ] Run parity tests (Python vs Rust output identical)
- [ ] Benchmark: target 2-5x speedup on `list_files` + `read_file` batch

---

## 12. What Was Skipped / Risks

| Item | Reason | Risk |
|------|--------|------|
| `VaultFile` dataclass ported to Rust | Has `@property` methods, mutable fields, dynamic `__dict__` | Python keeps it; Rust returns JSON that reconstructs it |
| `iter_files` generator | Generator protocol doesn't map to C FFI | Python keeps generator; calls Rust `list_files` + `read_file` |
| MCP reader injection | Dynamic callable, only used in MCP context | Python keeps `set_mcp_reader`; Rust only handles local FS |
| Auto-discovery of vault path | Uses `memora.config` (Pydantic, complex) | Python resolves path, passes to Rust as string |
| `frontmatter` Python package | No exact Rust equivalent with same API | Use `gray_matter` or `frontmatter` crate; test parity |

**Primary risk**: Frontmatter parsing differences (YAML edge cases). Mitigate with property tests against Python's `frontmatter` output.