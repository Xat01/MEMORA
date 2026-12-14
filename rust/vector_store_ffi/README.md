# vector_store_ffi

C-compatible FFI bridge for `memora.storage.vector_store`.

Provides a high-performance, thread-safe Rust implementation of ChromaDB-based vector storage with a C API that can be called from Python, C, C++, or any language with C FFI support.

## Features

- **C-compatible FFI** - Pure C API with opaque handles, no C++ name mangling
- **Thread-safe** - Multiple threads can use the same `VectorStoreHandle` concurrently
- **Zero-copy where possible** - Embeddings passed as raw pointers to avoid unnecessary copies
- **Result-based error handling** - No panics across FFI boundary; all errors returned as error codes
- **Memory safe** - Rust's ownership model prevents use-after-free, double-free, buffer overflows
- **ChromaDB compatible** - Uses the same ChromaDB client library as the Python version

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Python Application                       │
│  (memora.storage.vector_store.VectorStore API)             │
└─────────────────────────┬───────────────────────────────────┘
                          │ ctypes / cffi
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                  vector_store_ffi (Rust)                    │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │ C FFI Layer │  │  Registry   │  │  VectorStoreInner   │  │
│  │ (extern "C")│──│ (Arc<Mutex>)│──│ (chromadb::Client)  │  │
│  └─────────────┘  └─────────────┘  └─────────────────────┘  │
└─────────────────────────┬───────────────────────────────────┘
                          │ chromadb crate
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                    ChromaDB Server                          │
│              (Embedded in-process via chromadb)             │
└─────────────────────────────────────────────────────────────┘
```

## Building

```bash
# Build release version
cargo build --release -p vector_store_ffi

# Generate C headers (requires headers feature)
cargo build --release -p vector_store_ffi --features headers
```

The shared library will be at:
- Linux: `target/release/libvector_store_ffi.so`
- macOS: `target/release/libvector_store_ffi.dylib`
- Windows: `target/release/vector_store_ffi.dll`

C headers will be at: `include/vector_store_ffi.h`

## C API Reference

### Types

```c
// Opaque handles
typedef void* VectorStoreHandle;
typedef void* QueryResultsHandle;

// Error codes
typedef enum {
    VECTOR_STORE_SUCCESS = 0,
    VECTOR_STORE_INVALID_ARGUMENT = 1,
    VECTOR_STORE_NOT_INITIALIZED = 2,
    VECTOR_STORE_CHROMADB_ERROR = 3,
    VECTOR_STORE_SERIALIZATION_ERROR = 4,
    VECTOR_STORE_OUT_OF_MEMORY = 5,
    VECTOR_STORE_INVALID_HANDLE = 6,
    VECTOR_STORE_COLLECTION_NOT_FOUND = 7,
    VECTOR_STORE_INVALID_UTF8 = 8,
} VectorStoreErrorCode;

// Result structure (returned by all functions)
typedef struct {
    VectorStoreErrorCode code;
    char* message;  // NULL on success, allocated error string on failure
} VectorStoreResult;

// Configuration for creation
typedef struct {
    const char* persist_path;        // Required: ChromaDB persistence directory
    const char* collection_name;     // Optional: default "memora_vault"
    const char* embedding_model;     // Optional: default "nomic-embed-text"
    int embedding_dimensions;        // Optional: default 768
} VectorStoreConfig;

// Query parameters
typedef struct {
    const double** query_embeddings;  // Array of pointers to embedding arrays
    const size_t* embedding_lengths;  // Length of each embedding array
    size_t num_queries;               // Number of query embeddings
    int k;                            // Number of results to return
    const char* where_filter;         // JSON metadata filter (optional)
    const char* where_document_filter; // JSON document filter (optional)
} QueryParams;

// Collection info
typedef struct {
    char* name;
    size_t count;
    char* embedding_model;
    char* embedding_dimensions;
    char* description;
} CollectionInfo;
```

### Functions

#### Creation & Destruction

```c
// Create a new VectorStore instance
VectorStoreHandle vector_store_create(
    const VectorStoreConfig* config,
    VectorStoreResult* result
);

// Free a VectorStore instance
void vector_store_free(
    VectorStoreHandle handle,
    VectorStoreResult* result
);
```

#### Vector Operations

```c
// Add embeddings
void vector_store_add(
    VectorStoreHandle handle,
    const char** ids,
    const double** embeddings,
    size_t embedding_dim,
    const char** metadatas,  // JSON strings
    const char** documents,
    size_t count,
    VectorStoreResult* result
);

// Query similar vectors
void vector_store_query(
    VectorStoreHandle handle,
    const QueryParams* params,
    QueryResultsHandle* results,
    VectorStoreResult* result
);

// Free query results
void vector_store_query_results_free(QueryResultsHandle handle);

// Get vectors by IDs
void vector_store_get(
    VectorStoreHandle handle,
    const char** ids,
    size_t count,
    QueryResultsHandle* results,
    VectorStoreResult* result
);

// Delete vectors by IDs
void vector_store_delete(
    VectorStoreHandle handle,
    const char** ids,
    size_t count,
    VectorStoreResult* result
);

// Delete vectors by metadata filter
void vector_store_delete_by_metadata(
    VectorStoreHandle handle,
    const char* where_filter,  // JSON string
    VectorStoreResult* result
);
```

#### Collection Operations

```c
// Get total count
size_t vector_store_count(
    VectorStoreHandle handle,
    VectorStoreResult* result
);

// Peek at first N vectors
void vector_store_peek(
    VectorStoreHandle handle,
    int limit,
    QueryResultsHandle* results,
    VectorStoreResult* result
);

// Update metadata
void vector_store_update_metadata(
    VectorStoreHandle handle,
    const char** ids,
    const char** metadatas,  // JSON strings
    size_t count,
    VectorStoreResult* result
);

// Reset collection
void vector_store_reset(
    VectorStoreHandle handle,
    VectorStoreResult* result
);

// Get collection info
void vector_store_get_collection_info(
    VectorStoreHandle handle,
    CollectionInfo* info,
    VectorStoreResult* result
);
```

#### Memory Management

```c
// Free a C string allocated by the library
void vector_store_free_string(char* s);

// Free CollectionInfo strings
void vector_store_free_collection_info(CollectionInfo* info);

// Get error message from result
const char* vector_store_get_error(const VectorStoreResult* result);
```

## Python Usage

```python
from vector_store_ffi import VectorStore

# Create store
store = VectorStore(
    persist_path="./data/chromadb",
    collection_name="my_collection",
    embedding_model="nomic-embed-text",
    embedding_dimensions=768,
)

# Add embeddings
store.add(
    ids=["vec1", "vec2", "vec3"],
    embeddings=[
        [0.1] * 768,
        [0.2] * 768,
        [0.3] * 768,
    ],
    metadatas=[
        {"file_path": "a.md", "chunk_index": 0},
        {"file_path": "b.md", "chunk_index": 0},
        {"file_path": "a.md", "chunk_index": 1},
    ],
    documents=[
        "Document about machine learning",
        "Document about web development",
        "Another document about ML",
    ],
)

# Query
results = store.query(
    query_embeddings=[[0.1] * 768],
    k=2,
    where={"file_path": "a.md"},  # Optional metadata filter
)

# Get collection info
info = store.get_collection_info()
print(f"Collection: {info['name']}, Count: {info['count']}")

# Clean up
store.close()
```

## Error Handling

All FFI functions follow the same pattern:

1. Return `VectorStoreErrorCode` (0 = success)
2. Populate `VectorStoreResult` with error details on failure
3. Error message accessed via `vector_store_get_error()` or `result.message`

```c
VectorStoreResult result;
VectorStoreHandle handle = vector_store_create(&config, &result);

if (result.code != VECTOR_STORE_SUCCESS) {
    const char* error = vector_store_get_error(&result);
    fprintf(stderr, "Error: %s\n", error);
    // error string is owned by result, freed with vector_store_free_string
    return 1;
}
```

## Memory Ownership Rules

| Resource | Owner | Freed By |
|----------|-------|----------|
| `VectorStoreHandle` | Caller | `vector_store_free()` |
| `QueryResultsHandle` | Caller | `vector_store_query_results_free()` |
| Strings in `CollectionInfo` | Library | `vector_store_free_collection_info()` |
| `result.message` | Library | `vector_store_free_string()` |
| Input strings (`config`, `ids`, etc.) | Caller | Caller (not freed by library) |
| Input embeddings arrays | Caller | Caller (not freed by library) |

**Critical**: Never free input pointers passed to the library. The library only frees strings it allocates (output strings).

## Thread Safety

- `VectorStoreHandle` is **thread-safe** - protected by internal `Arc<Mutex<>>`
- Multiple threads can call functions on the same handle concurrently
- `QueryResultsHandle` is **NOT thread-safe** - don't share between threads
- Each thread should call `vector_store_query()` to get its own results handle

## Performance Considerations

1. **Batch operations** - Use `vector_store_add()` with multiple vectors at once
2. **Reuse handles** - Create once, use many times
3. **Avoid small queries** - Batch multiple query embeddings in one `vector_store_query()` call
4. **Embedding dimensions** - Must match collection configuration (default 768)

## Migration from Python VectorStore

The Python wrapper in `python/vector_store_ffi.py` provides a drop-in replacement:

```python
# Old
from memora.storage.vector_store import VectorStore

# New (same API)
from vector_store_ffi import VectorStore

store = VectorStore(persist_path="./data/chromadb")
# ... rest of API is identical
```

## Building from Source

Requirements:
- Rust 1.75+
- ChromaDB development libraries (included via `chromadb` crate)

```bash
git clone https://github.com/yourorg/memora
cd memora/rust/vector_store_ffi
cargo build --release
```

## License

MIT