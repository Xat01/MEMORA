# keyword-search-ffi

C-compatible FFI bridge for `memora.retrieval.keyword_search` with Python bindings via PyO3.

## Features

- **C FFI**: Full C-compatible interface for SQLite FTS5-based keyword search
- **Python bindings**: Native Python extension module via PyO3
- **Error handling**: Result-based error handling (no panics across FFI boundary)
- **Thread-safe**: Connection pooling with mutex-protected access

## Building

```bash
# Build C library only
cargo build --release

# Build with C headers
cargo build --release --features headers

# Build Python extension
cargo build --release --features python
```

## C API

### Types

```c
// Opaque handles
typedef void* KeywordSearchHandle;
typedef void* KeywordResultsHandle;

// Error codes
typedef enum {
    KEYWORD_SEARCH_SUCCESS = 0,
    KEYWORD_SEARCH_INVALID_ARGUMENT = 1,
    KEYWORD_SEARCH_NOT_INITIALIZED = 2,
    KEYWORD_SEARCH_DATABASE_ERROR = 3,
    KEYWORD_SEARCH_SERIALIZATION_ERROR = 4,
    KEYWORD_SEARCH_OUT_OF_MEMORY = 5,
    KEYWORD_SEARCH_INVALID_HANDLE = 6,
    KEYWORD_SEARCH_INVALID_UTF8 = 7,
    KEYWORD_SEARCH_EMPTY_QUERY = 8,
} KeywordSearchErrorCode;

// Configuration
typedef struct {
    const char* db_path;      // Required: path to SQLite database
    int default_k;            // Optional: default number of results (default: 10)
} KeywordSearchConfig;

// Search parameters
typedef struct {
    const char* query;              // Search query (FTS5 syntax)
    int k;                          // Maximum number of results
    const char** file_paths;        // Optional: array of file paths to filter
    size_t file_paths_count;        // Number of file paths in array
} KeywordSearchParams;

// Result entry
typedef struct {
    char* chunk_id;
    char* content;
    char* heading_path;
    char* file_path;
    double rank;    // BM25 score (lower is better)
    double score;   // Normalized score (0-1, higher is better)
} KeywordResult;

// Result container
typedef struct {
    const KeywordResult* results;
    size_t count;
} KeywordResults;

// Result with error info
typedef struct {
    KeywordSearchErrorCode code;
    char* message;  // Null on success, allocated error message on failure
} KeywordSearchResult;
```

### Functions

```c
// Create a new KeywordSearch instance
KeywordSearchHandle keyword_search_create(
    const KeywordSearchConfig* config,
    KeywordSearchResult* result
);

// Free a KeywordSearch instance
void keyword_search_free(
    KeywordSearchHandle handle,
    KeywordSearchResult* result
);

// Perform keyword search
void keyword_search_execute(
    KeywordSearchHandle handle,
    const KeywordSearchParams* params,
    KeywordResultsHandle* results,
    KeywordSearchResult* result
);

// Perform keyword search with context snippets
void keyword_search_execute_with_context(
    KeywordSearchHandle handle,
    const KeywordSearchParams* params,
    int context_chars,
    KeywordResultsHandle* results,
    KeywordSearchResult* result
);

// Free keyword search results
void keyword_search_results_free(KeywordResultsHandle handle);

// Get number of results
size_t keyword_search_results_count(KeywordResultsHandle handle);

// Get result at index
const KeywordResult* keyword_search_results_get(KeywordResultsHandle handle, size_t index);

// Free a C string allocated by this library
void keyword_search_free_string(char* s);

// Get last error message
const char* keyword_search_get_error(const KeywordSearchResult* result);
```

## Python API

```python
from keyword_search_rs import KeywordSearch, KeywordResult

# Create search instance
search = KeywordSearch("./data/memora.db")

# Search
results = search.search("machine learning", k=10)

# Search with context
results = search.search_with_context("machine learning", k=10, context_chars=200)

# Access results
for result in results:
    print(f"{result.file_path}: {result.content[:100]}...")
    print(f"  Score: {result.score:.4f}, Rank: {result.rank:.4f}")
```

## Architecture

### Type Mappings (Python → Rust)

| Python | Rust | C FFI |
|--------|------|-------|
| `str` | `String` | `*const c_char` / `*mut c_char` |
| `int` | `i64` / `usize` | `c_int` / `size_t` |
| `list[str]` | `Vec<String>` | `*const *const c_char` + `size_t` |
| `Optional[T]` | `Option<T>` | Null pointer for `None` |
| `KeywordResult` | `KeywordResult` (struct) | `KeywordResult` (struct) |
| `list[KeywordResult]` | `Vec<KeywordResult>` | `KeywordResults` (struct) |

### Ownership & Borrowing Rules

1. **Creation**: `keyword_search_create` returns an owned handle; caller must call `keyword_search_free`
2. **Search**: `keyword_search_execute` returns an owned `KeywordResultsHandle`; caller must call `keyword_search_results_free`
3. **Strings**: All returned C strings (`*mut c_char`) are owned by caller; must be freed with `keyword_search_free_string`
4. **Results**: `KeywordResult` pointers from `keyword_search_results_get` are valid until `keyword_search_results_free` is called
5. **Input strings**: Caller retains ownership of all input strings (`*const c_char`)

### Error Handling Strategy

- **No panics across FFI boundary**: All functions return error codes via `KeywordSearchResult`
- **Result pattern**: Functions take `KeywordSearchResult*` as output parameter for error info
- **Error codes**: Enum `KeywordSearchErrorCode` maps to specific error conditions
- **Error messages**: Human-readable error messages allocated on heap, freed with `keyword_search_free_string`

```c
KeywordSearchResult result;
KeywordSearchHandle handle = keyword_search_create(&config, &result);

if (result.code != KEYWORD_SEARCH_SUCCESS) {
    const char* error = keyword_search_get_error(&result);
    fprintf(stderr, "Error: %s\n", error);
    keyword_search_free_string((char*)error);  // Free error message
    return 1;
}

// ... use handle ...

// Always check results
keyword_search_execute(handle, &params, &results_handle, &result);
if (result.code != KEYWORD_SEARCH_SUCCESS) {
    // Handle error
}

// Free results
keyword_search_results_free(results_handle);

// Free handle
keyword_search_free(handle, &result);
```

## FTS5 Query Syntax

The search supports full FTS5 syntax:

- `"term"` - exact phrase
- `"term*"` - prefix match
- `"term1 term2"` - AND (both terms)
- `"term1 OR term2"` - OR
- `"term1 NOT term2"` - NOT
- `"column:term"` - column-specific

If query contains no operators, it's automatically converted to OR query with prefix matching:
- Input: `"machine learning"`
- Converted: `"machine* OR learning*"`

## Performance Notes

- Uses SQLite WAL mode for concurrent reads
- BM25 ranking via SQLite FTS5 `bm25()` function
- Connection reused across searches (thread-safe via mutex)
- Results normalized to 0-1 score (higher = better)
- Batch operations recommended for bulk inserts

## License

MIT