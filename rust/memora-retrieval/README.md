# memora-retrieval

Rust implementation of MEMORA's hybrid search functionality with C-compatible FFI bindings and Python bindings via pyo3.

## Features

- **Hybrid Search**: Combines keyword (BM25) and vector (semantic) search via Reciprocal Rank Fusion (RRF)
- **Keyword Search**: SQLite FTS5-based BM25 full-text search
- **Vector Search**: ChromaDB-based semantic similarity search with multiple embedding providers (Ollama, OpenAI-compatible)
- **C FFI**: C-compatible interface for integration with other languages
- **Python Bindings**: Native Python module via pyo3/maturin

## Architecture

```
memora-retrieval/
├── src/
│   ├── lib.rs          # Main library entry point
│   ├── config.rs       # Configuration
│   ├── error.rs        # Error types
│   ├── types.rs        # Core data types (SearchResult, KeywordResult, VectorResult)
│   ├── keyword.rs      # KeywordSearch implementation
│   ├── vector.rs       # VectorSearch implementation
│   ├── hybrid.rs       # HybridSearch implementation
│   ├── ffi.rs          # C-compatible FFI bindings
│   ├── port.rs         # rust-anything port functions
│   └── python.rs       # Python bindings (pyo3)
├── wrapper.h           # C header for bindgen
├── python/             # Python package
│   ├── pyproject.toml  # maturin config
│   └── memora_retrieval/
│       └── __init__.py # Python module entry
├── rust-anything.json  # rust-anything bridge config
├── Cargo.toml
└── build.rs
```

## Building

### Rust Library

```bash
cd rust/memora-retrieval
cargo build --release
```

### Python Package

```bash
cd rust/memora-retrieval/python
maturin develop --release
```

### C FFI

```bash
cd rust/memora-retrieval
cargo build --release --features ffi
# Output: target/release/libmemora_retrieval.so (or .dll/.dylib)
```

## Usage

### Python

```python
from memora_retrieval import HybridSearch, SearchMode

# Create hybrid search engine
hs = HybridSearch()

# Search with different modes
results = hs.search("machine learning", k=10, mode=SearchMode.Hybrid)
results = hs.search("machine learning", k=10, mode=SearchMode.Keyword)
results = hs.search("machine learning", k=10, mode=SearchMode.Vector)

# Search with filters
results = hs.search("query", k=10, file_paths=["docs/guide.md"], tags=["important"])

# Get chunk by ID
chunk = hs.get_chunk_by_id("chunk_123")

# Access result fields
for r in results:
    print(f"{r.chunk_id}: {r.rrf_score:.4f} ({r.source})")
    print(f"  File: {r.file_path}")
    print(f"  Content: {r.content[:100]}...")
```

### Rust

```rust
use memora_retrieval::{HybridSearch, SearchMode, SearchResult};

fn main() -> Result<(), memora_retrieval::error::MemoraError> {
    let hs = HybridSearch::new()?;

    let results = hs.search("machine learning", 10, SearchMode::Hybrid, None, None)?;

    for r in results {
        println!("{}: {:.4} ({})", r.chunk_id, r.rrf_score, r.source);
    }

    Ok(())
}
```

### C FFI

```c
#include "memora_retrieval.h"

int main() {
    HybridSearch* hs;
    MemoraError* err = hybrid_search_new(&hs, 60);
    if (err) { /* handle error */ }

    SearchResult* results;
    size_t len;
    err = hybrid_search_search(hs, "machine learning", 10, "hybrid", NULL, 0, NULL, 0, &results, &len);
    if (err) { /* handle error */ }

    for (size_t i = 0; i < len; i++) {
        printf("%s: %.4f (%s)\n", results[i].chunk_id, results[i].rrf_score, results[i].source);
    }

    search_result_array_free(results, len);
    hybrid_search_free(hs);
    return 0;
}
```

## FFI Types

### SearchResult
```c
typedef struct {
    char* chunk_id;
    char* content;
    char* file_path;
    int64_t chunk_index;
    char* heading_path;
    char** tags;
    size_t tags_len;
    int64_t keyword_rank;    // -1 if N/A
    double keyword_score;    // NaN if N/A
    int64_t vector_rank;     // -1 if N/A
    double vector_score;     // NaN if N/A
    double rrf_score;
    char* source;            // "hybrid", "keyword", "vector", "direct"
} SearchResult;
```

### KeywordResult
```c
typedef struct {
    char* chunk_id;
    char* content;
    char* heading_path;
    char* file_path;
    double rank;    // BM25 rank (lower = better)
    double score;   // Normalized 0-1 (higher = better)
} KeywordResult;
```

### VectorResult
```c
typedef struct {
    char* chunk_id;
    char* content;
    char* file_path;
    int64_t chunk_index;
    char* heading_path;
    char* tags;       // Comma-separated
    double distance;      // Cosine distance
    double similarity;    // Cosine similarity
    double score;         // Normalized 0-1
} VectorResult;
```

## Error Handling

All FFI functions return `MemoraError*` (NULL = success):

```c
typedef struct {
    int32_t code;      // MEMORA_OK=0, MEMORA_ERR_INVALID_ARG=1, etc.
    char* message;     // Owned string, must be freed with memora_error_free()
} MemoraError;
```

Error codes:
- `MEMORA_OK` (0): Success
- `MEMORA_ERR_INVALID_ARG` (1): Invalid argument
- `MEMORA_ERR_NOT_FOUND` (2): Resource not found
- `MEMORA_ERR_EMBEDDING_UNAVAILABLE` (3): Embedding provider not available
- `MEMORA_ERR_STORAGE` (4): Storage error (SQLite/ChromaDB)
- `MEMORA_ERR_CONFIG` (5): Configuration error
- `MEMORA_ERR_INTERNAL` (99): Internal error

## Memory Management

- **Input strings**: Borrowed - caller owns, valid for call duration
- **Output strings**: Owned - callee allocates, caller frees via `*_free()`
- **Output structs**: Owned - callee allocates, caller frees via `*_free()`
- **Opaque handles**: Created via `*_new()`, freed via `*_free()`

## RRF Algorithm

Reciprocal Rank Fusion combines rankings from multiple search engines:

```
score = 1/(k + rank_keyword) + 1/(k + rank_vector)
```

Where `k` (default 60) controls the influence of lower-ranked results.

## Configuration

Environment variables (via memora-config):

| Variable | Default | Description |
|----------|---------|-------------|
| `SQLITE_PATH` | `./data/memora.db` | SQLite database path |
| `CHROMA_PATH` | `./data/chromadb` | ChromaDB persistence path |
| `EMBEDDING_PROVIDER` | `ollama` | Embedding provider |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model name |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API endpoint |
| `HYBRID_RRF_K` | `60` | RRF constant |
| `DEFAULT_SEARCH_K` | `10` | Default result count |

## Testing

```bash
# Rust tests
cargo test

# Python tests (after maturin develop)
python -m pytest tests/
```

## rust-anything Integration

This crate is configured for rust-anything incremental migration:

```bash
# Record Python behavior
rust-anything record

# Build Rust port
rust-anything build

# Diff behavior
rust-anything diff

# Shadow test
rust-anything shadow

# Gate check
rust-anything gate
```

See `rust-anything.json` for the bridge configuration.

## License

MIT OR Apache-2.0