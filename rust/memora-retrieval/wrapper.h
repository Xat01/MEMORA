#ifndef MEMORA_RETRIEVAL_H
#define MEMORA_RETRIEVAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Error Handling
// ============================================================================

typedef enum {
    MEMORA_OK = 0,
    MEMORA_ERR_INVALID_ARG = 1,
    MEMORA_ERR_NOT_FOUND = 2,
    MEMORA_ERR_EMBEDDING_UNAVAILABLE = 3,
    MEMORA_ERR_STORAGE = 4,
    MEMORA_ERR_CONFIG = 5,
    MEMORA_ERR_INTERNAL = 99,
} MemoraErrorCode;

typedef struct {
    int32_t code;
    char* message;  // Owned by caller, must be freed with memora_error_free
} MemoraError;

void memora_error_free(MemoraError* err);

// ============================================================================
// SearchResult - Unified result from hybrid search
// ============================================================================

typedef struct {
    char* chunk_id;           // Owned
    char* content;            // Owned
    char* file_path;          // Owned
    int64_t chunk_index;
    char* heading_path;       // Owned
    char** tags;              // Array of owned strings
    size_t tags_len;
    int64_t keyword_rank;     // -1 if not available
    double keyword_score;     // NaN if not available
    int64_t vector_rank;      // -1 if not available
    double vector_score;      // NaN if not available
    double rrf_score;
    char* source;             // Owned: "hybrid", "keyword", "vector", "direct"
} SearchResult;

void search_result_free(SearchResult* result);
void search_result_array_free(SearchResult* results, size_t len);

// ============================================================================
// KeywordResult - Result from keyword (BM25) search
// ============================================================================

typedef struct {
    char* chunk_id;       // Owned
    char* content;        // Owned
    char* heading_path;   // Owned
    char* file_path;      // Owned
    double rank;          // BM25 rank (lower = better)
    double score;         // Normalized score 0-1 (higher = better)
} KeywordResult;

void keyword_result_free(KeywordResult* result);
void keyword_result_array_free(KeywordResult* results, size_t len);

// ============================================================================
// VectorResult - Result from vector (semantic) search
// ============================================================================

typedef struct {
    char* chunk_id;       // Owned
    char* content;        // Owned
    char* file_path;      // Owned
    int64_t chunk_index;
    char* heading_path;   // Owned
    char* tags;           // Owned: comma-separated string
    double distance;      // Cosine distance (0 = identical)
    double similarity;    // Cosine similarity (1 = identical)
    double score;         // Normalized score 0-1
} VectorResult;

void vector_result_free(VectorResult* result);
void vector_result_array_free(VectorResult* results, size_t len);

// ============================================================================
// HybridSearch - Opaque handle for hybrid search engine
// ============================================================================

typedef struct HybridSearch HybridSearch;

// Create new HybridSearch with default stores (requires config)
MemoraError* hybrid_search_new(HybridSearch** out, int64_t rrf_k);

// Create with explicit keyword and vector search handles (for testing/composition)
MemoraError* hybrid_search_new_with_stores(
    HybridSearch** out,
    void* keyword_search,
    void* vector_search,
    int64_t rrf_k
);

void hybrid_search_free(HybridSearch* hs);

// Search modes
#define MEMORA_MODE_HYBRID "hybrid"
#define MEMORA_MODE_KEYWORD "keyword"
#define MEMORA_MODE_VECTOR "vector"

// Main search function
MemoraError* hybrid_search_search(
    HybridSearch* hs,
    const char* query,
    int64_t k,
    const char* mode,           // "hybrid", "keyword", "vector"
    const char** file_paths,    // Optional array of file paths
    size_t file_paths_len,
    const char** tags,          // Optional array of tags
    size_t tags_len,
    SearchResult** out_results, // Output array (owned by caller)
    size_t* out_len
);

// Search with context snippets (currently returns full content)
MemoraError* hybrid_search_search_with_context(
    HybridSearch* hs,
    const char* query,
    int64_t k,
    const char* mode,
    int64_t context_chars,
    SearchResult** out_results,
    size_t* out_len
);

// Get a specific chunk by ID
MemoraError* hybrid_search_get_chunk_by_id(
    HybridSearch* hs,
    const char* chunk_id,
    SearchResult** out_result  // NULL if not found
);

// ============================================================================
// KeywordSearch - Opaque handle (for composition)
// ============================================================================

typedef struct KeywordSearch KeywordSearch;

MemoraError* keyword_search_new(KeywordSearch** out);
void keyword_search_free(KeywordSearch* ks);

MemoraError* keyword_search_search(
    KeywordSearch* ks,
    const char* query,
    int64_t k,
    const char** file_paths,
    size_t file_paths_len,
    KeywordResult** out_results,
    size_t* out_len
);

// ============================================================================
// VectorSearch - Opaque handle (for composition)
// ============================================================================

typedef struct VectorSearch VectorSearch;

MemoraError* vector_search_new(VectorSearch** out);
void vector_search_free(VectorSearch* vs);

MemoraError* vector_search_search(
    VectorSearch* vs,
    const char* query,
    int64_t k,
    const char** file_paths,
    size_t file_paths_len,
    const char** tags,
    size_t tags_len,
    VectorResult** out_results,
    size_t* out_len
);

MemoraError* vector_search_search_by_embedding(
    VectorSearch* vs,
    const double* embedding,
    size_t embedding_dim,
    int64_t k,
    const char** file_paths,
    size_t file_paths_len,
    VectorResult** out_results,
    size_t* out_len
);

MemoraError* vector_search_get_similar_chunks(
    VectorSearch* vs,
    const char* chunk_id,
    int64_t k,
    VectorResult** out_results,
    size_t* out_len
);

#ifdef __cplusplus
}
#endif

#endif // MEMORA_RETRIEVAL_H