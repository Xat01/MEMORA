"""
Python bindings for vector_store_ffi C library.

This module provides a Pythonic interface to the Rust FFI layer,
mirroring the memora.storage.vector_store.VectorStore API.
"""

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional, List, Dict, Union
from dataclasses import dataclass

# Load the shared library
def _load_library() -> ctypes.CDLL:
    """Load the vector_store_ffi shared library."""
    possible_paths = [
        Path(__file__).parent.parent / "target" / "debug" / "libvector_store_ffi.so",
        Path(__file__).parent.parent / "target" / "release" / "libvector_store_ffi.so",
        Path(__file__).parent.parent / "target" / "debug" / "vector_store_ffi.dll",
        Path(__file__).parent.parent / "target" / "release" / "vector_store_ffi.dll",
        Path(__file__).parent.parent / "target" / "debug" / "libvector_store_ffi.dylib",
        Path(__file__).parent.parent / "target" / "release" / "libvector_store_ffi.dylib",
        Path(sys.prefix) / "lib" / "libvector_store_ffi.so",
    ]

    for path in possible_paths:
        if path.exists():
            return ctypes.CDLL(str(path))

    try:
        return ctypes.CDLL("vector_store_ffi")
    except OSError:
        pass

    raise RuntimeError(
        "Could not load vector_store_ffi library. "
        "Build it first with: cargo build --release -p vector_store_ffi"
    )

_lib = _load_library()

# ============================================================================
# Type Definitions
# ============================================================================

class VectorStoreErrorCode:
    SUCCESS = 0
    INVALID_ARGUMENT = 1
    NOT_INITIALIZED = 2
    CHROMADB_ERROR = 3
    SERIALIZATION_ERROR = 4
    OUT_OF_MEMORY = 5
    INVALID_HANDLE = 6
    COLLECTION_NOT_FOUND = 7
    INVALID_UTF8 = 8

VectorStoreHandle = ctypes.c_void_p
QueryResultsHandle = ctypes.c_void_p

class VectorStoreResult(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_int),
        ("message", ctypes.c_char_p),
    ]

class VectorStoreConfig(ctypes.Structure):
    _fields_ = [
        ("persist_path", ctypes.c_char_p),
        ("collection_name", ctypes.c_char_p),
        ("embedding_model", ctypes.c_char_p),
        ("embedding_dimensions", ctypes.c_int),
    ]

class QueryParams(ctypes.Structure):
    _fields_ = [
        ("query_embeddings", ctypes.POINTER(ctypes.POINTER(ctypes.c_double))),
        ("embedding_lengths", ctypes.POINTER(ctypes.c_size_t)),
        ("num_queries", ctypes.c_size_t),
        ("k", ctypes.c_int),
        ("where_filter", ctypes.c_char_p),
        ("where_document_filter", ctypes.c_char_p),
    ]

class CollectionInfo(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("count", ctypes.c_size_t),
        ("embedding_model", ctypes.c_char_p),
        ("embedding_dimensions", ctypes.c_char_p),
        ("description", ctypes.c_char_p),
    ]

# ============================================================================
# Function Prototypes
# ============================================================================

_lib.vector_store_create.argtypes = [
    ctypes.POINTER(VectorStoreConfig),
    ctypes.POINTER(VectorStoreResult),
]
_lib.vector_store_create.restype = VectorStoreHandle

_lib.vector_store_free.argtypes = [
    VectorStoreHandle,
    ctypes.POINTER(VectorStoreResult),
]
_lib.vector_store_free.restype = None

_lib.vector_store_add.argtypes = [
    VectorStoreHandle,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.c_size_t,
    ctypes.POINTER(VectorStoreResult),
]
_lib.vector_store_add.restype = None

_lib.vector_store_query.argtypes = [
    VectorStoreHandle,
    ctypes.POINTER(QueryParams),
    ctypes.POINTER(QueryResultsHandle),
    ctypes.POINTER(VectorStoreResult),
]
_lib.vector_store_query.restype = None

_lib.vector_store_query_results_free.argtypes = [QueryResultsHandle]
_lib.vector_store_query_results_free.restype = None

_lib.vector_store_get.argtypes = [
    VectorStoreHandle,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.c_size_t,
    ctypes.POINTER(QueryResultsHandle),
    ctypes.POINTER(VectorStoreResult),
]
_lib.vector_store_get.restype = None

_lib.vector_store_delete.argtypes = [
    VectorStoreHandle,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.c_size_t,
    ctypes.POINTER(VectorStoreResult),
]
_lib.vector_store_delete.restype = None

_lib.vector_store_delete_by_metadata.argtypes = [
    VectorStoreHandle,
    ctypes.c_char_p,
    ctypes.POINTER(VectorStoreResult),
]
_lib.vector_store_delete_by_metadata.restype = None

_lib.vector_store_count.argtypes = [
    VectorStoreHandle,
    ctypes.POINTER(VectorStoreResult),
]
_lib.vector_store_count.restype = ctypes.c_size_t

_lib.vector_store_peek.argtypes = [
    VectorStoreHandle,
    ctypes.c_int,
    ctypes.POINTER(QueryResultsHandle),
    ctypes.POINTER(VectorStoreResult),
]
_lib.vector_store_peek.restype = None

_lib.vector_store_update_metadata.argtypes = [
    VectorStoreHandle,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.c_size_t,
    ctypes.POINTER(VectorStoreResult),
]
_lib.vector_store_update_metadata.restype = None

_lib.vector_store_reset.argtypes = [
    VectorStoreHandle,
    ctypes.POINTER(VectorStoreResult),
]
_lib.vector_store_reset.restype = None

_lib.vector_store_get_collection_info.argtypes = [
    VectorStoreHandle,
    ctypes.POINTER(CollectionInfo),
    ctypes.POINTER(VectorStoreResult),
]
_lib.vector_store_get_collection_info.restype = None

_lib.vector_store_free_string.argtypes = [ctypes.c_char_p]
_lib.vector_store_free_string.restype = None

_lib.vector_store_free_collection_info.argtypes = [ctypes.POINTER(CollectionInfo)]
_lib.vector_store_free_collection_info.restype = None

_lib.vector_store_get_error.argtypes = [ctypes.POINTER(VectorStoreResult)]
_lib.vector_store_get_error.restype = ctypes.c_char_p

# ============================================================================
# Helper Functions
# ============================================================================

def _check_result(result: VectorStoreResult, operation: str) -> None:
    if result.code != VectorStoreErrorCode.SUCCESS:
        msg = _lib.vector_store_get_error(ctypes.byref(result))
        if msg:
            error_msg = msg.decode('utf-8')
            _lib.vector_store_free_string(msg)
        else:
            error_msg = f"Unknown error in {operation}"
        raise RuntimeError(f"{operation} failed: {error_msg}")

def _to_c_string(s: str) -> bytes:
    return s.encode('utf-8')

def _from_c_string(ptr: ctypes.c_char_p) -> str:
    if not ptr:
        return ""
    return ptr.decode('utf-8')

# ============================================================================
# Pythonic Wrapper Classes
# ============================================================================

@dataclass
class QueryResult:
    ids: List[List[str]]
    distances: List[List[float]]
    metadatas: List[List[Dict[str, Any]]]
    documents: List[List[str]]

class VectorStore:
    """ChromaDB vector store for semantic search - FFI wrapper."""

    def __init__(
        self,
        persist_path: Optional[str] = None,
        collection_name: str = "memora_vault",
        embedding_model: str = "nomic-embed-text",
        embedding_dimensions: int = 768,
    ):
        if persist_path is None:
            persist_path = "./data/chromadb"

        config = VectorStoreConfig()
        config.persist_path = _to_c_string(persist_path)
        config.collection_name = _to_c_string(collection_name)
        config.embedding_model = _to_c_string(embedding_model)
        config.embedding_dimensions = embedding_dimensions

        result = VectorStoreResult()
        self._handle = _lib.vector_store_create(ctypes.byref(config), ctypes.byref(result))
        _check_result(result, "vector_store_create")

        if not self._handle:
            raise RuntimeError("Failed to create VectorStore")

        self._persist_path = persist_path
        self._collection_name = collection_name
        self._embedding_model = embedding_model
        self._embedding_dimensions = embedding_dimensions

    def __del__(self):
        self.close()

    def close(self) -> None:
        if hasattr(self, '_handle') and self._handle:
            result = VectorStoreResult()
            _lib.vector_store_free(self._handle, ctypes.byref(result))
            _check_result(result, "vector_store_free")
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    @property
    def persist_path(self) -> str:
        return self._persist_path

    @property
    def collection_name(self) -> str:
        return self._collection_name

    def add(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]],
        documents: List[str],
    ) -> None:
        if not ids:
            return

        count = len(ids)
        if not (len(embeddings) == len(metadatas) == len(documents) == count):
            raise ValueError("All input lists must have the same length")

        c_ids = (ctypes.c_char_p * count)()
        c_embeddings = (ctypes.POINTER(ctypes.c_double) * count)()
        c_metadatas = (ctypes.c_char_p * count)()
        c_documents = (ctypes.c_char_p * count)()

        embedding_arrays = []
        metadata_jsons = []

        for i in range(count):
            c_ids[i] = _to_c_string(ids[i])

            emb = embeddings[i]
            emb_array = (ctypes.c_double * len(emb))(*emb)
            embedding_arrays.append(emb_array)
            c_embeddings[i] = ctypes.cast(emb_array, ctypes.POINTER(ctypes.c_double))

            meta_json = json.dumps(metadatas[i]).encode('utf-8')
            metadata_jsons.append(meta_json)
            c_metadatas[i] = ctypes.c_char_p(meta_json)

            c_documents[i] = _to_c_string(documents[i])

        result = VectorStoreResult()
        _lib.vector_store_add(
            self._handle,
            c_ids,
            c_embeddings,
            self._embedding_dimensions,
            c_metadatas,
            c_documents,
            count,
            ctypes.byref(result)
        )
        _check_result(result, "vector_store_add")

    def query(
        self,
        query_embeddings: List[List[float]],
        k: int = 10,
        where: Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None,
    ) -> QueryResult:
        if not query_embeddings:
            return QueryResult([], [], [], [])

        num_queries = len(query_embeddings)
        c_query_embeddings = (ctypes.POINTER(ctypes.c_double) * num_queries)()
        c_embedding_lengths = (ctypes.c_size_t * num_queries)()
        query_emb_arrays = []

        for i, emb in enumerate(query_embeddings):
            emb_array = (ctypes.c_double * len(emb))(*emb)
            query_emb_arrays.append(emb_array)
            c_query_embeddings[i] = ctypes.cast(emb_array, ctypes.POINTER(ctypes.c_double))
            c_embedding_lengths[i] = len(emb)

        where_json = json.dumps(where).encode('utf-8') if where else None
        where_doc_json = json.dumps(where_document).encode('utf-8') if where_document else None

        params = QueryParams()
        params.query_embeddings = c_query_embeddings
        params.embedding_lengths = c_embedding_lengths
        params.num_queries = num_queries
        params.k = k
        params.where_filter = where_json if where_json else None
        params.where_document_filter = where_doc_json if where_doc_json else None

        results_handle = QueryResultsHandle()
        result = VectorStoreResult()

        _lib.vector_store_query(
            self._handle,
            ctypes.byref(params),
            ctypes.byref(results_handle),
            ctypes.byref(result)
        )
        _check_result(result, "vector_store_query")

        # NOTE: Need additional FFI getters to extract results
        # This is a placeholder - see comments at end of file
        query_result = QueryResult([], [], [], [])

        _lib.vector_store_query_results_free(results_handle)
        return query_result

    def get(self, ids: List[str]) -> QueryResult:
        if not ids:
            return QueryResult([], [], [], [])

        count = len(ids)
        c_ids = (ctypes.c_char_p * count)()
        for i, id_str in enumerate(ids):
            c_ids[i] = _to_c_string(id_str)

        results_handle = QueryResultsHandle()
        result = VectorStoreResult()

        _lib.vector_store_get(
            self._handle,
            c_ids,
            count,
            ctypes.byref(results_handle),
            ctypes.byref(result)
        )
        _check_result(result, "vector_store_get")

        query_result = QueryResult([], [], [], [])
        _lib.vector_store_query_results_free(results_handle)
        return query_result

    def delete(self, ids: List[str]) -> None:
        if not ids:
            return

        count = len(ids)
        c_ids = (ctypes.c_char_p * count)()
        for i, id_str in enumerate(ids):
            c_ids[i] = _to_c_string(id_str)

        result = VectorStoreResult()
        _lib.vector_store_delete(
            self._handle,
            c_ids,
            count,
            ctypes.byref(result)
        )
        _check_result(result, "vector_store_delete")

    def delete_by_metadata(self, where: Dict[str, Any]) -> None:
        where_json = json.dumps(where).encode('utf-8')

        result = VectorStoreResult()
        _lib.vector_store_delete_by_metadata(
            self._handle,
            where_json,
            ctypes.byref(result)
        )
        _check_result(result, "vector_store_delete_by_metadata")

    def count(self) -> int:
        result = VectorStoreResult()
        count = _lib.vector_store_count(self._handle, ctypes.byref(result))
        _check_result(result, "vector_store_count")
        return count

    def peek(self, limit: int = 10) -> QueryResult:
        results_handle = QueryResultsHandle()
        result = VectorStoreResult()

        _lib.vector_store_peek(
            self._handle,
            limit,
            ctypes.byref(results_handle),
            ctypes.byref(result)
        )
        _check_result(result, "vector_store_peek")

        query_result = QueryResult([], [], [], [])
        _lib.vector_store_query_results_free(results_handle)
        return query_result

    def update_metadata(self, ids: List[str], metadatas: List[Dict[str, Any]]) -> None:
        if not ids or not metadatas:
            return

        if len(ids) != len(metadatas):
            raise ValueError("ids and metadatas must have the same length")

        count = len(ids)
        c_ids = (ctypes.c_char_p * count)()
        c_metadatas = (ctypes.c_char_p * count)()
        metadata_jsons = []

        for i in range(count):
            c_ids[i] = _to_c_string(ids[i])
            meta_json = json.dumps(metadatas[i]).encode('utf-8')
            metadata_jsons.append(meta_json)
            c_metadatas[i] = ctypes.c_char_p(meta_json)

        result = VectorStoreResult()
        _lib.vector_store_update_metadata(
            self._handle,
            c_ids,
            c_metadatas,
            count,
            ctypes.byref(result)
        )
        _check_result(result, "vector_store_update_metadata")

    def reset(self) -> None:
        result = VectorStoreResult()
        _lib.vector_store_reset(self._handle, ctypes.byref(result))
        _check_result(result, "vector_store_reset")

    def get_collection_info(self) -> Dict[str, Any]:
        info = CollectionInfo()
        result = VectorStoreResult()

        _lib.vector_store_get_collection_info(
            self._handle,
            ctypes.byref(info),
            ctypes.byref(result)
        )
        _check_result(result, "vector_store_get_collection_info")

        try:
            return {
                "name": _from_c_string(info.name),
                "count": info.count,
                "embedding_model": _from_c_string(info.embedding_model),
                "embedding_dimensions": _from_c_string(info.embedding_dimensions),
                "description": _from_c_string(info.description),
            }
        finally:
            _lib.vector_store_free_collection_info(ctypes.byref(info))