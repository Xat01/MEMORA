"""
MEMORA Memory Capture - Rust Accelerated Backend

This module provides Python bindings to the Rust implementation of MemoryCapture.
When available, it replaces the pure Python implementation for improved speed and security.
"""

from typing import Optional, List, Dict, Any
from dataclasses import dataclass

try:
    from memora_memory_capture_ffi import (
        MemoryCapture as RustMemoryCapture,
        CaptureResult as RustCaptureResult,
        EmbeddingProvider as RustEmbeddingProvider,
        create_ollama_embedding,
        create_openai_embedding,
    )
    _HAS_RUST = True
except ImportError:
    _HAS_RUST = False

# Re-export the Python dataclasses for use as return types
from memora.memory.capture import CaptureResult, MemoryCapture as PythonMemoryCapture

# Import dependencies for Rust backend initialization
from memora.ingestion.chunker import Chunker
from memora.storage.metadata_store import MetadataStore
from memora.storage.vector_store import VectorStore
from memora.embeddings import get_default_provider


class MemoryCapture:
    """
    High-level memory capture for AI agents.

    Uses Rust backend when available for improved performance and security.
    Falls back to pure Python implementation when Rust is not available
    or when custom dependencies are injected (e.g., MCP reader).
    """

    def __init__(
        self,
        metadata_store: Optional[MetadataStore] = None,
        vector_store: Optional[VectorStore] = None,
        embedding_provider: Optional[Any] = None,  # EmbeddingProvider
        chunker: Optional[Chunker] = None,
    ):
        # Store Python fallbacks for dependency injection cases
        self._metadata_store = metadata_store
        self._vector_store = vector_store
        self._embedding_provider = embedding_provider
        self._chunker = chunker

        # Initialize Rust backend if available and all deps are default (no custom injection)
        self._rust_capture = None
        if _HAS_RUST and not embedding_provider and not metadata_store and not vector_store and not chunker:
            try:
                self._rust_capture = RustMemoryCapture(
                    chunker=chunker or Chunker(),
                    metadata_store=metadata_store or MetadataStore(),
                    vector_store=vector_store or VectorStore(),
                    embedding_provider=embedding_provider or get_default_provider(),
                )
            except Exception:
                # If Rust initialization fails, fall back to Python
                self._rust_capture = None

    def memorize(
        self,
        content: str,
        tags: Optional[List[str]] = None,
        source: Optional[str] = None,
        heading_path: str = "Captured Knowledge"
    ) -> CaptureResult:
        """
        Capture knowledge into memory.

        Args:
            content: Text content to memorize
            tags: Optional list of tags
            source: Source description (e.g., "session:abc123", "conversation", "manual")
            heading_path: Logical heading path for organization

        Returns:
            CaptureResult with chunk IDs and status
        """
        if self._rust_capture:
            try:
                rust_result = self._rust_capture.memorize(content, tags, source, heading_path)
                return CaptureResult(
                    success=rust_result.success,
                    chunk_ids=list(rust_result.chunk_ids),
                    message=rust_result.message,
                    chunk_count=rust_result.chunk_count,
                )
            except Exception:
                # Fall back to Python on any error
                pass

        # Python fallback
        return self._memorize_python(content, tags, source, heading_path)

    def memorize_structured(
        self,
        title: str,
        content: str,
        tags: Optional[List[str]] = None,
        source: Optional[str] = None
    ) -> CaptureResult:
        """
        Capture structured knowledge with title.

        Args:
            title: Title/heading for the knowledge
            content: Main content
            tags: Optional tags
            source: Source description

        Returns:
            CaptureResult
        """
        if self._rust_capture:
            try:
                rust_result = self._rust_capture.memorize_structured(title, content, tags, source)
                return CaptureResult(
                    success=rust_result.success,
                    chunk_ids=list(rust_result.chunk_ids),
                    message=rust_result.message,
                    chunk_count=rust_result.chunk_count,
                )
            except Exception:
                pass

        full_content = f"# {title}\n\n{content}"
        return self.memorize(full_content, tags, source, title)

    def capture_conversation(
        self,
        messages: List[Dict[str, str]],
        tags: Optional[List[str]] = None,
        session_id: Optional[str] = None
    ) -> CaptureResult:
        """
        Capture a conversation (list of role/content messages).

        Args:
            messages: List of {"role": "user|assistant", "content": "..."}
            tags: Optional tags
            session_id: Session identifier

        Returns:
            CaptureResult
        """
        if self._rust_capture:
            try:
                rust_result = self._rust_capture.capture_conversation(messages, tags, session_id)
                return CaptureResult(
                    success=rust_result.success,
                    chunk_ids=list(rust_result.chunk_ids),
                    message=rust_result.message,
                    chunk_count=rust_result.chunk_count,
                )
            except Exception:
                pass

        formatted = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            formatted.append(f"**{role.capitalize()}**: {content}")

        full_content = "\n\n---\n\n".join(formatted)
        source = f"conversation:{session_id}" if session_id else "conversation"

        return self.memorize(full_content, tags, source, "Conversation")

    def _memorize_python(
        self,
        content: str,
        tags: Optional[List[str]] = None,
        source: Optional[str] = None,
        heading_path: str = "Captured Knowledge"
    ) -> CaptureResult:
        """Pure Python fallback implementation."""
        # Delegate to the original Python implementation
        python_capture = PythonMemoryCapture(
            metadata_store=self._metadata_store,
            vector_store=self._vector_store,
            embedding_provider=self._embedding_provider,
            chunker=self._chunker,
        )
        return python_capture.memorize(content, tags, source, heading_path)


# Embedding provider factory functions
def create_ollama_embedding(host: str = "http://localhost:11434", model: str = "nomic-embed-text") -> Any:
    """Create an Ollama embedding provider (uses Rust backend if available)."""
    if _HAS_RUST:
        return create_ollama_embedding(host, model)

    # Python fallback
    from memora.embeddings.ollama import OllamaEmbeddingProvider
    return OllamaEmbeddingProvider(host=host, model=model)


def create_openai_embedding(
    api_base: str,
    api_key: str,
    model: str = "text-embedding-3-small",
    dimensions: int = 1536
) -> Any:
    """Create an OpenAI-compatible embedding provider (uses Rust backend if available)."""
    if _HAS_RUST:
        return create_openai_embedding(api_base, api_key, model, dimensions)

    # Python fallback
    from memora.embeddings.openai import OpenAIEmbeddingProvider
    return OpenAIEmbeddingProvider(api_base=api_base, api_key=api_key, model=model, dimensions=dimensions)


__all__ = [
    "MemoryCapture",
    "CaptureResult",
    "create_ollama_embedding",
    "create_openai_embedding",
    "_HAS_RUST",
]