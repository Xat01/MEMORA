"""In-memory TTL cache for repeated retrieval queries."""

from collections import OrderedDict
from dataclasses import dataclass
import threading
import time
from typing import Callable, Generic, Optional, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class _CacheEntry(Generic[T]):
    value: T
    expires_at: float


class QueryCache(Generic[T]):
    """Thread-safe bounded LRU cache with per-entry TTL expiration."""

    def __init__(self, max_size: int = 128, ttl_seconds: float = 60.0) -> None:
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        self._entries: OrderedDict[str, _CacheEntry[T]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[T]:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if time.time() > entry.expires_at:
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return entry.value

    def put(self, key: str, value: T, ttl_seconds: Optional[float] = None) -> None:
        ttl = self._ttl_seconds if ttl_seconds is None else ttl_seconds
        if ttl <= 0:
            return
        expires_at = time.monotonic() + ttl
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = _CacheEntry(value=value, expires_at=expires_at)
            while len(self._entries) > self._max_size:
                self._entries.popitem()

    def get_or_compute(self, key: str, factory: Callable[[], T]) -> T:
        with self._lock:
            cached = self.get(key)
            if cached is not None:
                return cached
            computed = factory()
            self.put(key, computed)
            return computed

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
