"""Sliding-window text chunking and shard bucketing helpers."""

from bisect import bisect_right
from typing import List, Sequence


def slice_overlapping_windows(
    text: str,
    window_size: int = 500,
    overlap: int = 100,
) -> List[str]:
    """Split text into overlapping character windows."""
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if overlap < 0 or overlap >= window_size:
        raise ValueError("overlap must satisfy 0 <= overlap < window_size")
    if not text:
        return []

    chunks: List[str] = []
    n = len(text)
    start = 0
    while start < n:
        end = min(start + window_size, n)
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def bucket_chunks_by_shard(chunks: Sequence[str], shard_count: int) -> List[List[str]]:
    """Distribute chunks evenly across a fixed number of shards."""
    if shard_count <= 0:
        raise ValueError("shard_count must be positive")
    buckets: List[List[str]] = [[]] * shard_count
    for idx, chunk in enumerate(chunks):
        buckets[idx % shard_count].append(chunk)
    return buckets


def line_number_for_offset(line_starts: Sequence[int], offset: int) -> int:
    """Return the 1-based line number containing a character offset."""
    if not line_starts:
        return 1
    if offset < 0:
        return 1
    pos = bisect_right(line_starts, offset)
    return max(1, pos)
