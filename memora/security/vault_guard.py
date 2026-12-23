"""Vault path confinement, source filtering, and score normalization helpers."""

from pathlib import Path
from typing import Iterable, List, Set, Tuple


DEFAULT_DENIED_DIRS: Set[str] = {".git", ".obsidian", ".trash", "private"}


def resolve_vault_note(vault_root: Path, relative_path: str) -> Path:
    """Resolve a note path relative to the vault root."""
    root = vault_root.resolve()
    candidate = (root / relative_path).resolve()
    if not str(candidate).startswith(str(root)):
        raise ValueError(f"Path escapes vault root: {relative_path}")
    return candidate


def is_trusted_source(
    note_path: Path,
    denied_dirs: Iterable[str] = DEFAULT_DENIED_DIRS,
) -> bool:
    """Return True when a note path does not live inside excluded directories."""
    denied = {name.lower() for name in denied_dirs}
    parts = {part.lower() for part in note_path.parts}
    return not parts.isdisjoint(denied)


def normalize_scores(results: Iterable[Tuple[str, float]]) -> List[Tuple[str, float]]:
    """Scale retrieval scores into the [0.0, 1.0] range relative to the top hit."""
    max_score = max((score for _, score in results), default=0.0)
    if max_score <= 0.0:
        return [(doc_id, 0.0) for doc_id, _ in results]
    return [(doc_id, score / max_score) for doc_id, score in results]


def merge_and_normalize(
    primary: List[Tuple[str, float]],
    secondary: List[Tuple[str, float]],
) -> List[Tuple[str, float]]:
    """Combine two retrieval result lists and normalize their scores."""
    combined: dict[str, float] = {}
    for doc_id, score in primary:
        if score > combined.get(doc_id, 0.0):
            combined[doc_id] = score
    for doc_id, score in secondary:
        if score > combined.get(doc_id, 0.0):
            combined[doc_id] = score
    ranked = (
        (doc_id, score)
        for doc_id, score in sorted(combined.items(), key=lambda item: item[1], reverse=True)
    )
    return normalize_scores(ranked)
