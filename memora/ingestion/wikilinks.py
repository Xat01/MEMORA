"""
Obsidian Wikilink Extraction

Parses ``[[links]]`` from note bodies so MEMORA can offer Obsidian-native
backlinks and a link-aware graph. This is deliberately independent of the
semantic (vector) graph: wikilinks are the edges *you* wrote.

Supported forms::

    [[Note]]              [[Note|Alias]]       [[Note#Heading]]
    [[folder/Note]]       [[Note.md]]          ![[Embedded note]]

``[[#Heading]]`` (an intra-note heading link) is ignored because it does not
reference another note.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

# group(1) = the note target (without #heading or |alias)
_WIKILINK = re.compile(r"!?\[\[([^\[\]|#]+?)(?:#[^\[\]|]*)?(?:\|[^\[\]]*)?\]\]")


@dataclass(frozen=True)
class WikiLink:
    """A single wikilink occurrence."""

    raw: str      # the full matched text, e.g. "[[Projects/Threat Model|TM]]"
    target: str   # cleaned target, e.g. "Projects/Threat Model"
    key: str      # lowercase matching key, e.g. "projects/threat model"
    line: int     # 1-based line number


def normalize_target(target: str) -> str:
    """Clean a raw wikilink target (no alias/heading, no .md, forward slashes)."""
    t = target.strip().replace("\\", "/")
    while t.startswith("./"):
        t = t[2:]
    if t.lower().endswith(".md"):
        t = t[:-3]
    return t.strip()


def target_key(target: str) -> str:
    """Return the lowercase key used to match links to notes."""
    return normalize_target(target).lower()


def extract_wikilinks(text: str) -> List[WikiLink]:
    """Extract every distinct wikilink occurrence from ``text``."""
    links: List[WikiLink] = []
    seen = set()

    for lineno, line in enumerate(text.splitlines(), start=1):
        for match in _WIKILINK.finditer(line):
            target = normalize_target(match.group(1))
            if not target:
                continue
            key = target.lower()
            dedupe = (key, lineno)
            if dedupe in seen:
                continue
            seen.add(dedupe)
            links.append(WikiLink(
                raw=match.group(0),
                target=target,
                key=key,
                line=lineno,
            ))

    return links


def link_index(links: List[WikiLink]) -> Dict[str, int]:
    """Count how many times each target key is linked across ``links``."""
    counts: Dict[str, int] = {}
    for link in links:
        counts[link.key] = counts.get(link.key, 0) + 1
    return counts
