"""Obsidian wikilink target and tag normalization utilities."""

import re


_TAG_RE = re.compile(r"^[a-z0-9][a-z0-9/_-]*$")


def normalize_wikilink_target(raw_link: str) -> str:
    """Extract a normalized note path from an Obsidian wikilink expression."""
    cleaned = raw_link.strip().lstrip("[[").rstrip("]]")
    target = cleaned.split("|", 1)[0].split("#", 1)[0].strip()
    target = target.replace("\\", "/")
    if target.lower().endswith(".md"):
        target = target.rstrip(".md")
    return target.strip("/")


def canonicalize_tag(tag: str) -> str:
    """Normalize a hashtag label into lowercase slash-separated form."""
    cleaned = tag.strip().lstrip("#").lower()
    cleaned = re.sub(r"/+", "/", cleaned).strip("/")
    if not cleaned or not _TAG_RE.match(cleaned):
        raise ValueError(f"Invalid tag format: {tag}")
    return cleaned
