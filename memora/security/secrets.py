"""
MEMORA Secrets Scanner

Detects exposed credentials in vault notes before they become part of an AI
agent's long-term memory. Read-only: notes are never modified.

Detection is regex-based (no ML, no network), so it works in embedding-free
mode and on completely offline machines. Findings are always **masked** — the
raw secret is never stored in a finding or printed.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from enum import IntEnum
from fnmatch import fnmatch
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Pattern, Sequence, Tuple


class Severity(IntEnum):
    """Finding severity, ordered so comparisons (``>=``) work naturally."""

    INFO = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

    @classmethod
    def parse(cls, value: str) -> "Severity":
        """Parse a severity name (case-insensitive)."""
        key = str(value).strip().upper()
        try:
            return cls[key]
        except KeyError:
            options = ", ".join(s.name.lower() for s in cls)
            raise ValueError(f"Unknown severity {value!r}; use one of: {options}")

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.name


@dataclass(frozen=True)
class SecretRule:
    """A single detection rule."""

    id: str
    name: str
    pattern: Pattern[str]
    severity: Severity
    group: int = 0


@dataclass
class SecretFinding:
    """A single detected secret (raw value intentionally not retained)."""

    rule_id: str
    name: str
    severity: Severity
    file: str
    line: int
    column: int
    masked: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "rule": self.rule_id,
            "name": self.name,
            "severity": self.severity.name.lower(),
            "file": self.file,
            "line": self.line,
            "column": self.column,
            "match": self.masked,
        }


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

SECRET_RULES: List[SecretRule] = [
    SecretRule(
        "private-key",
        "Private key block",
        re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"),
        Severity.CRITICAL,
    ),
    SecretRule(
        "aws-access-key",
        "AWS access key ID",
        re.compile(r"\b(?:AKIA|ASIA|ABIA|ACCA|AGPA|AIDA|AROA)[0-9A-Z]{16}\b"),
        Severity.CRITICAL,
    ),
    SecretRule(
        "aws-secret-key",
        "AWS secret access key",
        re.compile(r"(?i)aws_?secret_?access_?key\s*[:=]\s*['\"]?([A-Za-z0-9/+=]{40})"),
        Severity.CRITICAL,
        group=1,
    ),
    SecretRule(
        "github-token",
        "GitHub token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{22,255})\b"),
        Severity.CRITICAL,
    ),
    SecretRule(
        "openai-key",
        "OpenAI API key",
        re.compile(r"\bsk-(?!ant-)[A-Za-z0-9_-]{20,}\b"),
        Severity.CRITICAL,
    ),
    SecretRule(
        "anthropic-key",
        "Anthropic API key",
        re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
        Severity.CRITICAL,
    ),
    SecretRule(
        "google-api-key",
        "Google API key",
        re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
        Severity.HIGH,
    ),
    SecretRule(
        "slack-token",
        "Slack token",
        re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
        Severity.HIGH,
    ),
    SecretRule(
        "stripe-key",
        "Stripe secret key",
        re.compile(r"\b(?:sk|rk)_live_[0-9A-Za-z]{20,}\b"),
        Severity.CRITICAL,
    ),
    SecretRule(
        "twilio-key",
        "Twilio API key",
        re.compile(r"\bSK[0-9a-fA-F]{32}\b"),
        Severity.HIGH,
    ),
    SecretRule(
        "sendgrid-key",
        "SendGrid API key",
        re.compile(r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\b"),
        Severity.HIGH,
    ),
    SecretRule(
        "jwt",
        "JSON Web Token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
        Severity.MEDIUM,
    ),
    SecretRule(
        "conn-string",
        "Connection string with credentials",
        re.compile(
            r"\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|amqps|mssql)"
            r"://[^:\s/@]+:([^@\s/]+)@"
        ),
        Severity.HIGH,
        group=1,
    ),
    SecretRule(
        "generic-secret",
        "Generic secret assignment",
        re.compile(
            r"(?i)\b(?:api[_-]?key|apikey|secret|token|password|passwd|pwd|"
            r"access[_-]?key|client[_-]?secret|auth[_-]?token|private[_-]?key)\b"
            r"\s*[:=]\s*['\"]?([A-Za-z0-9_\-./+=!@#$%^&*]{8,})['\"]?"
        ),
        Severity.MEDIUM,
        group=1,
    ),
]

# Tokens long enough to be interesting for entropy analysis.
_ENTROPY_TOKEN = re.compile(r"[A-Za-z0-9+/=_-]{32,}")
_HEX_TOKEN = re.compile(r"[0-9a-fA-F]+")

# Values that look like secrets but are almost always placeholders/examples.
_PLACEHOLDER_TOKENS = (
    "your_", "your-", "yourkey", "example", "sample", "placeholder",
    "changeme", "change_me", "xxxx", "****", "${", "{{", "%(",
)
_PLACEHOLDER_VALUES = {
    "changeme", "change_me", "your_password", "your-password", "yourpassword",
    "password", "passwd", "secret", "token", "apikey", "api_key", "api-key",
    "example", "sample", "placeholder", "todo", "fixme", "null", "none",
    "true", "false", "redacted", "dummy",
}
_CODE_PREFIXES = ("self.", "cls.", "this.", "os.", "process.", "sys.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def shannon_entropy(value: str) -> float:
    """Shannon entropy of ``value`` in bits per character."""
    if not value:
        return 0.0
    n = len(value)
    return -sum((c / n) * math.log2(c / n) for c in Counter(value).values())


def mask_secret(value: str) -> str:
    """Return a safe preview: first/last 4 chars, or all asterisks if short."""
    v = value.strip().strip("'\"")
    if not v:
        return ""
    if len(v) <= 8:
        return "*" * max(4, len(v))
    return f"{v[:4]}…{v[-4:]}"


def _mask_for_rule(rule: SecretRule, value: str) -> str:
    # The PEM header itself is not secret; show it verbatim so users can locate it.
    if rule.id == "private-key":
        return value
    return mask_secret(value)


def _plausible_value(value: str) -> bool:
    """Filter values that are clearly placeholders, code, or prose."""
    v = value.strip().strip("'\"")
    if len(v) < 6:
        return False
    low = v.lower()
    if low in _PLACEHOLDER_VALUES:
        return False
    if any(tok in low for tok in _PLACEHOLDER_TOKENS):
        return False
    if "<" in v or ">" in v:
        return False
    if v.startswith(_CODE_PREFIXES):
        return False
    if v.startswith("$") or "://" in v:
        return False
    if len(set(v)) <= 2:
        return False
    # Pure words (no digits/specials) shorter than 20 chars are usually prose.
    if v.isalpha() and len(v) < 20:
        return False
    return True


def _overlaps(spans: Sequence[Tuple[int, int]], start: int, end: int) -> bool:
    return any(start < e and s < end for s, e in spans)


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------

def scan_text(text: str, filename: str = "<text>",
              include_entropy: bool = True) -> List[SecretFinding]:
    """Scan a single string for secrets, returning masked findings."""
    findings: List[SecretFinding] = []

    for lineno, line in enumerate(text.splitlines(), start=1):
        accepted: List[Tuple[int, int]] = []
        candidates: List[Tuple[SecretRule, str, int, int]] = []

        for rule in SECRET_RULES:
            for match in rule.pattern.finditer(line):
                group = rule.group
                try:
                    value = match.group(group)
                    start, end = match.span(group)
                except (IndexError, re.error):  # defensive
                    value = match.group(0)
                    start, end = match.span(0)
                if not value:
                    continue
                if rule.id == "generic-secret":
                    if not _plausible_value(value):
                        continue
                    # Skip attribute access like ``self.token = ...``.
                    before = line[:match.start()].rstrip()
                    if before.endswith(("self.", "cls.", "this.", "os.", "sys.", "process.")):
                        continue
                elif rule.id == "conn-string" and not _plausible_value(value):
                    continue
                candidates.append((rule, value, start, end))

        # Prefer the highest severity, then the longest match, when spans overlap.
        candidates.sort(key=lambda c: (-int(c[0].severity), -(c[3] - c[2])))

        for rule, value, start, end in candidates:
            if _overlaps(accepted, start, end):
                continue
            accepted.append((start, end))
            findings.append(SecretFinding(
                rule_id=rule.id,
                name=rule.name,
                severity=rule.severity,
                file=filename,
                line=lineno,
                column=start + 1,
                masked=_mask_for_rule(rule, value),
            ))

        if include_entropy:
            for match in _ENTROPY_TOKEN.finditer(line):
                token = match.group(0)
                start, end = match.span()
                if _overlaps(accepted, start, end):
                    continue
                # Hex digests (git SHAs, checksums) are high-entropy but not secrets.
                if _HEX_TOKEN.fullmatch(token):
                    continue
                if len(set(token)) < 8:
                    continue
                if shannon_entropy(token) < 4.2:
                    continue
                accepted.append((start, end))
                findings.append(SecretFinding(
                    rule_id="high-entropy",
                    name="High-entropy string",
                    severity=Severity.LOW,
                    file=filename,
                    line=lineno,
                    column=start + 1,
                    masked=mask_secret(token),
                ))

    return findings


def scan_vault(vault_path: Path,
               extensions: Optional[Iterable[str]] = None,
               include_entropy: bool = True,
               exclude: Optional[Iterable[str]] = None) -> List[SecretFinding]:
    """Scan every matching file under ``vault_path``."""
    root = Path(vault_path)
    exts = [e if e.startswith(".") else f".{e}" for e in (extensions or [".md"])]
    excludes = [p for p in (exclude or []) if p]
    findings: List[SecretFinding] = []

    for ext in exts:
        for path in sorted(root.rglob(f"*{ext}")):
            if not path.is_file():
                continue
            try:
                rel = str(path.relative_to(root)).replace("\\", "/")
            except ValueError:
                continue
            if any(fnmatch(rel, pattern) for pattern in excludes):
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            findings.extend(scan_text(text, rel, include_entropy=include_entropy))

    return findings


def at_least(findings: Iterable[SecretFinding],
             minimum: Severity) -> List[SecretFinding]:
    """Filter findings to those at or above ``minimum`` severity."""
    return [f for f in findings if f.severity >= minimum]


def summarize(findings: Iterable[SecretFinding]) -> Dict[str, int]:
    """Count findings by lowercase severity name."""
    counts = {s.name.lower(): 0 for s in Severity}
    for finding in findings:
        counts[finding.severity.name.lower()] += 1
    return counts
