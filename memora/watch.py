"""
MEMORA Watch Mode

Zero-dependency vault watcher. Polls file mtimes/sizes on an interval and runs
an incremental re-index when the vault changes. No ``watchdog``/fsnotify
dependency, so it works on any machine — in keeping with MEMORA's local-first,
install-nothing design.

The watcher is deliberately small and testable:

    watcher = VaultWatcher(vault_path, reindex=indexer.index, interval=2.0)
    watcher.run(on_change=lambda changes: print(changes))

``poll_once()`` is exposed for tests and single-shot use.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from memora.ingestion.vault_reader import VaultReader


# rel_path -> (mtime_ns, size)
Fingerprint = Tuple[int, int]


@dataclass
class VaultSnapshot:
    """A point-in-time fingerprint of the vault's files."""

    files: Dict[str, Fingerprint]

    @property
    def count(self) -> int:
        return len(self.files)


def snapshot_vault(vault_path: Path,
                   extensions: Optional[List[str]] = None) -> VaultSnapshot:
    """Stat every vault file to build a change-detection snapshot."""
    vault_path = Path(vault_path)
    reader = VaultReader(vault_path=vault_path)
    files: Dict[str, Fingerprint] = {}
    for rel in reader.list_files(extensions):
        try:
            st = (vault_path / rel).stat()
        except OSError:
            continue
        files[rel] = (st.st_mtime_ns, st.st_size)
    return VaultSnapshot(files=files)


def diff_snapshots(old: VaultSnapshot, new: VaultSnapshot) -> Dict[str, List[str]]:
    """Return the added / modified / removed files between two snapshots."""
    old_keys, new_keys = set(old.files), set(new.files)
    return {
        "added": sorted(new_keys - old_keys),
        "modified": sorted(p for p in (old_keys & new_keys)
                           if old.files[p] != new.files[p]),
        "removed": sorted(old_keys - new_keys),
    }


class VaultWatcher:
    """Polls the vault and calls ``reindex`` whenever files change.

    Parameters
    ----------
    vault_path:
        Root of the Obsidian vault to watch.
    reindex:
        Called after a change is detected and coalesced. Should run MEMORA's
        incremental index (a no-op when nothing actually changed).
    interval:
        Seconds between polls.
    debounce:
        Seconds to wait after the first change so bursts of saves coalesce
        into a single reindex.
    extensions:
        File extensions to watch (default: ``[".md"]``).
    sleep:
        Injectable sleep function (overridden in tests).
    """

    def __init__(self, vault_path,
                 reindex: Callable[[], object],
                 interval: float = 2.0,
                 debounce: float = 0.6,
                 extensions: Optional[List[str]] = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.vault_path = Path(vault_path)
        self.reindex = reindex
        self.interval = max(0.1, float(interval))
        self.debounce = max(0.0, float(debounce))
        self.extensions = extensions
        self._sleep = sleep
        self.snapshot = snapshot_vault(self.vault_path, self.extensions)

    def poll_once(self) -> Optional[Dict[str, List[str]]]:
        """Check for changes and reindex if needed.

        Returns the change map (added/modified/removed) that was applied, or
        ``None`` when nothing changed.
        """
        new = snapshot_vault(self.vault_path, self.extensions)
        changes = diff_snapshots(self.snapshot, new)
        if not any(changes.values()):
            return None
        if self.debounce:
            # Let a burst of saves settle, then re-stat before indexing.
            self._sleep(self.debounce)
            new = snapshot_vault(self.vault_path, self.extensions)
            changes = diff_snapshots(self.snapshot, new)
            if not any(changes.values()):
                return None
        self.reindex()
        self.snapshot = new
        return changes

    def run(self,
            on_change: Optional[Callable[[Dict[str, List[str]]], None]] = None) -> None:
        """Watch forever, until the caller is interrupted (KeyboardInterrupt)."""
        while True:
            changes = self.poll_once()
            if changes and on_change:
                on_change(changes)
            self._sleep(self.interval)
