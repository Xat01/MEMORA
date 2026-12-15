"""Tests for zero-dependency watch mode (``memora watch``)."""

from pathlib import Path

import pytest

from memora.watch import (
    VaultSnapshot,
    VaultWatcher,
    diff_snapshots,
    snapshot_vault,
)


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


class TestSnapshot:
    def test_snapshot_lists_markdown_only(self, tmp_path: Path) -> None:
        _write(tmp_path / "a.md", "# A\nhello")
        (tmp_path / "notes").mkdir()
        _write(tmp_path / "notes" / "b.md", "nested")
        _write(tmp_path / "ignore.txt", "not markdown")

        snap = snapshot_vault(tmp_path)

        assert set(snap.files) == {"a.md", "notes/b.md"}
        assert snap.count == 2
        # Fingerprint is (mtime_ns, size); size must match the real file.
        assert snap.files["a.md"][1] == (tmp_path / "a.md").stat().st_size

    def test_diff_added_modified_removed(self, tmp_path: Path) -> None:
        _write(tmp_path / "a.md", "alpha")
        _write(tmp_path / "b.md", "beta")
        old = snapshot_vault(tmp_path)

        _write(tmp_path / "a.md", "alpha plus a lot more text")  # modified
        (tmp_path / "b.md").unlink()                              # removed
        _write(tmp_path / "c.md", "gamma")                        # added
        new = snapshot_vault(tmp_path)

        changes = diff_snapshots(old, new)

        assert changes == {
            "added": ["c.md"],
            "modified": ["a.md"],
            "removed": ["b.md"],
        }

    def test_diff_empty(self, tmp_path: Path) -> None:
        _write(tmp_path / "a.md", "alpha")
        snap = snapshot_vault(tmp_path)
        assert diff_snapshots(snap, snap) == {
            "added": [], "modified": [], "removed": [],
        }


class TestWatcher:
    def _watcher(self, tmp_path: Path, calls: list, **kwargs) -> VaultWatcher:
        def reindex():
            calls.append(1)
            return None

        params = dict(interval=0.01, debounce=0.0, sleep=lambda _s: None)
        params.update(kwargs)
        return VaultWatcher(tmp_path, reindex=reindex, **params)

    def test_poll_once_none_when_unchanged(self, tmp_path: Path) -> None:
        _write(tmp_path / "a.md", "one")
        calls: list = []
        watcher = self._watcher(tmp_path, calls)

        assert watcher.poll_once() is None
        assert calls == []

    def test_poll_once_reindexes_on_add(self, tmp_path: Path) -> None:
        _write(tmp_path / "a.md", "one")
        calls: list = []
        watcher = self._watcher(tmp_path, calls)

        _write(tmp_path / "b.md", "two")
        changes = watcher.poll_once()

        assert changes is not None
        assert changes["added"] == ["b.md"]
        assert calls == [1]

        # The snapshot advanced, so an immediate second poll is a no-op.
        assert watcher.poll_once() is None
        assert calls == [1]

    def test_poll_once_reindexes_on_modify(self, tmp_path: Path) -> None:
        _write(tmp_path / "a.md", "one")
        calls: list = []
        watcher = self._watcher(tmp_path, calls)

        _write(tmp_path / "a.md", "one two three")
        changes = watcher.poll_once()

        assert changes is not None
        assert changes["modified"] == ["a.md"]
        assert calls == [1]

    def test_debounce_sleeps_before_indexing(self, tmp_path: Path) -> None:
        _write(tmp_path / "a.md", "one")
        calls: list = []
        slept: list = []
        watcher = self._watcher(
            tmp_path, calls, debounce=0.5, sleep=lambda s: slept.append(s)
        )

        _write(tmp_path / "a.md", "one two")
        watcher.poll_once()

        assert slept == [0.5]
        assert calls == [1]

    def test_debounce_cancels_if_change_disappears(self, tmp_path: Path) -> None:
        """A temp file created and removed inside the debounce window is ignored."""
        _write(tmp_path / "a.md", "one")
        calls: list = []

        def sleep(_s: float) -> None:
            # Simulate the transient file vanishing during the debounce window.
            (tmp_path / "transient.md").unlink(missing_ok=True)

        watcher = self._watcher(tmp_path, calls, debounce=0.5, sleep=sleep)

        _write(tmp_path / "transient.md", "temp")
        changes = watcher.poll_once()

        assert changes is None
        assert calls == []

    def test_run_calls_on_change(self, tmp_path: Path) -> None:
        _write(tmp_path / "a.md", "one")
        calls: list = []
        seen: list = []

        # Reindex creates a new file, then the third poll raises to stop run().
        polls = {"n": 0}

        def reindex():
            calls.append(1)
            return None

        def sleep(_s: float) -> None:
            polls["n"] += 1
            if polls["n"] == 1:
                _write(tmp_path / "b.md", "two")
            elif polls["n"] >= 3:
                raise KeyboardInterrupt

        watcher = VaultWatcher(
            tmp_path, reindex=reindex, interval=0.01, debounce=0.0, sleep=sleep
        )

        with pytest.raises(KeyboardInterrupt):
            watcher.run(on_change=seen.append)

        assert calls == [1]
        assert seen and seen[0]["added"] == ["b.md"]

    def test_interval_is_floored(self, tmp_path: Path) -> None:
        _write(tmp_path / "a.md", "one")
        watcher = self._watcher(tmp_path, [], interval=0.0)
        assert watcher.interval >= 0.1
