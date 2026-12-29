"""Bounded WebApp read cache for locally published files."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISLNK
from threading import Lock
from typing import Generic, TypeVar

T = TypeVar("T")


class SnapshotChanged(RuntimeError):
    """The files kept changing while a verified snapshot was being built."""


def _signature(stat_result) -> tuple[int, ...]:
    return (
        stat_result.st_dev,
        stat_result.st_ino,
        stat_result.st_mode,
        stat_result.st_mtime_ns,
        stat_result.st_ctime_ns,
        stat_result.st_size,
    )


def file_revision(path: Path) -> tuple[tuple[int, ...], ...]:
    try:
        entry = path.lstat()
        signature = (_signature(entry),)
        if S_ISLNK(entry.st_mode):
            try:
                return (*signature, _signature(path.stat()))
            except FileNotFoundError:
                pass
        return signature
    except FileNotFoundError:
        return ()


_Revision = tuple[tuple[tuple[int, ...], ...], ...]


@dataclass(frozen=True)
class _Entry(Generic[T]):
    revision: _Revision
    value: T
    weight: int


class RevisionCache(Generic[T]):
    def __init__(self, *, max_entries: int, max_bytes: int) -> None:
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._weight = 0
        self._entries: OrderedDict[tuple[Path, ...], _Entry[T]] = OrderedDict()
        self._lock = Lock()
        self._load_locks = tuple(Lock() for _ in range(32))

    def read(self, paths: tuple[Path, ...], build: Callable[[], T]) -> T:
        # Do not resolve symlinks. Replacing the link itself is a dependency change.
        paths = tuple(path.absolute() for path in paths)
        with self._load_locks[hash(paths) % len(self._load_locks)]:
            for _ in range(3):
                before = tuple(file_revision(path) for path in paths)
                with self._lock:
                    cached = self._entries.get(paths)
                    if cached and cached.revision == before:
                        self._entries.move_to_end(paths)
                        return cached.value
                try:
                    value = build()
                except (OSError, ValueError, RuntimeError):
                    if before == tuple(file_revision(path) for path in paths):
                        raise
                    continue
                if before != tuple(file_revision(path) for path in paths):
                    continue
                self._put(paths, before, value)
                return value
        raise SnapshotChanged(
            "Project files changed during loading. Retry the request."
        )

    def _put(self, paths: tuple[Path, ...], revision: _Revision, value: T) -> None:
        weight = sum(states[-1][-1] for states in revision if states)
        with self._lock:
            previous = self._entries.pop(paths, None)
            if previous:
                self._weight -= previous.weight
            if weight > self._max_bytes:
                return
            self._entries[paths] = _Entry(revision, value, weight)
            self._weight += weight
            while (
                len(self._entries) > self._max_entries or self._weight > self._max_bytes
            ):
                _, evicted = self._entries.popitem(last=False)
                self._weight -= evicted.weight
