"""A lock between the QGIS windows of one computer.

The locks of the plugin that live in memory (core/run_lock.py, the
installer's) hold inside one QGIS. Two QGIS windows, or QGIS 3 and QGIS 4
side by side, are two processes: what must not be done twice at once on the
same files (installing the forest engine, writing one output) takes a lock
file here as well. The operating system gives the lock back when its
process ends, however it ends, so a crash never leaves one behind.

Where a lock file cannot be made or the file system has no locks (some
network folders), the work is not refused: it goes on without this lock and
the caller is told, so that it can say it.

No QGIS imports.
"""
import contextlib
import hashlib
import logging
import os
from pathlib import Path
from typing import Callable, Optional

_LOG = logging.getLogger(__name__)
_POLL_S = 0.5


class LockWaitCancelled(Exception):
    """The wait for another QGIS window was cancelled."""


class LockBusy(Exception):
    """Another process holds the lock and the caller did not ask to wait."""


def lock_name(prefix: str, *parts) -> str:
    """A file name for the lock of the path that ``parts`` make together
    (a folder, then names inside it). One file has one lock name however its
    path is written: relative to any working folder, through a junction or
    a link, in another case on Windows."""
    path = os.path.join(*(str(part) for part in parts))
    try:
        path = os.path.realpath(path)
    except (OSError, ValueError):
        path = os.path.abspath(path)
    text = os.path.normcase(path)
    return f"{prefix}_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:20]}"


def _let_go(handle, path: Path, keep_file: bool) -> None:
    """Give the lock back and remove its file, in the order that is safe on
    each system: a waiter that had opened the removed file sees that it is
    gone once it gets the lock, and starts again on the new one."""
    from .licence import release_file_lock

    if keep_file:
        release_file_lock(handle)
        return
    if os.name == "nt":
        # An open file cannot be removed: after the release, the removal
        # succeeds only when no other process has the file open.
        release_file_lock(handle)
        try:
            os.unlink(str(path))
        except OSError:
            _LOG.debug("Lock file still in use: %s", path)
    else:
        # Removed while the lock is still held: nobody else holds this file.
        try:
            os.unlink(str(path))
        except OSError:
            _LOG.debug("Lock file not removed: %s", path)
        release_file_lock(handle)


@contextlib.contextmanager
def window_lock(folder, name: str, *, wait: bool = True,
                cancelled: Callable[[], bool] = lambda: False,
                on_wait: Optional[Callable[[], None]] = None,
                on_unavailable: Optional[Callable[[Exception], None]] = None,
                keep_file: bool = False):
    """Hold the lock ``name`` (a file in ``folder``) for the time of the block.

    While another process holds it: with ``wait`` the call waits, calls
    ``on_wait()`` once, and ends with LockWaitCancelled when ``cancelled()``
    becomes true; without ``wait`` it raises LockBusy at once.

    When the lock cannot be used at all (the folder cannot be written, the
    file system has no locks), ``on_unavailable(error)`` is called and the
    block runs without it."""
    from .licence import NoFileLocks, hold_file_lock

    handle = None
    path = Path(folder) / f"{name}.lock"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        told = False
        while handle is None:
            handle = hold_file_lock(path, _POLL_S if wait else 0.0, cancelled)
            if handle is not None:
                break
            if not wait:
                raise LockBusy(name)
            if cancelled():
                raise LockWaitCancelled(name)
            if not told and on_wait is not None:
                on_wait()
            told = True
    except (NoFileLocks, OSError) as exc:
        _LOG.warning("No lock between QGIS windows for %s: %s", name, exc)
        if on_unavailable is not None:
            on_unavailable(exc)
    try:
        yield handle is not None
    finally:
        if handle is not None:
            _let_go(handle, path, keep_file)
