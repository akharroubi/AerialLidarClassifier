"""Licences of the members' models: the keys on this computer and their checks.

Each members' model (Railway, Power lines) is sold on its own, so a user
may hold one key or several. One small file in the per-user configuration
folder of this computer (``licence.json``, see ``config_dir``; shared by
every QGIS profile and version of this user, and never carried to another
computer by a roaming Windows profile) holds the keys, the label of
this installation, and what the relay last said about each key. It is
kept apart from the plugin's cache folder (Python environments, tools),
which may be deleted or moved at any time; a file left there by an
earlier version is moved once (``state_path``). From the file, and from
nothing else, ``entitled`` answers whether a classifier is unlocked now.
It never touches the network, so it can be asked at every refresh of a
panel.

The rules, for each key (generous on purpose: the internet is needed once):

- it unlocks a classifier when the relay said "active", the classifier is
  among those the key covers, the key is not more than ``RENEWAL_GRACE_S``
  past its end date, and the last answer of the relay is less than
  ``OFFLINE_GRACE_S`` (a year) old; with a known end date, a key checked
  once is usable offline until its end date and its days of grace, even
  when that is more than a year after the last answer;
- ``refresh`` asks the relay again about once per ``VALIDATE_EVERY_S`` (a
  month), sooner for a key that ended or passed its end date (a renewal
  is then seen by itself), and never twice within ``RETRY_AFTER_S``.
  An answer changes the state; no answer (no internet, relay down) changes
  nothing, so work goes on offline until the year ends;
- a refusal by the relay (key disabled, removed from this computer) locks
  at once and keeps the reason, to show it; "ended" locks only once the
  key is ``RENEWAL_GRACE_S`` past its end date, online as offline;
- a place taken at the relay is never lost on the way: the label of this
  installation is saved before the first request (the relay gives the
  same place to the same label, so a lost answer costs nothing), and a
  key removed while the relay cannot be reached is kept in ``leaving``
  until the relay has freed its place (``free_pending_removals_quietly``
  tries at once, at each start of the plugin);
- the holder can free the places of every computer that has a key
  (``free_places``: a computer reinstalled, replaced or lost cannot remove
  the key itself); the relay allows it twice in any 365 days, and every
  computer that had the key must then activate it again;
- a licence file that cannot be read for a moment (another program holds
  it) is never taken for "no licence": what was last read stands, a check
  writes nothing, and adding or removing a key is refused with a message.
  The QGIS window never waits for it: a read there tries once, answers at
  once with what was last read (``storage_problem`` says the file is being
  read again), and a thread of its own reads it again until it can, then
  calls what ``when_read`` registered, so that what is on screen follows;
- a licence file that is damaged (cut short, or not the layout below) is
  never taken for "no licence" either and never written over: every
  change is refused until the user starts again from the licence window
  (``start_fresh``), which keeps the damaged file under another name;
- several QGIS windows share the file, and so do QGIS 3 and QGIS 4 running
  together: each request puts on the file as it is now only what it
  changed itself (``_merged``), and the file is read again, merged and
  written under a lock that holds between processes (``_transaction``: a
  lock file next to the licence file, held for the time of the read and
  the write, never during a request to the relay);
- no request to the relay is made while a lock is held: a request reads
  the file under the lock, asks the relay without it, and puts the answer
  on the file under it again, so a slow relay never makes another request
  or the QGIS window wait;
- a key leaves this computer before its place is freed: it is first moved
  to ``leaving`` on disk (it unlocks nothing from then on), then the relay
  is asked. When the file cannot be written, nothing is removed and the
  relay is not asked, so a key is never usable here while its place is
  free, and a place is never lost;
- a request made by a background task stops when QGIS cancels the task
  (QGIS is closing): it stops waiting for the relay at once and writes
  nothing from then on (``stoppable``, ``LicenceCancelled``). The relay may
  or may not have received it, exactly as when an answer is lost on the
  way: an activation finds the same place at the next attempt (same
  label), and a key already moved to ``leaving`` has its place freed at
  the next start;
- a key is never written to a log (``mask``).

The relay's answers are JSON objects: ``{"ok": true, ...}`` or
``{"ok": false, "code": "...", "message": "..."}``.

The file: ``{"version": 2, "instance_name": "QGIS a1b2c3d4", "licences":
[{"key", "instance_id", "status", "expires_at", "entitlements", "holder",
"validated_at", "activated_at", "asked_at"?, "models"?, "proof"?, "reason"?,
"grace_s"?, "why"?}, ...], "leaving"?: [{"key", "instance_id", "since"}]}``.
``grace_s`` is the length of the days of grace as the relay gave it (its
"grace_until" less the end date; without it they last ``RENEWAL_GRACE_S``);
``why`` is the relay's reason for a disabled key ("key_replaced", "refund",
"revoked"). ``leaving`` lists
the keys removed from this computer whose place the relay has not freed
yet (it could not be reached); they unlock nothing. ``asked_at`` is the time of the last attempt to reach the relay,
answered or not; ``models`` what the relay said about the newest version
of each model the key covers; ``proof`` the proof of activation the relay
signed for this computer, sent back with each request (the relay can
rebuild its record of the key from it). The first layout (one key at the top level) is read
as a list of one.
"""
import contextlib
import copy
import errno
import json
import logging
import os
import re
import sys
import threading
import time
import types
import uuid
import weakref
from pathlib import Path
from typing import List, Optional, Tuple

from ..core import licence_config
from ..core.run_lock import session_object

_LOG = logging.getLogger(__name__)


def _new_shared():
    return types.SimpleNamespace(
        lock=threading.RLock(), move_lock=threading.Lock(), last_read={},
        freeing=set(), asking=set())


# Kept across a reload or an update of the plugin (core.run_lock.session_object):
# QGIS imports this module again then, while a task started before it (the
# start-up freeing, a check from Processing) may still be running with the
# module it imported. Both must use the same lock and the same records.
_SHARED = session_object("licence_v1", _new_shared)
for _name, _make in (("activating", set), ("file_locks", dict), ("no_file_locks", set),
                     ("rereading", set), ("reread_lock", threading.Lock),
                     ("listeners", weakref.WeakSet)):
    # Records added after the first layout: a copy of this module imported
    # earlier in the session may have made the object without them.
    if not hasattr(_SHARED, _name):
        setattr(_SHARED, _name, _make())
# Held while the licence file is read and written. Never held during a
# request to the relay, by any function: a request can take seconds, and it
# may run in a task thread, where it can wait for the QGIS window (a proxy
# that asks for a password, a certificate to accept) while the QGIS window
# waits for this lock.
_LOCK = _SHARED.lock
# Not used any more (the move of an old licence file is done under _LOCK and
# the lock file); kept for a copy of this module imported earlier.
_MOVE_LOCK = _SHARED.move_lock
# The places of removed keys being freed at the relay just now, and the keys
# being asked about by a check, as (key, instance_id): changed under _LOCK.
_FREEING = _SHARED.freeing
_ASKING = _SHARED.asking
# The keys being activated just now by this QGIS: changed under _LOCK.
_ACTIVATING = _SHARED.activating
# The lock files held by this process, as {path: [depth, open file]}:
# changed under _LOCK (see _transaction).
_FILE_LOCKS = _SHARED.file_locks
# The folders whose file system has no locks (said once in the log).
_NO_FILE_LOCKS = _SHARED.no_file_locks
# The licence files being read again by a thread of their own (see
# _read_again_later), changed under _REREAD_LOCK. The QGIS window takes that
# lock for an instant; never _LOCK, which a task may hold while it waits.
_REREADING = _SHARED.rereading
_REREAD_LOCK = _SHARED.reread_lock
# What is called once a licence file that could not be read was read again
# (``when_read``): weak references, so that a window that is gone is not kept.
_LISTENERS = _SHARED.listeners
# How long the thread of _read_again_later tries before it gives up (the next
# read in the QGIS window starts it again).
_REREAD_FOR_S = 120.0
# At most this many former keys of this computer go with an activation.
# (The relay reads the first 16 items of "former".)
_FORMER_MAX = 16
# The relay reads an activation of up to 24576 bytes with "former" (8192 for its
# other fields): a batch of former keys stops before that (the following ones go
# with the next attempt). It skips a proof longer than 4096 characters (real
# ones are about 450), so such an entry is never sent.
_FORMER_BYTES = 24000
_FORMER_PROOF_MAX = 4096
# An activation refused as "expired" while former keys of this computer were
# not sent yet is asked once more, with the next batch: at most two requests.
_FORMER_TRIES = 2
_STATE_FILE = "licence.json"
# Next to the licence file: the lock between processes, and the mark that an
# earlier version's licence file was dealt with (see state_path).
_LOCK_SUFFIX = ".lock"
_MOVED_MARK = "licence.moved"
# How long a change waits for another QGIS that is writing the licence file
# (it holds the lock for the time of one read and one write).
_FILE_LOCK_WAIT_S = 10.0
# The per-user configuration folder: "LiDAR AI Classifier" on Windows and
# macOS, "lidar-ai-classifier" on Linux (the usual spelling there).
_CONFIG_FOLDER = "LiDAR AI Classifier"
_CONFIG_FOLDER_LINUX = "lidar-ai-classifier"
# The plugin's cache folder of the versions that kept the licence file in it.
_OLD_CACHE_DIR = "~/.qgis_aerial_lidar_classifier"
# _read_text's answer for a file that exists but cannot be read just now.
_UNREADABLE = object()
# The last state read from each licence file: used while the file cannot be read.
_LAST_READ = _SHARED.last_read
_NOT_READ_TEXT = ("The licence file of this computer could not be read just now ({path}): "
                  "another program may be holding it. Nothing was changed. Try again in a moment.")
_DAMAGED_TEXT = ("The licence file of this computer is damaged ({path}: {reason}). Nothing was "
                 "changed and the file was left as it is. Open the licence window (Plugins > "
                 "LiDAR AI Classifier > Licence of the members' models) for the ways to recover.")
# Said with a refusal of the licence service that could not be written to the
# licence file (utils.model_manager then gives no advice about the network).
NOT_RECORDED_TEXT = "This could not be recorded in the licence file of this computer"
_BUSY_FILE_TEXT = ("the licence file is in use by another QGIS window, which did not release "
                   "it within {seconds:.0f} seconds ({path})")
_ENTRY_FIELDS = ("key", "instance_id", "status", "expires_at", "entitlements", "holder",
                 "validated_at", "activated_at", "asked_at", "models", "proof", "reason",
                 "grace_s", "why")
# What the relay says in "reason" for a key replaced by a new one in the store.
_KEY_REPLACED = "key_replaced"

# Refusals that end a licence on this computer (the others, such as a
# network failure or a busy relay, change nothing).
_ENDING_CODES = ("invalid_key", "wrong_product", "expired", "disabled", "instance_unknown")
# How long a key that ended is asked about daily by the quiet check.
_ENDED_DAILY_S = 30 * 86400
# A place to free at the relay is given up after this long (the key's year is over).
_LEAVING_KEPT_S = 400 * 86400


class LicenceError(Exception):
    """A refusal or a failure, with a message for the user and a code.
    ``next_at``: for "free_limit", when the places can be freed again."""

    def __init__(self, message: str, code: str = ""):
        super().__init__(message)
        self.code = code
        self.next_at = None


class LicenceUnreachable(LicenceError):
    """The relay did not answer (no internet, proxy, relay down)."""


class LicenceCancelled(Exception):
    """The request was stopped before the relay answered, because the task
    that made it was cancelled (QGIS is closing). Not a LicenceError on
    purpose: nothing that handles a refusal or a relay out of reach, and
    writes the licence file after it, handles this one."""

    def __init__(self):
        super().__init__("The request was stopped before the licence service answered.")
        self.code = "cancelled"


# What stops the requests of the current thread (a QgsFeedback), when a
# task set one with ``stoppable``.
_REQUEST = threading.local()


@contextlib.contextmanager
def stoppable(feedback):
    """For the block, the requests this thread makes to the relay stop as
    soon as ``feedback`` (a QgsFeedback) is cancelled: the one under way
    stops waiting for its answer, and from then on this thread asks nothing
    and writes nothing to the licence file (``LicenceCancelled`` is raised
    instead). Meant for the ``run`` of a background task, with a feedback
    its ``cancel`` cancels."""
    before = getattr(_REQUEST, "feedback", None)
    _REQUEST.feedback = feedback
    try:
        yield
    finally:
        _REQUEST.feedback = before


def _stopped() -> bool:
    feedback = getattr(_REQUEST, "feedback", None)
    return feedback is not None and bool(feedback.isCanceled())


def _raise_if_stopped() -> None:
    if _stopped():
        raise LicenceCancelled()


def mask(key: str) -> str:
    key = str(key or "")
    return key if len(key) <= 8 else f"{key[:4]}...{key[-4:]}"


class NoFileLocks(Exception):
    """The file system of a folder has no locks between processes."""


class LicenceFileBusy(OSError):
    """Another QGIS held the lock of the licence file for too long."""


class LicenceFileDamaged(OSError):
    """The licence file is damaged: it is never written over."""


def _errors(*names) -> tuple:
    return tuple(getattr(errno, name) for name in names if hasattr(errno, name))


# The lock is held by another process; the file system has no locks.
_HELD_ERRORS = _errors("EACCES", "EAGAIN", "EDEADLK", "EWOULDBLOCK")
_NO_LOCK_ERRORS = _errors("ENOLCK", "ENOSYS", "ENOTSUP", "EOPNOTSUPP")


def _try_file_lock(handle) -> bool:
    """Take the lock of the open lock file ``handle`` without waiting: True
    when taken, False when another process (or another open file of this
    one) holds it. The system releases it when the file is closed and when
    the process ends, however it ends, so a lock is never left behind."""
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as error:
        if error.errno in _HELD_ERRORS:
            return False
        if error.errno in _NO_LOCK_ERRORS:
            raise NoFileLocks(str(error)) from error
        raise


def release_file_lock(handle) -> None:
    """Give back a lock taken by ``hold_file_lock`` (None is accepted)."""
    if handle is None:
        return
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except (OSError, ValueError):
        _LOG.debug("Ignored non-fatal error", exc_info=True)
    finally:
        try:
            handle.close()
        except OSError:
            _LOG.debug("Ignored non-fatal error", exc_info=True)


def _still_there(handle, path: Path) -> bool:
    """Is the open lock file still the file at ``path`` (it may have been
    removed and made again between the opening and the locking)?"""
    try:
        there = os.stat(str(path))
    except FileNotFoundError:
        return False
    except OSError:
        return True
    try:
        mine = os.fstat(handle.fileno())
    except OSError:
        return True
    return (mine.st_dev, mine.st_ino) == (there.st_dev, there.st_ino)


def hold_file_lock(path: Path, wait_s: float = 0.0, stop=None):
    """Take the lock file ``path`` (made when it is not there), waiting up
    to ``wait_s`` seconds while another process holds it. Returns the open
    file, to give to ``release_file_lock``; None when it is still held
    after the wait, or when ``stop()`` became true during it. Raises OSError
    when the lock file cannot be made (a folder that cannot be written) and
    NoFileLocks when the file system has no locks. The lock holds between
    processes and between threads."""
    deadline = time.monotonic() + max(0.0, float(wait_s))
    while True:
        handle = open(str(path), "a+b")
        try:
            taken = _try_file_lock(handle)
        except BaseException:
            handle.close()
            raise
        if taken:
            if _still_there(handle, path):
                return handle
            release_file_lock(handle)
            continue
        handle.close()
        if time.monotonic() >= deadline or (stop is not None and stop()):
            return None
        time.sleep(0.02)


def _lock_path(path: Path) -> Path:
    """The lock file of the licence file ``path``, next to it."""
    return path.with_name(path.name + _LOCK_SUFFIX)


@contextlib.contextmanager
def _transaction(path: Optional[Path] = None):
    """Hold _LOCK and the lock file of the licence file (``path``, the one of
    ``state_path`` when None) for the block: what reads the file again,
    merges and writes it, so that two QGIS (two windows, QGIS 3 and QGIS 4)
    never write over each other's change. May be entered again by the
    thread that holds it. Never held during a request to the relay.

    Raises OSError when the lock file cannot be made (the folder cannot be
    written: the licence file could not be written either) and
    LicenceFileBusy when another QGIS still holds it after
    ``_FILE_LOCK_WAIT_S``; LicenceCancelled when the task of this request
    was cancelled while it waited. On a file system without locks the block
    runs under _LOCK alone, as versions before this one did."""
    with _LOCK:
        target = _lock_path(state_path() if path is None else path)
        name = str(target)
        held = _FILE_LOCKS.get(name)
        if held is not None:
            held[0] += 1
            try:
                yield
            finally:
                held[0] -= 1
            return
        handle = None
        folder = str(target.parent)
        if folder not in _NO_FILE_LOCKS:
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                handle = hold_file_lock(target, _FILE_LOCK_WAIT_S, _stopped)
            except NoFileLocks:
                _NO_FILE_LOCKS.add(folder)
                _LOG.warning("The folder %s has no file locks: two QGIS that change the licence "
                             "at the same instant are not kept apart there.", folder)
            else:
                if handle is None:
                    _raise_if_stopped()
                    raise LicenceFileBusy(_BUSY_FILE_TEXT.format(
                        seconds=_FILE_LOCK_WAIT_S, path=target))
        _FILE_LOCKS[name] = [1, handle]
        try:
            yield
        finally:
            _FILE_LOCKS.pop(name, None)
            release_file_lock(handle)


def _windows_folder(variable: str, default: str) -> Path:
    """The folder named by the environment variable ``variable`` (``%LOCALAPPDATA%``,
    ``%APPDATA%``), or ``~/AppData/<default>`` when it is not set or not an
    absolute path."""
    value = os.environ.get(variable) or ""
    return Path(value) if value and os.path.isabs(value) else Path.home() / "AppData" / default


def config_dir(platform: Optional[str] = None) -> Path:
    """The per-user configuration folder of the plugin on this computer:
    ``%LOCALAPPDATA%\\LiDAR AI Classifier`` on Windows (machine-local: a
    roaming Windows profile never carries an activation to other
    computers), ``~/Library/Application Support/LiDAR AI Classifier`` on
    macOS, and ``$XDG_CONFIG_HOME/lidar-ai-classifier`` (``~/.config/...``
    when the variable is not set or not an absolute path) on Linux. It is
    not the cache folder of the plugin, which may be deleted or moved."""
    platform = sys.platform if platform is None else platform
    if platform.startswith("win"):
        return _windows_folder("LOCALAPPDATA", "Local") / _CONFIG_FOLDER
    if platform == "darwin":
        return Path.home() / "Library" / "Application Support" / _CONFIG_FOLDER
    xdg = os.environ.get("XDG_CONFIG_HOME") or ""
    base = Path(xdg) if xdg and os.path.isabs(xdg) else Path.home() / ".config"
    return base / _CONFIG_FOLDER_LINUX


def _roaming_state_path(platform: Optional[str] = None) -> Optional[Path]:
    """Where development builds kept the licence file on Windows, in the
    roaming profile (``%APPDATA%\\LiDAR AI Classifier``); None elsewhere."""
    platform = sys.platform if platform is None else platform
    if not platform.startswith("win"):
        return None
    return _windows_folder("APPDATA", "Roaming") / _CONFIG_FOLDER / _STATE_FILE


def _old_state_paths(platform: Optional[str] = None) -> List[Path]:
    """Where versions before this one kept the licence file: the cache folder
    of the plugin in use (``AERIAL_LIDAR_CLASSIFIER_CACHE_DIR`` moves it),
    then the default one, then on Windows the roaming folder that only
    development builds wrote to."""
    folders = []
    try:
        from .venv_manager import CACHE_DIR
        folders.append(str(CACHE_DIR))
    except Exception:
        _LOG.debug("Ignored non-fatal error", exc_info=True)
        folders.append(os.environ.get("AERIAL_LIDAR_CLASSIFIER_CACHE_DIR")
                       or os.environ.get("AERIAL_LIDAR_CLASSIFIER_VENV_DIR") or "")
    folders.append(os.path.expanduser(_OLD_CACHE_DIR))
    paths = []
    for folder in folders:
        if folder and Path(folder) / _STATE_FILE not in paths:
            paths.append(Path(folder) / _STATE_FILE)
    roaming = _roaming_state_path(platform)
    if roaming is not None and roaming not in paths:
        paths.append(roaming)
    return paths


def state_path() -> Path:
    """The licence file of this computer: ``licence.json`` in ``config_dir``
    (``ALC_LICENCE_STATE`` names another file, for tests and development).
    A licence file left by an earlier version in the plugin's cache folder,
    or by a development build in the roaming folder of Windows, is moved
    here once, the first time this folder is needed.

    The move is over when the mark ``licence.moved`` is in the folder, not
    when the folder exists: a move that stopped half-way (QGIS closed, the
    computer switched off) is done again at the next start, and no key is
    lost. Once the mark is there an old file is never read again, so a key
    removed on purpose never comes back from an old place."""
    override = os.environ.get("ALC_LICENCE_STATE")
    if override:
        return Path(override)
    path = config_dir() / _STATE_FILE
    try:
        if (path.parent / _MOVED_MARK).exists():
            return path
    except OSError:
        return path
    return _move_old_file(path)


def _write_mark(folder: Path) -> None:
    """Leave the mark that the old licence files were dealt with (best effort)."""
    try:
        mark = folder / _MOVED_MARK
        if not mark.exists():
            mark.write_text("The licence file of this folder is the one in use. A licence file "
                            "of an earlier version of the plugin is not read again.\n",
                            encoding="utf-8")
    except OSError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


def _mark_if_default(path: Path) -> None:
    """The mark next to the licence file of ``config_dir`` (never next to a
    file named by ``ALC_LICENCE_STATE``)."""
    try:
        if not os.environ.get("ALC_LICENCE_STATE") and path == config_dir() / _STATE_FILE:
            _write_mark(path.parent)
    except OSError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


def _clear_stale_parts(path: Path) -> None:
    """Remove what a write of the licence file ``path`` that was cut short
    left next to it (``licence.json.<8 characters>.part``, older than ten
    minutes: a write lasts an instant). Called under the lock of the file."""
    try:
        for leftover in path.parent.glob(f"{path.name}.*.part"):
            try:
                if time.time() - leftover.stat().st_mtime > 600:
                    leftover.unlink()
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
    except OSError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


def _move_old_file(path: Path) -> Path:
    """Move the licence file of an earlier version to ``path``. The old file
    is removed only once the new one holds the same text; until the move
    succeeds the old file is used where it is, so no key is ever lost.
    Returns the file to use now."""
    try:
        olds = [old for old in _old_state_paths() if old != path and old.is_file()]
        if not olds:
            if path.is_file():
                # Written here first (or by a build that left no mark).
                _write_mark(path.parent)
            # Nothing is made on a computer that never had a licence.
            return path
    except OSError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)
        return path
    try:
        with _transaction(path):
            return _move_locked(path, olds)
    except OSError as error:
        _LOG.warning("The licence file could not be moved to %s (%s); it is used where it "
                     "is and moved at the next start.", path.parent, error)
        try:
            return path if path.is_file() else olds[0]
        except OSError:
            return olds[0]


def _remove_old_files(olds: List[Path], path: Path) -> None:
    roaming = _roaming_state_path()
    for old in olds:
        try:
            old.unlink()
        except FileNotFoundError:
            continue
        except OSError:
            # Left as it is: never read again, since the mark is written.
            _LOG.warning("The old licence file %s could not be removed after it was moved "
                         "to %s.", old, path)
            continue
        if old == roaming:
            # The roaming folder held nothing else of the plugin: removed
            # when it is empty now, left as it is otherwise.
            try:
                old.parent.rmdir()
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)


def _move_locked(path: Path, olds: List[Path]) -> Path:
    """Under ``_transaction(path)``: the move itself. Every step can be done
    again after a stop: the new file is put in place in one step and never
    over a file already there, the old files are removed after that, and
    the mark is written last."""
    if (path.parent / _MOVED_MARK).exists():
        return path                          # another QGIS did it meanwhile
    if path.is_file():
        # The new file is there and the mark is not: a move that stopped
        # after its copy. The new file is the one in use since then; the old
        # ones are leftovers.
        _remove_old_files(olds, path)
        _write_mark(path.parent)
        return path
    found = []
    for old in olds:
        text = _read_text(old)
        if text is _UNREADABLE:
            return old                       # tried again at the next read
        if text is not None:
            found.append((old, text))
    if not found:
        return path
    moved = [old for old, _text in found]
    if len(found) == 1:
        content = found[0][1]
    else:
        # A file in the cache folder in use and one in the default folder:
        # the keys of both are kept, the label of the folder in use first.
        # A damaged one is left where it is and not read.
        parts = []
        moved = []
        for old, text in found:
            try:
                parts.append(_parse(text))
                moved.append(old)
            except _Damaged:
                _LOG.warning("The old licence file %s is damaged; it is left where it is.", old)
        if not parts:
            content, moved = found[0][1], [found[0][0]]
        else:
            merged = {"version": 2, "instance_name": next(
                (part["instance_name"] for part in parts if part["instance_name"]), ""),
                "licences": [], "leaving": []}
            for part in parts:
                for name in ("licences", "leaving"):
                    known = {_ident(item) for item in merged[name]}
                    merged[name].extend(item for item in part[name] if _ident(item) not in known)
            if not merged["leaving"]:
                merged.pop("leaving")
            content = json.dumps(merged, indent=1)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(content, encoding="utf-8")
        try:
            os.link(temporary, path)         # in one step, and never over a file already there
        except FileExistsError:
            pass
        except OSError:
            # A file system without hard links.
            if not path.exists():
                os.replace(temporary, path)
        if _read_text(path) != content:
            raise OSError(f"{path} does not hold the moved licence")
    except OSError as error:
        _LOG.warning("The licence file could not be moved to %s (%s); it is used where it "
                     "is and moved at the next start.", path.parent, error)
        return found[0][0]
    finally:
        try:
            if temporary.exists():
                temporary.unlink()
        except OSError:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
    _remove_old_files(moved, path)
    _write_mark(path.parent)
    _clear_stale_parts(path)
    _LOG.info("Licence file moved to %s.", path)
    return path


def _number(value) -> Optional[float]:
    """A time in seconds as a float; None for no value or one that is not a
    plain number (a damaged file, an unexpected answer)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) < 1e12 else None


def _read_once(path: Path):
    """One attempt at the text of the file at ``path``: None when there is
    none, "" for a text that is not UTF-8 (a damaged file), ``_UNREADABLE``
    when it is there but cannot be opened just now."""
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except UnicodeDecodeError:
        return ""
    except OSError:
        return _UNREADABLE


def _on_gui_thread() -> bool:
    """Is this the thread of the QGIS window (the thread of the Qt
    application)? False without Qt (plain Python) or without an application."""
    try:
        from qgis.PyQt.QtCore import QCoreApplication, QThread
    except Exception:
        return False
    application = QCoreApplication.instance()
    return application is not None and QThread.currentThread() == application.thread()


def _read_text(path: Path, wait: Optional[bool] = None):
    """The text of the file at ``path``; None when there is none, and
    ``_UNREADABLE`` when it is there but cannot be read (held by another
    program), never taken for "no licence". A text that is not UTF-8 is a
    damaged file: "".

    On Windows a file being replaced by another QGIS window cannot be opened
    for an instant: with ``wait``, that is retried for a moment first. The
    QGIS window never waits (``wait`` None: wait unless this is the thread of
    the QGIS window; the requests, which run in tasks, pass True): it gets
    ``_UNREADABLE`` at once, and the file is read again by a thread of its
    own (``_read_again_later``)."""
    text = _read_once(path)
    if text is not _UNREADABLE:
        return text
    if wait is None:
        wait = not _on_gui_thread()
    if not wait:
        _read_again_later(path)
        return _UNREADABLE
    for attempt in range(6):
        time.sleep(0.03 * (attempt + 1))
        text = _read_once(path)
        if text is not _UNREADABLE:
            return text
    _LOG.info("The licence file %s could not be read just now.", path)
    return _UNREADABLE


def when_read(callback) -> None:
    """Call ``callback()`` (from another thread) each time a licence file
    that the QGIS window could not read was read again, and each time a
    refusal of the relay outside a check ended a key. Kept by a weak
    reference: the caller keeps the callable alive for as long as it wants
    it called. A window that lives in the QGIS thread should emit a Qt
    signal from it (Qt then delivers it in the QGIS thread)."""
    _LISTENERS.add(callback)


def stop_hearing(callback) -> None:
    """``callback`` is no longer called (see ``when_read``)."""
    _LISTENERS.discard(callback)


def _read_again_later(path: Path) -> None:
    """Read ``path`` again in a thread of its own until it can be read (one
    thread per file at a time), then keep what it holds as the state last
    read and call the ``when_read`` callbacks."""
    name = str(path)
    with _REREAD_LOCK:
        if name in _REREADING:
            return
        _REREADING.add(name)
    try:
        threading.Thread(target=_reread, args=(Path(name),), daemon=True,
                         name="licence file read again").start()
    except RuntimeError:
        # No thread can be started (the interpreter is closing).
        with _REREAD_LOCK:
            _REREADING.discard(name)


def rereading() -> bool:
    """Is a licence file being read again just now (see ``_read_again_later``)?"""
    with _REREAD_LOCK:
        return bool(_REREADING)


def _reread(path: Path) -> None:
    name = str(path)
    text = _UNREADABLE
    try:
        delay = 0.05
        end = time.monotonic() + _REREAD_FOR_S
        while True:
            text = _read_once(path)
            if text is not _UNREADABLE or time.monotonic() >= end:
                break
            time.sleep(delay)
            delay = min(delay * 2.0, 0.5)
        if text is _UNREADABLE:
            _LOG.info("The licence file %s still could not be read; it is read again at the "
                      "next look.", path)
            return
        try:
            _LAST_READ[name] = _parse(text)
        except _Damaged:
            # Damaged: what was read before stays (see storage_problem).
            _LOG.debug("The licence file %s read again is damaged.", path)
    except Exception:
        _LOG.debug("Ignored non-fatal error", exc_info=True)
        return
    finally:
        with _REREAD_LOCK:
            _REREADING.discard(name)
    _tell_listeners()


def _tell_listeners() -> None:
    """Call the ``when_read`` callbacks: what the licence file says changed
    (read again after it could not be read, or a key ended by a refusal of
    the relay outside a check), and what is on screen follows."""
    for callback in list(_LISTENERS):
        try:
            callback()
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)


def file_stamp():
    """What tells one writing of the licence file from the next, without
    reading it: its date, its size and its number on the disk (the file is
    replaced in one step at each writing). None when there is no file, or
    when it cannot be looked at just now. Reads nothing, asks nothing of
    the licence service and never waits: the QGIS window may call it often."""
    try:
        # The file where it is written: the move of a file left by an earlier
        # version (``state_path``) is not started from here, so that one look
        # is one query of the file system, whatever the state of the folders.
        override = os.environ.get("ALC_LICENCE_STATE")
        found = os.stat(override if override else str(config_dir() / _STATE_FILE))
    except (OSError, ValueError):
        return None
    return (found.st_mtime_ns, found.st_size, getattr(found, "st_ino", 0))


def tell_file_changed() -> None:
    """The licence file was written by another QGIS window or by a run in
    another process (``file_stamp`` moved): what is on screen follows, as
    after a file read again (the ``when_read`` callbacks)."""
    _tell_listeners()


def _ident(item: dict) -> tuple:
    """What names a key's activation on this computer (one entry of the file)."""
    return (item.get("key"), item.get("instance_id"))


class _Damaged(ValueError):
    """The text is not a licence file: cut short, or not its layout."""


def _load_checked(wait: Optional[bool] = True) -> Tuple[Optional[dict], Optional[Tuple[str, str]]]:
    """(everything the file holds, None), see ``_parse``; or (None, problem)
    when the file is there but cannot be used: ``("unreadable", "")`` when it
    cannot be read just now, ``("damaged", what is wrong)`` when its text is
    not a licence file. ``wait``: see ``_read_text`` (True for what changes
    the file; None for what only shows it, which never waits in the QGIS
    window)."""
    path = state_path()
    text = _read_text(path, wait)
    if text is _UNREADABLE:
        return None, ("unreadable", "")
    try:
        state = _parse(text)
    except _Damaged as damage:
        _LOG.debug("The licence file %s is damaged: %s", path, damage)
        return None, ("damaged", str(damage))
    _LAST_READ[str(path)] = copy.deepcopy(state)
    return state, None


def _load(wait: Optional[bool] = True) -> Optional[dict]:
    """Everything the file holds (see ``_parse``); None when the file is
    there but cannot be read just now, or is damaged."""
    return _load_checked(wait)[0]


def _load_for_change() -> dict:
    """The file, for a request that changes it: refused when it cannot be
    read or is damaged (it is then never written over)."""
    state, problem = _load_checked()
    if state is None:
        if problem and problem[0] == "damaged":
            raise LicenceError(_DAMAGED_TEXT.format(path=state_path(), reason=problem[1]),
                               "damaged")
        raise LicenceError(_NOT_READ_TEXT.format(path=state_path()), "not_read")
    return state


def _read_file() -> dict:
    """Everything the file holds: ``{"instance_name", "licences", "leaving"}``
    (empty values when there is no file). While the file cannot be read or
    is damaged, what was last read from it stands. Never waits in the QGIS
    window (see ``_read_text``)."""
    state = _load(wait=None)
    if state is None:
        last = _LAST_READ.get(str(state_path()))
        return copy.deepcopy(last) if last is not None else _parse(None)
    return state


def _parse(text: Optional[str]) -> dict:
    """The state held by the text of a licence file (empty values for no
    file). Raises _Damaged, with what is wrong in a few words, for a text
    that is not a licence file: cut short, or with something else where a
    list or a text is expected. Single values inside a key (a date, the
    list of what it covers) are put right instead."""
    if text is None:
        return {"version": 2, "instance_name": "", "licences": [], "leaving": []}
    try:
        state = json.loads(text)
    except (ValueError, RecursionError):
        raise _Damaged("it is empty, cut short or not a licence file") from None
    if not isinstance(state, dict):
        raise _Damaged("it does not hold a licence record")
    if state.get("key"):                 # the first layout: one key at the top level
        entry = {name: state[name] for name in _ENTRY_FIELDS if name in state}
        state = {"instance_name": state.get("instance_name") or "", "licences": [entry]}
    label = state.get("instance_name")
    if label is not None and not isinstance(label, str):
        raise _Damaged("the label of this installation is not a text")
    entries = state.get("licences")
    entries = [] if entries is None else entries
    leaving = state.get("leaving")
    leaving = [] if leaving is None else leaving
    if not isinstance(entries, list):
        raise _Damaged("its list of keys is not a list")
    if not isinstance(leaving, list):
        raise _Damaged("its list of removed keys is not a list")
    for entry in entries:
        if (not isinstance(entry, dict) or not entry.get("key") or not isinstance(entry["key"], str)
                or not isinstance(entry.get("instance_id", ""), str)):
            raise _Damaged("an entry of its list of keys is not a key")
        # Times are plain numbers or nothing, whatever the file says.
        entry["expires_at"] = _number(entry.get("expires_at"))
        for name in ("validated_at", "asked_at", "activated_at"):
            if name in entry:
                entry[name] = _number(entry.get(name)) or 0.0
        if not isinstance(entry.get("entitlements"), list):
            entry["entitlements"] = []
        if not isinstance(entry.get("models") or {}, dict):
            entry["models"] = {}
    for item in leaving:
        if (not isinstance(item, dict) or not item.get("key") or not isinstance(item["key"], str)
                or not item.get("instance_id") or not isinstance(item["instance_id"], str)):
            raise _Damaged("an entry of its list of removed keys is not a key")
    return {"version": 2, "instance_name": label or "", "licences": entries, "leaving": leaving}


def storage_problem() -> Optional[dict]:
    """None when the licence file is fine or absent. Otherwise what is wrong
    with it, for the licence window: ``{"kind": "damaged" or "unreadable",
    "path": the file, "text": a sentence for the user}``. A damaged file
    refuses every change until ``start_fresh``. Never waits in the QGIS
    window: a file that cannot be read there is "unreadable" at once, and
    is read again by a thread of its own (``when_read``)."""
    state, problem = _load_checked(wait=None)
    if state is not None or not problem:
        return None
    path = state_path()
    known = _LAST_READ.get(str(path))
    if problem[0] != "damaged":
        shown = ("What is shown here is what was last read from it." if known is not None else
                 "The keys it holds are shown as soon as it can be read.")
        return {"kind": "unreadable", "path": str(path), "text": (
            f"The licence file of this computer cannot be read just now ({path}): another "
            f"program is holding it. {shown} It is being read again, and this view follows "
            "by itself.")}
    still = (" The keys read before the damage stay in use until QGIS is closed."
             if known and known.get("licences") else
             " The keys it held cannot be read, so the members' models stay locked.")
    return {"kind": "damaged", "path": str(path), "text": (
        f"The licence file of this computer is damaged ({problem[1]}).{still} The file is "
        f"left as it is: {path}. To recover, close every QGIS window and put a copy of this "
        "file back from a backup. Without a backup, press 'Start again with an empty licence "
        "file' and enter each key again: the damaged file is then kept next to the new one. "
        "If a key is then refused because all its places are taken, 'Free the places of my "
        "other computers' frees them.")}


def start_fresh() -> Path:
    """Put the damaged licence file aside, under another name in the same
    folder, so that the keys can be entered again; returns where it is kept.
    Only a damaged file is put aside (LicenceError "not_damaged" otherwise),
    and only when the user asked for it in the licence window. The places
    its keys held at the relay stay taken: the same keys entered again take
    new ones, and ``free_places`` frees the old ones."""
    def damaged() -> bool:
        state, problem = _load_checked(wait=True)
        return state is None and bool(problem) and problem[0] == "damaged"

    not_damaged = LicenceError("The licence file of this computer is not damaged: nothing "
                               "was changed.", "not_damaged")
    if not damaged():
        raise not_damaged                    # before anything is made (the lock file)
    try:
        with _transaction():
            path = state_path()
            if not damaged():
                raise not_damaged
            stamp = time.strftime("%Y%m%d-%H%M%S")
            kept = path.with_name(f"{path.stem}.damaged-{stamp}{path.suffix}")
            number = 2
            while kept.exists():
                kept = path.with_name(f"{path.stem}.damaged-{stamp}-{number}{path.suffix}")
                number += 1
            os.replace(str(path), str(kept))
            _LAST_READ.pop(str(path), None)
            _mark_if_default(path)
            _LOG.info("Damaged licence file kept as %s.", kept)
            return kept
    except OSError as error:
        raise LicenceError(
            f"The damaged licence file could not be put aside ({error}). Check that the "
            f"folder {state_path().parent} can be written, then try again.", "not_saved") from error


def load_state() -> dict:
    """The file as ``{"version", "instance_name", "licences"}``; ``{}`` when
    there is no key on this computer."""
    state = _read_file()
    if not state["licences"]:
        return {}
    return {"version": 2, "instance_name": state["instance_name"], "licences": state["licences"]}


def licences() -> List[dict]:
    """The keys on this computer, in the order they were added."""
    return list(_read_file()["licences"])


def pending_removals() -> int:
    """How many keys removed from this computer still hold their place at the
    licence service (it could not be reached when they were removed)."""
    return len(_read_file()["leaving"])


def _save_state(state: dict, keep_label: bool = False) -> None:
    """Write the file. A file with no key and no place to free is removed,
    unless ``keep_label`` (an activation is under way: its label must outlive
    a lost answer). For what read the file before: called under
    ``_transaction``. Raises OSError when the file cannot be written or
    removed: the caller then says that nothing was changed. A request whose
    task was cancelled writes nothing (LicenceCancelled)."""
    _raise_if_stopped()
    if not state.get("licences") and not state.get("leaving") and not (
            keep_label and state.get("instance_name")):
        _forget_state(str(state.get("instance_name") or ""))
        return
    content = {"version": 2, "instance_name": str(state.get("instance_name") or ""),
               "licences": list(state.get("licences") or [])}
    if state.get("leaving"):
        content["leaving"] = list(state["leaving"])
    _write_file(state_path(), content)


def _write_file(path: Path, content: dict) -> None:
    """Put ``content`` in place of the licence file ``path``, in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _mark_if_default(path)
    _clear_stale_parts(path)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        temporary.write_text(json.dumps(content, indent=1), encoding="utf-8")
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                return
            except OSError:
                # Windows: the file is open in another QGIS window for an instant.
                if attempt == 7:
                    raise
                time.sleep(0.04 * (attempt + 1))
    finally:
        try:
            if temporary.exists():
                temporary.unlink()
        except OSError:
            _LOG.debug("Ignored non-fatal error", exc_info=True)


def _forget_state(label: str = "") -> None:
    """Remove the licence file: no key and no place to free are left. A file
    that is not there is fine. One that cannot be removed gets an empty
    licence record instead, which says the same; when that cannot be
    written either, the error is raised (never "removed" for a file that
    still holds a key)."""
    path = state_path()
    failure = None
    for attempt in range(8):
        try:
            path.unlink()
            _mark_if_default(path)
            return
        except FileNotFoundError:
            return
        except OSError as error:
            # Windows: the file is open in another QGIS window for an instant.
            failure = error
            if attempt < 7:
                time.sleep(0.04 * (attempt + 1))
    try:
        _write_file(path, {"version": 2, "instance_name": label, "licences": []})
    except OSError:
        raise failure from None


def _merged(base: dict, mine: dict, latest: dict, prefer_mine: bool) -> dict:
    """``latest`` (the file as it is now) with what this request changed
    from ``base`` (the file as it read it) to ``mine``. Entries another QGIS
    window added, removed or changed meanwhile and this request did not
    touch are kept as they are now. When both changed the same entry, the
    request's own version wins with ``prefer_mine`` (a key added or removed
    by a click), the other window's otherwise (a quiet check). A place the
    relay freed is gone from ``leaving`` in every case."""
    result = {"version": 2, "instance_name": latest.get("instance_name") or mine.get("instance_name") or ""}
    for name in ("licences", "leaving"):
        before = {_ident(item): item for item in base.get(name) or []}
        after = {_ident(item): item for item in mine.get(name) or []}
        merged = []
        seen = set()
        for item in latest.get(name) or []:
            ident = _ident(item)
            if ident in seen:
                continue
            seen.add(ident)
            theirs_changed = before.get(ident) != item
            if ident in after:
                mine_changed = after[ident] != before.get(ident)
                merged.append(after[ident] if mine_changed and (prefer_mine or not theirs_changed) else item)
            elif ident in before:
                # Removed by this request.
                if theirs_changed and not prefer_mine and name == "licences":
                    merged.append(item)
            else:
                merged.append(item)          # added by another window
        for ident, item in after.items():
            if ident in seen:
                continue
            if ident not in before or (prefer_mine and after[ident] != before[ident]):
                # Added by this request (or changed by it after another window
                # removed it: a click wins).
                merged.append(item)
            seen.add(ident)
        result[name] = merged
    return result


def _commit(base: dict, mine: dict, prefer_mine: bool = True, keep_label: bool = False) -> dict:
    """Save what this request changed (``base`` -> ``mine``) on the file as it
    is now, read again under the lock between processes; returns what was
    written. A file that cannot be read again just now gets ``mine`` (itself
    read in full at the start of the request); a file found damaged is left
    as it is (LicenceFileDamaged). Raises OSError when nothing was written."""
    with _transaction():
        latest, problem = _load_checked()
        if latest is None and problem and problem[0] == "damaged":
            raise LicenceFileDamaged(f"the licence file is damaged: {problem[1]}")
        state = mine if latest is None else _merged(base, mine, latest, prefer_mine)
        _save_state(state, keep_label=keep_label)
        _LAST_READ[str(state_path())] = copy.deepcopy(state)
        return state


def _commit_quietly(base: dict, mine: dict, keep_label: bool = False) -> None:
    try:
        _commit(base, mine, keep_label=keep_label)
    except OSError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


def _forget_leaving(state: dict, key: str, instance: str) -> None:
    """The place ``instance`` of ``key`` is in use by this computer again: it
    is not freed later (it was in ``leaving`` when the key had been removed
    here without internet and the relay gave the same place back)."""
    state["leaving"] = [item for item in state.get("leaving") or []
                        if _ident(item) != (key, instance)]


def _expired(entry: dict, now: float, grace: float = 0.0) -> bool:
    """Past its end date by more than ``grace`` seconds."""
    end = _number(entry.get("expires_at"))
    return end is not None and now >= end + grace


def _stated_grace(answer: dict) -> Optional[float]:
    """The length of the days of grace an answer of the relay states: its
    "grace_until" less its "expires_at", in seconds. None when it states
    none, or one that is not a sensible time after the end date."""
    end = _number(answer.get("expires_at"))
    until = _number(answer.get("grace_until"))
    if end is None or until is None or not 0 <= until - end <= 3660 * 86400:
        return None
    return until - end


def _grace_s(entry: dict) -> float:
    """The days of grace of a key, in seconds: as the relay stated them with
    its last answer (``grace_s``), ``RENEWAL_GRACE_S`` when it stated none."""
    stated = _number(entry.get("grace_s"))
    if stated is None or not 0 <= stated <= 3660 * 86400:
        return float(licence_config.RENEWAL_GRACE_S)
    return stated


def _kind(entry: dict, now: float) -> str:
    """"active", "check_needed" (too long without an answer) or "ended".
    A key just past its end date stays active for its days of grace
    (``_grace_s``): a renewed subscription has a new end date, which the
    next answer brings. Without an answer a key stays active
    ``OFFLINE_GRACE_S`` after the last one, or until its end date and its
    days of grace when that is later (a key checked only on the day of its
    purchase keeps its whole year, and its days of grace, offline)."""
    if entry.get("status") != "active" or _expired(entry, now, _grace_s(entry)):
        return "ended"
    limit = (_number(entry.get("validated_at")) or 0.0) + licence_config.OFFLINE_GRACE_S
    end = _number(entry.get("expires_at"))
    if end is not None:
        limit = max(limit, end + _grace_s(entry))
    if now > limit:
        return "check_needed"
    return "active"


def _date_text(seconds) -> str:
    """"01 December 2027" for a time in seconds; "" when it is not a usable time."""
    moment = _number(seconds)
    if moment is None:
        return ""
    try:
        return time.strftime("%d %B %Y", time.localtime(moment))
    except (OSError, OverflowError, ValueError):
        return ""


def end_date_text(entry: dict) -> str:
    """"01 December 2027" for the end date of a key; "" when it has none."""
    return _date_text(entry.get("expires_at"))


def grace_days(entry: Optional[dict] = None) -> int:
    """The days of grace after the end date of a key: those of ``entry`` as
    the relay gave them, ``RENEWAL_GRACE_S`` without an entry."""
    seconds = licence_config.RENEWAL_GRACE_S if entry is None else _grace_s(entry)
    return int(round(seconds / 86400))


def in_grace(entry: dict, now: Optional[float] = None) -> bool:
    """Past its end date and still usable: in its days of grace."""
    now = time.time() if now is None else now
    return _expired(entry, now) and _kind(entry, now) == "active"


def grace_end_text(entry: dict) -> str:
    """"15 December 2027": the last day a key past its end date stays usable."""
    end = _number(entry.get("expires_at"))
    return "" if end is None else _date_text(end + _grace_s(entry))


def entitled(classifier_id: str, now: Optional[float] = None) -> bool:
    """True when a licence on this computer unlocks ``classifier_id`` now."""
    if not licence_config.available():
        return False
    now = time.time() if now is None else now
    return any(_kind(entry, now) == "active"
               and str(classifier_id) in (entry.get("entitlements") or [])
               for entry in licences())


def access_deadline(classifier_id: str, now: Optional[float] = None) -> Optional[float]:
    """The moment ``entitled(classifier_id)`` turns False by itself, with no
    answer of the relay and no change of the licence file: the latest end of
    the keys that unlock it now (end date and days of grace; without an end
    date, ``OFFLINE_GRACE_S`` after the last answer). None when nothing
    unlocks it now. An open panel locks itself at that moment."""
    if not licence_config.available():
        return None
    now = time.time() if now is None else now
    ends = []
    for entry in licences():
        if (_kind(entry, now) != "active"
                or str(classifier_id) not in (entry.get("entitlements") or [])):
            continue
        end = _number(entry.get("expires_at"))
        if end is not None:
            ends.append(end + _grace_s(entry))
        else:
            ends.append((_number(entry.get("validated_at")) or 0.0) + licence_config.OFFLINE_GRACE_S)
    return max(ends) if ends else None


def describe_entry(entry: dict, now: Optional[float] = None) -> Tuple[str, str]:
    """(state, sentence for the user) of one key: "active", "check_needed" or "ended"."""
    now = time.time() if now is None else now
    kind = _kind(entry, now)
    if kind == "ended":
        if entry.get("status") != "active":
            return kind, entry.get("reason") or "The licence is no longer active."
        return kind, ("The licence has reached its end date. If it was extended, connect this "
                      "computer to the internet and press 'Check now'; a new licence key can "
                      "also be entered below.")
    if kind == "check_needed":
        days = int(licence_config.OFFLINE_GRACE_S // 86400)
        span = "a year" if days >= 365 else f"{days} days"
        return kind, (
            f"The licence could not be checked for more than {span}. Connect this "
            "computer to the internet and press 'Check now'.")
    holder = f" Holder: {entry['holder']}." if entry.get("holder") else ""
    if in_grace(entry, now):
        # Never "valid until" a date already passed: the days of grace are named.
        return kind, (
            f"Licence active on this computer.{holder} Its end date, {end_date_text(entry)}, "
            f"has passed: the key stays usable until {grace_end_text(entry)} "
            f"({grace_days(entry)} days of grace). If it was extended, connect this computer to "
            "the internet and press 'Check now'.")
    until = f" Valid until {end_date_text(entry)}." if end_date_text(entry) else ""
    return kind, f"Licence active on this computer.{holder}{until}"


def describe(now: Optional[float] = None) -> Tuple[str, str]:
    """(state, sentence for the user) of this computer: "none", "damaged"
    (a licence file that cannot be used and no key known from before),
    "reading" (a licence file held by another program just now, and no key
    known from before: it is being read again), or
    the state of its best key ("active", then "check_needed", then "ended")."""
    entries = licences()
    if not entries:
        problem = storage_problem()
        if problem is not None and problem["kind"] == "damaged":
            # Never "no licence" for a file that may hold keys.
            return "damaged", ("The licence file of this computer is damaged: the keys it "
                               "held cannot be read.")
        if problem is not None and problem["kind"] == "unreadable":
            # Held by another program, with nothing read from it before: never
            # "no licence" either. Read again by itself (see storage_problem).
            return "reading", ("The licence file of this computer is being read: another "
                               "program is holding it just now. Trying again...")
        return "none", "No licence on this computer."
    now = time.time() if now is None else now
    described = [describe_entry(entry, now) for entry in entries]
    if len(entries) == 1:
        return described[0]
    for wanted in ("active", "check_needed", "ended"):
        matching = [sentence for kind, sentence in described if kind == wanted]
        if not matching:
            continue
        if wanted == "active":
            return wanted, (f"{len(matching)} of the {len(entries)} licences on this computer "
                            "are active." if len(matching) != len(entries) else
                            f"{len(entries)} licences active on this computer.")
        return wanted, matching[0]
    return "ended", "The licences are no longer active."


def _post(path: str, payload: dict, timeout_ms: Optional[int] = None) -> dict:
    """POST ``payload`` as JSON to the relay; returns its JSON answer.
    Inside ``stoppable``: nothing is sent once the task was cancelled, and a
    request under way stops waiting when it is (LicenceCancelled; an answer
    that arrives at that instant is dropped, as one lost on the way)."""
    from qgis.core import QgsBlockingNetworkRequest, QgsFeedback
    from qgis.PyQt.QtCore import QByteArray, QUrl
    from qgis.PyQt.QtNetwork import QNetworkRequest

    base = licence_config.relay_url()
    if not base:
        raise LicenceError("This version of the plugin has no licence service.", "unavailable")
    request = QNetworkRequest(QUrl(base + path))
    request.setRawHeader(b"Content-Type", b"application/json")
    request.setRawHeader(b"Accept", b"application/json")
    try:
        request.setTransferTimeout(int(timeout_ms or licence_config.REQUEST_TIMEOUT_MS))
    except AttributeError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)
    _raise_if_stopped()
    feedback = getattr(_REQUEST, "feedback", None)
    blocking = QgsBlockingNetworkRequest()
    body = QByteArray(json.dumps(payload).encode("utf-8"))
    if isinstance(feedback, QgsFeedback):
        blocking.post(request, body, True, feedback)
    else:
        blocking.post(request, body, True)
    _raise_if_stopped()
    reply = blocking.reply()
    body = bytes(reply.content())
    try:
        answer = json.loads(body.decode("utf-8")) if body else None
    except ValueError:
        answer = None
    if not isinstance(answer, dict) or "ok" not in answer:
        detail = blocking.errorMessage() or "no usable answer"
        raise LicenceUnreachable(
            f"The licence service could not be reached ({detail}). Check the internet "
            "connection, or the proxy in Settings > Options > Network.", "unreachable")
    return answer


_REASON_TEXTS = {
    _KEY_REPLACED: ("This licence key was replaced by a new one in the customer page of the "
                    "store, and stopped working at that moment. Enter the new key (shown there, "
                    "with the purchase) to activate this computer again."),
    "refund": ("This licence key has ended: its order was refunded in full, or its licence was "
               "withdrawn by the store."),
}


def _refusal_text(answer: dict) -> str:
    """The message of a refusal: the relay's own, else one for its reason."""
    return str(answer.get("message") or _REASON_TEXTS.get(str(answer.get("reason") or ""))
               or "The licence service refused the request.")


def _refusal(answer: dict) -> LicenceError:
    return LicenceError(_refusal_text(answer), str(answer.get("code") or "refused"))


def _complete(answer: dict) -> bool:
    """Is this "ok" answer one of the relay's: it says what the key unlocks.
    An "ok" without it (a proxy page that happens to be JSON, a relay in
    disorder) is treated as no answer, so it never empties a licence."""
    listed = answer.get("entitlements")
    return bool(answer.get("ok")) and isinstance(listed, list) and bool(listed)


def _apply(entry: dict, answer: dict, now: float) -> dict:
    entry.update({
        "status": "active",
        "expires_at": _number(answer.get("expires_at")),
        "entitlements": [str(item) for item in (answer.get("entitlements") or [])],
        # The holder's name comes with the first activation only.
        "holder": str(answer.get("holder") or entry.get("holder") or ""),
        "validated_at": now,
        "asked_at": now,
        "models": _newest_models(answer.get("models")),
    })
    if answer.get("proof"):
        entry["proof"] = str(answer["proof"])
    # The length of the days of grace, when the relay says where they end.
    stated = _stated_grace(answer)
    if stated is None:
        entry.pop("grace_s", None)
    else:
        entry["grace_s"] = stated
    entry.pop("reason", None)
    entry.pop("why", None)
    return entry


def _former_seats(state: dict, key: str) -> List[dict]:
    """What may go with the activation of ``key`` as ``former``: the key,
    the place and the proof of every other key of this computer that has a
    proof (whatever its state), those the relay refused as replaced first,
    then those that ended, then the others, each group in the order of the
    file. The relay finds among them the former key the store replaced by
    ``key`` (a holder who rotates a key, also in its days of grace) and
    ignores the others. ``_former_batches`` cuts the list in requests."""
    def rank(entry):
        if entry.get("why") == _KEY_REPLACED:
            return 0
        return 1 if entry.get("status") != "active" else 2
    others = [entry for entry in state.get("licences") or []
              if entry.get("key") != key and entry.get("proof") and entry.get("instance_id")
              and len(str(entry["proof"])) <= _FORMER_PROOF_MAX]
    others.sort(key=rank)
    return [{"key": entry["key"], "instance_id": entry["instance_id"], "proof": entry["proof"]}
            for entry in others]


def _former_batches(payload: dict, seats: List[dict]) -> List[List[dict]]:
    """``seats`` (``_former_seats``) cut in at most two batches for the
    ``former`` of an activation whose other fields are ``payload``: each at
    most ``_FORMER_MAX`` items, and the request under ``_FORMER_BYTES``. A
    seat too long for a request on its own is left out."""
    batches = []
    rest = list(seats)
    while rest and len(batches) < _FORMER_TRIES:
        batch = []
        while rest and len(batch) < _FORMER_MAX:
            trial = dict(payload, former=batch + [rest[0]])
            if len(json.dumps(trial).encode("utf-8")) >= _FORMER_BYTES:
                if not batch:
                    rest.pop(0)              # too long whatever goes with it
                    continue
                break
            batch.append(rest.pop(0))
        if batch:
            batches.append(batch)
    return batches


def _shown_tail(said) -> str:
    """The end of a key that the relay shows in ``replaced_keys`` ("****-"
    and its last six characters): "" when ``said`` is not of that form or
    shows fewer than four characters."""
    shown = re.fullmatch(r"\*+-?(.+)", str(said or "").strip())
    tail = shown.group(1) if shown else ""
    return tail if len(tail) >= 4 else ""


def _replaced_seats(answer: dict, sent: List[dict]) -> Tuple[List[dict], List[str]]:
    """The seats of ``sent`` (the ``former`` of this activation: keys of
    this computer only) that the relay's grant says the new key replaced,
    and the masked keys it named that could not be told apart here.

    The relay names them by the place of each, ``replaced_former`` (the
    ``instance_id`` of the items of ``former`` it matched): exactly those
    leave. A relay of before says only ``replaced_keys`` (masked, "****-"
    and the last six characters): a seat leaves only when it is the one
    item of ``sent`` that ends so; when several do, none leaves and the
    masked key is returned in the second list (the caller says so)."""
    places = answer.get("replaced_former")
    if isinstance(places, list):
        named = {str(place) for place in places if isinstance(place, str) and place}
        return [seat for seat in sent if seat["instance_id"] in named], []
    listed = answer.get("replaced_keys")
    if isinstance(listed, str):
        listed = [listed]
    if not isinstance(listed, list):
        return [], []
    found, unclear = [], []
    for said in listed:
        tail = _shown_tail(said)
        matching = [seat for seat in sent if tail and seat["key"].endswith(tail)]
        if len(matching) == 1:
            if matching[0] not in found:
                found.append(matching[0])
        elif matching:
            unclear.append(str(said))
    return found, unclear


def _seat(entry: dict) -> dict:
    """What names this computer's activation of a key to the relay."""
    seat = {"key": entry["key"], "instance_id": entry.get("instance_id", "")}
    if entry.get("proof"):
        seat["proof"] = entry["proof"]
    return seat


def _newest_models(value) -> dict:
    """``{model id: {"sha256", "plugin"}}`` from the relay's answer, texts only."""
    newest = {}
    if isinstance(value, dict):
        for model_id, info in value.items():
            if isinstance(info, dict):
                newest[str(model_id)] = {"sha256": str(info.get("sha256") or "").lower(),
                                         "plugin": str(info.get("plugin") or "")}
    return newest


def _due(entry: dict, now: float) -> bool:
    """Is it time to ask the relay about this key again (the quiet check)?"""
    validated = _number(entry.get("validated_at")) or 0.0
    asked = max(_number(entry.get("asked_at")) or 0.0, validated)
    if now < asked - 2 * 86400:
        return True                      # the clock of the computer went back: ask
    if now - asked < licence_config.RETRY_AFTER_S:
        return False                     # asked a short while ago, answered or not
    monthly = now - asked >= licence_config.VALIDATE_EVERY_S
    if entry.get("status") != "active":
        # Ended here: asked daily for a month (an extension is then seen by
        # itself), monthly after that. "Check now" always asks.
        return now - validated < _ENDED_DAILY_S or monthly
    if _expired(entry, now):
        end = _number(entry.get("expires_at")) or 0.0
        return now - end < _ENDED_DAILY_S or monthly
    return now - validated >= licence_config.VALIDATE_EVERY_S


def _ended_key_refusal(answer: dict, freeing: bool = False) -> LicenceError:
    """The error of a key refused because it reached its end date, for a
    request only a key in its paid year can make (a new installation, the
    freeing of its places). The relay keeps serving the installations
    activated before the end date for the days of grace: said here, with
    the dates when the relay gives the end date (``expires_at``)."""
    end = _number(answer.get("expires_at"))
    # The days of grace as the relay states them ("grace_until"), else this plugin's.
    grace = _grace_s({"grace_s": _stated_grace(answer)})
    days = int(round(grace / 86400))
    what = ("its places can no longer be freed" if freeing else
            "it can no longer be activated on a new installation")
    now = time.time()
    if end is not None and _date_text(end) and now < end + grace:
        text = (f"This key reached its end date on {_date_text(end)}, so {what}. Installations "
                f"activated before that date keep working until "
                f"{_date_text(end + grace)} ({days} days of grace).")
    elif end is not None and _date_text(end):
        text = (f"This key reached its end date on {_date_text(end)} and its {days} days of "
                f"grace are over, so {what}.")
    else:
        text = (f"This key has reached its end date, so {what}. Installations activated before "
                f"the end date keep working for {days} days after it.")
    return LicenceError(text, "expired")


def _not_saved(error, accepted: bool = False) -> LicenceError:
    """The error of a key that could not be written on this computer."""
    start = ("The key was accepted, but it could not be saved on this computer" if accepted else
             "The key could not be saved on this computer")
    return LicenceError(
        f"{start} ({error}). Check that the folder {state_path().parent} can be written, "
        "then enter the key again.", "not_saved")


def activate(key: str) -> dict:
    """Activate ``key`` on this computer, next to the keys already here.
    Returns its stored entry; raises LicenceError with the relay's message
    when it is refused. A key that ended here can be activated again.

    The file is read (and the label of this installation saved) under the
    lock, the relay is asked without it, and the answer is put on the file
    under it again: a slow relay holds nothing else back. Safe from any
    thread; meant for a task thread, never for the QGIS window.

    Inside ``stoppable``, when the task is cancelled, LicenceCancelled is
    raised and nothing is written from then on. The label saved before the
    request stays: had the relay received the request, the next activation
    gets the same place.

    The request carries ``former``, the other keys of this computer with
    their places and proofs (``_former_seats``, at most 16 per request and
    under 24000 bytes; refused as "expired" with some left out, it is asked
    once more with the next ones). When the store replaced one of them by
    ``key``, the relay knows this computer had it (it is served in the days
    of grace like a computer already activated) and names it in its grant:
    ``replaced_former``, the places it matched, or with a relay of before
    ``replaced_keys`` alone (masked, "****-" and the last six characters).
    The former keys named so leave this computer with the activation, and
    no other key does (``_replaced_seats``). The returned entry lists them,
    in full, in its own ``replaced_keys``, and in ``unclear_replaced`` the
    masked keys that several keys of this computer match (none of those is
    removed); both are for the caller's message and never stored. A
    refusal changes nothing here."""
    key = str(key or "").strip()
    _raise_if_stopped()
    if not key:
        raise LicenceError("Enter the licence key.", "bad_request")
    if not licence_config.available():
        raise LicenceError("This version of the plugin has no licence service.", "unavailable")
    with _LOCK:
        if key in _ACTIVATING:
            raise LicenceError(
                "This key is being activated on this computer just now. Wait for the answer "
                "of the licence service.", "busy")
        _ACTIVATING.add(key)
    try:
        return _activate(key)
    finally:
        with _LOCK:
            _ACTIVATING.discard(key)


def _activate(key: str) -> dict:
    now = time.time()
    try:
        with _transaction():
            # A file that cannot be read just now is never taken for "no key here":
            # the other keys and the label of this installation would be lost.
            base = _load_for_change()
            if any(_kind(entry, now) != "ended" for entry in base["licences"]
                   if entry.get("key") == key):
                raise LicenceError("This key is already on this computer.", "already_here")
            if any(item[0] == key for item in _FREEING):
                # The relay gives this computer the same place again: freed by the
                # request under way after this activation, it would be lost.
                raise LicenceError(
                    "The place this key held on this computer is being freed at the licence "
                    "service just now. Try again in a few seconds.", "busy")
            if not base["instance_name"]:
                # Saved before anything is asked: if the answer is lost on the way,
                # the next attempt carries the same label and the relay gives it the
                # same place, so no place is ever taken for nothing. Another QGIS
                # that made a label at the same instant wins: its label is used.
                state = copy.deepcopy(base)
                state["instance_name"] = f"QGIS {uuid.uuid4().hex[:8]}"
                base = _commit(base, state, keep_label=True)
            # The places to give back first are this request's from here on
            # (one a task is freeing just now is left to it).
            giving = {_ident(item) for item in base["leaving"]} - _FREEING
            _FREEING.update(giving)
    except OSError as error:
        # Nothing was asked yet: no place is taken for a key that could not be
        # kept on this computer.
        raise _not_saved(error) from error
    try:
        return _activate_at_relay(key, base, giving, now)
    finally:
        with _LOCK:
            _FREEING.difference_update(giving)


def _activate_at_relay(key: str, base: dict, giving: set, now: float) -> dict:
    """The requests of an activation, made without any lock, and their
    answers put on the file (``_commit``, under the lock)."""
    state = copy.deepcopy(base)
    label = state["instance_name"]
    same = [entry for entry in state["licences"] if entry.get("key") == key]
    # The other keys of this computer, with their proofs: the relay may find
    # among them the former key the store replaced by this one.
    former = _former_seats(state, key)
    sent = []
    again = None
    try:
        # A place to give back comes first.
        _free_places(state, now, quiet=False,
                     skip={_ident(item) for item in state["leaving"]} - giving)
        # The same key ended here and still names a place: that place is
        # checked first, so that entering the key again never takes a second one.
        for known in same:
            if not known.get("instance_id"):
                continue
            answer = _post("/v1/validate", _seat(known))
            if _complete(answer):
                again = _apply(known, answer, now)
                break
            if answer.get("ok") or answer.get("code") != "instance_unknown":
                raise _refusal(answer) if not answer.get("ok") else LicenceUnreachable(
                    "The licence service gave an incomplete answer. Try again in a moment.",
                    "bad_answer")
            break
        if again is None:
            payload = {"key": key, "instance_name": label}
            batches = _former_batches(payload, former)
            for number, batch in enumerate(batches or [[]]):
                asked = dict(payload, former=batch) if batch else payload
                answer = _post("/v1/activate", asked)
                sent = batch
                # Refused as ended while former keys of this computer were left
                # out (the request has a limit): asked once more with the next
                # ones, since the former key of a key rotated in its days of
                # grace may be among them.
                if answer.get("ok") or answer.get("code") != "expired" or number + 1 >= len(batches):
                    break
    except LicenceUnreachable:
        # The label stays: the next attempt keeps its place. A place freed
        # meanwhile is not freed twice.
        _commit_quietly(base, state, keep_label=True)
        raise
    except LicenceError:
        _commit_quietly(base, state)     # refused: nothing of this key is kept
        raise
    if again is not None:
        _forget_leaving(state, key, again["instance_id"])
        try:
            _commit(base, state)
        except OSError as error:
            # The place was this computer's already: it stays taken at the
            # relay, and entering the key again finds it.
            raise _not_saved(error, accepted=True) from error
        _LOG.info("Licence %s active again on this computer.", mask(key))
        return dict(again, instance_name=label)
    if not answer.get("ok"):
        # Refused: nothing changes here, except a place given back first (kept
        # as done) and a label made for this activation alone (not kept).
        if state != base or not (state["licences"] or state["leaving"]):
            _commit_quietly(base, state)
        if answer.get("code") == "expired":
            raise _ended_key_refusal(answer)
        raise _refusal(answer)
    instance = str(answer.get("instance_id") or "")
    entry = _apply({"key": key, "instance_id": instance, "activated_at": now}, answer, now)
    if not instance or not _complete(answer):
        _give_back(key, instance)
        _commit_quietly(base, state)
        raise LicenceUnreachable(
            "The licence service gave an incomplete answer. Try again in a moment.", "bad_answer")
    # A former key the store replaced by this one leaves with it, when the
    # relay names it in this answer (it found it among ``former``), and only
    # then: another key of this computer for the same models is no sign of a
    # replacement (two purchases), and a key refused as replaced keeps its
    # row, its message and its proof until then (or until removed by hand).
    gone, unclear = _replaced_seats(answer, sent)
    gone_idents = {(seat["key"], seat["instance_id"]) for seat in gone}
    replaced = [other["key"] for other in state["licences"] if _ident(other) in gone_idents]
    state["licences"] = [other for other in state["licences"]
                         if other.get("key") != key and _ident(other) not in gone_idents]
    state["licences"].append(entry)
    # The relay may give back the place of this key removed here without
    # internet: it is this computer's again, never to be freed later.
    _forget_leaving(state, key, instance)
    try:
        _commit(base, state)
    except OSError as error:
        # Accepted by the relay but not written here: the place is given back,
        # so that it is not lost, and the user is told why.
        _give_back(key, instance)
        raise _not_saved(error, accepted=True) from error
    _LOG.info("Licence %s activated on this computer.", mask(key))
    for former in replaced:
        _LOG.info("Licence %s, replaced in the store, removed from this computer.", mask(former))
    for said in unclear:
        _LOG.info("The licence service named %s as replaced; several keys of this computer end "
                  "so, and none was removed.", said)
    # "replaced_keys" and "unclear_replaced" are for the caller's message: not stored.
    return dict(entry, instance_name=label, replaced_keys=replaced, unclear_replaced=unclear)


def _give_back(key: str, instance: str) -> None:
    """Free a place just taken at the relay (best effort)."""
    if not instance:
        return
    try:
        _post("/v1/deactivate", {"key": key, "instance_id": instance})
    except LicenceError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


def _free_places(state: dict, now: float, quiet: bool = True, skip=(),
                 report: Optional[dict] = None) -> bool:
    """Ask the relay to free the place of each key removed from this computer
    while it could not be reached, except those named in ``skip`` (as
    ``_ident``), kept as they are. Returns True when ``state`` changed.
    Called without any lock. ``report`` (a dict), when given, receives
    ``unresolved`` (how many places were asked for and are still held) and
    ``error`` (the first failure, a LicenceError, or None)."""
    if report is not None:
        report.update(unresolved=0, error=None)
    leaving = list(state.get("leaving") or [])
    if not leaving:
        return False
    kept = []
    unreachable = None
    for item in leaving:
        if _ident(item) in skip:
            kept.append(item)
            continue
        if now - (_number(item.get("since")) or now) > _LEAVING_KEPT_S:
            continue                         # the key's year is over: nothing left to free
        freed = False
        failure = unreachable
        if unreachable is None:
            try:
                answer = _post("/v1/deactivate", {"key": item["key"], "instance_id": item["instance_id"]},
                               licence_config.BACKGROUND_TIMEOUT_MS if quiet else None)
                freed = bool(answer.get("ok"))
                if not freed:
                    failure = _refusal(answer)
            except LicenceUnreachable as error:
                unreachable = failure = error   # no answer for one: none for the others either
            except LicenceError as error:
                failure = error
        if not freed:
            kept.append(item)
            if report is not None:
                report["unresolved"] += 1
                report["error"] = report["error"] or failure
    state["leaving"] = kept
    return len(kept) != len(leaving)


def _put_answers(base: dict, state: dict, report: Optional[dict] = None) -> dict:
    """Under _LOCK: what a check learnt (``base`` -> ``state``) put on the
    file as it is now. Another QGIS window, or this one, may have added,
    removed or activated again a key meanwhile: only what was asked is
    changed, and a change made meanwhile to the same key wins. Returns the
    state to use now. ``report`` (a dict), when given, receives ``saved``
    (was the file written?) and, when it was not, ``reason`` (why, in a few
    words, without the path of the file)."""
    if report is not None:
        report.update(saved=False, reason="")
    try:
        with _transaction():
            latest = _load()
            if latest is None:
                # Cannot be read again just now, or damaged: nothing is written
                # (writing what this check holds could undo another window's
                # work). What was learnt is used now and asked again at the
                # next check.
                _LOG.info("The licence file could not be read again; the answers of this "
                          "check are not saved.")
                if report is not None:
                    report["reason"] = "the file could not be read again"
                return state
            merged = _merged(base, state, latest, prefer_mine=False)
            _save_state(merged)
            _LAST_READ[str(state_path())] = copy.deepcopy(merged)
            if report is not None:
                report["saved"] = True
            return merged
    except OSError as error:
        # Not written (the file or its lock): used now, asked again next time.
        _LOG.debug("Ignored non-fatal error", exc_info=True)
        if report is not None:
            if isinstance(error, LicenceFileBusy):
                report.update(busy=True, reason="it is in use by another QGIS window")
            else:
                report["reason"] = str(getattr(error, "strerror", None)
                                       or type(error).__name__).rstrip(".")
        return state


def _take_refusal(entry: dict, answer: dict, now: float) -> bool:
    """A refusal of the relay about ``entry`` (a check, or a model download)
    put into the entry. True when it was taken: the key ended on this
    computer (``_ENDING_CODES``: refund, withdrawal, key replaced, unknown
    key...), or it is just past its end date and in its days of grace, which
    hold online as offline. False for any other refusal (busy, not covered):
    nothing changes and the caller reports it."""
    if answer.get("ok"):
        return False
    if answer.get("code") == "expired" and _number(answer.get("expires_at")) is not None:
        # The relay gives the end date with this refusal, and the end of
        # the days of grace: they are counted from it, not from an older
        # date kept here.
        entry["expires_at"] = _number(answer.get("expires_at"))
        if _stated_grace(answer) is not None:
            entry["grace_s"] = _stated_grace(answer)
    if (answer.get("code") == "expired" and entry.get("status") == "active"
            and not _expired(entry, now, _grace_s(entry))):
        # Just past its end date: the days of grace hold online as they do
        # offline. The relay is asked again tomorrow; nothing ends today.
        _LOG.info("Licence %s: past its end date, in its days of grace.", mask(entry["key"]))
        return True
    if answer.get("code") not in _ENDING_CODES:
        return False
    entry["status"] = str(answer.get("code"))
    entry["reason"] = (_refusal_text(answer) if answer.get("message") or answer.get("reason")
                       else "The licence is no longer active.")
    # Why a key is disabled, when the relay says it (a key replaced
    # in the store leaves with the activation of the new one).
    if answer.get("reason"):
        entry["why"] = str(answer["reason"])
    else:
        entry.pop("why", None)
    entry["validated_at"] = now
    _LOG.info("Licence %s: %s", mask(entry["key"]), entry["status"])
    return True


def _same_answer(entry: dict, other: dict) -> bool:
    """Do two readings of a key hold the same answer of the relay? The time
    of the last request alone ("asked_at") also moves when a check got no
    answer, and is left out."""
    def held(item):
        return {name: value for name, value in item.items() if name != "asked_at"}
    return held(entry) == held(other)


def _record_refusal(seat: tuple, answer: dict, asked: Optional[dict] = None,
                    report: Optional[dict] = None, sent: Optional[float] = None) -> bool:
    """A refusal the relay gave outside a check (a model download) about the
    key of ``seat`` (``_ident``) put on the file, as a check would: a key
    that ended (a refund, for instance) locks its classifiers at once
    instead of waiting for the next monthly check. True when the key ended
    here. Never raises: a file that cannot be read or written changes
    nothing, and the next check says the same.

    ``asked``: the key as it was on this computer when the request left. The
    refusal answers that state. When the key has another answer by now (a
    renewed subscription checked while the request was under way, a key
    activated again), that newer answer stays and the refusal is dropped:
    an old refusal never undoes a newer answer. ``sent``: when the request
    left; given, the refusal is dropped only when the answer the key holds
    now came after it (``asked`` may be an older reading of the file, taken
    while another program held it: the key then differs without any newer
    answer, and the refusal applies). What is on screen follows what the
    file holds after the merge, not what this request held.

    ``report`` (a dict), when given, receives ``taken`` (did the refusal
    apply to the key as it is now?), ``saved`` (was it written?) and
    ``reason`` (why it was not written)."""
    if report is not None:
        report.update(taken=False, saved=False, reason="")
    try:
        with _LOCK:
            base = _load()
            if base is None:
                if report is not None:
                    report.update(taken=True, reason="the file could not be read")
                return False
            state = copy.deepcopy(base)
            for entry in state["licences"]:
                if _ident(entry) != seat:
                    continue
                if asked is not None and not _same_answer(entry, asked):
                    newest = max(_number(entry.get("validated_at")) or 0.0,
                                 _number(entry.get("activated_at")) or 0.0)
                    if sent is None or newest >= sent:
                        _LOG.info("Licence %s: a refusal that answers an older state of the "
                                  "key was dropped; the newer answer stays.", mask(entry["key"]))
                        return False
                before = entry.get("status")
                now = time.time()
                entry["asked_at"] = now
                if not _take_refusal(entry, answer, now):
                    return False
                if report is not None:
                    report["taken"] = True
                written = {}
                merged = _put_answers(base, state, written)
                if report is not None:
                    report.update(saved=bool(written.get("saved")),
                                  reason=str(written.get("reason") or ""),
                                  busy=bool(written.get("busy")))
                # What the file holds now: another window may have changed
                # this key between the two readings, and its change stays.
                kept = next((item for item in merged["licences"] if _ident(item) == seat), None)
                ended = (bool(written.get("saved")) and before == "active"
                         and kept is not None and kept.get("status") != "active")
                break
            else:
                return False
    except Exception:
        _LOG.debug("Ignored non-fatal error", exc_info=True)
        return False
    if ended:
        # The toolbar, the menu and an open panel follow at once, also when the
        # refusal came from Processing or Setup (no panel run to tell them).
        _tell_listeners()
    return ended


def _ask_relay(state: dict, force: bool, freeing: set, asking: set,
               report: Optional[dict] = None):
    """The requests of ``refresh``, made without _LOCK: free the places named
    in ``freeing``, ask about the keys named in ``asking``. Changes ``state``;
    returns (failure or None, True when ``state`` changed). ``report``: see
    ``_free_places`` (the places asked for that are still held)."""
    failure = None
    changed = False
    if freeing:
        # Places still held at the relay by keys removed from this computer.
        now = time.time()
        others = {_ident(item) for item in state["leaving"]} - freeing
        for item in state["leaving"]:
            if _ident(item) in freeing:
                item["asked"] = now
        _free_places(state, now, quiet=not force, skip=others, report=report)
        changed = True
    for entry in state["licences"]:
        if _ident(entry) not in asking:
            continue
        now = time.time()
        # An ended key is asked again too: a renewed subscription unlocks by itself.
        entry["asked_at"] = now          # answered or not, not again before a day
        changed = True
        try:
            # The quiet check must not hold the panel for long on a bad network.
            answer = _post("/v1/validate", _seat(entry),
                           None if force else licence_config.BACKGROUND_TIMEOUT_MS)
        except LicenceUnreachable as error:
            failure = error
            # No answer for one key: none for the others either, and no
            # second attempt for any of them before a day.
            for other in state["licences"]:
                if _ident(other) in asking:
                    other["asked_at"] = now
            break
        if _complete(answer):
            _apply(entry, answer, now)
        elif answer.get("ok"):
            # "ok" that says nothing of what the key unlocks: not an answer.
            failure = failure or LicenceUnreachable(
                "The licence service gave an incomplete answer. Try again in a moment.", "bad_answer")
        elif _take_refusal(entry, answer, now):
            pass                              # the key ended here, or is in its days of grace
        elif failure is None:
            failure = _refusal(answer)
    # A key refused as replaced stays here, locked, with its message and its
    # proof: the proof lets this computer enter the key that replaced it
    # (also in the days of grace), and only the relay's answer to that
    # activation says which key it replaced (see activate).
    return failure, changed


def refresh(force: bool = False) -> List[dict]:
    """Ask the relay about each stored key whose last answer is old enough
    (every key with ``force``). Returns the keys after it. A relay that
    cannot be reached raises LicenceUnreachable only with ``force``.

    The file is read under _LOCK, the relay is asked without it, and the
    answers are put on the file under it again (see _LOCK: this may run in
    a task thread). A key another check asks about at this moment is not
    asked twice, except with ``force``; a place another request is freeing
    at this moment is left to it. With ``force`` ("Check now"), a check or a
    freeing under way is waited for first (it ends within its own timeout),
    then every key and place is asked again, so "Checked just now" is always
    the answer of this request. With ``force``, a place of a removed key
    that the relay did not free is an error too (LicenceError
    "removal_pending", or the failure of the keys with it said as well): the
    removal stays queued, and the caller never reports a check that did not
    reach the relay as done.

    Inside ``stoppable``, a check whose task is cancelled raises
    LicenceCancelled (``refresh_quietly`` keeps it to itself) and writes
    nothing: the keys are asked about again at the next check, the places
    again at the next start."""
    _raise_if_stopped()
    if force:
        deadline = time.monotonic() + 2.0 * licence_config.BACKGROUND_TIMEOUT_MS / 1000.0 + 2.0
        while time.monotonic() < deadline:
            _raise_if_stopped()
            with _LOCK:
                if not _ASKING and not _FREEING:
                    break
            time.sleep(0.1)
    with _LOCK:
        base = _load()
        if base is None:
            # The file cannot be read just now, or is damaged: what was last
            # read stands, and nothing is asked or written (a check never
            # empties the file).
            if force:
                _load_for_change()           # raises, with the reason
            return list(_read_file()["licences"])
        state = copy.deepcopy(base)
        if not licence_config.available() or not (state["licences"] or state["leaving"]):
            return list(state["licences"])
        now = time.time()
        freeing = set()
        if state["leaving"] and (force or now - (_number(state["leaving"][0].get("asked")) or 0.0)
                                 >= licence_config.RETRY_AFTER_S):
            freeing = {_ident(item) for item in state["leaving"]}
            if not force:
                freeing -= _FREEING
        asking = {_ident(entry) for entry in state["licences"] if force or _due(entry, now)}
        if not force:
            asking -= _ASKING
        _FREEING.update(freeing)
        _ASKING.update(asking)
    done = False
    report = {}
    try:
        failure, changed = _ask_relay(state, force, freeing, asking, report)
        done = True
    finally:
        with _LOCK:
            try:
                # (A stopped request raised before it was done: nothing is put.)
                if done and changed and not _stopped():
                    state = _put_answers(base, state)
            finally:
                _FREEING.difference_update(freeing)
                _ASKING.difference_update(asking)
    if force:
        failure = _with_unfreed_places(failure, report)
        if failure is not None:
            raise failure
    return list(state["licences"])


def _with_unfreed_places(failure: Optional[LicenceError], report: dict) -> Optional[LicenceError]:
    """The failure of an explicit check, with the places of removed keys the
    relay did not free said too (None when there is nothing to say)."""
    count = int(report.get("unresolved") or 0)
    if not count:
        return failure
    held = ("A key removed from this computer still holds its place at the licence service"
            if count == 1 else
            f"{count} keys removed from this computer still hold their place at the licence "
            "service")
    queued = ("The removal stays queued: it is tried again at the next start of QGIS and at "
              "the next 'Check now'.")
    if failure is not None:
        # The same failure, most often: said once, with what it leaves undone.
        combined = type(failure)(f"{failure} {held}. {queued}", failure.code)
        combined.next_at = failure.next_at
        return combined
    reason = str(report.get("error") or "").strip()
    if reason and reason[-1] not in ".!?":
        reason += "."
    them = "it" if count == 1 else "them"
    why = f", which did not free {them}: {reason}" if reason else f", which did not free {them}."
    return LicenceError(f"{held}{why} {queued}", "removal_pending")


def check_due(now: Optional[float] = None) -> bool:
    """Would ``refresh`` (the quiet check) contact the relay now? Read from
    the file alone, so a caller can skip starting a task when nothing is due."""
    if not licence_config.available():
        return False
    try:
        state = _read_file()
        now = time.time() if now is None else now
        if any(_due(entry, now) for entry in state["licences"]):
            return True
        leaving = state["leaving"]
        return bool(leaving) and (now - (_number(leaving[0].get("asked")) or 0.0)
                                  >= licence_config.RETRY_AFTER_S)
    except Exception:
        _LOG.debug("Ignored non-fatal error", exc_info=True)
        return False


def refresh_quietly() -> None:
    """The daily check, for callers that only want it done: never raises."""
    try:
        refresh()
    except Exception:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


def free_pending_removals_quietly() -> bool:
    """Free at the relay, now, the places of the keys removed from this
    computer while it could not be reached (``pending_removals``). Meant for
    the start of the plugin, in a background task: it does nothing and
    contacts nobody when there is no such key; otherwise each place is asked
    at once (no wait of a day), with the short time-out of the quiet check.
    A relay that cannot be reached changes nothing and raises nothing.

    Safe from any thread. The file is read under _LOCK, the relay is asked
    without it, and the answers are put on the file under it again, so the
    QGIS window never waits for these requests (a request from a task
    thread may itself wait for the QGIS window: a proxy that asks for a
    password, a certificate to accept). While a place is being freed, the
    same key is not activated here (``activate`` says to try again in a
    moment): the relay would give back that place, which the request under
    way would then free. Returns True when the state on this computer
    changed (a place was freed)."""
    try:
        if not licence_config.available() or not pending_removals():
            return False
        with _LOCK:
            base = _load()
            if base is None or not base["leaving"]:
                return False
            listed = {_ident(item) for item in base["leaving"]}
            freeing = listed - _FREEING
            if not freeing:
                return False             # another request is freeing them just now
            _FREEING.update(freeing)
        state = copy.deepcopy(base)
        changed = False
        try:
            changed = _free_places(state, time.time(), quiet=True, skip=listed - freeing)
        finally:
            with _LOCK:
                try:
                    if changed:
                        with _transaction():
                            latest = _load()
                            if latest is None:
                                # Freed at the relay but not written here: asked again
                                # next time, which the relay answers as freed.
                                changed = False
                            else:
                                merged = _merged(base, state, latest, prefer_mine=False)
                                _save_state(merged)
                                _LAST_READ[str(state_path())] = copy.deepcopy(merged)
                finally:
                    _FREEING.difference_update(freeing)
        if changed:
            _LOG.info("Freed at the licence service: %d place(s) of keys removed from this "
                      "computer.", len(base["leaving"]) - len(state["leaving"]))
        return changed
    except Exception:
        _LOG.debug("Ignored non-fatal error", exc_info=True)
        return False


def deactivate(key: Optional[str] = None) -> bool:
    """Remove ``key`` (every key when None) from this computer and free its
    place at the relay. Returns True when the relay freed every place; False
    when it did not for some: those are kept in ``leaving`` and freed at the
    next contact (``free_pending_removals_quietly`` at the next start,
    ``refresh``), so that a place is never lost.

    In two steps, so that a key is never usable here while its place is
    free. First the key is moved to ``leaving`` in the licence file, under
    the lock: from then on it unlocks nothing on this computer. When that
    cannot be written (a read-only file, a folder that cannot be written),
    LicenceError "not_saved" is raised, nothing is removed and the relay is
    not asked: the key stays usable here and keeps its place. Then the relay
    is asked, without any lock, and the places it freed leave ``leaving``.
    A licence file that cannot be read just now ("not_read") or is damaged
    ("damaged") raises LicenceError too: nothing is removed.

    Inside ``stoppable``, when the task is cancelled: before the first step,
    LicenceCancelled is raised and nothing is removed; after it, the relay
    is no longer waited for, nothing more is written, and False is returned
    (the key is in ``leaving``: its place is freed at the next start)."""
    def chosen(state):
        return [entry for entry in state["licences"] if key is None or entry.get("key") == key]

    if not chosen(_load_for_change()):
        return True
    now = time.time()
    try:
        with _transaction():
            base = _load_for_change()
            state = copy.deepcopy(base)
            leaving = chosen(state)
            if not leaving:
                return True
            state["licences"] = [entry for entry in state["licences"] if entry not in leaving]
            asked = []
            if licence_config.available():
                for entry in leaving:
                    if not entry.get("instance_id"):
                        continue
                    item = {"key": entry["key"], "instance_id": entry["instance_id"],
                            "since": now, "asked": now}
                    state["leaving"] = [other for other in state["leaving"]
                                        if _ident(other) != _ident(item)] + [item]
                    asked.append(item)
            _commit(base, state)
            # A place another request is freeing just now is left to it.
            mine = {_ident(item) for item in asked} - _FREEING
            _FREEING.update(mine)
    except OSError as error:
        raise LicenceError(
            f"The key could not be removed from this computer: the licence file could not be "
            f"written ({error}). Nothing was removed, and this computer's place for the key "
            f"was not freed. Check that the file {state_path()} is not read-only and that "
            "its folder can be written, then try again.", "not_saved") from error
    freed = set()
    stopped = False
    try:
        reachable = True
        for item in asked:
            if _ident(item) not in mine or not reachable:
                continue
            try:
                answer = _post("/v1/deactivate", {"key": item["key"],
                                                  "instance_id": item["instance_id"]})
                if answer.get("ok"):
                    freed.add(_ident(item))
            except LicenceCancelled:
                # The task was cancelled: nothing more is asked or written. What
                # the relay freed before or meanwhile is asked again at the next
                # start, which it answers as freed.
                stopped = True
                break
            except LicenceUnreachable:
                reachable = False            # no answer for one: none for the others either
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            except LicenceError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
    finally:
        with _LOCK:
            try:
                if freed and not stopped:
                    _drop_freed(freed)
            finally:
                _FREEING.difference_update(mine)
    for entry in leaving:
        _LOG.info("Licence %s removed from this computer.", mask(entry["key"]))
    return len(freed) == len(asked) and not stopped


def _drop_freed(freed: set) -> None:
    """The places the relay freed leave ``leaving`` in the licence file. When
    that cannot be written they stay listed and are asked again at the next
    start, which the relay answers as freed: nothing is lost."""
    try:
        with _transaction():
            latest = _load()
            if latest is None:
                return
            state = copy.deepcopy(latest)
            state["leaving"] = [item for item in state["leaving"] if _ident(item) not in freed]
            _save_state(state)
            _LAST_READ[str(state_path())] = copy.deepcopy(state)
    except OSError:
        _LOG.info("The licence file could not be written after a place was freed; it is "
                  "tidied at the next start.")


def moment_text(seconds) -> str:
    """"12 March 2027 at 14:05" (time of this computer) for a time in
    seconds; "" when it is not a usable time."""
    moment = _number(seconds)
    if moment is None:
        return ""
    try:
        return time.strftime("%d %B %Y at %H:%M", time.localtime(moment))
    except (OSError, OverflowError, ValueError):
        return ""


def _free_refusal(answer: dict) -> LicenceError:
    """The error of a refused ``/v1/free-places``. "free_limit" says from when
    the places can be freed again (``next_at``, kept on the error)."""
    if answer.get("code") != "free_limit":
        return _refusal(answer)
    next_at = _number(answer.get("next_at"))
    when = moment_text(next_at)
    text = ("The places of this key were already freed twice in the last 365 days, the most "
            "the licence service allows.")
    text += f" They can be freed again from {when}." if when else ""
    error = LicenceError(text, "free_limit")
    error.next_at = next_at
    return error


def free_places(key: str) -> dict:
    """Free at the relay the place of every computer that has ``key``, for a
    holder whose computers are all taken and who cannot remove the key from
    one of them (reinstalled, replaced, lost). Every computer that had the
    key must activate it again; this one too, if it had it. The relay allows
    it twice in any 365 days; a key with no place taken frees nothing and
    does not count. Returns ``{"freed": places freed, "frees_left": frees
    left in the last 365 days (None when not said)}``.

    Nothing is changed on this computer except its own entries of ``key``
    (in the keys or in the places to free) when the relay freed places:
    those places no longer exist, so they are dropped and the next
    activation starts clean. Raises LicenceError: "free_limit" (said with
    the date from when it is possible again), the refusals of the relay
    ("invalid_key", "disabled", "expired", ...), "not_read"; and
    LicenceUnreachable when the relay does not answer. Inside ``stoppable``,
    LicenceCancelled when the task is cancelled: nothing is written from
    then on (had the relay freed the places, an entry of this key left here
    is found unknown at its next check, as when the answer is lost)."""
    key = str(key or "").strip()
    _raise_if_stopped()
    if not key:
        raise LicenceError("Enter the licence key.", "bad_request")
    if not licence_config.available():
        raise LicenceError("This version of the plugin has no licence service.", "unavailable")
    try:
        with _transaction():
            base = _load_for_change()
            made_label = not base["instance_name"]
            if made_label:
                # The label of this installation, kept for the activation that follows.
                state = copy.deepcopy(base)
                state["instance_name"] = f"QGIS {uuid.uuid4().hex[:8]}"
                base = _commit(base, state, keep_label=True)
    except OSError as error:
        raise LicenceError(
            "The licence file of this computer could not be written "
            f"({error}). Check that the folder {state_path().parent} can be written, "
            "then try again.", "not_saved") from error
    state = copy.deepcopy(base)

    def drop_new_label():
        # Nothing was freed: a label made just above is not kept alone in a file.
        if made_label:
            _commit_quietly(base, state)
    # Asked without any lock: the answer can take seconds.
    try:
        answer = _post("/v1/free-places", {"key": key, "instance_name": state["instance_name"]})
    except LicenceError:
        drop_new_label()
        raise
    if not answer.get("ok"):
        drop_new_label()
        if answer.get("code") == "expired":
            raise _ended_key_refusal(answer, freeing=True)
        raise _free_refusal(answer)
    freed = _number(answer.get("freed"))
    if freed is None or freed < 0 or freed != int(freed):
        drop_new_label()
        raise LicenceUnreachable(
            "The licence service gave an incomplete answer. Try again in a moment.", "bad_answer")
    left = _number(answer.get("frees_left"))
    if freed:
        # Every place of the key is gone at the relay, this computer's too.
        state["licences"] = [entry for entry in state["licences"] if entry.get("key") != key]
        state["leaving"] = [item for item in state["leaving"] if item.get("key") != key]
        # Not written: an entry of this key left here is found unknown at its
        # next check, and an activation replaces it.
        _commit_quietly(base, state, keep_label=True)
    _LOG.info("Licence %s: %d place(s) freed at the licence service.", mask(key), int(freed))
    return {"freed": int(freed), "frees_left": None if left is None else max(0, int(left))}


def _classifiers_of(model_id: str) -> List[str]:
    from ..core.registry import CLASSIFIERS
    return [classifier.id for classifier in CLASSIFIERS
            if any(getattr(engine, "id", None) == model_id for engine in classifier.engines)]


def model_download(model_id: str, sha256: str = "") -> dict:
    """{"url", "sha256", "size"} of a model a licence on this computer covers.
    ``sha256`` names the version wanted: the one this plugin carries, so
    that a newer model at the service never reaches a plugin that does not
    know it. The address is short-lived: ask for it just before
    downloading. With several keys, the one that covers the model answers."""
    now = time.time()
    entries = [entry for entry in licences() if _kind(entry, now) != "ended"]
    if not entries:
        raise LicenceError("There is no active licence on this computer.", "no_licence")
    wanted = set(_classifiers_of(str(model_id)))
    # The keys known to cover this model first; the relay decides in every case.
    entries.sort(key=lambda entry: not wanted.intersection(entry.get("entitlements") or []))
    refusal = None
    for entry in entries:
        payload = dict(_seat(entry), model=str(model_id))
        if sha256:
            payload["sha256"] = str(sha256).lower()
        sent = time.time()
        answer = _post("/v1/download", payload)
        if answer.get("ok") and answer.get("url"):
            return answer
        said = _refusal(answer)
        # A key the relay says has ended (refunded, withdrawn, replaced) ends
        # here too, at once: its classifiers lock, as after "Check now".
        # ``entry`` is the key as it was when the request left: a refusal
        # that answers an older state of the key changes nothing.
        if not answer.get("ok") and answer.get("code") in _ENDING_CODES:
            report = {}
            _record_refusal(_ident(entry), answer, asked=entry, report=report, sent=sent)
            if report.get("taken") and not report.get("saved"):
                # The key ended at the service and this computer could not
                # record it: said as it is, a problem of the licence file
                # and not of the network.
                why = f" ({report['reason']})" if report.get("reason") else ""
                advice = ("Run again in a moment." if report.get("busy") else
                          f"Check that the folder {state_path().parent} can be written.")
                said = LicenceError(
                    f"{str(said).rstrip('.')}. {NOT_RECORDED_TEXT}{why}. {advice}", said.code)
        if refusal is None or refusal.code == "not_entitled":
            refusal = said
    raise refusal


def covered_names(entry: Optional[dict] = None, short: bool = False) -> List[str]:
    """Display names of the classifiers ``entry`` covers (every active key on
    this computer when None); one whose model is not in this version of the
    plugin says so, unless ``short``."""
    from ..core.registry import CLASSIFIERS
    if entry is not None:
        covered = set(entry.get("entitlements") or [])
    else:
        now = time.time()
        covered = {item for active in licences() if _kind(active, now) == "active"
                   for item in (active.get("entitlements") or [])}
    names = []
    for classifier in CLASSIFIERS:
        if classifier.id in covered:
            names.append(classifier.display_name if classifier.engines or short else
                         f"{classifier.display_name} (its model arrives with a coming version)")
    return names


def _version_tuple(text: str):
    """(1, 4, 0) from "1.4.0"; None when ``text`` is not a plain version."""
    parts = str(text or "").strip().split(".")
    if not 2 <= len(parts) <= 4 or not all(part.isdigit() and len(part) <= 6 for part in parts):
        return None
    return tuple(int(part) for part in parts)


def model_updates() -> List[dict]:
    """The members' models of which the licence service holds a newer version
    than this plugin carries, when a newer plugin brings it:
    ``[{"classifier", "model", "plugin", "text"}]``. Read from what the relay
    last said; it never touches the network. The model in use is not
    changed: a model changes only with the plugin version that carries it,
    so results stay the same until the user updates."""
    from ..config import PLUGIN_VERSION
    from ..core.registry import CLASSIFIERS
    now = time.time()
    newest = {}
    for entry in licences():
        if _kind(entry, now) == "active":
            newest.update(entry.get("models") or {})
    mine = _version_tuple(PLUGIN_VERSION)
    updates = []
    for classifier in CLASSIFIERS:
        for engine in classifier.engines:
            info = newest.get(engine.id)
            if not info or not getattr(engine, "licensed", False):
                continue
            theirs = _version_tuple(info.get("plugin"))
            if (not info.get("sha256") or info["sha256"] == str(engine.weights_sha256).lower()
                    or theirs is None or mine is None or theirs <= mine):
                continue
            version = ".".join(str(part) for part in theirs)
            updates.append({
                "classifier": classifier.id, "model": engine.id, "plugin": version,
                "text": (f"A newer {engine.short_name} is available. Update the plugin to "
                         f"version {version} or later (Plugins > Manage and Install Plugins): "
                         "the new model then downloads by itself."),
            })
    return updates
