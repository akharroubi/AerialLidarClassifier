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
  writes nothing, and adding or removing a key is refused with a message;
- several QGIS windows share the file: each request puts on the file as it
  is now only what it changed itself (``_merged``);
- a key is never written to a log (``mask``).

The relay's answers are JSON objects: ``{"ok": true, ...}`` or
``{"ok": false, "code": "...", "message": "..."}``.

The file: ``{"version": 2, "instance_name": "QGIS a1b2c3d4", "licences":
[{"key", "instance_id", "status", "expires_at", "entitlements", "holder",
"validated_at", "activated_at", "asked_at"?, "models"?, "proof"?, "reason"?},
...], "leaving"?: [{"key", "instance_id", "since"}]}``. ``leaving`` lists
the keys removed from this computer whose place the relay has not freed
yet (it could not be reached); they unlock nothing. ``asked_at`` is the time of the last attempt to reach the relay,
answered or not; ``models`` what the relay said about the newest version
of each model the key covers; ``proof`` the proof of activation the relay
signed for this computer, sent back with each request (the relay can
rebuild its record of the key from it). The first layout (one key at the top level) is read
as a list of one.
"""
import copy
import json
import logging
import os
import sys
import threading
import time
import types
import uuid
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
# Held while the licence file is read and written, and by the actions of the
# licence window during their requests. Never held during a request by
# ``refresh`` or ``free_pending_removals_quietly``: they may run in a task
# thread, where a request can wait for the QGIS window (a proxy that asks for
# a password, a certificate to accept), and the QGIS window may be waiting
# for this lock.
_LOCK = _SHARED.lock
# Held only while a licence file of an earlier version is moved (never
# during a request to the relay, so that reading the state never waits).
_MOVE_LOCK = _SHARED.move_lock
# The places of removed keys being freed at the relay just now, and the keys
# being asked about by a check, as (key, instance_id): changed under _LOCK.
_FREEING = _SHARED.freeing
_ASKING = _SHARED.asking
_STATE_FILE = "licence.json"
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
_ENTRY_FIELDS = ("key", "instance_id", "status", "expires_at", "entitlements", "holder",
                 "validated_at", "activated_at", "asked_at", "models", "proof", "reason")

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


def mask(key: str) -> str:
    key = str(key or "")
    return key if len(key) <= 8 else f"{key[:4]}...{key[-4:]}"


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
    here once, the first time this folder is needed."""
    override = os.environ.get("ALC_LICENCE_STATE")
    if override:
        return Path(override)
    path = config_dir() / _STATE_FILE
    try:
        if path.parent.is_dir():
            # Moved already, or written here first: an old file found later is
            # a leftover (its keys may have been removed since) and stays unread.
            return path
    except OSError:
        return path
    return _move_old_file(path)


def _move_old_file(path: Path) -> Path:
    """Move the licence file of an earlier version to ``path``. The old file
    is removed only once the new one holds the same text; until the move
    succeeds the old file is used where it is, so no key is ever lost.
    Returns the file to use now."""
    with _MOVE_LOCK:
        try:
            if path.parent.is_dir():
                return path
            olds = [old for old in _old_state_paths() if old != path and old.is_file()]
        except OSError:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
            return path
        found = []
        for old in olds:
            text = _read_text(old)
            if text is _UNREADABLE:
                return old                   # tried again at the next read
            if text is not None:
                found.append((old, text))
        if not found:
            return path
        if len(found) == 1:
            content = found[0][1]
        else:
            # A file in the cache folder in use and one in the default folder:
            # the keys of both are kept, the label of the folder in use first.
            parts = [_parse(text) for _old, text in found]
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
        created = False
        temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.part")
        try:
            try:
                path.parent.mkdir(parents=True)
                created = True
            except FileExistsError:
                # Another QGIS window is moving it at this moment: the new file
                # if it is there already, else the old one, which it still is.
                return path if path.exists() else found[0][0]
            temporary.write_text(content, encoding="utf-8")
            try:
                os.link(temporary, path)     # in one step, and never over a file already there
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
            if created:
                # The folder is this call's own (made just above): emptied and
                # removed, so that the move is tried again next time.
                for leftover in (temporary, path, path.parent):
                    try:
                        if leftover.is_dir():
                            leftover.rmdir()
                        elif leftover.exists():
                            leftover.unlink()
                    except OSError:
                        _LOG.debug("Ignored non-fatal error", exc_info=True)
            return found[0][0]
        finally:
            try:
                if temporary.exists():
                    temporary.unlink()
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        roaming = _roaming_state_path()
        for old, _text in found:
            try:
                old.unlink()
            except OSError:
                # Left as it is: never read again, since the new folder exists.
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


def _read_text(path: Path):
    """The text of the file at ``path``; None when there is none, and
    ``_UNREADABLE`` when it is there but cannot be read (held by another
    program), never taken for "no licence". On Windows a file being
    replaced by another QGIS window cannot be opened for an instant: that is
    retried first. A text that is not UTF-8 is a damaged file: ""."""
    for attempt in range(7):
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except UnicodeDecodeError:
            return ""
        except OSError:
            if attempt < 6:
                time.sleep(0.03 * (attempt + 1))
    _LOG.info("The licence file %s could not be read just now.", path)
    return _UNREADABLE


def _ident(item: dict) -> tuple:
    """What names a key's activation on this computer (one entry of the file)."""
    return (item.get("key"), item.get("instance_id"))


def _load() -> Optional[dict]:
    """Everything the file holds (see ``_parse``); None when the file is
    there but cannot be read just now."""
    path = state_path()
    text = _read_text(path)
    if text is _UNREADABLE:
        return None
    state = _parse(text)
    _LAST_READ[str(path)] = copy.deepcopy(state)
    return state


def _load_for_change() -> dict:
    """The file, for a request that changes it: refused when it cannot be read."""
    state = _load()
    if state is None:
        raise LicenceError(_NOT_READ_TEXT.format(path=state_path()), "not_read")
    return state


def _read_file() -> dict:
    """Everything the file holds: ``{"instance_name", "licences", "leaving"}``
    (empty values when there is no file). While the file cannot be read,
    what was last read from it stands."""
    state = _load()
    if state is None:
        last = _LAST_READ.get(str(state_path()))
        return copy.deepcopy(last) if last is not None else _parse(None)
    return state


def _parse(text: Optional[str]) -> dict:
    """The state held by the text of a licence file (empty values for no
    text or a text that is not a licence file)."""
    try:
        state = json.loads(text or "null")
    except ValueError:
        state = None
    if not isinstance(state, dict):
        state = {}
    if state.get("key"):                 # the first layout: one key at the top level
        entry = {name: state[name] for name in _ENTRY_FIELDS if name in state}
        state = {"instance_name": state.get("instance_name") or "", "licences": [entry]}
    entries = [entry for entry in (state.get("licences") or [])
               if isinstance(entry, dict) and entry.get("key") and isinstance(entry.get("key"), str)]
    for entry in entries:
        # Times are plain numbers or nothing, whatever the file says.
        entry["expires_at"] = _number(entry.get("expires_at"))
        for name in ("validated_at", "asked_at", "activated_at"):
            if name in entry:
                entry[name] = _number(entry.get(name)) or 0.0
        if not isinstance(entry.get("entitlements"), list):
            entry["entitlements"] = []
    leaving = [item for item in (state.get("leaving") or [])
               if isinstance(item, dict) and item.get("key") and item.get("instance_id")]
    return {"version": 2, "instance_name": str(state.get("instance_name") or ""),
            "licences": entries, "leaving": leaving}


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
    a lost answer)."""
    if not state.get("licences") and not state.get("leaving") and not (
            keep_label and state.get("instance_name")):
        _forget_state()
        return
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {"version": 2, "instance_name": str(state.get("instance_name") or ""),
               "licences": list(state.get("licences") or [])}
    if state.get("leaving"):
        content["leaving"] = list(state["leaving"])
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


def _forget_state() -> None:
    try:
        state_path().unlink()
    except OSError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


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
    is now; returns what was written. A file that cannot be read again just
    now gets ``mine`` (itself read in full at the start of the request)."""
    latest = _load()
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


def _kind(entry: dict, now: float) -> str:
    """"active", "check_needed" (too long without an answer) or "ended".
    A key just past its end date stays active for ``RENEWAL_GRACE_S``: a
    renewed subscription has a new end date, which the next answer brings.
    Without an answer a key stays active ``OFFLINE_GRACE_S`` after the last
    one, or until its end date and its days of grace when that is later (a
    key checked only on the day of its purchase keeps its whole year, and
    its days of grace, offline)."""
    if entry.get("status") != "active" or _expired(entry, now, licence_config.RENEWAL_GRACE_S):
        return "ended"
    limit = (_number(entry.get("validated_at")) or 0.0) + licence_config.OFFLINE_GRACE_S
    end = _number(entry.get("expires_at"))
    if end is not None:
        limit = max(limit, end + licence_config.RENEWAL_GRACE_S)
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


def grace_days() -> int:
    """The days of grace after the end date of a key (``RENEWAL_GRACE_S``)."""
    return int(licence_config.RENEWAL_GRACE_S // 86400)


def in_grace(entry: dict, now: Optional[float] = None) -> bool:
    """Past its end date and still usable: in its days of grace."""
    now = time.time() if now is None else now
    return _expired(entry, now) and _kind(entry, now) == "active"


def grace_end_text(entry: dict) -> str:
    """"15 December 2027": the last day a key past its end date stays usable."""
    end = _number(entry.get("expires_at"))
    return "" if end is None else _date_text(end + licence_config.RENEWAL_GRACE_S)


def entitled(classifier_id: str, now: Optional[float] = None) -> bool:
    """True when a licence on this computer unlocks ``classifier_id`` now."""
    if not licence_config.available():
        return False
    now = time.time() if now is None else now
    return any(_kind(entry, now) == "active"
               and str(classifier_id) in (entry.get("entitlements") or [])
               for entry in licences())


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
            f"({grace_days()} days of grace). If it was extended, connect this computer to "
            "the internet and press 'Check now'.")
    until = f" Valid until {end_date_text(entry)}." if end_date_text(entry) else ""
    return kind, f"Licence active on this computer.{holder}{until}"


def describe(now: Optional[float] = None) -> Tuple[str, str]:
    """(state, sentence for the user) of this computer: "none", or the state
    of its best key ("active", then "check_needed", then "ended")."""
    entries = licences()
    if not entries:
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
    """POST ``payload`` as JSON to the relay; returns its JSON answer."""
    from qgis.core import QgsBlockingNetworkRequest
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
    blocking = QgsBlockingNetworkRequest()
    blocking.post(request, QByteArray(json.dumps(payload).encode("utf-8")), True)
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


def _refusal(answer: dict) -> LicenceError:
    return LicenceError(str(answer.get("message") or "The licence service refused the request."),
                        str(answer.get("code") or "refused"))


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
    entry.pop("reason", None)
    return entry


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


def activate(key: str) -> dict:
    """Activate ``key`` on this computer, next to the keys already here.
    Returns its stored entry; raises LicenceError with the relay's message
    when it is refused. A key that ended here can be activated again."""
    key = str(key or "").strip()
    if not key:
        raise LicenceError("Enter the licence key.", "bad_request")
    if not licence_config.available():
        raise LicenceError("This version of the plugin has no licence service.", "unavailable")
    with _LOCK:
        # A file that cannot be read just now is never taken for "no key here":
        # the other keys and the label of this installation would be lost.
        base = _load_for_change()
        now = time.time()
        if any(_kind(entry, now) != "ended" for entry in base["licences"] if entry.get("key") == key):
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
            # same place, so no place is ever taken for nothing.
            state = copy.deepcopy(base)
            state["instance_name"] = f"QGIS {uuid.uuid4().hex[:8]}"
            try:
                base = _commit(base, state, keep_label=True)
            except OSError as error:
                # Nothing was asked yet: no place is taken for a key that could
                # not be kept on this computer.
                raise LicenceError(
                    "The key could not be saved on this computer "
                    f"({error}). Check that the folder {state_path().parent} can be written, "
                    "then enter the key again.", "not_saved")
        state = copy.deepcopy(base)
        label = state["instance_name"]
        same = [entry for entry in state["licences"] if entry.get("key") == key]
        again = None
        try:
            # A place to give back comes first (one a task is freeing just now
            # is left to it).
            _free_places(state, now, quiet=False, skip=set(_FREEING))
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
                answer = _post("/v1/activate", {"key": key, "instance_name": label})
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
                raise LicenceError(
                    "The key was accepted, but it could not be saved on this computer "
                    f"({error}). Check that the folder {state_path().parent} can be "
                    "written, then enter the key again.", "not_saved") from error
            _LOG.info("Licence %s active again on this computer.", mask(key))
            return dict(again, instance_name=label)
        if not answer.get("ok"):
            _commit_quietly(base, state)
            raise _refusal(answer)
        instance = str(answer.get("instance_id") or "")
        entry = _apply({"key": key, "instance_id": instance, "activated_at": now}, answer, now)
        if not instance or not _complete(answer):
            _give_back(key, instance)
            _commit_quietly(base, state)
            raise LicenceUnreachable(
                "The licence service gave an incomplete answer. Try again in a moment.", "bad_answer")
        state["licences"] = [other for other in state["licences"] if other.get("key") != key]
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
            raise LicenceError(
                "The key was accepted, but it could not be saved on this computer "
                f"({error}). Check that the folder {state_path().parent} can be written, "
                "then enter the key again.", "not_saved")
        _LOG.info("Licence %s activated on this computer.", mask(key))
        return dict(entry, instance_name=label)


def _give_back(key: str, instance: str) -> None:
    """Free a place just taken at the relay (best effort)."""
    if not instance:
        return
    try:
        _post("/v1/deactivate", {"key": key, "instance_id": instance})
    except LicenceError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


def _free_places(state: dict, now: float, quiet: bool = True, skip=()) -> bool:
    """Ask the relay to free the place of each key removed from this computer
    while it could not be reached, except those named in ``skip`` (as
    ``_ident``), kept as they are. Returns True when ``state`` changed."""
    leaving = list(state.get("leaving") or [])
    if not leaving:
        return False
    kept = []
    reachable = True
    for item in leaving:
        if _ident(item) in skip:
            kept.append(item)
            continue
        if now - (_number(item.get("since")) or now) > _LEAVING_KEPT_S:
            continue                         # the key's year is over: nothing left to free
        freed = False
        if reachable:
            try:
                answer = _post("/v1/deactivate", {"key": item["key"], "instance_id": item["instance_id"]},
                               licence_config.BACKGROUND_TIMEOUT_MS if quiet else None)
                freed = bool(answer.get("ok"))
            except LicenceUnreachable:
                reachable = False            # no answer for one: none for the others either
            except LicenceError:
                freed = False
        if not freed:
            kept.append(item)
    state["leaving"] = kept
    return len(kept) != len(leaving)


def _put_answers(base: dict, state: dict) -> dict:
    """Under _LOCK: what a check learnt (``base`` -> ``state``) put on the
    file as it is now. Another QGIS window, or this one, may have added,
    removed or activated again a key meanwhile: only what was asked is
    changed, and a change made meanwhile to the same key wins. Returns the
    state to use now."""
    latest = _load()
    if latest is None:
        # Cannot be read again just now: nothing is written (writing what this
        # check holds could undo another window's work). What was learnt is
        # used now and asked again at the next check.
        _LOG.info("The licence file could not be read again; the answers of this "
                  "check are not saved.")
        return state
    merged = _merged(base, state, latest, prefer_mine=False)
    try:
        _save_state(merged)
        _LAST_READ[str(state_path())] = copy.deepcopy(merged)
    except OSError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)
    return merged


def _ask_relay(state: dict, force: bool, freeing: set, asking: set):
    """The requests of ``refresh``, made without _LOCK: free the places named
    in ``freeing``, ask about the keys named in ``asking``. Changes ``state``;
    returns (failure or None, True when ``state`` changed)."""
    failure = None
    changed = False
    if freeing:
        # Places still held at the relay by keys removed from this computer.
        now = time.time()
        others = {_ident(item) for item in state["leaving"]} - freeing
        for item in state["leaving"]:
            if _ident(item) in freeing:
                item["asked"] = now
        _free_places(state, now, quiet=not force, skip=others)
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
        elif (answer.get("code") == "expired" and entry.get("status") == "active"
              and not _expired(entry, now, licence_config.RENEWAL_GRACE_S)):
            # Just past its end date: the days of grace hold online as they do
            # offline. The relay is asked again tomorrow; nothing ends today.
            _LOG.info("Licence %s: past its end date, in its days of grace.", mask(entry["key"]))
        elif answer.get("code") in _ENDING_CODES:
            entry["status"] = str(answer.get("code"))
            entry["reason"] = str(answer.get("message") or "The licence is no longer active.")
            entry["validated_at"] = now
            _LOG.info("Licence %s: %s", mask(entry["key"]), entry["status"])
        elif failure is None:
            failure = _refusal(answer)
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
    the answer of this request."""
    if force:
        deadline = time.monotonic() + 2.0 * licence_config.BACKGROUND_TIMEOUT_MS / 1000.0 + 2.0
        while time.monotonic() < deadline:
            with _LOCK:
                if not _ASKING and not _FREEING:
                    break
            time.sleep(0.1)
    with _LOCK:
        base = _load()
        if base is None:
            # The file cannot be read just now: what was last read stands, and
            # nothing is asked or written (a check never empties the file).
            if force:
                raise LicenceError(_NOT_READ_TEXT.format(path=state_path()), "not_read")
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
    try:
        failure, changed = _ask_relay(state, force, freeing, asking)
        done = True
    finally:
        with _LOCK:
            try:
                if done and changed:
                    state = _put_answers(base, state)
            finally:
                _FREEING.difference_update(freeing)
                _ASKING.difference_update(asking)
    if force and failure is not None:
        raise failure
    return list(state["licences"])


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
    place at the relay. The key leaves this computer in every case. Returns
    True when the relay freed every place; False when it could not be reached
    for some: those are kept in ``leaving`` and freed at the next contact
    (``free_pending_removals_quietly`` at the next start, ``refresh``), so
    that a place is never lost. A licence file that cannot be read just now
    raises LicenceError ("not_read"): nothing is removed."""
    with _LOCK:
        base = _load_for_change()
        state = copy.deepcopy(base)
        leaving = [entry for entry in state["licences"] if key is None or entry.get("key") == key]
        if not leaving:
            return True
        state["licences"] = [entry for entry in state["licences"] if entry not in leaving]
        now = time.time()
        freed_all = True
        try:
            for entry in leaving:
                if not entry.get("instance_id"):
                    continue
                freed = False
                try:
                    answer = _post("/v1/deactivate", {"key": entry["key"],
                                                      "instance_id": entry.get("instance_id", "")})
                    freed = bool(answer.get("ok"))
                except LicenceError:
                    _LOG.debug("Ignored non-fatal error", exc_info=True)
                if not freed and licence_config.available():
                    freed_all = False
                    state["leaving"].append({"key": entry["key"], "instance_id": entry["instance_id"],
                                             "since": now, "asked": now})
        finally:
            try:
                _commit(base, state)
            except OSError as error:
                raise LicenceError(
                    f"The licence file of this computer could not be written ({error}). Check "
                    f"that the folder {state_path().parent} can be written, then try again.",
                    "not_saved") from error
        return freed_all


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
    LicenceUnreachable when the relay does not answer."""
    key = str(key or "").strip()
    if not key:
        raise LicenceError("Enter the licence key.", "bad_request")
    if not licence_config.available():
        raise LicenceError("This version of the plugin has no licence service.", "unavailable")
    with _LOCK:
        base = _load_for_change()
        made_label = not base["instance_name"]
        if made_label:
            # The label of this installation, kept for the activation that follows.
            state = copy.deepcopy(base)
            state["instance_name"] = f"QGIS {uuid.uuid4().hex[:8]}"
            try:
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
        try:
            answer = _post("/v1/free-places", {"key": key, "instance_name": state["instance_name"]})
        except LicenceError:
            drop_new_label()
            raise
        if not answer.get("ok"):
            drop_new_label()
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
            try:
                _commit(base, state, keep_label=True)
            except OSError:
                # Not written: an entry of this key left here is found unknown
                # at its next check, and an activation replaces it.
                _LOG.debug("Ignored non-fatal error", exc_info=True)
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
        answer = _post("/v1/download", payload)
        if answer.get("ok") and answer.get("url"):
            return answer
        if refusal is None or refusal.code == "not_entitled":
            refusal = _refusal(answer)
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
                "text": (f"A newer {engine.short_name} model is available. Update the plugin to "
                         f"version {version} or later (Plugins > Manage and Install Plugins): "
                         "the new model then downloads by itself."),
            })
    return updates
