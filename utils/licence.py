"""Licences of the members' models: the keys on this computer and their checks.

Each members' model (Railway, Power lines) is sold on its own, so a user
may hold one key or several. One small file in the plugin's per-user
folder (``licence.json``, shared by every QGIS profile and version of
this user) holds the keys, the label of this installation, and what the
relay last said about each key. From it, and from nothing else,
``entitled`` answers whether a classifier is unlocked now. It never
touches the network, so it can be asked at every refresh of a panel.

The rules, for each key (generous on purpose: the internet is needed once):

- it unlocks a classifier when the relay said "active", the classifier is
  among those the key covers, the last answer of the relay is less than
  ``OFFLINE_GRACE_S`` (a year) old, and the key is not more than
  ``RENEWAL_GRACE_S`` past its end date;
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
  until the relay has freed its place;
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
import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

from ..core import licence_config

_LOG = logging.getLogger(__name__)
_LOCK = threading.RLock()
_STATE_FILE = "licence.json"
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
    """A refusal or a failure, with a message for the user and a code."""

    def __init__(self, message: str, code: str = ""):
        super().__init__(message)
        self.code = code


class LicenceUnreachable(LicenceError):
    """The relay did not answer (no internet, proxy, relay down)."""


def mask(key: str) -> str:
    key = str(key or "")
    return key if len(key) <= 8 else f"{key[:4]}...{key[-4:]}"


def state_path() -> Path:
    override = os.environ.get("ALC_LICENCE_STATE")
    if override:
        return Path(override)
    from . import tools_env
    return Path(tools_env.tools_dir()).parent / _STATE_FILE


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


def _read_text() -> Optional[str]:
    """The text of the licence file; None when there is none. On Windows a
    file being replaced by another QGIS window cannot be opened for an
    instant: that is retried, never taken for "no licence"."""
    path = state_path()
    for attempt in range(6):
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError:
            time.sleep(0.03 * (attempt + 1))
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _read_file() -> dict:
    """Everything the file holds: ``{"instance_name", "licences", "leaving"}``
    (empty values when there is no file)."""
    try:
        state = json.loads(_read_text() or "null")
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


def _expired(entry: dict, now: float, grace: float = 0.0) -> bool:
    """Past its end date by more than ``grace`` seconds."""
    end = _number(entry.get("expires_at"))
    return end is not None and now >= end + grace


def _kind(entry: dict, now: float) -> str:
    """"active", "check_needed" (too long without an answer) or "ended".
    A key just past its end date stays active for ``RENEWAL_GRACE_S``: a
    renewed subscription has a new end date, which the next answer brings."""
    if entry.get("status") != "active" or _expired(entry, now, licence_config.RENEWAL_GRACE_S):
        return "ended"
    if now - (_number(entry.get("validated_at")) or 0.0) > licence_config.OFFLINE_GRACE_S:
        return "check_needed"
    return "active"


def end_date_text(entry: dict) -> str:
    """"01 December 2027" for the end date of a key; "" when it has none."""
    end = _number(entry.get("expires_at"))
    if end is None:
        return ""
    try:
        return time.strftime("%d %B %Y", time.localtime(end))
    except (OSError, OverflowError, ValueError):
        return ""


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
        state = _read_file()
        now = time.time()
        same = [entry for entry in state["licences"] if entry.get("key") == key]
        if any(_kind(entry, now) != "ended" for entry in same):
            raise LicenceError("This key is already on this computer.", "already_here")
        label = state["instance_name"] or f"QGIS {uuid.uuid4().hex[:8]}"
        if not state["instance_name"]:
            # Saved before anything is asked: if the answer is lost on the way,
            # the next attempt carries the same label and the relay gives it the
            # same place, so no place is ever taken for nothing.
            state["instance_name"] = label
            try:
                _save_state(state, keep_label=True)
            except OSError as error:
                # Nothing was asked yet: no place is taken for a key that could
                # not be kept on this computer.
                raise LicenceError(
                    "The key could not be saved on this computer "
                    f"({error}). Check that the folder {state_path().parent} can be written, "
                    "then enter the key again.", "not_saved")
        try:
            _free_places(state, now, quiet=False)       # a place to give back comes first
            # The same key ended here and still names a place: that place is
            # checked first, so that entering the key again never takes a second one.
            for known in same:
                if not known.get("instance_id"):
                    continue
                answer = _post("/v1/validate", _seat(known))
                if _complete(answer):
                    entry = _apply(known, answer, now)
                    _save_state(state)
                    _LOG.info("Licence %s active again on this computer.", mask(key))
                    return dict(entry, instance_name=label)
                if answer.get("ok") or answer.get("code") != "instance_unknown":
                    raise _refusal(answer) if not answer.get("ok") else LicenceUnreachable(
                        "The licence service gave an incomplete answer. Try again in a moment.",
                        "bad_answer")
                break
            answer = _post("/v1/activate", {"key": key, "instance_name": label})
        except LicenceUnreachable:
            raise                            # the label stays: the next attempt keeps its place
        except LicenceError:
            _save_state(state)               # refused: nothing of this key is kept
            raise
        if not answer.get("ok"):
            _save_state(state)
            raise _refusal(answer)
        instance = str(answer.get("instance_id") or "")
        entry = _apply({"key": key, "instance_id": instance, "activated_at": now}, answer, now)
        if not instance or not _complete(answer):
            _give_back(key, instance)
            _save_state(state)
            raise LicenceUnreachable(
                "The licence service gave an incomplete answer. Try again in a moment.", "bad_answer")
        state["licences"] = [other for other in state["licences"] if other.get("key") != key]
        state["licences"].append(entry)
        try:
            _save_state(state)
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


def _free_places(state: dict, now: float, quiet: bool = True) -> bool:
    """Ask the relay to free the place of each key removed from this computer
    while it could not be reached. Returns True when ``state`` changed."""
    leaving = list(state.get("leaving") or [])
    if not leaving:
        return False
    kept = []
    reachable = True
    for item in leaving:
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


def refresh(force: bool = False) -> List[dict]:
    """Ask the relay about each stored key whose last answer is old enough
    (every key with ``force``). Returns the keys after it. A relay that
    cannot be reached raises LicenceUnreachable only with ``force``."""
    with _LOCK:
        state = _read_file()
        if not licence_config.available() or not (state["licences"] or state["leaving"]):
            return list(state["licences"])
        failure = None
        changed = False
        _started_leaving = [dict(item) for item in state["leaving"]]
        if state["leaving"] and (force or time.time() - (_number(state["leaving"][0].get("asked")) or 0.0)
                                 >= licence_config.RETRY_AFTER_S):
            # Places still held at the relay by keys removed from this computer.
            for item in state["leaving"]:
                item["asked"] = time.time()
            _free_places(state, time.time(), quiet=not force)
            changed = True
        for entry in state["licences"]:
            now = time.time()
            if not force and not _due(entry, now):
                continue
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
                    if force or _due(other, now):
                        other["asked_at"] = now
                break
            if _complete(answer):
                _apply(entry, answer, now)
                changed = True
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
                changed = True
                _LOG.info("Licence %s: %s", mask(entry["key"]), entry["status"])
            elif failure is None:
                failure = _refusal(answer)
        if changed:
            # Another QGIS window may have added or removed a key meanwhile:
            # what was learnt here is put on the file as it is now.
            latest = _read_file()
            learnt = {(entry.get("key"), entry.get("instance_id")): entry for entry in state["licences"]}
            latest["licences"] = [learnt.get((entry.get("key"), entry.get("instance_id")), entry)
                                  for entry in latest["licences"]]
            asked = {(item.get("key"), item.get("instance_id")): item for item in state["leaving"]}
            started = {(item.get("key"), item.get("instance_id")) for item in _started_leaving}
            latest["leaving"] = [asked.get((item.get("key"), item.get("instance_id")), item)
                                 for item in latest["leaving"]
                                 if (item.get("key"), item.get("instance_id")) in asked
                                 or (item.get("key"), item.get("instance_id")) not in started]
            latest["instance_name"] = latest["instance_name"] or state["instance_name"]
            try:
                _save_state(latest)
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            state = latest
        if force and failure is not None:
            raise failure
        return list(state["licences"])


def refresh_quietly() -> None:
    """The daily check, for callers that only want it done: never raises."""
    try:
        refresh()
    except Exception:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


def deactivate(key: Optional[str] = None) -> bool:
    """Remove ``key`` (every key when None) from this computer and free its
    place at the relay. The key leaves this computer in every case. Returns
    True when the relay freed every place; False when it could not be reached
    for some: those are kept in ``leaving`` and freed at the next contact
    (``refresh``), so that a place is never lost."""
    with _LOCK:
        state = _read_file()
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
            _save_state(state)
        return freed_all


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
