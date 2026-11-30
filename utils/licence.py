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
- a refusal by the relay (key disabled, ended, removed from this
  computer) locks at once and keeps the reason, to show it;
- a key is never written to a log (``mask``).

The relay's answers are JSON objects: ``{"ok": true, ...}`` or
``{"ok": false, "code": "...", "message": "..."}``.

The file: ``{"version": 2, "instance_name": "QGIS a1b2c3d4", "licences":
[{"key", "instance_id", "status", "expires_at", "entitlements", "holder",
"validated_at", "activated_at", "asked_at"?, "models"?, "proof"?, "reason"?},
...]}``. ``asked_at`` is the time of the last attempt to reach the relay,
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


def load_state() -> dict:
    """The file as ``{"version", "instance_name", "licences"}``; ``{}`` when
    there is no key on this computer."""
    try:
        state = json.loads(state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(state, dict):
        return {}
    if state.get("key"):                 # the first layout: one key at the top level
        entry = {name: state[name] for name in _ENTRY_FIELDS if name in state}
        state = {"instance_name": state.get("instance_name") or "", "licences": [entry]}
    entries = [entry for entry in (state.get("licences") or [])
               if isinstance(entry, dict) and entry.get("key")]
    if not entries:
        return {}
    return {"version": 2, "instance_name": str(state.get("instance_name") or ""),
            "licences": entries}


def licences() -> List[dict]:
    """The keys on this computer, in the order they were added."""
    return list(load_state().get("licences") or [])


def _save_state(state: dict) -> None:
    if not state.get("licences"):
        _forget_state()
        return
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.part")
    temporary.write_text(json.dumps(dict(state, version=2), indent=1), encoding="utf-8")
    os.replace(temporary, path)


def _forget_state() -> None:
    try:
        state_path().unlink()
    except OSError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


def _expired(entry: dict, now: float, grace: float = 0.0) -> bool:
    """Past its end date by more than ``grace`` seconds."""
    end = entry.get("expires_at")
    return end is not None and now >= float(end) + grace


def _kind(entry: dict, now: float) -> str:
    """"active", "check_needed" (too long without an answer) or "ended".
    A key just past its end date stays active for ``RENEWAL_GRACE_S``: a
    renewed subscription has a new end date, which the next answer brings."""
    if entry.get("status") != "active" or _expired(entry, now, licence_config.RENEWAL_GRACE_S):
        return "ended"
    if now - float(entry.get("validated_at") or 0) > licence_config.OFFLINE_GRACE_S:
        return "check_needed"
    return "active"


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
    end = entry.get("expires_at")
    until = (" Valid until " + time.strftime("%d %B %Y", time.localtime(float(end))) + "."
             if end is not None else "")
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


def _apply(entry: dict, answer: dict, now: float) -> dict:
    entry.update({
        "status": "active",
        "expires_at": answer.get("expires_at"),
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
    asked = max(float(entry.get("asked_at") or 0), float(entry.get("validated_at") or 0))
    if now - asked < licence_config.RETRY_AFTER_S:
        return False                     # asked a short while ago, answered or not
    if entry.get("status") != "active" or _expired(entry, now):
        return True                      # ended or past its end date: a renewal is seen by itself
    return now - float(entry.get("validated_at") or 0) >= licence_config.VALIDATE_EVERY_S


def activate(key: str) -> dict:
    """Activate ``key`` on this computer, next to the keys already here.
    Returns its stored entry; raises LicenceError with the relay's message
    when it is refused. A key that ended here can be activated again."""
    key = str(key or "").strip()
    if not key:
        raise LicenceError("Enter the licence key.", "bad_request")
    with _LOCK:
        state = load_state() or {"instance_name": "", "licences": []}
        now = time.time()
        same = [entry for entry in state["licences"] if entry.get("key") == key]
        if any(_kind(entry, now) != "ended" for entry in same):
            raise LicenceError("This key is already on this computer.", "already_here")
        label = state.get("instance_name") or f"QGIS {uuid.uuid4().hex[:8]}"
        answer = _post("/v1/activate", {"key": key, "instance_name": label})
        if not answer.get("ok"):
            raise _refusal(answer)
        entry = _apply({"key": key, "instance_id": str(answer.get("instance_id") or ""),
                        "activated_at": now}, answer, now)
        if not entry["instance_id"]:
            raise LicenceError("The licence service gave an incomplete answer.", "bad_answer")
        state["instance_name"] = label
        state["licences"] = [other for other in state["licences"] if other.get("key") != key]
        state["licences"].append(entry)
        _save_state(state)
        _LOG.info("Licence %s activated on this computer.", mask(key))
        return dict(entry, instance_name=label)


def refresh(force: bool = False) -> List[dict]:
    """Ask the relay about each stored key whose last answer is old enough
    (every key with ``force``). Returns the keys after it. A relay that
    cannot be reached raises LicenceUnreachable only with ``force``."""
    with _LOCK:
        state = load_state()
        if not state or not licence_config.available():
            return list(state.get("licences") or [])
        failure = None
        changed = False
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
            if answer.get("ok"):
                _apply(entry, answer, now)
                changed = True
            elif answer.get("code") in _ENDING_CODES:
                entry["status"] = str(answer.get("code"))
                entry["reason"] = str(answer.get("message") or "The licence is no longer active.")
                entry["validated_at"] = now
                changed = True
                _LOG.info("Licence %s: %s", mask(entry["key"]), entry["status"])
            elif failure is None:
                failure = _refusal(answer)
        if changed:
            _save_state(state)
        if force and failure is not None:
            raise failure
        return list(state["licences"])


def refresh_quietly() -> None:
    """The daily check, for callers that only want it done: never raises."""
    try:
        refresh()
    except Exception:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


def deactivate(key: Optional[str] = None) -> None:
    """Remove ``key`` (every key when None) from this computer and free its
    place at the relay. The key leaves this computer even when the relay
    cannot be reached."""
    with _LOCK:
        state = load_state()
        if not state:
            return
        leaving = [entry for entry in state["licences"] if key is None or entry.get("key") == key]
        state["licences"] = [entry for entry in state["licences"] if entry not in leaving]
        try:
            for entry in leaving:
                try:
                    _post("/v1/deactivate", {"key": entry["key"],
                                             "instance_id": entry.get("instance_id", "")})
                except LicenceError:
                    _LOG.debug("Ignored non-fatal error", exc_info=True)
        finally:
            _save_state(state)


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
