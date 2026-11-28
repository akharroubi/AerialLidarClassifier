"""Licence of the members' models: the key on this computer and its checks.

One small file in the plugin's per-user folder (``licence.json``, shared
by every QGIS profile and version of this user) holds the key, the label
of this installation, and what the relay last said about the key. From
it, and from nothing else, ``entitled`` answers whether a classifier is
unlocked now. It never touches the network, so it can be asked at every
refresh of a panel.

The rules:

- unlocked = the relay said "active", the key has not passed its end
  date, the classifier is among those the key covers, and the last
  answer of the relay is less than ``OFFLINE_GRACE_S`` old;
- ``refresh`` asks the relay again at most once per ``VALIDATE_EVERY_S``.
  An answer changes the state; no answer (no internet, relay down) changes
  nothing, so work goes on offline until the grace period ends;
- a refusal by the relay (key disabled, ended, removed from this
  computer) locks at once and keeps the reason, to show it;
- the key is never written to a log (``mask``).

The relay's answers are JSON objects: ``{"ok": true, ...}`` or
``{"ok": false, "code": "...", "message": "..."}``.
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

# Refusals that end the licence on this computer (the others, such as a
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
    try:
        state = json.loads(state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) and state.get("key") else {}


def _save_state(state: dict) -> None:
    path = state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.part")
    temporary.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def _forget_state() -> None:
    try:
        state_path().unlink()
    except OSError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


def _expired(state: dict, now: float) -> bool:
    end = state.get("expires_at")
    return end is not None and now >= float(end)


def entitled(classifier_id: str, now: Optional[float] = None) -> bool:
    """True when the licence on this computer unlocks ``classifier_id`` now."""
    if not licence_config.available():
        return False
    state = load_state()
    if not state or state.get("status") != "active":
        return False
    now = time.time() if now is None else now
    if _expired(state, now):
        return False
    if now - float(state.get("validated_at") or 0) > licence_config.OFFLINE_GRACE_S:
        return False
    return str(classifier_id) in (state.get("entitlements") or [])


def describe(now: Optional[float] = None) -> Tuple[str, str]:
    """(state, sentence for the user): "none", "active", "check_needed" or "ended"."""
    state = load_state()
    if not state:
        return "none", "No licence on this computer."
    now = time.time() if now is None else now
    if state.get("status") != "active":
        return "ended", state.get("reason") or "The licence is no longer active."
    if _expired(state, now):
        return "ended", "The licence has reached its end date."
    if now - float(state.get("validated_at") or 0) > licence_config.OFFLINE_GRACE_S:
        days = int(licence_config.OFFLINE_GRACE_S // 86400)
        return "check_needed", (
            f"The licence could not be checked for more than {days} days. Connect this "
            "computer to the internet and press 'Check now'.")
    holder = f" Holder: {state['holder']}." if state.get("holder") else ""
    end = state.get("expires_at")
    until = (" Valid until " + time.strftime("%d %B %Y", time.localtime(float(end))) + "."
             if end is not None else "")
    return "active", f"Licence active on this computer.{holder}{until}"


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


def _apply(state: dict, answer: dict, now: float) -> dict:
    state.update({
        "status": "active",
        "expires_at": answer.get("expires_at"),
        "entitlements": [str(item) for item in (answer.get("entitlements") or [])],
        "holder": str(answer.get("holder") or ""),
        "validated_at": now,
    })
    state.pop("reason", None)
    return state


def activate(key: str) -> dict:
    """Activate ``key`` on this computer. Returns the stored state; raises
    LicenceError with the relay's message when it is refused."""
    key = str(key or "").strip()
    if not key:
        raise LicenceError("Enter the licence key.", "bad_request")
    with _LOCK:
        previous = load_state()
        label = previous.get("instance_name") or f"QGIS {uuid.uuid4().hex[:8]}"
        answer = _post("/v1/activate", {"key": key, "instance_name": label})
        if not answer.get("ok"):
            raise _refusal(answer)
        now = time.time()
        state = _apply({"key": key, "instance_id": str(answer.get("instance_id") or ""),
                        "instance_name": label, "activated_at": now}, answer, now)
        if not state["instance_id"]:
            raise LicenceError("The licence service gave an incomplete answer.", "bad_answer")
        _save_state(state)
        _LOG.info("Licence %s activated on this computer.", mask(key))
        return state


def refresh(force: bool = False) -> dict:
    """Ask the relay about the stored key when the last answer is old enough
    (always with ``force``). Returns the state after it. A relay that cannot
    be reached raises LicenceUnreachable only with ``force``."""
    with _LOCK:
        state = load_state()
        if not state or not licence_config.available():
            return state
        now = time.time()
        if not force and now - float(state.get("validated_at") or 0) < licence_config.VALIDATE_EVERY_S:
            return state
        try:
            # The daily check must not hold the panel for long on a bad network.
            answer = _post("/v1/validate", {"key": state["key"],
                                            "instance_id": state.get("instance_id", "")},
                           None if force else licence_config.BACKGROUND_TIMEOUT_MS)
        except LicenceUnreachable:
            if force:
                raise
            return state
        if answer.get("ok"):
            state = _apply(state, answer, now)
        elif answer.get("code") in _ENDING_CODES:
            state["status"] = str(answer.get("code"))
            state["reason"] = str(answer.get("message") or "The licence is no longer active.")
            state["validated_at"] = now
            _LOG.info("Licence %s: %s", mask(state["key"]), state["status"])
        else:
            if force:
                raise _refusal(answer)
            return state
        _save_state(state)
        return state


def refresh_quietly() -> None:
    """The daily check, for callers that only want it done: never raises."""
    try:
        refresh()
    except Exception:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


def deactivate() -> None:
    """Remove the licence from this computer and free its place at the relay.
    The local file is removed even when the relay cannot be reached."""
    with _LOCK:
        state = load_state()
        if not state:
            return
        try:
            _post("/v1/deactivate", {"key": state["key"],
                                     "instance_id": state.get("instance_id", "")})
        except LicenceError:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        finally:
            _forget_state()


def model_download(model_id: str) -> dict:
    """{"url", "sha256", "size"} of a model this licence covers. The address
    is short-lived: ask for it just before downloading."""
    state = load_state()
    if not state:
        raise LicenceError("There is no licence on this computer.", "no_licence")
    answer = _post("/v1/download", {"key": state["key"],
                                    "instance_id": state.get("instance_id", ""),
                                    "model": str(model_id)})
    if not answer.get("ok") or not answer.get("url"):
        raise _refusal(answer)
    return answer


def covered_names() -> List[str]:
    """Display names of the classifiers the stored key covers; one whose model
    is not in this version of the plugin says so."""
    from ..core.registry import CLASSIFIERS
    covered = set(load_state().get("entitlements") or [])
    names = []
    for classifier in CLASSIFIERS:
        if classifier.id in covered:
            names.append(classifier.display_name if classifier.engines else
                         f"{classifier.display_name} (its model arrives with a coming version)")
    return names
