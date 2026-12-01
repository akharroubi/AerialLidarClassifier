"""Model weight discovery, download, import and cache management.

One ``ModelManager`` per model (``core.registry.ModelSpec``). Weights live
under the QGIS user profile, ``AerialLidarClassifier/models/<model id>/``.
Downloads are atomic (write to a temporary file, then rename) so a failure
never leaves truncated weights on disk, every candidate URL is tried in
order, and the SHA-256 declared in the registry is verified before the
file is accepted. ``import_file`` does the same for a file the user
already has (an offline machine, or a release that is not published yet).
"""

import hashlib
import re
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Iterable, Optional

from qgis.core import (
    QgsApplication,
    QgsBlockingNetworkRequest,
    QgsFeedback,
    QgsSettings,
)
from qgis.PyQt.QtCore import QUrl
from qgis.PyQt.QtNetwork import QNetworkRequest

from ..config import SETTINGS_PREFIX
from ..core.registry import ModelSpec, get_model
from .compat import scoped_enum
from .logger import log_error, log_info, log_warning
from .weights import is_verified
import logging

_LOG = logging.getLogger(__name__)


_CHUNK = 1024 * 256


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(str(path), "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


class ModelManager:
    """Manage the weights of one model."""

    PLUGIN_FOLDER_NAME = "AerialLidarClassifier"

    def __init__(self, spec: ModelSpec):
        self.spec = spec

    @classmethod
    def for_id(cls, model_id: str) -> "ModelManager":
        return cls(get_model(model_id))

    # ------------------------------------------------------------------
    # Paths and availability
    # ------------------------------------------------------------------

    @staticmethod
    def models_root() -> Path:
        profile_dir = Path(QgsApplication.qgisSettingsDirPath())
        root = profile_dir / ModelManager.PLUGIN_FOLDER_NAME / "models"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def model_dir(self) -> Path:
        directory = self.models_root() / self.spec.id
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def _cache_path(self) -> Path:
        return self.model_dir() / self.spec.weights_filename

    def get_model_path(self) -> Path:
        path = self._cache_path()
        if not path.exists():
            # v1.0 kept the single model directly under models/; adopt it.
            legacy = self.models_root() / self.spec.weights_filename
            if legacy.exists() and is_verified(legacy, self.spec.weights_sha256):
                try:
                    legacy.replace(path)
                    log_info(f"Moved {legacy.name} into models/{self.spec.id}/")
                except OSError as exc:
                    log_warning(f"Could not move legacy model file: {exc}")
                    return legacy
        return path

    def get_config_path(self) -> Path:
        """The bundled model-configuration file."""
        return self.spec.config_path

    def is_model_available(self) -> bool:
        return self.get_config_path().exists() and is_verified(self.get_model_path(), self.spec.weights_sha256)

    def get_model_size_mb(self) -> float:
        path = self.get_model_path()
        if path.exists():
            return path.stat().st_size / 1e6
        return 0.0

    # ------------------------------------------------------------------
    # URL handling
    # ------------------------------------------------------------------

    def _url_setting_key(self) -> str:
        return f"{SETTINGS_PREFIX}/model_url/{self.spec.id}"

    def get_model_url(self) -> str:
        """Primary URL: a user override (QgsSettings) or the registry's first."""
        s = QgsSettings()
        default = self.spec.weights_urls[0] if self.spec.weights_urls else ""
        return s.value(self._url_setting_key(), default)

    def set_model_url(self, url: str) -> None:
        QgsSettings().setValue(self._url_setting_key(), url)

    def _licensed_source(self) -> bool:
        """True when this model comes through the licence service and there is
        a licence on this computer to ask it with."""
        if not getattr(self.spec, "licensed", False):
            return False
        try:
            from ..core import licence_config
            from . import licence
            return licence_config.available() and bool(licence.load_state())
        except Exception:
            return False

    def get_candidate_urls(self, override: Optional[str] = None) -> list:
        """Ordered URLs to try: the override, else the setting then the registry."""
        seen: set = set()
        ordered: list = []
        candidates: Iterable[str] = (
            [override] if override else
            [self.get_model_url(), *self.spec.weights_urls]
        )
        for url in candidates:
            if not url:
                continue
            url = url.strip()
            if url and url not in seen:
                seen.add(url)
                ordered.append(url)
        return ordered

    # ------------------------------------------------------------------
    # Download / import
    # ------------------------------------------------------------------

    def _verify_and_promote(self, tmp_path: Path, origin: str):
        """SHA-256 check then atomic rename onto the final path."""
        expected = (self.spec.weights_sha256 or "").lower().strip()
        if not expected:
            return False, "No released SHA-256 configured for this model."
        if expected:
            got = _sha256_of(tmp_path)
            if got != expected:
                try:
                    tmp_path.unlink()
                except OSError:
                    _LOG.debug("Ignored non-fatal error", exc_info=True)
                return False, (
                    f"SHA-256 mismatch for {origin} (expected "
                    f"{expected[:12]}..., got {got[:12]}...). The file is "
                    "not the released model; it was discarded."
                )
            log_info(f"{self.spec.short_name}: SHA-256 verified.")
        final_path = self._cache_path()
        try:
            tmp_path.replace(final_path)
        except OSError as exc:
            tmp_path.unlink(missing_ok=True)
            try:
                in_place = final_path.exists() and _sha256_of(final_path) == expected
            except OSError:
                in_place = False
            if in_place:
                # Another run (or another QGIS window) put the same verified
                # file in place meanwhile: the model is there, nothing failed.
                log_info(f"{self.spec.short_name}: weights already in place and verified.")
                return True, ""
            return False, f"Cannot replace the model file; the previous weights were retained: {exc}"
        size_mb = final_path.stat().st_size / 1e6
        log_info(f"{self.spec.short_name}: weights ready ({size_mb:.1f} MB) from {origin}")
        return True, ""

    def ensure_available(
        self,
        progress_callback: Callable[[int, int], None] = None,
        cancel_callback: Callable[[], bool] = None,
    ):
        """Download the weights when they are not on disk yet.

        This is what every run calls: users never have to fetch weights
        by hand. Returns ``(success, error_message)``; raises
        ``InterruptedError`` when ``cancel_callback`` asks to stop.
        """
        if self.is_model_available():
            return True, ""
        if not self.get_candidate_urls() and not self._licensed_source():
            return False, (
                f"The {self.spec.display_name} weights are missing or failed "
                "their SHA-256 check, and no download URL is configured. "
                f"Import {self.spec.weights_filename} with the folder icon "
                "next to the model selector."
            )
        log_info(
            f"{self.spec.display_name}: weights not found locally; "
            f"downloading them now (about {self.spec.weights_size_mb:.0f} MB, "
            "once)."
        )
        ok, msg = self.download_model(
            progress_callback=progress_callback,
            cancel_callback=cancel_callback,
        )
        if cancel_callback is not None and cancel_callback():
            raise InterruptedError("Weights download cancelled.")
        if not ok:
            if msg.startswith(("Cannot replace the model file", "Cannot write the model file")):
                # The file could not be written or put in place: a folder or
                # disk problem, not a network one.
                advice = (
                    f"Check that {self.model_dir()} is writable, that the disk has about "
                    f"{2 * self.spec.weights_size_mb:.0f} MB free and, on "
                    "Windows, that its full path stays under 260 characters."
                )
            elif getattr(self.spec, "licensed", False) and not self.spec.weights_urls:
                # A members' model: it comes through the licence service only.
                advice = (
                    "Check the internet connection or the proxy in Settings > "
                    "Options > Network, then run again: the download goes on by "
                    "itself. The model needs the internet once, at its first run."
                )
            else:
                advice = (
                    "Check the internet connection or the proxy in Settings > "
                    "Options > Network, then run again. On an offline "
                    "machine, import the weights file with the folder icon "
                    "next to the model selector."
                )
            return False, (
                f"Could not get the {self.spec.display_name} weights: "
                f"{msg.rstrip('.')}. {advice}"
            )
        return True, ""

    def download_model(
        self,
        url: Optional[str] = None,
        progress_callback: Callable[[int, int], None] = None,
        cancel_callback: Callable[[], bool] = None,
    ):
        """Download the weights, trying every candidate URL in turn.

        Uses :class:`QgsBlockingNetworkRequest` so the request honours the
        user's QGIS proxy / authentication / certificate settings.
        Returns ``(success, error_message)``.
        """
        urls = self.get_candidate_urls(url)
        relay_error = ""
        if not url and self._licensed_source():
            # A members' model: it comes through the licence service, for
            # this computer's key. That source is tried first.
            ok, relay_error = self._download_from_licence_service(progress_callback, cancel_callback)
            if ok:
                return True, ""
            if cancel_callback is not None and cancel_callback():
                return False, "Download cancelled."
            log_warning(f"{self.spec.short_name}: not received through the licence service "
                        f"({relay_error}).")
        if not urls:
            return False, relay_error or "No model URL configured."

        final_path = self._cache_path()
        fd, name = tempfile.mkstemp(prefix="weights-", suffix=".part", dir=str(final_path.parent))
        import os
        os.close(fd)
        tmp_path = Path(name)

        last_error = ""
        try:
            for idx, current_url in enumerate(urls, start=1):
                if cancel_callback is not None and cancel_callback():
                    return False, "Download cancelled."
                # The address may carry a download token: it is not logged.
                log_info(
                    f"Downloading {self.spec.short_name} weights, candidate "
                    f"{idx}/{len(urls)}: {current_url.split('?')[0]}"
                )
                ok, msg = self._download_one(
                    current_url, tmp_path, progress_callback, cancel_callback)
                if not ok:
                    last_error = msg
                    log_warning(f"Candidate {idx} failed: {msg}")
                    continue
                ok, msg = self._verify_and_promote(tmp_path, current_url.split("?")[0])
                if ok:
                    return True, ""
                last_error = msg
                log_warning(f"Candidate {idx}: {msg}")
        finally:
            tmp_path.unlink(missing_ok=True)

        # For a members' model the answer of the licence service says more
        # than the failure of the other addresses.
        return False, relay_error or last_error or "All download URLs failed."

    # ------------------------------------------------------------------
    # Members' models: through the licence service, in parts
    # ------------------------------------------------------------------

    # A model is fetched in parts of this size. A part that fails is asked
    # again from the byte where the file stopped, so a connection that drops
    # does not start a 170 MB download over, and the download address (valid
    # a few minutes) is renewed by itself when it ends.
    PART_BYTES = 16 * 1024 * 1024
    PART_TRIES = 4                    # failures in a row before giving up
    PART_WAITS_S = (1.0, 3.0, 6.0)    # pause before the 2nd, 3rd and 4th try

    def _download_from_licence_service(self, progress_callback=None, cancel_callback=None):
        """Fetch this members' model through the licence service, verify it
        and put it in place. Returns ``(success, message)``."""
        import os
        final_path = self._cache_path()
        self._clear_old_parts(final_path.parent)
        try:
            fd, name = tempfile.mkstemp(prefix="weights-", suffix=".part", dir=str(final_path.parent))
            os.close(fd)
        except OSError as exc:
            return False, f"Cannot write the model file in {final_path.parent} ({exc})"
        tmp_path = Path(name)
        try:
            log_info(f"Downloading {self.spec.short_name} weights through the licence service.")
            try:
                ok, message = self._fetch_in_parts(tmp_path, progress_callback, cancel_callback)
            except OSError as exc:
                # A full disk, a folder that cannot be written: said plainly.
                return False, f"Cannot write the model file in {final_path.parent} ({exc})"
            if not ok:
                return False, message
            return self._verify_and_promote(tmp_path, "the licence service")
        finally:
            tmp_path.unlink(missing_ok=True)

    @staticmethod
    def _clear_old_parts(folder: Path) -> None:
        """Remove the partial downloads a QGIS that was killed left behind
        (older than a day; a download under way in another window is younger)."""
        import time
        try:
            leftovers = list(folder.glob("weights-*.part"))
        except OSError:
            return
        for leftover in leftovers:
            try:
                if time.time() - leftover.stat().st_mtime > 86400:
                    leftover.unlink()
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)

    @staticmethod
    def _without_token(text) -> str:
        """An error text without the download token an address may carry."""
        return re.sub(r"token=[^&\s\"'<>)]+", "token=...", str(text))

    def _fetch_in_parts(self, tmp_path: Path, progress_callback=None, cancel_callback=None):
        """Write the model to ``tmp_path``, part by part. ``(success, message)``."""
        import time

        from . import licence

        def cancelled() -> bool:
            return cancel_callback is not None and cancel_callback()

        def address():
            # The version this plugin carries, named by its SHA-256.
            return licence.model_download(self.spec.id, self.spec.weights_sha256)

        def busy(error) -> bool:
            """No answer, or a service that says "not just now": worth asking again."""
            return isinstance(error, licence.LicenceUnreachable) or getattr(error, "code", "") in (
                "upstream_unavailable", "not_configured")

        def patient_address():
            """``(grant, "")``, asking again a few times while the service is
            only busy or out of reach; ``(None, message)`` when it refuses or
            stays silent."""
            for attempt in range(self.PART_TRIES):
                try:
                    return address(), ""
                except licence.LicenceError as error:
                    if not busy(error) or attempt == self.PART_TRIES - 1:
                        return None, str(error)
                    wait_until = time.monotonic() + self.PART_WAITS_S[
                        min(attempt, len(self.PART_WAITS_S) - 1)]
                    while time.monotonic() < wait_until:
                        if cancelled():
                            return None, "Download cancelled."
                        time.sleep(0.1)
            return None, "the licence service did not answer"

        grant, message = patient_address()
        if grant is None:
            return False, message
        total = int(grant.get("size") or 0) or None
        offset = 0
        failures = 0
        last = ""
        plain = False
        # Bounds the work whatever the network does (parts cut short, addresses renewed).
        budget = 6 * ((total or self.PART_BYTES) // self.PART_BYTES + 1) + 40
        with open(str(tmp_path), "wb") as handle:
            while total is None or offset < total:
                if cancelled():
                    return False, "Download cancelled."
                budget -= 1
                if budget < 0:
                    return False, f"the download kept being interrupted ({last or 'no detail'})"

                def on_bytes(received, start=offset):
                    if progress_callback and received >= 0:
                        progress_callback(int(start + received), int(total or 0))

                kind, data, whole, detail = self._get_part(
                    grant["url"], offset, self.PART_BYTES, on_bytes, cancel_callback)
                if kind == "cancelled":
                    return False, "Download cancelled."
                if kind == "norange":
                    # Something on the way (a proxy) does not pass part
                    # requests: the file is fetched in one piece instead.
                    plain = True
                    break
                if kind == "whole":            # the server sent the whole file at once
                    handle.seek(0)
                    handle.truncate()
                    handle.write(data)
                    offset = total = len(data)
                    break
                if kind == "part" and data:
                    handle.write(data)
                    offset += len(data)
                    total = whole or total
                    if not detail:             # a complete part: the line is fine again
                        failures = 0
                        continue
                if kind == "expired":          # the address ended: a new one, not a failure
                    grant, message = patient_address()
                    if grant is None:
                        return False, message
                    continue
                # A part that failed or came short: wait a little, then go on
                # from the byte where the file stopped, with a new address.
                failures += 1
                last = self._without_token(detail or "no data received")
                if failures >= self.PART_TRIES:
                    done = f"{offset / 1e6:.0f} MB" + (f" of {total / 1e6:.0f} MB" if total else "")
                    return False, (f"the download stopped at {done} after {failures} tries "
                                   f"({last})")
                log_warning(f"{self.spec.short_name}: download interrupted at "
                            f"{offset / 1e6:.0f} MB ({last}); trying again.")
                wait_until = time.monotonic() + self.PART_WAITS_S[
                    min(failures, len(self.PART_WAITS_S)) - 1]
                while time.monotonic() < wait_until:
                    if cancelled():
                        return False, "Download cancelled."
                    time.sleep(0.1)
                try:
                    grant = address()
                except licence.LicenceError as exc:
                    if not busy(exc):
                        return False, str(exc)
                    last = str(exc)            # counted with the next part's failure
        if plain:
            log_info(f"{self.spec.short_name}: part requests are not passed on this network; "
                     "downloading in one piece.")
            grant, message = patient_address()
            if grant is None:
                return False, message
            ok, message = self._download_one(grant["url"], tmp_path, progress_callback, cancel_callback)
            return ok, self._without_token(message)
        if progress_callback and total:
            progress_callback(int(total), int(total))
        return True, ""

    @staticmethod
    def _get_part(url: str, start: int, length: int, on_bytes=None, cancel_callback=None):
        """One part of a file, ``length`` bytes from ``start``.

        Returns ``(kind, data, whole size or None, detail)``: ``"part"``
        (``detail`` is not empty when the part came short), ``"whole"``
        (the server sent the entire file), ``"norange"`` (part requests
        are not honoured on this network), ``"expired"`` (the download
        address is no longer valid), ``"cancelled"`` or ``"failed"``.
        """
        import json
        import re

        request = None
        handler = None
        active = True
        try:
            network = QNetworkRequest(QUrl(url))
            network.setRawHeader(b"Range", f"bytes={start}-{start + length - 1}".encode("ascii"))
            request = QgsBlockingNetworkRequest()
            feedback = QgsFeedback()

            def handler(received, _total):
                if not active:
                    return
                if cancel_callback is not None and cancel_callback():
                    feedback.cancel()
                if on_bytes is not None:
                    on_bytes(received)

            try:
                request.downloadProgress.connect(handler)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            # forceRefresh: a part never comes from, or goes to, the network cache.
            err = request.get(network, True, feedback)
            if feedback.isCanceled():
                return "cancelled", b"", None, ""
            reply = request.reply()
            data = bytes(reply.content())
            status = reply.attribute(scoped_enum(QNetworkRequest, "Attribute", "HttpStatusCodeAttribute"))
            try:
                status = int(status)
            except (TypeError, ValueError):
                status = 0
            failed = err != scoped_enum(QgsBlockingNetworkRequest, "ErrorCode", "NoError")
            problem = (request.errorMessage() or f"HTTP {status}") if failed else ""
            if status == 206:
                header = bytes(reply.rawHeader(b"Content-Range")).decode("ascii", "replace")
                match = re.match(r"\s*bytes\s+(\d+)-(\d+)/(\d+)", header)
                if match and int(match.group(1)) == start:
                    expected = int(match.group(2)) - start + 1
                    if len(data) == expected and not failed:
                        return "part", data, int(match.group(3)), ""
                    if 0 < len(data) < expected:
                        # Cut short: what arrived is kept, the rest is asked again.
                        return "part", data, int(match.group(3)), problem or "the part came short"
                return "failed", b"", None, problem or "unexpected answer to a part request"
            if status == 200:
                # The whole file instead of the part asked for.
                if not failed and data and start == 0:
                    return "whole", data, len(data), ""
                return "norange", b"", None, problem
            if status == 403:
                try:
                    code = json.loads(data.decode("utf-8")).get("code")
                except (ValueError, AttributeError):
                    code = ""
                if code == "bad_token":
                    return "expired", b"", None, ""
            return "failed", b"", None, problem or f"HTTP {status}"
        except Exception as exc:  # pragma: no cover - surfaced to user
            log_error(f"Unexpected error downloading a model part: {exc}")
            return "failed", b"", None, f"Error: {exc}"
        finally:
            active = False
            if request is not None and handler is not None:
                try:
                    request.downloadProgress.disconnect(handler)
                except (TypeError, RuntimeError):
                    _LOG.debug("Download progress signal already disconnected", exc_info=True)

    @staticmethod
    def _download_one(
        url: str,
        tmp_path: Path,
        progress_callback: Callable[[int, int], None] = None,
        cancel_callback: Callable[[], bool] = None,
    ):
        """Download a single URL to ``tmp_path`` via the QGIS network stack."""
        request = None
        on_progress = None
        download_active = True
        try:
            request = QgsBlockingNetworkRequest()
            feedback = QgsFeedback()

            def on_progress(received, total):
                # The blocking request can leave queued progress events behind.
                # Processing may destroy its feedback before Qt delivers them.
                if not download_active:
                    return
                # Also the place where a cancel request aborts the transfer.
                if cancel_callback is not None and cancel_callback():
                    feedback.cancel()
                if progress_callback and received >= 0:
                    progress_callback(int(received), int(total))

            try:
                request.downloadProgress.connect(on_progress)
            except Exception:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
            err = request.get(QNetworkRequest(QUrl(url)), False, feedback)
            if feedback.isCanceled():
                return False, "Download cancelled."
            if err != scoped_enum(QgsBlockingNetworkRequest, "ErrorCode", "NoError"):
                return False, "Network error: " + ModelManager._without_token(request.errorMessage() or err)

            reply = request.reply()
            content = reply.content()
            total = len(content)
            if total == 0:
                return False, "Downloaded file is empty"
            if progress_callback:
                progress_callback(total, total)

            with open(str(tmp_path), "wb") as fh:
                fh.write(content.data())

            if not tmp_path.exists() or tmp_path.stat().st_size == 0:
                return False, "Downloaded file is empty"
            return True, ""

        except Exception as exc:  # pragma: no cover - surfaced to user
            # The address may carry a download token: neither it nor the token is logged.
            log_error(f"Unexpected error downloading {str(url).split('?')[0]}: "
                      f"{ModelManager._without_token(exc)}")
            return False, f"Error: {ModelManager._without_token(exc)}"
        finally:
            # Disconnect prevents new deliveries; the guard also covers events
            # which Qt queued before the disconnect. Do not retain caller-owned
            # Processing feedback beyond this download's lifetime.
            download_active = False
            if request is not None and on_progress is not None:
                try:
                    request.downloadProgress.disconnect(on_progress)
                except (TypeError, RuntimeError):
                    _LOG.debug("Download progress signal already disconnected", exc_info=True)

    def import_file(self, source):
        """Adopt a weights file the user already has (copied, then verified)."""
        source = Path(source)
        if not source.is_file():
            return False, f"File not found: {source}"
        final_path = self._cache_path()
        fd, name = tempfile.mkstemp(prefix="weights-", suffix=".part", dir=str(final_path.parent))
        import os
        os.close(fd)
        tmp_path = Path(name)
        try:
            shutil.copyfile(str(source), str(tmp_path))
        except OSError as exc:
            tmp_path.unlink(missing_ok=True)
            return False, f"Could not copy the file: {exc}"
        return self._verify_and_promote(tmp_path, source.name)

    def delete_model(self) -> None:
        path = self._cache_path()
        if path.exists():
            path.unlink()
            log_info(f"{self.spec.short_name}: weights deleted from cache.")
