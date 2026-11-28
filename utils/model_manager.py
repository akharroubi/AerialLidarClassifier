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
            if msg.startswith("Cannot replace the model file"):
                # Downloaded and verified, but the file could not be put in
                # place: a folder problem, not a network one.
                advice = (
                    f"Check that {self.model_dir()} is writable and, on "
                    "Windows, that its full path stays under 260 characters."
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
            # A members' model: the licence service gives a short-lived
            # address for this computer's key. It is tried first.
            try:
                from . import licence
                urls.insert(0, licence.model_download(self.spec.id)["url"])
            except Exception as exc:
                relay_error = str(exc)
                log_warning(f"{self.spec.short_name}: the licence service gave no download "
                            f"address ({exc}).")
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

        return False, last_error or "All download URLs failed."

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
                return False, f"Network error: {request.errorMessage() or err}"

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
            log_error(f"Unexpected error downloading {url}: {exc}")
            return False, f"Error: {exc}"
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
