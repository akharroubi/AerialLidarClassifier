"""Model weight discovery, download, import and cache management.

One ``ModelManager`` per model (``core.registry.ModelSpec``). Weights live
under the QGIS user profile, ``AerialLidarClassifier/models/<model id>/``.
Downloads are atomic (write to a temporary file, then rename) so a failure
never leaves truncated weights in place of the model, every candidate URL
is tried in order, and the SHA-256 declared in the registry is verified
before the file is accepted. ``import_file`` does the same for a file the
user already has (an offline machine, or a release that is not published
yet). A members' model download is written part by part into a file of its
own (``weights-<sha>.resume``), each part put on disk as soon as it is
received, so the next run goes on from it however the previous one ended:
an error, a cancel, QGIS closed, or QGIS killed.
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
from ..core.registry import ModelSpec, classifier_for_model, get_model, model_locked
from .compat import scoped_enum
from .logger import log_error, log_info, log_warning
from .neutral import neutral_text, os_reason, source_label
from .weights import is_verified
import logging

_LOG = logging.getLogger(__name__)


_CHUNK = 1024 * 256


def _source_label(url: str) -> str:
    """Where a download comes from, for the log (``neutral.source_label``):
    its host and, for a GitHub release, its tag. It only words a message: an
    address it cannot read is still tried by the download."""
    return source_label(url)


# How a message names the folder of the weights: the folder of one model is
# named after its internal id, the folder that holds them all is not.
_MODELS_FOLDER = "the models folder of the plugin"
# Where a weights file is imported: the button as the user sees it.
_IMPORT_BUTTON = ("the folder icon at the top right of the classifier's panel, beside the name "
                  "of the classifier")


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
                    log_info(f"{self.spec.short_name}: the weights kept by an earlier version "
                             "were moved to the folder of this model.")
                except OSError as exc:
                    log_warning(f"{self.spec.short_name}: the weights kept by an earlier "
                                "version could not be moved to the folder of this model "
                                f"({os_reason(exc)}); they are used where they are.")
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
                    f"SHA-256 mismatch for the file from {origin} (expected "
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
            return False, ("Cannot replace the model file; the previous weights were retained: "
                           f"{os_reason(exc)}")
        size_mb = final_path.stat().st_size / 1e6
        log_info(f"{self.spec.short_name}: weights ready ({size_mb:.1f} MB) from {origin}")
        # A download of the same weights stopped earlier is no longer needed.
        try:
            self._resume_path().unlink(missing_ok=True)
        except OSError:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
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
                f"The {self.spec.short_name} weights are missing or failed "
                "their SHA-256 check, and no download URL is configured. "
                f"Import its weights file (.pth) with {_IMPORT_BUTTON}."
            )
        log_info(
            f"{self.spec.short_name}: weights not found locally; "
            f"downloading them now (about {self.spec.weights_size_mb:.0f} MB, "
            "once)."
        )
        ok, msg = self.download_model(
            progress_callback=progress_callback,
            cancel_callback=cancel_callback,
        )
        if cancel_callback is not None and cancel_callback():
            raise InterruptedError("Weights download cancelled.")
        if not ok and getattr(self.spec, "licensed", False) and self._not_recorded(msg):
            # The licence service said the key ended, and this computer could
            # not write it to its licence file: the message says so and names
            # the folder. Advice about the network or about importing the
            # model would point the wrong way.
            return False, f"Could not get the {self.spec.short_name} weights: {msg}"
        if not ok and getattr(self.spec, "licensed", False) and model_locked(self.spec.id):
            # The licence service said the key ended (a refund, a withdrawn
            # licence, a key replaced in the store): the key ended here too and
            # the classifier is locked. Its message says why; no advice about
            # the network or about importing the model, which cannot help.
            name = classifier_for_model(self.spec.id).display_name
            return False, (f"{msg.rstrip('.')}. The {name} is locked again on this computer.")
        if not ok:
            if msg.startswith(("Cannot replace the model file", "Cannot write the model file")):
                # The file could not be written or put in place: a folder or
                # disk problem, not a network one.
                advice = (
                    f"Check that {_MODELS_FOLDER} is writable ({self.models_root()}), "
                    "that the disk has about "
                    f"{2 * self.spec.weights_size_mb:.0f} MB free and, on "
                    "Windows, that its full path stays under 260 characters."
                )
            elif msg.startswith("SHA-256 mismatch"):
                # The whole file arrived but is not the released one, and it was
                # removed: nothing is kept, the next run starts from its first byte.
                if getattr(self.spec, "licensed", False) and not self.spec.weights_urls:
                    elsewhere = (
                        "If the model already runs in another QGIS profile or QGIS version "
                        f"on this computer, import its weights file with {_IMPORT_BUTTON}: "
                        "the .pth file of this model in the "
                        "AerialLidarClassifier/models folder of that profile (another "
                        "file is refused)."
                    )
                else:
                    elsewhere = ("On an offline machine, import the weights file with "
                                 f"{_IMPORT_BUTTON}.")
                advice = (
                    "The next run downloads the whole file again from the beginning. "
                    "If this happens again, a proxy, a "
                    "firewall or an antivirus may be changing the file on its way; check "
                    "the proxy in Settings > Options > Network. " + elsewhere
                )
            elif getattr(self.spec, "licensed", False) and not self.spec.weights_urls:
                # A members' model: it comes through the licence service only.
                # The weights are kept per QGIS profile, so a second profile or
                # another QGIS version asks for them again unless they are imported.
                check = ("Run again" if "Check the internet connection" in msg else
                         "Check the internet connection or the proxy in Settings > "
                         "Options > Network, then run again")
                advice = (
                    f"{check}: the download goes on by "
                    "itself from the part already received. The model needs the "
                    "internet once per QGIS profile, at its first run there. If it "
                    "already runs in another QGIS profile or QGIS version on this "
                    f"computer, import its weights file with {_IMPORT_BUTTON}: "
                    "the .pth file of this model in the "
                    "AerialLidarClassifier/models folder of that profile (another file "
                    "is refused)."
                )
            else:
                advice = (
                    "Check the internet connection or the proxy in Settings > "
                    "Options > Network, then run again. On an offline "
                    f"machine, import the weights file with {_IMPORT_BUTTON}."
                )
            return False, (
                f"Could not get the {self.spec.short_name} weights: "
                f"{msg.rstrip('.')}. {advice}"
            )
        return True, ""

    @staticmethod
    def _not_recorded(message: str) -> bool:
        """Does ``message`` say that a refusal of the licence service could
        not be written to the licence file of this computer?"""
        try:
            from .licence import NOT_RECORDED_TEXT
        except Exception:
            return False
        return NOT_RECORDED_TEXT in str(message)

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
        import os
        try:
            fd, name = tempfile.mkstemp(prefix="weights-", suffix=".part",
                                        dir=str(final_path.parent))
            os.close(fd)
        except OSError as exc:
            return False, f"Cannot write the model file in {_MODELS_FOLDER} ({os_reason(exc)})"
        tmp_path = Path(name)

        last_error = ""
        try:
            for idx, current_url in enumerate(urls, start=1):
                if cancel_callback is not None and cancel_callback():
                    return False, "Download cancelled."
                # The address may carry a download token: it is not logged.
                log_info(
                    f"Downloading the {self.spec.short_name} weights, source "
                    f"{idx} of {len(urls)}: {_source_label(current_url)}"
                )
                ok, msg = self._download_one(
                    current_url, tmp_path, progress_callback, cancel_callback)
                if not ok:
                    last_error = msg
                    log_warning(f"Source {idx} failed: {msg}")
                    continue
                ok, msg = self._verify_and_promote(tmp_path, _source_label(current_url))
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
    # The download is written into ``weights-<sha>.resume`` in the model's
    # folder, named after the SHA-256 of the weights it belongs to, and each
    # part is put on disk (flushed and synced) as soon as it is received.
    # A download that stopped, in whatever way (connection lost, run
    # cancelled, QGIS closed, QGIS killed, power cut), therefore leaves the
    # parts it completed, and the next run goes on from the size of that
    # file. When the file completed from it fails the SHA-256 check, it is
    # discarded and the whole file is downloaded once more from its first
    # byte, in the same run. It is removed when the plugin carries other
    # weights (another SHA-256), and when nothing was added to it for this
    # many days.
    #
    # One run at a time writes it: the run holds a lock file next to it
    # (``weights-<sha>.resume.lock``, a lock of the operating system, gone
    # with the process that held it). A second QGIS window that downloads
    # the same weights at the same time writes a file of its own.
    RESUME_KEEP_DAYS = 30

    def _resume_path(self) -> Path:
        sha = (self.spec.weights_sha256 or "").lower().strip()[:16] or "unknown"
        # Next to the weights file, where its partial downloads are written.
        return self._cache_path().parent / f"weights-{sha}.resume"

    def _clear_stale_resumes(self) -> None:
        """Remove the stopped downloads of other weights, and old ones."""
        import time
        keep = self._resume_path()
        try:
            found = list(keep.parent.glob("weights-*.resume"))
        except OSError:
            return
        for path in found:
            try:
                age = time.time() - path.stat().st_mtime
                if path != keep or age > self.RESUME_KEEP_DAYS * 86400:
                    path.unlink()
                    log_info(f"{self.spec.short_name}: removed a stopped download that is "
                             f"no longer of use ({path.name}).")
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        try:
            # The lock files of other weights (one held by a download under
            # way cannot be removed on Windows, and is left).
            for lock in keep.parent.glob("weights-*.resume.lock"):
                if lock != self._resume_lock_path():
                    lock.unlink()
        except OSError:
            _LOG.debug("Ignored non-fatal error", exc_info=True)

    def _resume_lock_path(self) -> Path:
        resume = self._resume_path()
        return resume.with_name(resume.name + ".lock")

    def _hold_resume(self):
        """Take, for this run, the right to write ``weights-<sha>.resume``.
        Returns ``(lock, locks_work)``: ``lock`` is to be given to
        ``_release_resume``, and is None when another QGIS window (or
        another task of this one) is downloading the same weights just now,
        or when the folder has no file locks (``locks_work`` False)."""
        from .licence import NoFileLocks, hold_file_lock
        try:
            return hold_file_lock(self._resume_lock_path(), 0.0), True
        except NoFileLocks:
            return None, False
        except OSError:
            # The lock file cannot be made: the download says the same of its own file.
            _LOG.debug("Could not make the lock file of the download", exc_info=True)
            return None, False

    def _release_resume(self, lock, tidy: bool = True) -> None:
        """Give the lock back and remove its file. Removed while still held
        where the system allows it (a process that opened it meanwhile sees
        that it is gone and makes a new one); on Windows after it is closed,
        where a file another process has open cannot be removed."""
        import os
        from .licence import release_file_lock
        path = self._resume_lock_path()

        def remove():
            try:
                path.unlink()
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        if tidy and os.name != "nt":
            remove()
        release_file_lock(lock)
        if tidy and os.name == "nt":
            remove()

    def _keep_for_resume(self, tmp_path: Path) -> None:
        """Keep what ``tmp_path`` received for the next run, or remove it."""
        import os
        try:
            size = tmp_path.stat().st_size if tmp_path.exists() else 0
        except OSError:
            size = 0
        if size <= 0:
            tmp_path.unlink(missing_ok=True)
            return
        resume = self._resume_path()
        try:
            # Two QGIS windows may have downloaded at once: the longer part stays.
            if resume.exists() and resume.stat().st_size >= size:
                tmp_path.unlink(missing_ok=True)
                return
            os.replace(str(tmp_path), str(resume))
            log_info(f"{self.spec.short_name}: {size / 1e6:.0f} MB received are kept; the next "
                     "run goes on from there.")
        except OSError:
            _LOG.debug("Could not keep the partial download", exc_info=True)
            tmp_path.unlink(missing_ok=True)

    def _download_from_licence_service(self, progress_callback=None, cancel_callback=None):
        """Fetch this members' model through the licence service, verify it
        and put it in place. Returns ``(success, message)``.

        The model is written into ``weights-<sha>.resume``, held by this run
        (``_hold_resume``), from the size that file already has: what an
        earlier run received is taken back, and what this run receives stays
        there when it stops before the end, however it stops. When another
        QGIS window holds that file, this run writes a file of its own."""
        import os
        final_path = self._cache_path()
        self._clear_old_parts(final_path.parent)
        self._clear_stale_resumes()
        resume = self._resume_path()
        lock, locks_work = self._hold_resume()
        direct = lock is not None
        resume_from = 0
        if direct:
            tmp_path = resume
            try:
                resume_from = resume.stat().st_size
            except OSError:
                resume_from = 0
        else:
            try:
                fd, name = tempfile.mkstemp(prefix="weights-", suffix=".part",
                                            dir=str(final_path.parent))
                os.close(fd)
            except OSError as exc:
                return False, (f"Cannot write the model file in {_MODELS_FOLDER} "
                               f"({os_reason(exc)})")
            tmp_path = Path(name)
            if not locks_work:
                # A folder without file locks: the stopped download is taken by
                # a rename, which is atomic, so two windows never take the same.
                try:
                    os.replace(str(resume), str(tmp_path))
                    resume_from = tmp_path.stat().st_size
                except FileNotFoundError:
                    pass
                except OSError:
                    _LOG.debug("Could not take back the partial download", exc_info=True)
        try:
            if resume_from:
                log_info(f"Downloading {self.spec.short_name} weights through the licence service, "
                         f"going on from {resume_from / 1e6:.0f} MB received earlier.")
            else:
                log_info(f"Downloading {self.spec.short_name} weights through the licence service.")
            while True:
                fetched = {}
                try:
                    ok, message = self._fetch_in_parts(tmp_path, progress_callback, cancel_callback,
                                                       resume_from=resume_from, fetched=fetched)
                except OSError as exc:
                    # A full disk, a folder that cannot be written: said plainly.
                    return False, (f"Cannot write the model file in {_MODELS_FOLDER} "
                                   f"({os_reason(exc)})")
                if not ok:
                    return False, message
                # A SHA-256 mismatch removes tmp_path.
                ok, message = self._verify_and_promote(tmp_path, "the licence service")
                mismatch = not ok and message.startswith("SHA-256 mismatch")
                if not (mismatch and fetched.get("kept_bytes")):
                    return ok, message
                # The file was completed from a part kept by an earlier run, and
                # that part may be what was wrong: the whole file is downloaded
                # once more, from its first byte, in this same run.
                log_warning(f"{self.spec.short_name}: the file completed from the part kept "
                            "from an earlier run failed the SHA-256 check. That part was "
                            "discarded; downloading the whole file again from the beginning.")
                resume_from = 0
        finally:
            if direct:
                self._say_kept(tmp_path)
                self._release_resume(lock)
            elif locks_work:
                # Another window was writing the stopped download when this
                # run began: what this run received replaces it only when that
                # window is done and this part is the longer one.
                lock, _works = self._hold_resume()
                if lock is not None:
                    self._keep_for_resume(tmp_path)
                    self._release_resume(lock)
                else:
                    tmp_path.unlink(missing_ok=True)
            else:
                self._keep_for_resume(tmp_path)

    def _say_kept(self, path: Path) -> None:
        """After a run that wrote ``weights-<sha>.resume`` itself: an empty
        file is removed, a part received is said to be kept."""
        try:
            size = path.stat().st_size if path.exists() else 0
            if size <= 0:
                path.unlink(missing_ok=True)
            else:
                log_info(f"{self.spec.short_name}: {size / 1e6:.0f} MB received are kept; the next "
                         "run goes on from there.")
        except OSError:
            _LOG.debug("Ignored non-fatal error", exc_info=True)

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
        """An error text without the download token an address may carry,
        and without the address of a model or its file name (QGIS quotes the
        whole address in its network errors): see ``neutral_text``."""
        return neutral_text(re.sub(r"token=[^&\s\"'<>)]+", "token=...", str(text)))

    def _fetch_in_parts(self, tmp_path: Path, progress_callback=None, cancel_callback=None,
                        resume_from: int = 0, fetched: Optional[dict] = None):
        """Write the model to ``tmp_path``, part by part. ``(success, message)``.

        ``resume_from``: the bytes ``tmp_path`` already holds from a run that
        stopped; the download goes on after them. ``fetched`` (a dict), when
        given, receives ``kept_bytes``: how many of those bytes the finished
        file still starts with (0 when they were not used or were replaced
        by a download of the whole file)."""
        if fetched is None:
            fetched = {}
        fetched["kept_bytes"] = 0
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
        offset = max(0, int(resume_from or 0))
        if offset and (total is None or offset > total):
            # The size of the file is not known, or what was kept is longer
            # than it: the kept bytes cannot be trusted as its beginning.
            offset = 0
        fetched["kept_bytes"] = offset
        failures = 0
        last = ""
        plain = False
        # Bounds the work whatever the network does (parts cut short, addresses renewed).
        budget = 6 * ((total or self.PART_BYTES) // self.PART_BYTES + 1) + 40
        import os

        def on_disk(handle):
            """A part received is on disk before the next one is asked for:
            a QGIS that is killed, or a computer that loses power, keeps it."""
            handle.flush()
            os.fsync(handle.fileno())

        try:
            handle = open(str(tmp_path), "r+b" if offset else "wb")
        except FileNotFoundError:
            # The kept part went away meanwhile: from the first byte.
            offset = fetched["kept_bytes"] = 0
            handle = open(str(tmp_path), "wb")
        with handle:
            if offset:
                handle.seek(offset)
                handle.truncate()
                if progress_callback:
                    progress_callback(int(offset), int(total or 0))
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
                    on_disk(handle)
                    offset = total = len(data)
                    fetched["kept_bytes"] = 0
                    break
                if kind == "part" and data:
                    handle.write(data)
                    on_disk(handle)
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
            fetched["kept_bytes"] = 0          # the whole file replaces what was kept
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
            problem = (ModelManager._without_token(request.errorMessage() or f"HTTP {status}")
                       if failed else "")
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
            detail = ModelManager._without_token(exc)
            log_error(f"Unexpected error downloading a model part: {detail}")
            return "failed", b"", None, f"Error: {detail}"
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
            # The address may carry a download token and names the file:
            # the log says where the download came from, not its address.
            log_error(f"Unexpected error downloading from {source_label(url)}: "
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
        import os
        try:
            fd, name = tempfile.mkstemp(prefix="weights-", suffix=".part",
                                        dir=str(final_path.parent))
            os.close(fd)
        except OSError as exc:
            return False, f"Cannot write the model file in {_MODELS_FOLDER} ({os_reason(exc)})"
        tmp_path = Path(name)
        try:
            shutil.copyfile(str(source), str(tmp_path))
        except OSError as exc:
            tmp_path.unlink(missing_ok=True)
            return False, f"Could not copy the file: {os_reason(exc)}"
        return self._verify_and_promote(tmp_path, "the imported file")

    def delete_model(self) -> None:
        path = self._cache_path()
        if path.exists():
            path.unlink()
            log_info(f"{self.spec.short_name}: weights deleted from cache.")
