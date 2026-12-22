"""Install and locate the weights of the wood and leaf model.

The weights are one file (core/woodleaf_config.py: name, size, SHA-256).
``ensure`` returns its path in ``<plugin data>/woodleaf/``, installing it
first when it is missing or no longer the pinned file:

  1. the file is downloaded from the release (or copied from the folder
     named by ``ALC_WOODLEAF_ASSETS``) to a temporary file next to its place;
  2. its size and SHA-256 must be the pinned ones, else it is deleted and
     nothing is installed;
  3. only then does it take its name.

One installation runs at a time, also between QGIS windows; a second run
waits for it.

No QGIS imports.
"""
import hashlib
import logging
import os
import shutil
import threading
import uuid
from pathlib import Path
from typing import Callable, Optional

from ..core import woodleaf_config as config
from .window_lock import LockWaitCancelled

_LOG = logging.getLogger(__name__)
_LOCK = threading.Lock()
_LOCK_POLL_S = 0.1

NOT_PUBLISHED = (
    "The wood and leaf model is not published yet, so the tool cannot install it on this "
    "computer. Nothing was downloaded or run.")
_CANCELLED = "Cancelled: the wood and leaf model was not installed."


class WoodLeafModelUnavailable(Exception):
    """The weights cannot be made available; the message says why and what to do."""


def _credit() -> str:
    """Who made the model, their paper and where its weights come from."""
    from ..core.credits import forpt_model_credit
    return forpt_model_credit("Wood and leaf separation", converted=True)


def root_dir() -> Path:
    """Folder of the model, next to the plugin's environments."""
    from .venv_manager import CACHE_DIR
    return Path(CACHE_DIR) / "woodleaf"


def weights_path() -> Path:
    return root_dir() / config.WEIGHTS.file


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_installed() -> bool:
    """True when the pinned weights are in place, with their size and SHA-256."""
    path = weights_path()
    try:
        return (path.is_file() and path.stat().st_size == config.WEIGHTS.size
                and sha256_of(path) == config.WEIGHTS.sha256)
    except OSError:
        return False


def local_assets_folder() -> Optional[Path]:
    text = os.environ.get(config.LOCAL_ASSETS_VARIABLE, "").strip()
    return Path(text) if text else None


def source_available() -> bool:
    """True when the weights can be installed from somewhere."""
    return local_assets_folder() is not None or bool(config.RELEASE_URL)


def _download(asset, target: Path, report, cancelled) -> None:
    """``asset`` from the release into ``target`` (the plugin's downloader:
    QGIS proxy settings, resumable, cancellable)."""
    from .model_manager import ModelManager

    shown = {"percent": -25}

    def progress(received, total):
        if total > 0:
            percent = int(received * 100 / total)
            if percent >= shown["percent"] + 25:
                shown["percent"] = percent
                report(f"Downloading the {asset.label}: {percent} % of {total / 1e6:.0f} MB")

    ok, message = ModelManager._download_one(config.RELEASE_URL + asset.file, target,
                                             progress, cancelled)
    if not ok:
        if cancelled():
            raise WoodLeafModelUnavailable(_CANCELLED)
        raise WoodLeafModelUnavailable(
            f"The {asset.label} could not be downloaded ({message}). Check the internet "
            "connection and the proxy settings of QGIS (Settings > Options > Network), then "
            "run the tool again. Nothing was installed.")


def ensure(report: Callable[[str], None] = lambda _text: None,
           cancelled: Callable[[], bool] = lambda: False) -> Path:
    """The path of the verified weights, installing them first when needed.
    Raises WoodLeafModelUnavailable with the reason and the way out."""
    while not _LOCK.acquire(timeout=_LOCK_POLL_S):
        if cancelled():
            raise WoodLeafModelUnavailable("Cancelled.")
    try:
        from .window_lock import window_lock

        def no_lock(error):
            report("The plugin's folder cannot hold a lock between QGIS windows "
                   f"({type(error).__name__}): the model is installed without it.")

        with window_lock(root_dir() / "locks", "install", cancelled=cancelled,
                         on_wait=lambda: report(
                             "Another QGIS window is installing the wood and leaf model: "
                             "waiting for it."),
                         on_unavailable=no_lock, keep_file=True):
            return _ensure_locked(report, cancelled)
    except LockWaitCancelled:
        raise WoodLeafModelUnavailable("Cancelled.") from None
    finally:
        _LOCK.release()


def _ensure_locked(report, cancelled) -> Path:
    if is_installed():
        return weights_path()
    if cancelled():
        raise WoodLeafModelUnavailable(_CANCELLED)
    folder = local_assets_folder()
    if folder is None and not config.RELEASE_URL:
        raise WoodLeafModelUnavailable(NOT_PUBLISHED)
    asset = config.WEIGHTS
    source = folder / asset.file if folder is not None else None
    if source is not None and not source.is_file():
        raise WoodLeafModelUnavailable(
            f"The folder {folder} ({config.LOCAL_ASSETS_VARIABLE}) does not hold the "
            f"{asset.label} ({asset.size / 1e6:.0f} MB). Nothing was installed.")
    root = root_dir()
    try:
        root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(root).free
    except OSError as exc:
        raise WoodLeafModelUnavailable(
            f"The plugin's folder {root} cannot be written ({exc}). Nothing was "
            "installed.") from exc
    if free < 2 * asset.size:
        raise WoodLeafModelUnavailable(
            f"The disk of {root} has {free / 1e6:.0f} MB free; the {asset.label} needs "
            f"{2 * asset.size / 1e6:.0f} MB while it is installed. Free some space and run "
            "the tool again. Nothing was installed.")
    where = folder if source is not None else "the plugin's GitHub release"
    report(f"First use of the Wood and leaf separation tool: installing the {asset.label} "
           f"({asset.size / 1e6:.0f} MB, once) from {where} into {root}. "
           + _credit())
    part = root / f"{asset.file}.{uuid.uuid4().hex[:10]}.part"
    try:
        if source is not None:
            with open(source, "rb") as data, open(part, "wb") as out:
                for block in iter(lambda: data.read(8 * 1024 * 1024), b""):
                    if cancelled():
                        raise WoodLeafModelUnavailable(_CANCELLED)
                    out.write(block)
        else:
            _download(asset, part, report, cancelled)
        if cancelled():
            raise WoodLeafModelUnavailable(_CANCELLED)
        size = part.stat().st_size if part.is_file() else -1
        actual = sha256_of(part) if size >= 0 else ""
        if size != asset.size or actual != asset.sha256:
            raise WoodLeafModelUnavailable(
                f"The file received for the {asset.label} is not the expected one (size {size} "
                f"for {asset.size}, SHA-256 {actual[:16]}... for {asset.sha256[:16]}...). It "
                "was deleted and nothing was installed. Run the tool again; if this repeats, a "
                "proxy or an antivirus is altering the download.")
        os.replace(part, weights_path())
    finally:
        try:
            part.unlink()
        except OSError:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
    report(f"The {asset.label} is installed (checksum verified).")
    return weights_path()
