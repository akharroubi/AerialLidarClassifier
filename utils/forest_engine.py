"""Get and locate the forest engine, the program the Forest inventory tool runs.

The forest engine is not part of the plugin (core/forest_config.py says
which version, what its files are and why one version is pinned). ``ensure``
returns where it is installed, installing it first when needed:

  1. the user must have accepted the engine's licence (``accept_licence``
     keeps a record; nothing is downloaded before);
  2. each missing file (the engine package, the two files of the tree
     model) is fetched to a temporary file, from the folder named by
     ``ALC_FOREST_ASSETS`` when that variable is set, else with QGIS's
     network stack from the address of core/forest_config.py;
  3. its size and SHA-256 must be those of core/forest_config.py, else it
     is deleted and nothing is installed;
  4. the package is unpacked into a temporary folder (every path is
     checked: no file may land outside it), the digest of its file tree
     must be the pinned one and its own list of model files
     (``SHA256SUMS.json``) must name the same checksums as the plugin; the
     folder is renamed to ``<plugin data>/forest/v<version>`` only then;
  5. the model files are moved to ``<plugin data>/forest/weights``.

Before every run the installed files are checked again (file tree digest,
size and SHA-256 of the model files): files changed after their
installation are installed again, never run. A half-finished download or
unpacking never looks like an installed engine, and a second run needs no
network. One installation runs at a time; a caller that waits for another
one, or that was cancelled, stops at once.

No QGIS imports at module level (the download step imports them).
"""
import contextlib
import hashlib
import json
import logging
import os
import shutil
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Callable, Dict, NamedTuple, Optional

from ..core import forest_config
from .window_lock import LockWaitCancelled

_LOG = logging.getLogger(__name__)
_LOCK = threading.Lock()
_LOCK_POLL_S = 0.1
_RECORD = "installed.json"
_ACCEPTED = "licence_accepted.json"
_SUMS = ("port", "weights", "SHA256SUMS.json")
_NOT_INSTALLED = "Cancelled: the forest engine was not installed."


class ForestEngineUnavailable(Exception):
    """The forest engine cannot be made available; the message says why and
    what to do."""


class Installation(NamedTuple):
    engine: Path        # folder that holds plugin_ready/ and port/
    weights: Path       # folder that holds the model files


def root_dir() -> Path:
    """Folder of the forest engine, next to the plugin's environments."""
    from .venv_manager import CACHE_DIR
    return Path(CACHE_DIR) / "forest"


@contextlib.contextmanager
def between_windows(name: str, cancelled: Callable[[], bool], say: Callable[[str], None],
                    waiting: str, unlocked: Optional[Callable[[str], None]] = None):
    """One holder of ``name`` at a time among the QGIS windows of this
    computer that share the plugin's folder (utils/window_lock.py, lock files
    in ``forest/locks``). ``say(waiting)`` is called once when another window
    holds it; the wait ends with LockWaitCancelled when ``cancelled()``
    becomes true. Where the folder cannot hold a lock, the work goes on
    without it and ``unlocked(text)`` says so."""
    from .window_lock import window_lock

    def no_lock(error):
        (unlocked or say)(
            "The plugin's folder cannot hold a lock between QGIS windows "
            f"({type(error).__name__}): do not run the Forest inventory tool in two QGIS "
            "windows at the same time.")

    with window_lock(root_dir() / "locks", name, cancelled=cancelled,
                     on_wait=lambda: say(waiting), on_unavailable=no_lock,
                     keep_file=(name == "install")):
        yield


def drop_bytecode() -> None:
    """Remove compiled files left in the installed engine. The engine is
    checked file by file before every run; compiled copies are not part of
    it and are never written by the plugin (the worker runs with -B), so
    any that appear are removed before Python could prefer them."""
    folder = install_dir()
    try:
        caches = [path for path in folder.rglob("__pycache__") if path.is_dir()]
    except OSError:
        return
    for path in caches:
        shutil.rmtree(path, ignore_errors=True)


def install_dir() -> Path:
    return root_dir() / f"v{forest_config.ENGINE_VERSION}"


def weights_dir() -> Path:
    return root_dir() / "weights"


# ---------------------------------------------------------------------------
# Licence
# ---------------------------------------------------------------------------
def licence_accepted() -> bool:
    """True when the terms of this engine (``LICENCE_ID``) were accepted on
    this computer, by this user."""
    try:
        record = json.loads((root_dir() / _ACCEPTED).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(record, dict) and record.get("licence") == forest_config.LICENCE_ID


def accept_licence() -> None:
    """Record that the user accepted the terms of this engine."""
    root = root_dir()
    root.mkdir(parents=True, exist_ok=True)
    record = {"licence": forest_config.LICENCE_ID,
              "accepted": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    temporary = root / f"{_ACCEPTED}.{uuid.uuid4().hex[:8]}.part"
    temporary.write_text(json.dumps(record, indent=1), encoding="utf-8")
    os.replace(temporary, root / _ACCEPTED)


def withdraw_licence() -> None:
    """Forget the acceptance (tests; the next run asks again)."""
    try:
        (root_dir() / _ACCEPTED).unlink()
    except OSError:
        _LOG.debug("Ignored non-fatal error", exc_info=True)


LICENCE_SUMMARY_HTML = (
    "<p><b>Licence of the forest engine.</b> The tool runs the forest engine, a separate "
    "package that is not part of the plugin and is not under the plugin's licence. It is "
    "downloaded once, at the first run, and comes with its own terms:</p>"
    "<ul><li>its tree segmentation program and its tree model are for "
    "<b>non-commercial use only</b> (parts of the program are under the Creative Commons "
    "Attribution-NonCommercial 4.0 licence);</li>"
    "<li>the works it builds on must be credited when results are published. They are "
    "listed in the About window of the plugin and in the file NOTICE.md of the "
    "engine.</li></ul>"
    "<p>Ticking <i>I accept the licence of the forest engine</i> records your agreement "
    "on this computer; it is asked once.</p>"
)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_digest(folder: Path) -> str:
    """SHA-256 over the lines "<path> <sha256>" of every file below
    ``folder`` except the installation record, sorted by path (``/``
    separators): the rule of build_forest_engine.py."""
    lines = []
    folder = Path(folder)
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        name = path.relative_to(folder).as_posix()
        if name == _RECORD:
            continue
        lines.append((name, sha256_of(path)))
    text = "".join(f"{name} {digest}\n" for name, digest in sorted(lines))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def engine_installed() -> bool:
    """True when the pinned engine is unpacked and none of its files changed."""
    folder = install_dir()
    try:
        record = json.loads((folder / _RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(record, dict) or record.get("version") != forest_config.ENGINE_VERSION:
        return False
    try:
        return tree_digest(folder) == forest_config.ENGINE_TREE_SHA256
    except OSError:
        return False


def weight_installed(asset) -> bool:
    """True when the model file ``asset`` is there with its size and SHA-256."""
    path = weights_dir() / asset.file
    try:
        return (path.is_file() and path.stat().st_size == asset.size
                and sha256_of(path) == asset.sha256)
    except OSError:
        return False


def missing_assets() -> list:
    """The assets of core/forest_config.py that are not installed (or no
    longer what was installed)."""
    missing = []
    if not engine_installed():
        missing.append(forest_config.ENGINE_ARCHIVE)
    missing.extend(asset for asset in forest_config.WEIGHTS if not weight_installed(asset))
    return missing


def is_installed() -> bool:
    return not missing_assets()


def install_message(missing, root: Path) -> str:
    """What the tool says before it fetches ``missing``. A computer that has
    the tree model already (another version of the plugin installed it with
    its own engine) fetches the engine alone: it is told so, with the real
    size, and not that this is a first use."""
    needed = sum(asset.size for asset in missing)
    if missing and all(asset.key == "engine" for asset in missing):
        return (f"Installing the forest engine {forest_config.ENGINE_VERSION} "
                f"({max(1, round(needed / 1e3))} KB, once) into {root}. The tree model is "
                "already on this computer and is kept.")
    return (f"First use of the Forest inventory tool: installing the forest engine "
            f"{forest_config.ENGINE_VERSION} ({needed / 1e6:.0f} MB, once) into {root}.")


def sums_of_package(folder: Path) -> Dict[str, str]:
    """{file name: SHA-256} of the model files, from the engine's own list."""
    text = Path(folder).joinpath(*_SUMS).read_text(encoding="utf-8")
    listed = json.loads(text).get("files", {})
    return {name: str(entry.get("sha256", "")) for name, entry in listed.items()}


# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------
def _safe_target(folder: Path, name: str) -> Path:
    name = name.replace("\\", "/")
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if not parts or name.startswith("/") or ".." in parts or ":" in parts[0]:
        raise ForestEngineUnavailable(
            f"The forest engine package holds an unsafe path ({name!r}); nothing was installed.")
    return folder.joinpath(*parts)


def unpack(archive: Path, folder: Path) -> None:
    """Unpack the engine package into the empty ``folder``: folders and
    regular files only, each written inside ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    try:
        source = zipfile.ZipFile(archive)
    except (OSError, zipfile.BadZipFile) as exc:
        raise ForestEngineUnavailable(
            f"The forest engine package could not be read ({exc}); nothing was installed.") from exc
    with source:
        for member in source.infolist():
            target = _safe_target(folder, member.filename)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as data, open(target, "wb") as out:
                shutil.copyfileobj(data, out)


def local_assets_folder() -> Optional[Path]:
    """The folder of ``ALC_FOREST_ASSETS`` (None when the variable is not set)."""
    text = os.environ.get(forest_config.LOCAL_ASSETS_VARIABLE, "").strip()
    return Path(text) if text else None


def source_available() -> bool:
    """True when the engine's files can be fetched from somewhere."""
    return local_assets_folder() is not None or bool(forest_config.RELEASE_URL)


NOT_PUBLISHED = (
    "The files of the forest engine are not published yet, so the Forest inventory tool "
    "cannot install it on this computer. Nothing was downloaded.")


def _copy_local(folder: Path, asset, target: Path, cancelled) -> None:
    source = folder / asset.file
    if not source.is_file():
        raise ForestEngineUnavailable(
            f"The folder {folder} ({forest_config.LOCAL_ASSETS_VARIABLE}) does not hold the "
            f"{asset.label} ({asset.size / 1e6:.1f} MB). Nothing was installed.")
    with open(source, "rb") as data, open(target, "wb") as out:
        for block in iter(lambda: data.read(8 * 1024 * 1024), b""):
            if cancelled():
                raise ForestEngineUnavailable(_NOT_INSTALLED)
            out.write(block)


def _download(asset, target: Path, report, cancelled) -> None:
    from .model_manager import ModelManager

    shown = {"percent": -25}

    def progress(received, total):
        if total > 0:
            percent = int(received * 100 / total)
            if percent >= shown["percent"] + 25:
                shown["percent"] = percent
                size = (f"{total / 1e6:.0f} MB" if total >= 1e6
                        else f"{max(1, round(total / 1e3))} KB")
                report(f"Downloading the {asset.label}: {percent} % of {size}")

    ok, message = ModelManager._download_one(
        forest_config.RELEASE_URL + asset.file, target, progress, cancelled)
    if not ok:
        if cancelled():
            raise ForestEngineUnavailable(_NOT_INSTALLED)
        raise ForestEngineUnavailable(
            f"The {asset.label} could not be downloaded ({message}). Check the internet "
            "connection and the proxy settings of QGIS (Settings > Options > Network), then "
            "run the tool again. Nothing was installed.")


def _fetch(asset, target: Path, report, cancelled, download) -> None:
    """``asset`` at ``target``, with its size and SHA-256 checked."""
    folder = local_assets_folder()
    if download is not None:
        download(asset, target, report, cancelled)
    elif folder is not None:
        report(f"Copying the {asset.label} from {folder}...")
        _copy_local(folder, asset, target, cancelled)
    else:
        _download(asset, target, report, cancelled)
    if cancelled():
        raise ForestEngineUnavailable(_NOT_INSTALLED)
    size = target.stat().st_size if target.is_file() else -1
    actual = sha256_of(target) if size >= 0 else ""
    if size != asset.size or actual != asset.sha256:
        raise ForestEngineUnavailable(
            f"The file received for the {asset.label} is not the published one (size {size} "
            f"for {asset.size}, SHA-256 {actual[:16]}... for {asset.sha256[:16]}...). It was "
            "deleted and nothing was installed. Run the tool again; if this repeats, a proxy "
            "or an antivirus is altering the download.")


def _install_engine(archive: Path, token: str, cancelled) -> None:
    root = root_dir()
    staging = root / f"v{forest_config.ENGINE_VERSION}.{token}.partial"
    final = install_dir()
    try:
        unpack(archive, staging)
        if tree_digest(staging) != forest_config.ENGINE_TREE_SHA256:
            raise ForestEngineUnavailable(
                "The forest engine package does not hold the files this version of the "
                "plugin was tested with; nothing was installed.")
        try:
            listed = sums_of_package(staging)
        except (OSError, ValueError) as exc:
            raise ForestEngineUnavailable(
                f"The forest engine package has no readable list of its model files ({exc}); "
                "nothing was installed.") from exc
        for asset in forest_config.WEIGHTS:
            if listed.get(asset.file) != asset.sha256:
                raise ForestEngineUnavailable(
                    "The forest engine package names other model files than this version of "
                    "the plugin; nothing was installed.")
        (staging / _RECORD).write_text(json.dumps({
            "version": forest_config.ENGINE_VERSION,
            "archive_sha256": forest_config.ENGINE_ARCHIVE.sha256,
            "tree_sha256": forest_config.ENGINE_TREE_SHA256}, indent=1), encoding="utf-8")
        if cancelled():
            raise ForestEngineUnavailable(_NOT_INSTALLED)
        if final.exists():                  # incomplete, or changed after its installation
            shutil.rmtree(final, ignore_errors=True)
        os.replace(staging, final)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def ensure(report: Callable[[str], None] = lambda _text: None,
           cancelled: Callable[[], bool] = lambda: False,
           download: Optional[Callable] = None) -> Installation:
    """Where the pinned engine and its model files are, installing first
    what is missing.

    ``download(asset, target, report, cancelled)`` replaces the fetch step
    (tests). Raises ForestEngineUnavailable with the reason and the way out:
    the licence was not accepted, the files are not published, a file is
    not the published one, or ``cancelled()`` said to stop."""
    while not _LOCK.acquire(timeout=_LOCK_POLL_S):
        if cancelled():
            raise ForestEngineUnavailable("Cancelled.")
    try:
        # Two QGIS windows must not install at once: one would remove the
        # folder the other has just checked.
        with between_windows(
                "install", cancelled, report,
                "Another QGIS window is checking or installing the forest engine: waiting "
                "for it."):
            return _ensure_locked(report, cancelled, download)
    except LockWaitCancelled:
        raise ForestEngineUnavailable("Cancelled.") from None
    finally:
        _LOCK.release()


def _ensure_locked(report, cancelled, download) -> Installation:
    missing = missing_assets()
    if cancelled():
        raise ForestEngineUnavailable(_NOT_INSTALLED if missing else "Cancelled.")
    if not missing:
        return Installation(install_dir(), weights_dir())
    if not licence_accepted():
        raise ForestEngineUnavailable(
            "The licence of the forest engine has not been accepted on this computer. "
            "Nothing was downloaded.")
    if download is None and not source_available():
        raise ForestEngineUnavailable(NOT_PUBLISHED)
    root = root_dir()
    try:
        root.mkdir(parents=True, exist_ok=True)
        weights_dir().mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(root).free
    except OSError as exc:
        raise ForestEngineUnavailable(
            f"The plugin's folder {root} cannot be written ({exc}). Nothing was "
            "installed.") from exc
    needed = sum(asset.size for asset in missing)
    if free < 2 * needed:
        raise ForestEngineUnavailable(
            f"The disk of {root} has {free / 1e6:.0f} MB free; the forest engine needs "
            f"{2 * needed / 1e6:.0f} MB while it is installed. Free some space and run the "
            "tool again. Nothing was installed.")
    report(install_message(missing, root))
    token = uuid.uuid4().hex[:10]
    for asset in missing:
        part = root / f"{asset.file}.{token}.part"
        try:
            _fetch(asset, part, report, cancelled, download)
            if asset.key == "engine":
                _install_engine(part, token, cancelled)
            else:
                os.replace(part, weights_dir() / asset.file)
        finally:
            try:
                part.unlink()
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        report(f"The {asset.label} is installed (checksum verified).")
    still = missing_assets()
    if still:
        raise ForestEngineUnavailable(
            "The forest engine was installed but its files do not pass their check ("
            + ", ".join(asset.label for asset in still)
            + f"). Delete the folder {root} and run the tool again.")
    if cancelled():
        # The engine is complete and stays for the next run; this run stops.
        raise ForestEngineUnavailable("Cancelled.")
    return Installation(install_dir(), weights_dir())
