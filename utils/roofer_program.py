"""Get and locate roofer, the program the 3D buildings tool runs.

roofer is not part of the plugin (core/roofer_config.py says which
version, and why one version is pinned). ``ensure`` returns the path of
its executable, downloading the official release archive first when it
is not there yet:

  1. the archive for this system is downloaded with QGIS's network stack
     to a temporary file;
  2. its size and SHA-256 must be those of core/roofer_config.py, else it
     is deleted and nothing is installed;
  3. it is unpacked into a temporary folder (every path is checked: no
     file may land outside it, and links are refused), which is renamed
     to ``<plugin data>/roofer/v<version>`` only when complete;
  4. a small record (``installed.json``) says which archive it came from.

So a half-finished download or unpacking never looks like an installed
program, and a second run finds the program without any network access.
One installation runs at a time; a caller that waits for another one, or
that was cancelled, stops at once: Cancel is looked at while waiting, again
before the download starts and again before the path is returned.
An expert may point the tool at another roofer (the tool's advanced
parameter); that path is used as given and never modified.
"""
import hashlib
import json
import logging
import os
import platform
import shutil
import stat
import sys
import tarfile
import tempfile
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

from ..core import roofer_config

_LOG = logging.getLogger(__name__)
_LOCK = threading.Lock()
_LOCK_POLL_S = 0.1          # how often a caller waiting for the lock looks at Cancel
_RECORD = "installed.json"
_NOT_INSTALLED = "Cancelled: roofer was not installed."


class RooferUnavailable(Exception):
    """roofer cannot be made available; the message says why and what to do."""


def platform_key(system: Optional[str] = None, machine: Optional[str] = None) -> Tuple[str, str]:
    """(system, machine) of this computer in the words of ``ASSETS``."""
    system = (system or sys.platform).lower()
    machine = (machine or platform.machine() or "").lower()
    if system.startswith("win"):
        system = "windows"
    elif system.startswith("linux"):
        system = "linux"
    elif system == "darwin":
        system = "macos"
    machine = {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    return system, machine


def asset(system: Optional[str] = None, machine: Optional[str] = None) -> Tuple[str, int, str]:
    """(file name, size, SHA-256) of the release archive for this computer."""
    key = platform_key(system, machine)
    try:
        return roofer_config.ASSETS[key]
    except KeyError:
        available = ", ".join(f"{s} {m}" for s, m in sorted(roofer_config.ASSETS))
        raise RooferUnavailable(
            f"roofer {roofer_config.VERSION} is not published for this computer "
            f"({key[0]} {key[1] or 'unknown processor'}). Its official builds are: {available}. "
            "If you have built roofer yourself, give its path in the advanced parameter "
            "'roofer program'.") from None


def root_dir() -> Path:
    """Folder that holds the roofer versions, next to the plugin's environments."""
    from . import tools_env
    return Path(tools_env.tools_dir()).parent / "roofer"


def install_dir() -> Path:
    return root_dir() / f"v{roofer_config.VERSION}"


def executable(folder: Optional[Path] = None) -> Path:
    folder = Path(folder) if folder is not None else install_dir()
    return folder / "bin" / ("roofer.exe" if sys.platform == "win32" else "roofer")


def is_installed() -> bool:
    """True when the pinned version is unpacked and its record matches."""
    folder = install_dir()
    try:
        record = json.loads((folder / _RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    try:
        expected = asset()[2]
    except RooferUnavailable:
        return False
    return (record.get("version") == roofer_config.VERSION
            and record.get("sha256") == expected and executable(folder).is_file())


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_target(folder: Path, name: str) -> Path:
    """Where the archive member ``name`` goes inside ``folder``; refuses a
    name that would leave it."""
    name = name.replace("\\", "/")
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if not parts or name.startswith("/") or ".." in parts or ":" in parts[0]:
        raise RooferUnavailable(f"The roofer archive holds an unsafe path ({name!r}); "
                                "nothing was installed.")
    return folder.joinpath(*parts)


def unpack(archive: Path, folder: Path) -> None:
    """Unpack a release archive (.zip or .tar.gz) into the empty ``folder``.

    Only folders and regular files are accepted, each written inside
    ``folder``; links and special files are refused."""
    folder.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                target = _safe_target(folder, member.filename)
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open(member) as data, open(target, "wb") as out:
                    shutil.copyfileobj(data, out)
        return
    try:
        source = tarfile.open(archive, "r:*")
    except tarfile.TarError as exc:
        raise RooferUnavailable(f"The roofer archive could not be read ({exc}); "
                                "nothing was installed.") from exc
    with source:
        for member in source:
            target = _safe_target(folder, member.name)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise RooferUnavailable(
                    f"The roofer archive holds something that is not a plain file "
                    f"({member.name!r}); nothing was installed.")
            target.parent.mkdir(parents=True, exist_ok=True)
            data = source.extractfile(member)
            with open(target, "wb") as out:
                shutil.copyfileobj(data, out)


def _download(url: str, target: Path, report, cancelled) -> None:
    from .model_manager import ModelManager

    shown = {"percent": -10}

    def progress(received, total):
        if total > 0:
            percent = int(received * 100 / total)
            if percent >= shown["percent"] + 10:
                shown["percent"] = percent
                report(f"Downloading roofer: {percent} % of {total / 1e6:.0f} MB")

    ok, message = ModelManager._download_one(url, target, progress, cancelled)
    if not ok:
        try:
            target.unlink()
        except OSError:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        raise RooferUnavailable(
            f"roofer could not be downloaded from {url} ({message}). Check the internet "
            "connection and run the tool again. On a computer without internet, download "
            "that file on another computer, unpack it, and give the path of its "
            "bin/roofer program in the advanced parameter 'roofer program'.")


def ensure(report: Callable[[str], None] = lambda _text: None,
           cancelled: Callable[[], bool] = lambda: False,
           download: Optional[Callable] = None) -> Path:
    """Path of the pinned roofer, installing it first when needed.

    ``download(url, target, report, cancelled)`` replaces the network step
    (tests). Raises RooferUnavailable with the reason and the way out, also
    when ``cancelled()`` says to stop: while another installation is waited
    for, before the download and before the path is returned."""
    while not _LOCK.acquire(timeout=_LOCK_POLL_S):
        if cancelled():
            raise RooferUnavailable(_NOT_INSTALLED if not is_installed() else "Cancelled.")
    try:
        return _ensure_locked(report, cancelled, download)
    finally:
        _LOCK.release()


def _ensure_locked(report, cancelled, download) -> Path:
    """``ensure`` once the installation lock is held."""
    if is_installed():
        if cancelled():
            raise RooferUnavailable("Cancelled.")
        return executable()
    if cancelled():
        raise RooferUnavailable(_NOT_INSTALLED)
    name, size, digest = asset()
    root = root_dir()
    root.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:10]
    archive = root / f"{name}.{token}.part"
    staging = root / f"v{roofer_config.VERSION}.{token}.partial"
    final = install_dir()
    url = roofer_config.RELEASE_URL + name
    report(f"The 3D buildings tool runs {roofer_config.CREDIT}. It is downloaded once "
           f"from its official release ({size / 1e6:.0f} MB) into {final}.")
    try:
        if cancelled():
            raise RooferUnavailable(_NOT_INSTALLED)
        (download or _download)(url, archive, report, cancelled)
        if cancelled():
            raise RooferUnavailable(_NOT_INSTALLED)
        actual_size = archive.stat().st_size
        actual = sha256_of(archive)
        if actual_size != size or actual != digest:
            raise RooferUnavailable(
                f"The file downloaded from {url} is not the published one (size "
                f"{actual_size} for {size}, SHA-256 {actual[:16]}... for {digest[:16]}...). "
                "It was deleted and nothing was installed. Run the tool again; if this "
                "repeats, a proxy or an antivirus is altering the download.")
        report("Checksum verified; unpacking...")
        unpack(archive, staging)
        program = executable(staging)
        if not program.is_file():
            raise RooferUnavailable(
                "The roofer archive does not hold bin/roofer; nothing was installed.")
        if sys.platform != "win32":
            # The archive stores it without the execute bit. The folder is the
            # user's own: the owner alone needs to run it.
            os.chmod(program, stat.S_IRWXU)
        (staging / _RECORD).write_text(json.dumps({
            "version": roofer_config.VERSION, "archive": name, "sha256": digest,
            "source": url}, indent=1), encoding="utf-8")
        if cancelled():
            raise RooferUnavailable(_NOT_INSTALLED)
        if final.exists():                  # an older, incomplete folder
            shutil.rmtree(final, ignore_errors=True)
        os.replace(staging, final)
    finally:
        for leftover in (archive,):
            try:
                leftover.unlink()
            except OSError:
                _LOG.debug("Ignored non-fatal error", exc_info=True)
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    report(f"roofer {roofer_config.VERSION} is installed.")
    if cancelled():
        # The program is complete and stays for the next run; this run stops.
        raise RooferUnavailable("Cancelled.")
    return executable()


def program_environment(program: Path) -> Dict[str, str]:
    """Environment roofer runs in: its own GDAL and PROJ data (the folders
    of its release, not those of QGIS, which belong to other versions of
    these libraries), and none of QGIS's Python variables."""
    from .tool_process import tool_environment
    env = tool_environment()
    root = Path(program).resolve().parent.parent
    gdal, proj = root / "share" / "gdal", root / "share" / "proj"
    if gdal.is_dir():
        env["GDAL_DATA"] = str(gdal)
    if proj.is_dir():
        env["PROJ_DATA"] = str(proj)
        env["PROJ_LIB"] = str(proj)
    for name in ("GDAL_DRIVER_PATH", "PYTHONHOME", "PYTHONPATH", "PYTHONUNBUFFERED", "PYTHONUTF8"):
        env.pop(name, None)
    return env


def reported_version(program: Path, cancelled: Callable[[], bool] = lambda: False) -> str:
    """What ``roofer --version`` prints (first line). Raises RooferUnavailable
    when the program does not start on this computer."""
    from .tool_process import ToolCancelled, run_tool
    lines = []
    try:
        # roofer creates a log file in its working folder, even for this
        # question: give it a folder of its own, removed afterwards.
        with tempfile.TemporaryDirectory(prefix="alc_roofer_") as scratch:
            code = run_tool([str(program), "--version"], lines.append, cancelled,
                            env=program_environment(program), cwd=scratch)
    except ToolCancelled:
        raise RooferUnavailable("Cancelled.") from None
    except FileNotFoundError as exc:
        raise RooferUnavailable(f"roofer could not be started ({exc}).") from exc
    text = next((line.strip() for line in lines if line.strip()), "")
    if code != 0 or "roofer" not in text.lower():
        detail = " | ".join(line.strip() for line in lines[:4] if line.strip()) or f"exit code {code}"
        raise RooferUnavailable(
            f"roofer does not start on this computer ({detail}). Its official build needs a "
            "64-bit Windows 10 or later, a recent Linux (x86_64) or a Mac with Apple "
            "silicon.")
    return text
