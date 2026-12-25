"""Python standalone manager for the Aerial LiDAR Classifier plugin.

Downloads and manages a standalone Python interpreter that matches
the QGIS Python version, ensuring compatibility. The interpreter is
fetched from the python-build-standalone project so the plugin does
not depend on a system / OSGeo4W / Flatpak Python being writable.
"""

import os
import copy
import platform
import shutil
import sys
import tarfile
import tempfile
import threading
import zipfile
from typing import Callable, Optional, Tuple

from qgis.core import Qgis, QgsBlockingNetworkRequest, QgsFeedback, QgsMessageLog
from qgis.PyQt.QtCore import QUrl
from qgis.PyQt.QtNetwork import QNetworkRequest

from . import proc
from .compat import scoped_enum
from ..config import PLUGIN_NAME

CACHE_DIR = (
    os.environ.get("AERIAL_LIDAR_CLASSIFIER_CACHE_DIR")
    or os.environ.get("AERIAL_LIDAR_CLASSIFIER_VENV_DIR")
    or os.path.expanduser("~/.qgis_aerial_lidar_classifier")
)
# The portable Python of releases up to 1.3.2, one folder for every QGIS.
# A QGIS with another Python version now gets its own folder (see
# get_standalone_dir), so two QGIS installs no longer replace each other's.
STANDALONE_DIR = os.path.join(CACHE_DIR, "python_standalone")

# Release tag from python-build-standalone
RELEASE_TAG = "20241219"

# Mapping of Python minor versions to their latest patch versions in the
# release
PYTHON_VERSIONS = {
    (3, 9): "3.9.21",
    (3, 10): "3.10.16",
    (3, 11): "3.11.11",
    (3, 12): "3.12.8",
    (3, 13): "3.13.1",
}


def _log(message: str, level=Qgis.MessageLevel.Info):
    """Log a message to the QGIS message log.

    Args:
        message: The message to log.
        level: The log level (default: Qgis.MessageLevel.Info).
    """
    QgsMessageLog.logMessage(message, PLUGIN_NAME, level=level)


def _safe_extract_tar(tar: tarfile.TarFile, dest_dir: str,
                      cancel_check: Optional[Callable[[], bool]] = None) -> None:
    """Safely extract tar archive with path traversal protection.

    Args:
        tar: The tarfile object to extract.
        dest_dir: The destination directory for extraction.
        cancel_check: Checked before each entry; True stops the extraction.

    Raises:
        ValueError: If path traversal is detected.
        InterruptedError: If ``cancel_check`` returned True (the caller
            removes the partly extracted folder).
    """
    dest_dir = os.path.realpath(dest_dir)
    use_filter = hasattr(tarfile, "data_filter")
    for member in tar.getmembers():
        if cancel_check and cancel_check():
            raise InterruptedError("extraction cancelled")
        member_path = os.path.realpath(os.path.join(dest_dir, member.name))
        if not member_path.startswith(
                dest_dir + os.sep) and member_path != dest_dir:
            raise ValueError(
                f"Attempted path traversal in tar archive: {member.name}")
        if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
            raise ValueError(f"Unsupported tar entry: {member.name}")
        if member.issym() or member.islnk():
            if os.path.isabs(member.linkname):
                raise ValueError(f"Absolute archive link: {member.name}")
            base = os.path.dirname(member_path) if member.issym() else dest_dir
            target = os.path.realpath(os.path.join(base, member.linkname))
            if os.path.commonpath([dest_dir, target]) != dest_dir:
                raise ValueError(f"Link escapes archive directory: {member.name}")
        if use_filter:
            if member.issym():
                # Some distro backports of data_filter resolve symlink targets
                # against the archive root instead of the link's parent. The
                # correct parent-relative target was validated above. Retain
                # tar_filter's path checks and strip ownership metadata here.
                def symlink_filter(info, destination):
                    clean = tarfile.tar_filter(info, destination)
                    clean = copy.copy(clean)
                    clean.uid = clean.gid = clean.uname = clean.gname = None
                    clean.mode = None
                    return clean
                tar.extract(member, dest_dir, filter=symlink_filter)
            else:
                tar.extract(member, dest_dir, filter="data")
        else:
            clean = copy.copy(member)
            clean.mode &= 0o755
            clean.uid = clean.gid = clean.uname = clean.gname = None
            tar.extract(clean, dest_dir)


def _safe_extract_zip(zip_file: zipfile.ZipFile, dest_dir: str,
                      cancel_check: Optional[Callable[[], bool]] = None) -> None:
    """Safely extract zip archive with path traversal protection.

    Args:
        zip_file: The zipfile object to extract.
        dest_dir: The destination directory for extraction.
        cancel_check: Checked before each entry; True stops the extraction.

    Raises:
        ValueError: If path traversal is detected.
        InterruptedError: If ``cancel_check`` returned True.
    """
    dest_dir = os.path.realpath(dest_dir)
    for member in zip_file.namelist():
        if cancel_check and cancel_check():
            raise InterruptedError("extraction cancelled")
        member_path = os.path.realpath(os.path.join(dest_dir, member))
        if not member_path.startswith(
                dest_dir + os.sep) and member_path != dest_dir:
            raise ValueError(
                f"Attempted path traversal in zip archive: {member}")
        zip_file.extract(member, dest_dir)


def get_qgis_python_version() -> Tuple[int, int]:
    """Get the Python version used by QGIS.

    Returns:
        Tuple of (major, minor) version numbers.
    """
    return (sys.version_info.major, sys.version_info.minor)


def get_python_full_version() -> str:
    """Get the full Python version string for download.

    Returns:
        Full Python version string (e.g., '3.12.8').
    """
    version_tuple = get_qgis_python_version()
    if version_tuple in PYTHON_VERSIONS:
        return PYTHON_VERSIONS[version_tuple]
    return f"{version_tuple[0]}.{version_tuple[1]}.0"


def _installed_minor(standalone_dir: str) -> Optional[Tuple[int, int]]:
    """Python version of a portable Python folder, from its files only
    (no process is started): ``python3XY.dll`` on Windows,
    ``lib/python3.X`` elsewhere."""
    python_dir = os.path.join(standalone_dir, "python")
    try:
        names = os.listdir(python_dir if sys.platform == "win32"
                           else os.path.join(python_dir, "lib"))
    except OSError:
        return None
    for name in names:
        low = name.lower()
        if sys.platform == "win32":
            if low.startswith("python3") and low.endswith(".dll") and low[7:-4].isdigit():
                return 3, int(low[7:-4])
        elif low.startswith("python3.") and low[8:].isdigit():
            return 3, int(low[8:])
    return None


def get_standalone_dir() -> str:
    """Get the directory where Python standalone is installed.

    The folder of releases up to 1.3.2 (``python_standalone``) when it
    holds this QGIS's Python version, else ``python_standalone_3.X``: a
    second QGIS with another Python version keeps the first one's folder.

    Returns:
        Path to the standalone Python directory.
    """
    version = get_qgis_python_version()
    versioned = os.path.join(CACHE_DIR, f"python_standalone_{version[0]}.{version[1]}")
    if os.path.isdir(versioned):
        return versioned
    if _installed_minor(STANDALONE_DIR) == version:
        return STANDALONE_DIR
    return versioned


def get_standalone_python_path() -> str:
    """Get the path to the standalone Python executable.

    Returns:
        Path to the Python executable.
    """
    python_dir = os.path.join(get_standalone_dir(), "python")
    if sys.platform == "win32":
        return os.path.join(python_dir, "python.exe")
    else:
        return os.path.join(python_dir, "bin", "python3")


def standalone_python_exists() -> bool:
    """Check if standalone Python for this QGIS's version is installed.

    Files only, no process is started: safe on the main thread (the
    dock calls it when it opens). Setup runs the interpreter itself
    (verify_standalone_python) before using it.

    Returns:
        True if the standalone Python executable exists.
    """
    return (os.path.exists(get_standalone_python_path())
            and _installed_minor(get_standalone_dir()) == get_qgis_python_version())


def _get_platform_info() -> Tuple[str, str]:
    """Get platform and architecture info for download URL.

    Returns:
        Tuple of (platform_string, file_extension).
    """
    system = sys.platform
    machine = platform.machine().lower()

    if system == "darwin":
        if machine in ("arm64", "aarch64"):
            return ("aarch64-apple-darwin", ".tar.gz")
        else:
            return ("x86_64-apple-darwin", ".tar.gz")
    elif system == "win32":
        return ("x86_64-pc-windows-msvc", ".tar.gz")
    else:  # Linux
        if machine in ("arm64", "aarch64"):
            return ("aarch64-unknown-linux-gnu", ".tar.gz")
        else:
            return ("x86_64-unknown-linux-gnu", ".tar.gz")


def get_download_url() -> str:
    """Construct the download URL for the standalone Python.

    Returns:
        Full URL for downloading the Python standalone archive.
    """
    python_version = get_python_full_version()
    platform_str, ext = _get_platform_info()

    filename = (
        f"cpython-{python_version}+{RELEASE_TAG}-{platform_str}-install_only{ext}")
    url = (
        f"https://github.com/astral-sh/python-build-standalone/releases/"
        f"download/{RELEASE_TAG}/{filename}"
    )
    return url


def _get_subprocess_kwargs() -> dict:
    """Extra keyword arguments for ``proc.run``: a folder of the plugin to
    work in. ``python -c`` looks for modules in the working folder first, and
    that of QGIS can be a folder of data.

    QProcess already starts console programs without a window when
    QGIS (a GUI application) launches them on Windows.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    return {"cwd": CACHE_DIR}


def _get_clean_env() -> dict:
    """Get a clean environment dict without QGIS-specific variables.

    Returns:
        A copy of os.environ with PYTHONPATH, PYTHONHOME, etc. removed.
    """
    env = os.environ.copy()
    for var in (
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONEXECUTABLE",  # set by QGIS 4's launcher; see venv_manager
        "__PYVENV_LAUNCHER__",
        "PYTHONSTARTUP",
        "VIRTUAL_ENV",
        "QGIS_PREFIX_PATH",
        "QGIS_PLUGINPATH",
    ):
        env.pop(var, None)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


# How often a download checks whether it was cancelled (seconds).
_CANCEL_POLL_S = 0.1


def cancellable_get(request, url: str,
                    cancel_check: Optional[Callable[[], bool]] = None):
    """``request.get`` of ``url`` that ``cancel_check`` can interrupt.

    QgsBlockingNetworkRequest waits until the whole reply has arrived.
    A watcher thread polls ``cancel_check`` while it waits and cancels the
    request's QgsFeedback, which aborts the reply: the call then returns
    within about ``_CANCEL_POLL_S``. The request's error code after an
    abort is not reliable (QGIS 3.44 and 4.2 report NoError with an empty
    reply), so callers check ``cancel_check`` again after this returns and
    never use the reply of a cancelled request.
    """
    qrequest = QNetworkRequest(QUrl(url))
    if cancel_check is None:
        return request.get(qrequest)
    feedback = QgsFeedback()
    finished = threading.Event()

    def watch():
        while not finished.wait(_CANCEL_POLL_S):
            try:
                stop = cancel_check()
            except Exception:
                return
            if stop:
                feedback.cancel()
                return

    watcher = threading.Thread(target=watch, name="alc-download-cancel", daemon=True)
    watcher.start()
    try:
        return request.get(qrequest, False, feedback)
    finally:
        finished.set()
        watcher.join(5)


def download_python_standalone(
    progress_callback: Optional[Callable[[int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[bool, str]:
    """Download and install Python standalone using QGIS network manager.

    Uses QgsBlockingNetworkRequest to respect QGIS proxy settings.

    Args:
        progress_callback: Function called with (percent, message) for progress.
        cancel_check: Function that returns True if operation should be cancelled.

    Returns:
        Tuple of (success, message).
    """
    if standalone_python_exists() and verify_standalone_python()[0]:
        _log("Python standalone already exists", Qgis.MessageLevel.Info)
        return True, "Python standalone already installed"

    from .download_hashes import PYTHON_STANDALONE_SHA256, check_archive

    url = get_download_url()
    archive_name = url.rsplit("/", 1)[-1]
    target_dir = get_standalone_dir()
    python_version = get_python_full_version()

    _log(f"Downloading Python {python_version} from: {url}", Qgis.MessageLevel.Info)

    if progress_callback:
        progress_callback(0, f"Downloading Python {python_version}...")

    fd, temp_path = tempfile.mkstemp(suffix=".tar.gz")
    os.close(fd)
    os.makedirs(CACHE_DIR, exist_ok=True)
    staging = tempfile.mkdtemp(prefix="python-staging-", dir=CACHE_DIR)

    try:
        if cancel_check and cancel_check():
            return False, "Download cancelled"

        request = QgsBlockingNetworkRequest()

        if progress_callback:
            progress_callback(2, "Connecting to download server...")

        err = cancellable_get(request, url, cancel_check)

        # Before the error code: an aborted request reports no error.
        if cancel_check and cancel_check():
            return False, "Download cancelled"

        if err != scoped_enum(QgsBlockingNetworkRequest, "ErrorCode", "NoError"):
            error_msg = request.errorMessage()
            if "404" in error_msg or "Not Found" in error_msg:
                error_msg = (
                    f"Python {python_version} not available for this platform. "
                    f"URL: {url}"
                )
            else:
                error_msg = f"Download failed: {error_msg}"
            _log(error_msg, Qgis.MessageLevel.Critical)
            return False, error_msg

        reply = request.reply()
        content = reply.content()

        if progress_callback:
            total_mb = len(content) / (1024 * 1024)
            progress_callback(
                5, f"Downloaded {total_mb:.1f} MB, extracting...")

        with open(temp_path, "wb") as f:
            f.write(content.data())

        # The interpreter is run below: only the published archive is used.
        problem = check_archive(temp_path, archive_name, PYTHON_STANDALONE_SHA256)
        if problem:
            _log(f"Python download rejected: {problem}", Qgis.MessageLevel.Critical)
            return False, (
                f"The downloaded Python archive failed its integrity check ({problem}). "
                "A proxy or security product may have altered the download; try "
                "again, or report the Setup log on the issue tracker.")

        _log(
            f"Download complete ({len(content)} bytes, SHA-256 verified), extracting...",
            Qgis.MessageLevel.Info)

        if progress_callback:
            progress_callback(6, "Extracting Python...")

        if temp_path.endswith(".tar.gz") or temp_path.endswith(".tgz"):
            with tarfile.open(temp_path, "r:gz") as tar:
                _safe_extract_tar(tar, staging, cancel_check)
        else:
            with zipfile.ZipFile(temp_path, "r") as z:
                _safe_extract_zip(z, staging, cancel_check)

        if progress_callback:
            progress_callback(9, "Verifying Python installation...")

        relative_python = os.path.relpath(get_standalone_python_path(), get_standalone_dir())
        success, verify_msg = verify_standalone_python(os.path.join(staging, relative_python))

        if success:
            if cancel_check and cancel_check():
                return False, "Download cancelled"
            # Keep the old runtime until the replacement has passed verification.
            if os.path.exists(target_dir):
                backup = tempfile.mkdtemp(prefix="python-backup-", dir=CACHE_DIR)
                os.rmdir(backup)
                os.replace(target_dir, backup)
                try:
                    os.replace(staging, target_dir)
                except Exception:
                    os.replace(backup, target_dir)
                    raise
                shutil.rmtree(backup, ignore_errors=True)
            else:
                os.replace(staging, target_dir)
            if progress_callback:
                progress_callback(10, f"Python {python_version} installed")
            _log("Python standalone installed successfully", Qgis.MessageLevel.Success)
            return True, f"Python {python_version} installed successfully"
        else:
            return False, f"Verification failed: {verify_msg}"

    except InterruptedError:
        return False, "Download cancelled"
    except Exception as e:
        error_msg = f"Installation failed: {str(e)}"
        _log(error_msg, Qgis.MessageLevel.Critical)

        error_lower = str(e).lower()
        if isinstance(e, PermissionError) or any(
                w in error_lower for w in ("access is denied", "permission denied",
                                           "winerror 5", "winerror 32")):
            access_help = (
                "The system refused access to a file while extracting Python into "
                f"{CACHE_DIR}. Usually a file is still in use (another program, a "
                "security scan) or the folder is not writable for your account. "
                "Restart QGIS and try again; if it fails again, check that you can "
                "write to that folder, or set AERIAL_LIDAR_CLASSIFIER_CACHE_DIR to "
                "a folder you can write to."
            )
            _log(access_help, Qgis.MessageLevel.Warning)
            error_msg = f"{error_msg}\n\n{access_help}"

        return False, error_msg
    finally:
        if os.path.isdir(staging):
            shutil.rmtree(staging)
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def verify_standalone_python(python_path=None) -> Tuple[bool, str]:
    """Verify that the standalone Python installation works.

    Returns:
        Tuple of (success, message).
    """
    python_path = python_path or get_standalone_python_path()

    if not os.path.exists(python_path):
        return False, f"Python executable not found at {python_path}"

    if sys.platform != "win32":
        try:
            import stat

            os.chmod(
                python_path,
                stat.S_IRWXU
                | stat.S_IRGRP
                | stat.S_IXGRP
                | stat.S_IROTH
                | stat.S_IXOTH,
            )
        except OSError:
            pass

    try:
        env = _get_clean_env()
        subprocess_kwargs = _get_subprocess_kwargs()

        result = proc.run(
            [python_path, "-c", "import sys, ssl, venv, encodings; print(sys.version)"],
            timeout=30,
            env=env,
            **subprocess_kwargs,
        )

        if result.returncode == 0:
            version_output = result.stdout.strip().split()[0]

            if tuple(map(int, version_output.split('.')[:2])) != get_qgis_python_version():
                _log(
                    f"Python version mismatch: got {version_output}, "
                    f"expected {get_python_full_version()}",
                    Qgis.MessageLevel.Warning,
                )
                return (
                    False,
                    f"Version mismatch: downloaded {version_output}, "
                    f"expected {get_python_full_version()}",
                )

            _log(f"Verified Python standalone: {version_output}", Qgis.MessageLevel.Success)
            return True, f"Python {version_output} verified"
        else:
            error = result.stderr or "Unknown error"
            _log(f"Python verification failed: {error}", Qgis.MessageLevel.Warning)
            return False, f"Verification failed: {error[:100]}"

    except proc.TimeoutExpired:
        return False, "Python verification timed out"
    except Exception as e:
        from .venv_manager import blocked_by_policy
        _log(f"Python verification failed: {e}", Qgis.MessageLevel.Warning)
        return False, blocked_by_policy(e) or f"Verification error: {str(e)[:300]}"


def remove_standalone_python() -> Tuple[bool, str]:
    """Remove the standalone Python installation.

    Returns:
        Tuple of (success, message).
    """
    target_dir = get_standalone_dir()
    if not os.path.exists(target_dir):
        return True, "Standalone Python not installed"

    try:
        shutil.rmtree(target_dir)
        _log("Removed standalone Python installation", Qgis.MessageLevel.Success)
        return True, "Standalone Python removed"
    except Exception as e:
        error_msg = f"Failed to remove: {str(e)}"
        _log(error_msg, Qgis.MessageLevel.Warning)
        return False, error_msg
