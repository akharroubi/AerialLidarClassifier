"""UV package installer manager for Aerial LiDAR Classifier QGIS Plugin.

Downloads and manages the uv package installer binary for fast
dependency installation in the plugin's virtual environment.

Source: https://github.com/astral-sh/uv
"""

import os
import platform
import shutil
import stat
import sys
import tarfile
import tempfile
import zipfile

from qgis.core import Qgis, QgsBlockingNetworkRequest, QgsMessageLog

from . import proc
from .compat import scoped_enum
from ..config import PLUGIN_NAME

CACHE_DIR = (
    os.environ.get("AERIAL_LIDAR_CLASSIFIER_CACHE_DIR")
    or os.environ.get("AERIAL_LIDAR_CLASSIFIER_VENV_DIR")
    or os.path.expanduser("~/.qgis_aerial_lidar_classifier")
)
UV_DIR = os.path.join(CACHE_DIR, "uv")

# Pin a known-good uv version.
UV_VERSION = "0.10.6"


def _log(message, level=Qgis.MessageLevel.Info):
    """Log a message to the QGIS message log.

    Args:
        message: The message to log.
        level: The log level (Qgis.MessageLevel.Info, Qgis.MessageLevel.Warning, Qgis.MessageLevel.Critical).
    """
    QgsMessageLog.logMessage(
        str(message),
        PLUGIN_NAME,
        level=level)


def get_uv_path():
    """Get the path to the uv binary.

    Returns:
        The absolute path to the uv executable.
    """
    if sys.platform == "win32":
        return os.path.join(UV_DIR, "uv.exe")
    return os.path.join(UV_DIR, "uv")


def uv_exists():
    """Check if the uv binary is already installed.

    Returns:
        True if the uv executable exists.
    """
    return os.path.exists(get_uv_path())


def _get_uv_platform_info():
    """Get platform and architecture info for the uv download URL.

    Returns:
        A tuple of (platform_string, file_extension).
    """
    system = sys.platform
    machine = platform.machine().lower()

    if system == "darwin":
        if machine in ("arm64", "aarch64"):
            return ("aarch64-apple-darwin", ".tar.gz")
        return ("x86_64-apple-darwin", ".tar.gz")
    elif system == "win32":
        return ("x86_64-pc-windows-msvc", ".zip")
    else:
        if machine in ("arm64", "aarch64"):
            return ("aarch64-unknown-linux-gnu", ".tar.gz")
        return ("x86_64-unknown-linux-gnu", ".tar.gz")


def get_uv_download_url():
    """Construct the download URL for the uv binary.

    Returns:
        The full download URL string.
    """
    platform_str, ext = _get_uv_platform_info()
    filename = f"uv-{platform_str}{ext}"
    return f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/{filename}"


def download_uv(progress_callback=None, cancel_check=None):
    """Download and install the uv binary using QGIS network manager.

    Uses QgsBlockingNetworkRequest to respect QGIS proxy settings.

    Args:
        progress_callback: Function called with (percent, message) for progress.
        cancel_check: Function that returns True if operation should be cancelled.

    Returns:
        A tuple of (success: bool, message: str).
    """
    if uv_exists():
        # A uv left half-written (Setup stopped during the copy) or damaged
        # would fail every later install: check that it runs.
        if verify_uv()[0]:
            _log("uv already exists")
            return True, "uv already installed"
        _log("The existing uv does not run; downloading it again", Qgis.MessageLevel.Warning)
        remove_uv()

    from .download_hashes import UV_SHA256, check_archive

    url = get_uv_download_url()
    archive_name = url.rsplit("/", 1)[-1]
    _log(f"Downloading uv {UV_VERSION} from: {url}")

    if progress_callback:
        progress_callback(0, f"Downloading uv {UV_VERSION}...")

    _, ext = _get_uv_platform_info()
    fd, temp_path = tempfile.mkstemp(suffix=ext)
    os.close(fd)

    try:
        if cancel_check and cancel_check():
            return False, "Download cancelled"

        from .python_manager import cancellable_get

        request = QgsBlockingNetworkRequest()

        if progress_callback:
            progress_callback(5, "Connecting to download server...")

        err = cancellable_get(request, url, cancel_check)

        # Before the error code: an aborted request reports no error.
        if cancel_check and cancel_check():
            return False, "Download cancelled"

        if err != scoped_enum(QgsBlockingNetworkRequest, "ErrorCode", "NoError"):
            error_msg = request.errorMessage()
            if "404" in error_msg or "Not Found" in error_msg:
                error_msg = (
                    f"uv {UV_VERSION} not available for this platform. URL: {url}")
            else:
                error_msg = f"Download failed: {error_msg}"
            _log(error_msg, Qgis.MessageLevel.Critical)
            return False, error_msg

        reply = request.reply()
        content = reply.content()

        if progress_callback:
            total_mb = len(content) / (1024 * 1024)
            progress_callback(50, f"Downloaded {total_mb:.1f} MB, saving...")

        with open(temp_path, "wb") as f:
            f.write(content.data())

        # uv is run by Setup: only the published archive is used.
        problem = check_archive(temp_path, archive_name, UV_SHA256)
        if problem:
            _log(f"uv download rejected: {problem}", Qgis.MessageLevel.Critical)
            return False, (
                f"The downloaded uv archive failed its integrity check ({problem}). "
                "A proxy or security product may have altered the download.")

        _log(f"Download complete ({len(content)} bytes, SHA-256 verified), extracting...")

        if progress_callback:
            progress_callback(60, "Extracting uv...")

        if cancel_check and cancel_check():
            return False, "Download cancelled"

        if os.path.exists(UV_DIR):
            shutil.rmtree(UV_DIR)
        os.makedirs(UV_DIR, exist_ok=True)

        # Extract archive to a temporary directory, then move the binary
        extract_dir = tempfile.mkdtemp()
        try:
            if temp_path.endswith(".zip"):
                with zipfile.ZipFile(temp_path, "r") as z:
                    from .python_manager import _safe_extract_zip

                    _safe_extract_zip(z, extract_dir, cancel_check)
            else:
                with tarfile.open(temp_path, "r:gz") as tar:
                    from .python_manager import _safe_extract_tar

                    _safe_extract_tar(tar, extract_dir, cancel_check)

            # Find the uv binary in the extracted contents
            uv_binary_name = "uv.exe" if sys.platform == "win32" else "uv"
            uv_binary = _find_file_in_dir(extract_dir, uv_binary_name)

            if uv_binary is None:
                return False, "uv binary not found in archive"

            dest = get_uv_path()
            # Copy under a temporary name and rename: a copy cut short
            # never leaves a damaged uv at its final path.
            partial = dest + ".partial"
            shutil.copy2(uv_binary, partial)
            os.replace(partial, dest)

            # Set executable permissions on Unix
            if sys.platform != "win32":
                os.chmod(
                    dest,
                    stat.S_IRWXU
                    | stat.S_IRGRP
                    | stat.S_IXGRP
                    | stat.S_IROTH
                    | stat.S_IXOTH,
                )

        finally:
            shutil.rmtree(extract_dir, ignore_errors=True)

        if progress_callback:
            progress_callback(80, "Verifying uv installation...")

        success, verify_msg = verify_uv()

        if success:
            if progress_callback:
                progress_callback(100, f"uv {UV_VERSION} installed")
            _log("uv installed successfully", Qgis.MessageLevel.Success)
            return True, f"uv {UV_VERSION} installed successfully"
        else:
            # Verification failed; clean up partially installed uv so
            # uv_exists() won't return True for a broken binary.
            shutil.rmtree(UV_DIR, ignore_errors=True)
            return False, f"Verification failed: {verify_msg}"

    except InterruptedError:
        shutil.rmtree(UV_DIR, ignore_errors=True)
        return False, "Download cancelled"
    except Exception as e:
        shutil.rmtree(UV_DIR, ignore_errors=True)
        error_msg = f"uv installation failed: {str(e)}"
        _log(error_msg, Qgis.MessageLevel.Critical)
        return False, error_msg
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def _find_file_in_dir(directory, filename):
    """Find a file by name within a directory tree.

    Args:
        directory: The root directory to search.
        filename: The filename to find.

    Returns:
        The full path to the file, or None if not found.
    """
    for root, _dirs, files in os.walk(directory):
        if filename in files:
            return os.path.join(root, filename)
    return None


def verify_uv():
    """Verify that the uv binary works.

    Returns:
        A tuple of (success: bool, message: str).
    """
    uv_path = get_uv_path()

    if not os.path.exists(uv_path):
        return False, f"uv not found at {uv_path}"

    try:
        env = os.environ.copy()
        for var in ("PYTHONPATH", "PYTHONHOME", "PYTHONEXECUTABLE",
                    "__PYVENV_LAUNCHER__", "PYTHONSTARTUP"):
            env.pop(var, None)

        result = proc.run([uv_path, "--version"], timeout=30, env=env, cwd=os.path.dirname(uv_path))

        if result.returncode == 0:
            version_output = result.stdout.strip()
            _log(f"Verified uv: {version_output}", Qgis.MessageLevel.Success)
            return True, version_output
        else:
            error = result.stderr or "Unknown error"
            _log(f"uv verification failed: {error}", Qgis.MessageLevel.Warning)
            return False, f"Verification failed: {error[:100]}"

    except proc.TimeoutExpired:
        return False, "uv verification timed out"
    except Exception as e:
        from .venv_manager import blocked_by_policy
        _log(f"uv verification failed: {e}", Qgis.MessageLevel.Warning)
        return False, blocked_by_policy(e) or f"Verification error: {str(e)[:300]}"


def remove_uv():
    """Remove the uv installation.

    Returns:
        A tuple of (success: bool, message: str).
    """
    if not os.path.exists(UV_DIR):
        return True, "uv not installed"

    try:
        shutil.rmtree(UV_DIR)
        _log("Removed uv installation", Qgis.MessageLevel.Success)
        return True, "uv removed"
    except Exception as e:
        error_msg = f"Failed to remove uv: {str(e)}"
        _log(error_msg, Qgis.MessageLevel.Warning)
        return False, error_msg
