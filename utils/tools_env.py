"""The Python environment of the tools (class from polygons, footprints).

The tools do not use PyTorch. They get an environment of their own, next
to the classifiers' one in the plugin's per-user folder, for two reasons:

  - the classifiers' packages are imported inside QGIS (their folder is
    added to QGIS's Python path). Putting pandas, geopandas, numba or
    shapely there could replace, for every other plugin, the versions
    QGIS itself ships. The tools environment is never imported into
    QGIS: its programs run as separate processes (utils/tool_process.py);
  - a user who only wants a tool does not have to install PyTorch.

The environment is created the first time a tool runs, with the same
pieces as the classifiers' Setup (the portable Python, uv, prebuilt
wheels only, QGIS's proxy settings), and each tool adds the packages it
needs to it once. No admin rights; nothing changes in QGIS's own Python.
"""
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import proc

_LOG = logging.getLogger(__name__)

# (import name, requirement). The import name is what the check runs;
# the requirement is what the installer is asked for.
BASE_PACKAGES: Tuple[Tuple[str, str], ...] = (
    ("numpy", "numpy>=1.26"),
    ("laspy", "laspy>=2.4.0"),
    ("lazrs", "lazrs>=0.6.0"),
    ("shapely", "shapely>=2.0.2"),
)

_LOCK = threading.Lock()
# How often a caller waiting for another one's setup checks for cancellation (s).
_LOCK_POLL_S = 0.1
# Import name -> the files its successful import loaded, with their size and
# modification time, and the interpreter's. A name is trusted without a new
# check only while all those files are unchanged (a few os.stat calls), so a
# package removed or replaced after its check is checked again.
_VERIFIED: Dict[str, Tuple[Tuple[str, int, int], ...]] = {}
_FILES_MARKER = "FILES="
_REPAIR_ADVICE = ("Delete that folder and run the tool again; if it fails the same way, "
                  "report the log on the issue tracker.")


class ToolSetupError(Exception):
    """The tools environment could not be prepared. The message is written
    for the user: what failed and what to do."""


def tools_dir() -> str:
    from .venv_manager import CACHE_DIR, PYTHON_VERSION
    return os.path.join(CACHE_DIR, f"tools_{PYTHON_VERSION}")


def tools_python() -> str:
    """The interpreter of the tools environment (it may not exist yet)."""
    from .venv_manager import get_venv_python_path
    return get_venv_python_path(tools_dir())


def environment_exists() -> bool:
    return os.path.isfile(tools_python())


def _process_context(proxy: bool = True) -> Tuple[dict, dict]:
    """``proxy``: the program downloads something."""
    from .venv_manager import _get_clean_env_for_venv, _get_subprocess_kwargs
    return _get_clean_env_for_venv(proxy), _get_subprocess_kwargs()


def _create(report: Callable[[str], None], cancelled: Callable[[], bool]) -> None:
    """Create the environment: portable Python and uv first when the
    classifiers' Setup has not downloaded them yet."""
    from .python_manager import download_python_standalone, standalone_python_exists
    from .uv_manager import download_uv, uv_exists
    from .venv_manager import CACHE_DIR, blocked_by_policy, create_venv

    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        probe = os.path.join(CACHE_DIR, ".write_test")
        with open(probe, "w", encoding="utf-8") as handle:
            handle.write("test")
        os.remove(probe)
    except OSError as exc:
        raise ToolSetupError(
            f"The plugin's folder {CACHE_DIR} is not writable ({exc}). Set the "
            "AERIAL_LIDAR_CLASSIFIER_CACHE_DIR environment variable to a writable folder "
            "before starting QGIS.") from exc

    report("First use of the tools: preparing their Python environment "
           "(one download of about 100 MB, no admin rights)...")

    def progress(_percent, message):
        if message:
            report(str(message))

    if not standalone_python_exists():
        ok, message = download_python_standalone(progress_callback=progress,
                                                 cancel_check=cancelled)
        if cancelled():
            raise ToolSetupError("Installation cancelled.")
        if not ok:
            # create_venv falls back to QGIS's or the system's Python.
            report(f"The portable Python could not be downloaded ({message}); "
                   "trying the Python already on this computer.")
    if not uv_exists():
        ok, message = download_uv(progress_callback=progress, cancel_check=cancelled)
        if cancelled():
            raise ToolSetupError("Installation cancelled.")
        if not ok and blocked_by_policy(message):
            raise ToolSetupError(blocked_by_policy(message))
        if not ok:
            raise ToolSetupError(
                f"The package installer (uv) could not be downloaded: {message}. Check the "
                "internet connection and the proxy settings of QGIS (Settings > Options > "
                "Network), then run the tool again.")
    ok, message = create_venv(tools_dir(), progress_callback=progress)
    if not ok or not environment_exists():
        raise ToolSetupError(
            f"The tools environment could not be created in {tools_dir()}: {message}")


def _stat(path: str) -> Optional[Tuple[str, int, int]]:
    try:
        info = os.stat(path)
    except OSError:
        return None
    return path, info.st_size, info.st_mtime_ns


def _still_verified(name: str) -> bool:
    """True when every file the last successful import of ``name`` loaded
    is still there, unchanged."""
    fingerprint = _VERIFIED.get(name)
    if not fingerprint:
        return False
    return all(_stat(path) == (path, size, mtime) for path, size, mtime in fingerprint)


def _remember(name: str, files: Sequence[str]) -> None:
    fingerprint = []
    for path in [tools_python(), *files]:
        entry = _stat(path)
        if entry is None:
            # Gone already, or a module without a file: check it every time.
            _VERIFIED.pop(name, None)
            return
        fingerprint.append(entry)
    _VERIFIED[name] = tuple(fingerprint)


# Imports each name, then lists the files of the modules each successful
# import loaded (the package and its submodules, compiled ones included).
_CHECK_CODE = (
    "import importlib, json, sys\n"
    "bad = []\n"
    "for name in sys.argv[1:]:\n"
    "    try:\n"
    "        importlib.import_module(name)\n"
    "    except Exception:\n"
    "        bad.append(name)\n"
    "files = {}\n"
    "for name in sys.argv[1:]:\n"
    "    if name in bad:\n"
    "        continue\n"
    "    found = set()\n"
    "    for key, module in list(sys.modules.items()):\n"
    "        if key == name or key.startswith(name + '.'):\n"
    "            path = getattr(module, '__file__', None)\n"
    "            if isinstance(path, str):\n"
    "                found.add(path)\n"
    "    files[name] = sorted(found)\n"
    "print('MISSING=' + ','.join(bad))\n"
    f"print('{_FILES_MARKER}' + json.dumps(files))\n"
)


def _run_check(cmd: Sequence[str], timeout: float, env: dict, kwargs: dict,
               cancelled: Optional[Callable[[], bool]]) -> proc.CompletedProcess:
    """``proc.run`` for the package check, stopped as soon as ``cancelled``
    returns True (the program is ended, ``ToolSetupError`` is raised).

    Without ``cancelled`` it is ``proc.run`` itself. With it, the program
    writes to two temporary files and is polled every ``_LOCK_POLL_S``.
    """
    if cancelled is None:
        return proc.run(cmd, timeout=timeout, env=env, **kwargs)
    if cancelled():
        raise ToolSetupError("Installation cancelled.")
    folder = tempfile.mkdtemp(prefix="alc_check_")
    out_path = os.path.join(folder, "stdout.txt")
    err_path = os.path.join(folder, "stderr.txt")

    def read(name: str) -> str:
        try:
            with open(name, "r", encoding="utf-8", errors="replace") as handle:
                return handle.read()
        except OSError:
            return ""

    process = None
    try:
        process = proc.Background(cmd, out_path, err_path, env=env, cwd=kwargs.get("cwd"))
        start = time.monotonic()
        while not process.wait(_LOCK_POLL_S):
            if cancelled():
                raise ToolSetupError("Installation cancelled.")
            if time.monotonic() - start >= timeout:
                raise proc.TimeoutExpired(cmd, timeout)
        return proc.CompletedProcess([str(arg) for arg in cmd], process.returncode,
                                     read(out_path), read(err_path))
    finally:
        if process is not None:
            process.stop()
        shutil.rmtree(folder, ignore_errors=True)


def missing_imports(imports: Sequence[str],
                    cancelled: Optional[Callable[[], bool]] = None) -> List[str]:
    """The names of ``imports`` the environment cannot import.

    One short run of its Python: an import that fails for any reason
    (absent, broken, wrong binary) counts as missing, which is what the
    tool would hit. A name that imported before is not run again while
    the files that import loaded are unchanged. ``cancelled`` is polled
    while that run lasts (a first import of large packages can take
    minutes): the run is stopped and ``ToolSetupError`` raised.
    """
    names = [name for name in imports if not _still_verified(name)]
    if not names:
        return []
    for name in names:
        _VERIFIED.pop(name, None)
    env, kwargs = _process_context(proxy=False)
    try:
        result = _run_check([tools_python(), "-c", _CHECK_CODE, *names],
                            300, env, kwargs, cancelled)
    except ToolSetupError:
        raise
    except proc.TimeoutExpired as exc:
        raise ToolSetupError(
            f"The Python of the tools environment ({tools_dir()}) did not finish the "
            "package check within 5 minutes. Run the tool again. If it happens again, "
            f"{_REPAIR_ADVICE[0].lower()}{_REPAIR_ADVICE[1:]}") from exc
    except Exception as exc:
        # Present but unusable (a damaged or half-copied python.exe).
        raise ToolSetupError(
            f"The Python of the tools environment ({tools_dir()}) cannot be started: "
            f"{str(exc)[:300]}\n{_REPAIR_ADVICE}") from exc
    lines = result.stdout.splitlines()
    marker = [line for line in lines if line.startswith("MISSING=")]
    if result.returncode != 0 or not marker:
        detail = (result.stderr or result.stdout or "").strip()[-300:]
        raise ToolSetupError(
            f"The Python of the tools environment ({tools_dir()}) starts but does not "
            f"work (exit code {result.returncode}): {detail}\n{_REPAIR_ADVICE}")
    missing = [name for name in marker[-1][len("MISSING="):].split(",") if name]
    files: Dict[str, List[str]] = {}
    for line in lines:
        if line.startswith(_FILES_MARKER):
            try:
                files = json.loads(line[len(_FILES_MARKER):])
            except ValueError:
                files = {}
    for name in names:
        if name not in missing and isinstance(files.get(name), list) and files[name]:
            _remember(name, files[name])
    return missing


def install(requirements: Sequence[str], label: str,
            report: Optional[Callable[[str], None]] = None,
            cancelled: Optional[Callable[[], bool]] = None,
            timeout: int = 3600, reinstall: Sequence[str] = ()) -> None:
    """Install ``requirements`` (names with version rules, or wheel files)
    into the tools environment. ``reinstall`` names distributions to
    install again even though the installer's records say they are there.
    Raises ``ToolSetupError`` with the reason."""
    from .uv_manager import get_uv_path, uv_exists
    from .venv_manager import (
        _get_pip_install_policy_flags, _get_pip_proxy_args,
        _get_uv_install_policy_flags, _run_pip_install,
    )

    report = report or (lambda text: None)
    env, kwargs = _process_context()
    python_path = tools_python()
    if uv_exists():
        cmd = [get_uv_path(), "pip", "install", "--python", python_path]
        cmd.extend(_get_uv_install_policy_flags())
        for name in reinstall:
            cmd.extend(["--reinstall-package", name])
    else:
        cmd = [python_path, "-m", "pip", "install", "--disable-pip-version-check"]
        cmd.extend(_get_pip_install_policy_flags())
        cmd.extend(_get_pip_proxy_args())
        if reinstall:
            # pip has no per-package reinstall: the caller passes only the
            # requirements of the packages to reinstall.
            cmd.extend(["--force-reinstall", "--no-deps"])
    cmd.extend(requirements)
    report(f"Installing {label} again (files of {', '.join(reinstall)} are missing or "
           "cannot be loaded)..." if reinstall
           else f"Installing {label} (first use only)...")

    def progress(_percent: int, message: str) -> None:
        if message:
            report(message)

    try:
        result = _run_pip_install(
            cmd=cmd, timeout=timeout, env=env, subprocess_kwargs=kwargs, label=label,
            progress_start=0, progress_end=100, progress_callback=progress,
            cancel_check=cancelled,
        )
    except Exception as exc:
        raise ToolSetupError(f"{label} could not be installed: {str(exc)[:400]}") from exc
    if cancelled and cancelled():
        raise ToolSetupError("Installation cancelled.")
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()[-600:]
        raise ToolSetupError(
            f"{label} could not be installed.\n{detail}\n"
            "Check the internet connection and the proxy settings of QGIS (Settings > "
            "Options > Network), then run the tool again. Nothing else on the computer "
            "was changed.")


def ensure(packages: Sequence[Tuple[str, str]], label: str,
           report: Optional[Callable[[str], None]] = None,
           cancelled: Optional[Callable[[], bool]] = None,
           requirements: Optional[Sequence[str]] = None) -> Dict[str, bool]:
    """Make ``packages`` importable in the tools environment, creating it
    and installing what is missing. ``requirements`` replaces what the
    installer is asked for (a wheel file whose dependencies are the
    packages checked). Returns {import name: installed now}. Raises
    ``ToolSetupError``; the message says what to do."""
    report = report or (lambda text: None)
    cancelled = cancelled or (lambda: False)
    _acquire(report, cancelled)
    try:
        # A setup cancelled while it waited for the lock, or during any step
        # below, never reports success: checked on entry and before every return.
        _stop_if_cancelled(cancelled)
        if not environment_exists():
            _VERIFIED.clear()
            _create(report, cancelled)
        imports = [name for name, _requirement in packages]
        missing = missing_imports(imports, cancelled)
        _stop_if_cancelled(cancelled)
        if not missing:
            return {name: False for name in imports}
        wanted = (list(requirements) if requirements is not None
                  else [requirement for name, requirement in packages if name in missing])
        install(wanted, label, report, cancelled)
        still = missing_imports(imports, cancelled)
        if still:
            # The installer goes by its records: a package whose files were
            # removed or damaged after its install (another program, a
            # security scan) still counts as installed. Install those again.
            by_name = dict(packages)
            names = [_distribution(by_name[name]) for name in still]
            if all(names):
                again = [by_name[name] for name in still]
                if _uses_uv():
                    # uv reinstalls only the named packages, within the same resolution.
                    again = list(wanted) + [spec for spec in again if spec not in wanted]
                install(again, label, report, cancelled, reinstall=names)
                still = missing_imports(imports, cancelled)
        _stop_if_cancelled(cancelled)
        if still:
            raise ToolSetupError(
                f"{', '.join(still)} was installed but cannot be imported by the tools "
                f"environment ({tools_dir()}). {_REPAIR_ADVICE}")
        report(f"{label}: ready.")
        return {name: name in missing for name in imports}
    finally:
        _LOCK.release()


def _stop_if_cancelled(cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise ToolSetupError("Installation cancelled.")


def _uses_uv() -> bool:
    """True when ``install`` goes through uv (else through the environment's pip)."""
    from .uv_manager import uv_exists
    return uv_exists()


def _distribution(requirement: str) -> Optional[str]:
    """The distribution name of a requirement such as ``lazrs>=0.6.0``."""
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    return match.group(1) if match else None


def _acquire(report: Callable[[str], None], cancelled: Callable[[], bool]) -> None:
    """Take the setup lock, waiting while another tool prepares the
    environment, and stop waiting as soon as ``cancelled`` returns True."""
    if _LOCK.acquire(blocking=False):
        return
    report("Another tool is checking or preparing the tools environment; waiting for it...")
    while not _LOCK.acquire(timeout=_LOCK_POLL_S):
        if cancelled():
            raise ToolSetupError("Installation cancelled.")
