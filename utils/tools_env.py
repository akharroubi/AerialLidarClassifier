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
import logging
import os
import threading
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
_VERIFIED: set = set()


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


def _process_context() -> Tuple[dict, dict]:
    from .venv_manager import _get_clean_env_for_venv, _get_subprocess_kwargs
    return _get_clean_env_for_venv(), _get_subprocess_kwargs()


def _create(report: Callable[[str], None], cancelled: Callable[[], bool]) -> None:
    """Create the environment: portable Python and uv first when the
    classifiers' Setup has not downloaded them yet."""
    from .python_manager import download_python_standalone, standalone_python_exists
    from .uv_manager import download_uv, uv_exists
    from .venv_manager import CACHE_DIR, create_venv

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
        if not ok:
            raise ToolSetupError(
                f"The package installer (uv) could not be downloaded: {message}. Check the "
                "internet connection and the proxy settings of QGIS (Settings > Options > "
                "Network), then run the tool again.")
    ok, message = create_venv(tools_dir(), progress_callback=progress)
    if not ok or not environment_exists():
        raise ToolSetupError(
            f"The tools environment could not be created in {tools_dir()}: {message}")


def missing_imports(imports: Sequence[str]) -> List[str]:
    """The names of ``imports`` the environment cannot import.

    One short run of its Python: an import that fails for any reason
    (absent, broken, wrong binary) counts as missing, which is what the
    tool would hit.
    """
    names = [name for name in imports if name not in _VERIFIED]
    if not names:
        return []
    env, kwargs = _process_context()
    code = (
        "import importlib, sys\n"
        "bad = []\n"
        "for name in sys.argv[1:]:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except Exception:\n"
        "        bad.append(name)\n"
        "print('MISSING=' + ','.join(bad))\n"
    )
    try:
        result = proc.run([tools_python(), "-c", code, *names], timeout=300, env=env, **kwargs)
    except Exception as exc:
        raise ToolSetupError(f"The tools environment could not be started: {exc}") from exc
    marker = [line for line in result.stdout.splitlines() if line.startswith("MISSING=")]
    if result.returncode != 0 or not marker:
        raise ToolSetupError(
            "The tools environment did not answer the package check: "
            f"{(result.stderr or result.stdout or '').strip()[:300]}")
    missing = [name for name in marker[-1][len("MISSING="):].split(",") if name]
    _VERIFIED.update(name for name in names if name not in missing)
    return missing


def install(requirements: Sequence[str], label: str,
            report: Optional[Callable[[str], None]] = None,
            cancelled: Optional[Callable[[], bool]] = None,
            timeout: int = 3600) -> None:
    """Install ``requirements`` (names with version rules, or wheel files)
    into the tools environment. Raises ``ToolSetupError`` with the reason."""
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
    else:
        cmd = [python_path, "-m", "pip", "install", "--disable-pip-version-check"]
        cmd.extend(_get_pip_install_policy_flags())
        cmd.extend(_get_pip_proxy_args())
    cmd.extend(requirements)
    report(f"Installing {label} (first use only)...")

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
    with _LOCK:
        if not environment_exists():
            _VERIFIED.clear()
            _create(report, cancelled)
        imports = [name for name, _requirement in packages]
        missing = missing_imports(imports)
        if not missing:
            return {name: False for name in imports}
        wanted = (list(requirements) if requirements is not None
                  else [requirement for name, requirement in packages if name in missing])
        install(wanted, label, report, cancelled)
        still = missing_imports(imports)
        if still:
            raise ToolSetupError(
                f"{', '.join(still)} was installed but cannot be imported by the tools "
                f"environment ({tools_dir()}). Delete that folder and run the tool again; "
                "if it fails the same way, report the log on the issue tracker.")
        report(f"{label}: ready.")
        return {name: name in missing for name in imports}
