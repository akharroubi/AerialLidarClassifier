"""Checks of the setup of the tools environment in a real QGIS (headless).

Run with QGIS's Python (python-qgis-ltr.bat on QGIS 3, python-qgis.bat on
QGIS 4):

    python-qgis.bat tests/qgis_setup_env_checks.py

What is checked:
  - cancelling the download of the portable Python or of uv stops it
    within about a second (a server on this computer that answers after
    8 s stands in for a slow connection) and leaves no file behind;
  - a tool waiting for another one's setup stops waiting when cancelled;
  - a package removed after a successful check is checked again, and
    installed again when its installer records are still there;
  - a damaged interpreter of the tools environment gets the same repair
    advice as damaged packages;
  - a setup cancelled while the package check runs stops within about a
    second (the check is ended) and never reports success;
  - on Linux, a system Python of another version than QGIS's is refused
    with what to install, and a python3.X of the right version is found
    (the platform and the interpreters' answers are substituted);
  - the environment of another Python version is not removed while a
    setup builds it: a second process holds its install lock, ends
    normally or is stopped, and a recent environment without a lock is
    left alone until it has been idle;
  - the texts of the interpreter check: no mention of a licence file,
    permissions before antivirus for a refused access.

Everything is written in temporary folders: the plugin's own tools
environment, Python and uv are only read (the portable Python and uv
serve to build a small throw-away environment). No internet access.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from qgis.core import QgsApplication  # noqa: E402

app = QgsApplication([], False)
app.initQgis()

import importlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
import unittest  # noqa: E402
import zipfile  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
from unittest.mock import patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [entry for entry in sys.path
               if entry not in ("", ".") and Path(entry).resolve() != ROOT]
sys.path.insert(0, str(ROOT.parent))


def module(name):
    return importlib.import_module(ROOT.name + "." + name)


pm = module("utils.python_manager")
uv = module("utils.uv_manager")
te = module("utils.tools_env")
proc = module("utils.proc")
venv = module("utils.venv_manager")

SLOW_REPLY_S = 8.0
CANCEL_AFTER_S = 1.0
# Cancel must be seen within about a second; the old blocking request took 8 s.
CANCEL_LIMIT_S = CANCEL_AFTER_S + 1.5
PROBE = "alc_setup_probe"


class _SlowServer:
    """HTTP server on this computer that answers every GET after SLOW_REPLY_S."""

    def __init__(self):
        stop = self.stop = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if stop.wait(SLOW_REPLY_S):
                    return
                try:
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", "4")
                    self.end_headers()
                    self.wfile.write(b"late")
                except OSError:
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.count = 0

    def url(self, name):
        # A new path every time: the QGIS network cache must not answer.
        self.count += 1
        return f"http://127.0.0.1:{self.server.server_port}/{name}-{self.count}-{time.time()}"

    def close(self):
        self.stop.set()
        self.server.shutdown()
        self.server.server_close()


def _cancel_after(seconds):
    start = time.monotonic()
    return lambda: time.monotonic() - start > seconds


def _base_python():
    """An interpreter of this computer to build small test environments
    with: the plugin's portable Python (only read)."""
    if pm.standalone_python_exists():
        return pm.get_standalone_python_path()
    return None


def _environment(extra):
    def context(proxy=True):
        from importlib import import_module
        venv = import_module(ROOT.name + ".utils.venv_manager")
        env = venv._get_clean_env_for_venv(proxy)
        env.update(extra)
        return env, {}
    return context


def _probe_wheel(folder):
    """A pure-Python wheel of the package PROBE, version 1.0."""
    path = Path(folder) / f"{PROBE}-1.0-py3-none-any.whl"
    info = f"{PROBE}-1.0.dist-info"
    files = {
        f"{PROBE}/__init__.py": "VALUE = 1\n",
        f"{PROBE}/part.py": "OTHER = 2\n",
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {PROBE}\nVersion: 1.0\n",
        f"{info}/WHEEL": ("Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\n"
                          "Tag: py3-none-any\n"),
    }
    record = "".join(f"{name},,\n" for name in files) + f"{info}/RECORD,,\n"
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
        archive.writestr(f"{info}/RECORD", record)
    return str(path)


class DownloadCancelChecks(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.server = _SlowServer()

    @classmethod
    def tearDownClass(cls):
        cls.server.close()

    def test_01_python_download_stops_when_cancelled(self):
        with tempfile.TemporaryDirectory() as cache, tempfile.TemporaryDirectory() as temp, \
                patch.object(pm, "CACHE_DIR", cache), \
                patch.object(pm, "STANDALONE_DIR", os.path.join(cache, "python_standalone")), \
                patch.object(pm, "get_download_url", return_value=self.server.url("python")), \
                patch.object(tempfile, "tempdir", temp):
            start = time.monotonic()
            ok, message = pm.download_python_standalone(
                cancel_check=_cancel_after(CANCEL_AFTER_S))
            elapsed = time.monotonic() - start
            print(f"python download cancelled after {elapsed:.3f} s: {message}")
            self.assertFalse(ok)
            self.assertIn("cancelled", message)
            self.assertLess(elapsed, CANCEL_LIMIT_S)
            # Nothing is left that a later setup could take for a Python.
            self.assertEqual(os.listdir(cache), [])
            self.assertEqual(os.listdir(temp), [])
            self.assertFalse(pm.standalone_python_exists())

    def test_02_uv_download_stops_when_cancelled_in_a_worker_thread(self):
        with tempfile.TemporaryDirectory() as cache, tempfile.TemporaryDirectory() as temp, \
                patch.object(uv, "UV_DIR", os.path.join(cache, "uv")), \
                patch.object(uv, "get_uv_download_url", return_value=self.server.url("uv")), \
                patch.object(tempfile, "tempdir", temp):
            outcome = {}

            def worker():
                start = time.monotonic()
                outcome["result"] = uv.download_uv(cancel_check=_cancel_after(CANCEL_AFTER_S))
                outcome["elapsed"] = time.monotonic() - start

            # The tools prepare their environment in a Processing worker thread.
            thread = threading.Thread(target=worker)
            thread.start()
            thread.join(SLOW_REPLY_S + 10)
            self.assertFalse(thread.is_alive())
            ok, message = outcome["result"]
            print(f"uv download cancelled after {outcome['elapsed']:.3f} s: {message}")
            self.assertFalse(ok)
            self.assertIn("cancelled", message)
            self.assertLess(outcome["elapsed"], CANCEL_LIMIT_S)
            self.assertFalse(uv.uv_exists())
            self.assertEqual(os.listdir(cache), [])
            self.assertEqual(os.listdir(temp), [])

    def test_03_a_download_that_is_not_cancelled_is_unchanged(self):
        # Without cancellation the request waits for the reply as before
        # (here a reply that is not the published archive: refused).
        with tempfile.TemporaryDirectory() as cache, tempfile.TemporaryDirectory() as temp, \
                patch.object(uv, "UV_DIR", os.path.join(cache, "uv")), \
                patch.object(uv, "get_uv_download_url", return_value=self.server.url("uv")), \
                patch.object(tempfile, "tempdir", temp):
            start = time.monotonic()
            ok, message = uv.download_uv(cancel_check=lambda: False)
            elapsed = time.monotonic() - start
            self.assertFalse(ok)
            self.assertNotIn("cancelled", message)
            self.assertGreaterEqual(elapsed, SLOW_REPLY_S - 0.5)
            self.assertFalse(uv.uv_exists())
            self.assertEqual(os.listdir(temp), [])


class LockWaitChecks(unittest.TestCase):

    def test_10_a_cancelled_waiter_stops_waiting(self):
        cancel = threading.Event()
        outcome = {}
        lines = []

        def waiter():
            try:
                outcome["result"] = te.ensure(te.BASE_PACKAGES, "base", lines.append, cancel.is_set)
            except te.ToolSetupError as exc:
                outcome["error"] = str(exc)
            outcome["at"] = time.monotonic()

        with tempfile.TemporaryDirectory() as folder, \
                patch.object(te, "tools_dir", return_value=folder), \
                patch.object(te, "_create", side_effect=AssertionError("set up while cancelled")):
            # Another setup holds the lock for 3.5 s.
            te._LOCK.acquire()
            try:
                thread = threading.Thread(target=waiter)
                thread.start()
                time.sleep(0.5)
                cancel.set()
                cancelled_at = time.monotonic()
                thread.join(1.0)
                still_waiting = thread.is_alive()
                thread.join(3.0)
            finally:
                te._LOCK.release()
            thread.join(10)
        self.assertFalse(still_waiting, "the cancelled caller kept waiting for the lock")
        self.assertIn("cancelled", outcome.get("error", ""))
        self.assertLess(outcome["at"] - cancelled_at, 1.0)
        self.assertTrue(any("waiting" in line for line in lines))
        # The lock is free again for the next tool.
        self.assertTrue(te._LOCK.acquire(timeout=1))
        te._LOCK.release()


class ImportCacheChecks(unittest.TestCase):

    def setUp(self):
        te._VERIFIED.clear()

    def tearDown(self):
        te._VERIFIED.clear()

    def test_20_removed_package_is_checked_again(self):
        python = _base_python()
        if python is None:
            self.skipTest("the plugin's portable Python is not installed on this computer")
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder) / PROBE
            package.mkdir()
            (package / "__init__.py").write_text("from . import part\n", encoding="utf-8")
            (package / "part.py").write_text("VALUE = 1\n", encoding="utf-8")
            starts = []
            real_run = proc.run

            def counting_run(cmd, *args, **kwargs):
                starts.append(cmd)
                return real_run(cmd, *args, **kwargs)

            with patch.object(te, "tools_python", return_value=python), \
                    patch.object(te, "_process_context",
                                 _environment({"PYTHONPATH": folder})), \
                    patch.object(te.proc, "run", counting_run):
                self.assertEqual(te.missing_imports([PROBE]), [])
                self.assertEqual(len(starts), 1)
                # Unchanged files: trusted without starting the interpreter.
                self.assertEqual(te.missing_imports([PROBE]), [])
                self.assertEqual(len(starts), 1)
                # Removed after the check (the installer's records may remain).
                moved = Path(folder) / "moved_away"
                package.rename(moved)
                try:
                    self.assertEqual(te.missing_imports([PROBE]), [PROBE])
                    self.assertEqual(len(starts), 2)
                finally:
                    moved.rename(package)
                self.assertEqual(te.missing_imports([PROBE]), [])
                # A replaced submodule (another version) is checked again too.
                time.sleep(0.05)
                (package / "part.py").write_text("VALUE = 22\n", encoding="utf-8")
                self.assertEqual(te.missing_imports([PROBE]), [])
                self.assertEqual(len(starts), 4)

    def test_21_removed_package_is_installed_again(self):
        python = _base_python()
        if python is None or not uv.uv_exists():
            self.skipTest("the plugin's portable Python or uv is not installed on this computer")
        packages = ((PROBE, f"{PROBE}==1.0"),)
        with tempfile.TemporaryDirectory() as folder:
            tools = os.path.join(folder, "tools")
            extra = {"UV_CACHE_DIR": os.path.join(folder, "uv_cache"), "UV_OFFLINE": "1",
                     "UV_PYTHON_DOWNLOADS": "never", "UV_NO_CONFIG": "1"}
            context = _environment(extra)
            env, _kwargs = context()
            made = proc.run([uv.get_uv_path(), "venv", "--python", python, tools],
                            timeout=120, env=env)
            self.assertEqual(made.returncode, 0, made.stderr)
            wheel = _probe_wheel(folder)
            lines = []
            with patch.object(te, "tools_dir", return_value=tools), \
                    patch.object(te, "_process_context", context):
                self.assertEqual(te.ensure(packages, "probe", lines.append,
                                           requirements=[wheel]), {PROBE: True})
                self.assertEqual(te.ensure(packages, "probe", lines.append,
                                           requirements=[wheel]), {PROBE: False})
                installed = next(Path(tools).rglob(f"site-packages/{PROBE}"))
                self.assertTrue(installed.is_dir())
                # Files removed by another program; the installer's records stay.
                moved = installed.with_name("removed_by_someone")
                installed.rename(moved)
                lines.clear()
                self.assertEqual(te.ensure(packages, "probe", lines.append,
                                           requirements=[wheel]), {PROBE: True})
                self.assertTrue((installed / "__init__.py").is_file())
                self.assertTrue(any("again" in line for line in lines), lines)
                check = proc.run([te.tools_python(), "-c", f"import {PROBE}"],
                                 timeout=60, env=env)
                self.assertEqual(check.returncode, 0, check.stderr)


class BrokenInterpreterChecks(unittest.TestCase):

    def setUp(self):
        te._VERIFIED.clear()

    def _broken_tools(self, folder):
        python = Path(te.tools_python())
        python.parent.mkdir(parents=True)
        python.write_bytes(b"MZ half a copy")
        return python

    def test_30_damaged_interpreter_gets_the_repair_advice(self):
        with tempfile.TemporaryDirectory() as folder:
            tools = os.path.join(folder, "tools")
            with patch.object(te, "tools_dir", return_value=tools):
                self._broken_tools(folder)
                self.assertTrue(te.environment_exists())
                with self.assertRaises(te.ToolSetupError) as raised:
                    te.ensure(te.BASE_PACKAGES, "base")
        message = str(raised.exception)
        print(message)
        self.assertIn(tools, message)
        self.assertIn("Delete that folder and run the tool again", message)
        self.assertIn("cannot be started", message)

    def test_31_interpreter_that_fails_at_start_gets_the_repair_advice(self):
        failed = proc.CompletedProcess(["python"], 1, "",
                                       "Fatal Python error: init_fs_encoding")
        with tempfile.TemporaryDirectory() as folder:
            tools = os.path.join(folder, "tools")
            with patch.object(te, "tools_dir", return_value=tools), \
                    patch.object(te, "_run_check", return_value=failed):
                self._broken_tools(folder)
                with self.assertRaises(te.ToolSetupError) as raised:
                    te.ensure(te.BASE_PACKAGES, "base")
        message = str(raised.exception)
        self.assertIn(tools, message)
        self.assertIn("init_fs_encoding", message)
        self.assertIn("Delete that folder and run the tool again", message)


class CheckCancelChecks(unittest.TestCase):
    """The package check of the tools environment can last minutes (first
    import of large packages): cancelling must stop it."""

    SLOW = "alc_slow_probe"
    SLOW_IMPORT_S = 4.0

    def setUp(self):
        te._VERIFIED.clear()

    def tearDown(self):
        te._VERIFIED.clear()

    def test_40_a_setup_cancelled_during_the_package_check_stops(self):
        python = _base_python()
        if python is None:
            self.skipTest("the plugin's portable Python is not installed on this computer")
        with tempfile.TemporaryDirectory() as folder:
            done = Path(folder) / "import_finished.txt"
            (Path(folder) / f"{self.SLOW}.py").write_text(
                "import time\n"
                f"time.sleep({self.SLOW_IMPORT_S})\n"
                f"open({str(done)!r}, 'w').close()\n", encoding="utf-8")
            packages = ((self.SLOW, self.SLOW),)
            outcome = {}
            with patch.object(te, "tools_python", return_value=python), \
                    patch.object(te, "_process_context",
                                 _environment({"PYTHONPATH": folder})), \
                    patch.object(te, "install",
                                 side_effect=AssertionError("installed while cancelled")):
                start = time.monotonic()
                try:
                    outcome["result"] = te.ensure(packages, "slow package", None,
                                                  _cancel_after(CANCEL_AFTER_S))
                except te.ToolSetupError as exc:
                    outcome["error"] = str(exc)
                elapsed = time.monotonic() - start
                print(f"package check cancelled after {elapsed:.3f} s: {outcome}")
                self.assertNotIn("result", outcome, "a cancelled setup reported success")
                self.assertIn("cancelled", outcome.get("error", ""))
                self.assertLess(elapsed, CANCEL_LIMIT_S)
                # The check itself was ended, not left running behind the tool.
                time.sleep(self.SLOW_IMPORT_S + 0.5 - elapsed)
                self.assertFalse(done.exists(), "the package check kept running")
            # The lock is free again for the next tool.
            self.assertTrue(te._LOCK.acquire(timeout=1))
            te._LOCK.release()

    def test_41_a_cancel_that_arrives_as_the_check_ends_is_not_a_success(self):
        cancel = threading.Event()

        def check(imports, cancelled=None):
            cancel.set()        # the user cancels just as the check answers
            return []

        with tempfile.TemporaryDirectory() as folder:
            python = Path(folder) / "python.exe"
            python.write_bytes(b"")
            with patch.object(te, "tools_python", return_value=str(python)), \
                    patch.object(te, "missing_imports", check):
                with self.assertRaises(te.ToolSetupError) as raised:
                    te.ensure(te.BASE_PACKAGES, "base", None, cancel.is_set)
        self.assertIn("cancelled", str(raised.exception))

    def test_42_a_check_that_is_not_cancelled_answers_as_before(self):
        python = _base_python()
        if python is None:
            self.skipTest("the plugin's portable Python is not installed on this computer")
        with patch.object(te, "tools_python", return_value=python), \
                patch.object(te, "_process_context", _environment({})):
            # Through the polled run (a cancel function is given) and the plain one.
            self.assertEqual(te.missing_imports(["json", "alc_no_such_package"], lambda: False),
                             ["alc_no_such_package"])
            te._VERIFIED.clear()
            self.assertEqual(te.missing_imports(["json", "alc_no_such_package"]),
                             ["alc_no_such_package"])


class _HostPython:
    """``sys`` as the installer sees it in a QGIS on Linux with Python
    ``version``; everything else is the real ``sys``."""

    def __init__(self, version, executable=""):
        self.platform = "linux"
        self.version_info = types.SimpleNamespace(major=version[0], minor=version[1], micro=0)
        self.executable = executable
        self.exec_prefix = self.base_exec_prefix = "/alc-test-no-such-prefix"

    def __getattr__(self, name):
        return getattr(sys, name)


class LinuxSystemPythonChecks(unittest.TestCase):
    """The fallback of a Linux setup whose portable Python could not be
    downloaded. The environment's packages are loaded inside QGIS, so the
    Python that builds it must have QGIS's own major.minor version."""

    def _select(self, host, on_path, answers, executable=""):
        """Run the selector in a QGIS with Python ``host``; ``on_path`` maps
        program names to paths, ``answers`` paths to (code, stdout, stderr)."""
        asked = []

        def run(cmd, **_kwargs):
            asked.append(cmd[0])
            code, out, err = answers[cmd[0]]
            return proc.CompletedProcess(list(cmd), code, out, err)

        with patch.object(venv, "sys", _HostPython(host, executable)), \
                patch.object(venv.shutil, "which", lambda name: on_path.get(name)), \
                patch.object(venv, "_get_clean_env_for_venv", return_value={}), \
                patch.object(venv, "_get_subprocess_kwargs", return_value={}), \
                patch.object(venv.proc, "run", run):
            chosen = venv._get_linux_system_python()
            advice = venv._linux_python_advice()
        return chosen, asked, advice

    def test_50_another_minor_version_is_refused_with_what_to_install(self):
        for found, text in (("3 9 20", "3.9.20"), ("3 13 1", "3.13.1")):
            with self.subTest(system_python=text):
                chosen, asked, advice = self._select(
                    (3, 12), {"python3": "/usr/bin/python3"},
                    {"/usr/bin/python3": (0, found + "\n", "")})
                self.assertIsNone(chosen, "a Python of another version than QGIS's was accepted")
                self.assertEqual(asked, ["/usr/bin/python3"])
                print(advice)
                self.assertIn("QGIS runs Python 3.12", advice)
                self.assertIn(f"{text} (/usr/bin/python3)", advice)
                self.assertIn("python3.12-venv", advice)
                self.assertNotIn("\u2014", advice)

    def test_51_a_python_of_the_same_version_is_found_by_its_name(self):
        chosen, asked, _advice = self._select(
            (3, 12), {"python3": "/usr/bin/python3", "python3.12": "/usr/bin/python3.12"},
            {"/usr/bin/python3": (0, "3 9 20\n", ""),
             "/usr/bin/python3.12": (0, "3 12 3\n", "")})
        self.assertEqual(chosen, "/usr/bin/python3.12")
        self.assertEqual(asked[0], "/usr/bin/python3.12")
        # The usual case: python3 is QGIS's version (any micro release).
        chosen, _asked, _advice = self._select(
            (3, 12), {"python3": "/usr/bin/python3"}, {"/usr/bin/python3": (0, "3 12 9\n", "")})
        self.assertEqual(chosen, "/usr/bin/python3")

    def test_52_the_right_version_without_venv_gets_the_venv_advice(self):
        chosen, _asked, advice = self._select(
            (3, 12), {"python3": "/usr/bin/python3"},
            {"/usr/bin/python3": (1, "3 12 3\n", "ModuleNotFoundError: No module named 'venv'")})
        self.assertIsNone(chosen)
        self.assertIn("has no venv module", advice)
        self.assertIn("python3.12-venv", advice)
        chosen, _asked, advice = self._select((3, 12), {}, {})
        self.assertIsNone(chosen)
        self.assertIn("No Python 3.12 was found", advice)

    def test_54_the_qgis_program_itself_is_never_started_as_a_python(self):
        with tempfile.TemporaryDirectory() as folder:
            program = os.path.join(folder, "qgis")
            interpreter = os.path.join(folder, "python3.12")
            for path in (program, interpreter):
                Path(path).write_bytes(b"")
            mismatch = {"/usr/bin/python3": (0, "3 9 20\n", "")}
            # sys.executable is the QGIS program: not a candidate.
            chosen, asked, _advice = self._select(
                (3, 12), {"python3": "/usr/bin/python3"}, mismatch, executable=program)
            self.assertIsNone(chosen)
            self.assertEqual(asked, ["/usr/bin/python3"])
            # sys.executable is a Python of QGIS's version: tried after PATH.
            real = os.path.realpath(interpreter)
            chosen, asked, _advice = self._select(
                (3, 12), {"python3": "/usr/bin/python3"},
                dict(mismatch, **{real: (0, "3 12 3\n", "")}), executable=interpreter)
            self.assertEqual(chosen, real)
            self.assertEqual(asked, ["/usr/bin/python3", real])

    def test_53_the_setup_reports_the_mismatch_instead_of_building(self):
        pm_module = module("utils.python_manager")

        def run(cmd, **_kwargs):
            return proc.CompletedProcess(list(cmd), 0, "3 9 20\n", "")

        with tempfile.TemporaryDirectory() as cache, \
                patch.object(venv, "CACHE_DIR", cache), \
                patch.object(venv, "VENV_DIR", os.path.join(cache, "venv_py3.12")), \
                patch.object(venv, "sys", _HostPython((3, 12))), \
                patch.object(venv, "_log_system_info"), \
                patch.object(venv, "_check_rosetta_warning", return_value=None), \
                patch.object(venv.shutil, "which",
                             lambda name: "/usr/bin/python3" if name == "python3" else None), \
                patch.object(venv, "_get_clean_env_for_venv", return_value={}), \
                patch.object(venv, "_get_subprocess_kwargs", return_value={}), \
                patch.object(venv.proc, "run", run), \
                patch.object(pm_module, "standalone_python_exists", return_value=False), \
                patch.object(pm_module, "download_python_standalone",
                             return_value=(False, "offline")), \
                patch.object(venv, "create_venv",
                             side_effect=AssertionError("built with another Python")):
            ok, message = venv.create_venv_and_install()
            print(message)
            self.assertFalse(ok)
            self.assertIn("offline", message)
            self.assertIn("QGIS runs Python 3.12", message)
            self.assertIn("3.9.20 (/usr/bin/python3)", message)
            with self.assertRaises(RuntimeError) as raised:
                venv._get_system_python()
            self.assertIn("3.9.20 (/usr/bin/python3)", str(raised.exception))
            # Nothing is left behind, the install lock included.
            self.assertEqual(os.listdir(cache), [])


# A second process, as another QGIS with another Python version would be:
# it holds the install lock of its environment until its input is closed.
_HOLD_LOCK = (
    "import importlib, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "v = importlib.import_module(sys.argv[2] + '.utils.venv_manager')\n"
    "v.CACHE_DIR = sys.argv[3]\n"
    "v._INSTALL_LOCK_BEAT_S = 0.2\n"
    "with v._install_lock(sys.argv[4]):\n"
    "    print('LOCKED', flush=True)\n"
    "    sys.stdin.readline()\n"
    "print('RELEASED', flush=True)\n"
)


def _age(path, seconds):
    """Give ``path`` and everything in it a modification time in the past."""
    past = time.time() - seconds
    for folder, _dirs, files in os.walk(path):
        for name in files:
            os.utime(os.path.join(folder, name), (past, past))
        os.utime(folder, (past, past))


class SiblingEnvironmentChecks(unittest.TestCase):
    """Cleanup after a setup: the environment of another Python version is
    removed only when nothing shows that a setup is building it."""

    OTHER = "venv_py3.99"

    def _sibling(self, cache, age_s=None):
        """An environment as a setup leaves it before its last step: built,
        with packages, without the final install marker."""
        path = Path(cache) / self.OTHER
        (path / "Lib" / "site-packages" / "torch").mkdir(parents=True)
        (path / "pyvenv.cfg").write_text("version = 3.99.0\n", encoding="utf-8")
        if age_s:
            _age(str(path), age_s)
        return path

    def _holder(self, cache, sibling):
        child = subprocess.Popen(
            [sys.executable, "-c", _HOLD_LOCK, str(ROOT.parent), ROOT.name, cache, str(sibling)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        line = child.stdout.readline().strip()
        if line != "LOCKED":
            child.kill()
            self.fail(f"the second process did not take the lock: {line!r} "
                      f"{child.stderr.read()[-600:]}")
        return child

    def test_60_an_environment_another_process_is_building_is_kept(self):
        with tempfile.TemporaryDirectory() as cache, patch.object(venv, "CACHE_DIR", cache):
            # Idle for two days: only the lock of the other process protects it.
            sibling = self._sibling(cache, age_s=2 * 86400)
            child = self._holder(cache, sibling)
            try:
                lock = venv._read_install_lock(str(sibling))
                self.assertEqual(lock.get("pid"), child.pid)
                self.assertIn("started_at", lock)
                for _ in range(3):      # the lock stays live while the setup lasts
                    self.assertEqual(venv.cleanup_old_venv_directories(), [])
                    self.assertTrue((sibling / "pyvenv.cfg").is_file())
                    time.sleep(0.4)
                child.stdin.close()     # the other setup ends
                self.assertEqual(child.wait(timeout=30), 0)
            finally:
                if child.poll() is None:
                    child.kill()
                for stream in (child.stdout, child.stderr):
                    stream.close()
            self.assertFalse(os.path.exists(venv._install_lock_path(str(sibling))))
            # No lock, no marker, idle for two days: removed as before.
            removed = venv.cleanup_old_venv_directories()
            self.assertEqual([Path(p).name for p in removed], [self.OTHER])
            self.assertFalse(sibling.exists())

    def test_61_the_lock_of_a_setup_that_was_stopped_expires(self):
        with tempfile.TemporaryDirectory() as cache, patch.object(venv, "CACHE_DIR", cache):
            sibling = self._sibling(cache, age_s=2 * 86400)
            child = self._holder(cache, sibling)
            try:
                child.kill()            # QGIS closed or crashed during its setup
                child.wait(timeout=30)
            finally:
                for stream in (child.stdin, child.stdout, child.stderr):
                    stream.close()
            lock_path = venv._install_lock_path(str(sibling))
            self.assertTrue(os.path.isfile(lock_path), "the stopped setup left its lock")
            # Refreshed a moment ago: still taken for a running setup.
            self.assertEqual(venv.cleanup_old_venv_directories(), [])
            self.assertTrue(sibling.exists())
            # Not refreshed for longer than the limit: it no longer counts.
            with patch.object(venv, "_INSTALL_LOCK_STALE_S", 0.5):
                time.sleep(0.8)
                self.assertIsNone(venv._read_install_lock(str(sibling)))
                removed = venv.cleanup_old_venv_directories()
            self.assertEqual([Path(p).name for p in removed], [self.OTHER])
            self.assertFalse(os.path.exists(lock_path), "the stale lock was left behind")

    def test_62_a_recent_environment_without_a_lock_waits_until_it_is_idle(self):
        """A setup run by a plugin version that writes no lock."""
        with tempfile.TemporaryDirectory() as cache, patch.object(venv, "CACHE_DIR", cache):
            sibling = self._sibling(cache)
            self.assertEqual(venv.cleanup_old_venv_directories(), [],
                             "an environment that may still be installing was removed")
            self.assertTrue((sibling / "pyvenv.cfg").is_file())
            # A package added a moment ago in an otherwise old environment.
            _age(str(sibling), 2 * 86400)
            (sibling / "Lib" / "site-packages" / "laspy").mkdir()
            self.assertEqual(venv.cleanup_old_venv_directories(), [])
            # Idle for less, then for more than the limit.
            _age(str(sibling), venv._SIBLING_IDLE_BEFORE_REMOVAL_S - 600)
            self.assertEqual(venv.cleanup_old_venv_directories(), [])
            _age(str(sibling), venv._SIBLING_IDLE_BEFORE_REMOVAL_S + 600)
            removed = venv.cleanup_old_venv_directories()
            self.assertEqual([Path(p).name for p in removed], [self.OTHER])

    def test_63_environments_in_use_or_outdated_are_handled_as_before(self):
        with tempfile.TemporaryDirectory() as cache, patch.object(venv, "CACHE_DIR", cache):
            current = self._sibling(cache)
            with open(current / venv._INSTALL_MARKER_FILENAME, "w", encoding="utf-8") as f:
                json.dump({"install_schema_version": venv._INSTALL_SCHEMA_VERSION}, f)
            outdated = Path(cache) / "venv_py3.98"
            outdated.mkdir()
            with open(outdated / venv._INSTALL_MARKER_FILENAME, "w", encoding="utf-8") as f:
                json.dump({"install_schema_version": "old-schema"}, f)
            own = Path(cache) / f"venv_{venv.PYTHON_VERSION}"
            own.mkdir()
            removed = venv.cleanup_old_venv_directories()
            # A finished environment of an older pipeline is rebuilt at its
            # next use anyway: removed, however recent. The current ones stay.
            self.assertEqual([Path(p).name for p in removed], ["venv_py3.98"])
            self.assertTrue(current.exists() and own.exists())

    def test_64_a_setup_holds_the_lock_of_its_own_environment(self):
        seen = {}

        def setup(**_kwargs):
            seen["lock"] = venv._read_install_lock(venv.VENV_DIR)
            seen["file"] = os.path.isfile(venv._install_lock_path(venv.VENV_DIR))
            return False, "stopped by the test"

        with tempfile.TemporaryDirectory() as cache, patch.object(venv, "CACHE_DIR", cache), \
                patch.object(venv, "VENV_DIR", os.path.join(cache, "venv_py3.97")), \
                patch.object(venv, "_create_venv_and_install", setup):
            self.assertEqual(venv.create_venv_and_install(), (False, "stopped by the test"))
            self.assertTrue(seen["file"])
            self.assertEqual(seen["lock"].get("pid"), os.getpid())
            self.assertEqual(seen["lock"].get("environment"), "venv_py3.97")
            # Released when the setup ends, whatever its result.
            self.assertEqual(os.listdir(cache), [])


class _SetupProcess:
    """Another QGIS running the real Setup worker on the plugin folder
    ``cache`` (tests/_setup_lock_child.py): its lines are read as they come."""

    WAITING = "Another QGIS is installing the AI dependencies in the same folder"

    def __init__(self, cache, mode="build", outcome="ready", cuda=False):
        import queue
        env = dict(os.environ, AERIAL_LIDAR_CLASSIFIER_CACHE_DIR=cache, PYTHONUNBUFFERED="1")
        self.child = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve().parent / "_setup_lock_child.py"),
             str(ROOT.parent), ROOT.name, mode, outcome, "cuda" if cuda else "cpu"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", env=env)
        self.lines = []
        self._queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.child.stdout:
            self._queue.put(line.rstrip("\n"))
        self._queue.put(None)

    def wait_for(self, *starts, timeout=90.0):
        """The first line that starts with one of ``starts`` (None when the
        process ended or the time ran out first)."""
        import queue
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = self._queue.get(timeout=max(0.05, deadline - time.monotonic()))
            except queue.Empty:
                return None
            if line is None:
                self._queue.put(None)
                return None
            self.lines.append(line)
            if line.startswith(starts):
                return line
            if time.monotonic() > deadline:
                return None

    def said(self, text):
        return any(text in line for line in self.lines)

    def send(self, command):
        self.child.stdin.write(command + "\n")
        self.child.stdin.flush()

    def end(self):
        if self.child.poll() is None:
            try:
                self.child.stdin.close()
            except OSError:
                pass
            try:
                self.child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait(timeout=30)
        for stream in (self.child.stdin, self.child.stdout):
            with __import__("contextlib").suppress(OSError, ValueError):
                stream.close()

    def log(self):
        return "\n".join(self.lines[-40:])


class SameEnvironmentChecks(unittest.TestCase):
    """SET-04 of the review of 1.4.0: QGIS 3.44 and QGIS 4.2 both run Python
    3.12 and set up the same environment. A setup started in the second one
    removed the environment the first one was building. Two real processes
    run the real Setup worker on one plugin folder; only the long step of
    each is a stand-in the test ends when it chooses."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.cache = self.folder.name
        self.venv_dir = Path(self.cache) / f"venv_{venv.PYTHON_VERSION}"
        self.processes = []

    def tearDown(self):
        for process in self.processes:
            if process.child.poll() is None:
                process.child.kill()
            process.end()
        self.folder.cleanup()

    def start(self, **kwargs):
        process = _SetupProcess(self.cache, **kwargs)
        self.processes.append(process)
        return process

    def building(self, process):
        line = process.wait_for("BUILDING", "DONE")
        self.assertTrue(line and line.startswith("BUILDING"),
                        f"the setup did not reach its long step: {line!r}\n{process.log()}")
        return Path(self.venv_dir) / f"made_by_{line.split()[1]}.txt"

    def assert_waits(self, first, second, own):
        """``second`` says that it waits and removes nothing of ``first``'s
        environment while ``first`` works."""
        line = second.wait_for(f"PROGRESS 0 {second.WAITING}", "BUILDING", "DONE")
        print(f"MEASURE second setup: {line!r}", flush=True)
        self.assertTrue(own.is_file(), "the second setup removed the environment the first one "
                                       f"was building\n{second.log()}")
        self.assertTrue(line and second.WAITING in line,
                        f"the second setup did not wait for the first one: {line!r}\n{second.log()}")
        self.assertIn(str(self.venv_dir), line)
        self.assertIn("Click Cancel to stop waiting", line)
        # It keeps waiting while the first one works.
        self.assertIsNone(second.wait_for("BUILDING", "DONE", "PROGRESS 1 Removing", timeout=3.0),
                          second.log())
        self.assertTrue(own.is_file())
        self.assertIsNone(first.child.poll())

    def test_65_a_second_setup_of_the_same_environment_waits_and_uses_it(self):
        first = self.start()
        own = self.building(first)
        second = self.start()
        self.assert_waits(first, second, own)
        first.send("go")
        self.assertEqual(first.wait_for("DONE"), "DONE True Virtual environment ready", first.log())
        done = second.wait_for("DONE")
        print(f"MEASURE second setup after the first one: {done!r}", flush=True)
        self.assertTrue(done and done.startswith("DONE True Another QGIS installed the CPU version "
                                                 "of the AI dependencies"), second.log())
        self.assertNotIn("To install the", done)
        # Nothing was built again: the first one's environment is the one in use.
        self.assertFalse(second.said("BUILDING") or second.said("Removing previous"), second.log())
        self.assertTrue(own.is_file())
        self.assertEqual(sorted(p.name for p in self.venv_dir.glob("made_by_*")), [own.name])
        self.assertEqual(sorted(p.name for p in Path(self.cache).glob(".setup_*")), [])

    def test_66_cancel_stops_the_wait_at_once_and_removes_nothing(self):
        first = self.start()
        own = self.building(first)
        second = self.start()
        self.assert_waits(first, second, own)
        cancelled_at = time.monotonic()
        second.send("cancel")
        done = second.wait_for("DONE", timeout=30)
        elapsed = time.monotonic() - cancelled_at
        print(f"MEASURE wait cancelled after {elapsed:.3f} s: {done!r}", flush=True)
        self.assertEqual(done, "DONE False Installation cancelled", second.log())
        self.assertLess(elapsed, CANCEL_LIMIT_S)
        self.assertTrue(own.is_file())
        # The first setup ends as if it had been alone.
        first.send("go")
        self.assertEqual(first.wait_for("DONE"), "DONE True Virtual environment ready", first.log())
        self.assertTrue(own.is_file())

    def test_67_a_setup_that_was_stopped_does_not_block_the_next_one(self):
        first = self.start(outcome="fail")
        own = self.building(first)
        first.child.kill()          # QGIS closed or crashed during its setup
        first.child.wait(timeout=30)
        second = self.start()
        line = second.wait_for(f"PROGRESS 0 {second.WAITING}", "BUILDING", "DONE")
        self.assertTrue(line and line.startswith("BUILDING"), f"{line!r}\n{second.log()}")
        self.assertFalse(second.said(second.WAITING), second.log())
        # The environment the stopped setup left unfinished was removed and built again.
        self.assertTrue(second.said("Removing previous virtual environment"), second.log())
        self.assertFalse(own.exists())
        second.send("go")
        self.assertEqual(second.wait_for("DONE"), "DONE True Virtual environment ready", second.log())

    def test_68_a_waiting_setup_goes_on_when_the_first_one_failed(self):
        first = self.start(outcome="fail")
        own = self.building(first)
        second = self.start()
        self.assert_waits(first, second, own)
        first.send("go")
        self.assertEqual(first.wait_for("DONE"), "DONE False failed by the test", first.log())
        # Nothing usable was left: the second one sets the environment up itself.
        self.building(second)
        self.assertTrue(second.said("Removing previous virtual environment"), second.log())
        second.send("go")
        self.assertEqual(second.wait_for("DONE"), "DONE True Virtual environment ready", second.log())

    def test_69_adding_packages_in_place_is_protected_too(self):
        """A QGIS adds spconv to the environment (RTX 50 series) while the
        other one is asked for a reinstall, which removes the environment."""
        _fake_environment(self.cache, marker=_marker(cuda_mode="cuda", cuda_index="cu128"))
        first = self.start(mode="complete", cuda=True)
        own = self.building(first)
        self.assertTrue(first.said("Adding spconv"), first.log())
        second = self.start()
        self.assert_waits(first, second, own)
        first.send("go")
        done = first.wait_for("DONE")
        self.assertTrue(done and done.startswith("DONE False spconv-cu126 could not be added"),
                        first.log())
        # The completed environment is ready: the CPU setup uses it and says how to change.
        done = second.wait_for("DONE")
        print(f"MEASURE second setup after a completion: {done!r}", flush=True)
        self.assertTrue(done and done.startswith("DONE True Another QGIS installed the GPU (CUDA) "
                                                 "version of the AI dependencies"), second.log())
        self.assertIn("To install the CPU version instead, close the other QGIS", done)
        self.assertTrue(own.is_file())
        self.assertFalse(second.said("BUILDING"), second.log())

    def test_69b_the_lock_is_taken_again_by_the_thread_that_holds_it(self):
        """The worker holds the lock around create_venv_and_install and
        complete_venv_packages, which take it too: no wait on itself."""
        reports = []
        with patch.object(venv, "CACHE_DIR", self.cache), \
                patch.object(venv, "VENV_DIR", str(self.venv_dir)), \
                patch.object(venv, "_create_venv_and_install", return_value=(False, "inner")):
            with venv.setup_lock(report=reports.append) as waited:
                self.assertFalse(waited)
                lock_file = venv._setup_lock_path(str(self.venv_dir))
                self.assertTrue(os.path.isfile(lock_file))
                start = time.monotonic()
                self.assertEqual(venv.create_venv_and_install(progress_callback=lambda p, m: reports.append(m)),
                                 (False, "inner"))
                self.assertLess(time.monotonic() - start, 2.0)
                # Another thread of this process waits like another QGIS.
                outcome = {}
                stop = threading.Event()

                def other():
                    try:
                        with venv.setup_lock(cancel_check=stop.is_set, report=reports.append):
                            outcome["entered"] = True
                    except venv.SetupCancelled:
                        outcome["cancelled"] = True
                thread = threading.Thread(target=other)
                thread.start()
                time.sleep(1.0)
                self.assertNotIn("entered", outcome)
                stop.set()
                thread.join(5)
                self.assertEqual(outcome, {"cancelled": True})
            self.assertFalse(os.path.exists(lock_file))
        self.assertEqual(sum(_SetupProcess.WAITING in r for r in reports), 1, reports)


class WorkingFolderChecks(unittest.TestCase):
    """QGIS that was started by a double click on a project works in the
    folder of that project, which somebody else may have made."""

    def test_72_a_program_of_the_working_folder_is_not_taken(self):
        with patch.object(venv.shutil, "which", return_value=".\\nvidia-smi.EXE"):
            found = venv._find_nvidia_smi()
        self.assertTrue(found is None or os.path.isabs(found), found)
        with patch.object(venv.shutil, "which", return_value=sys.executable):
            self.assertEqual(venv._find_nvidia_smi(), sys.executable)

    def test_73_helpers_work_in_the_folder_of_the_plugin(self):
        self.assertEqual(pm._get_subprocess_kwargs(), {"cwd": pm.CACHE_DIR})
        self.assertTrue(os.path.isdir(pm.CACHE_DIR))
        self.assertEqual(venv._get_subprocess_kwargs(), {"cwd": venv.CACHE_DIR})

    def test_74_a_socks_proxy_stops_downloads_only(self):
        from importlib import import_module
        from qgis.core import QgsSettings
        process = import_module(ROOT.name + ".utils.tool_process")
        tools = import_module(ROOT.name + ".utils.tools_env")
        settings = QgsSettings()
        names = ("proxy/proxyEnabled", "proxy/proxyType", "proxy/proxyHost", "proxy/proxyPort")
        before = {name: settings.value(name) for name in names}
        kept = {name: os.environ.pop(name) for name in ("HTTP_PROXY", "HTTPS_PROXY") if name in os.environ}
        try:
            for kind, value in zip(names, (True, "Socks5Proxy", "127.0.0.1", "1080")):
                settings.setValue(kind, value)
            with self.assertRaises(RuntimeError):
                venv._get_clean_env_for_venv()
            for env in (process.tool_environment(), tools._process_context(proxy=False)[0]):
                self.assertFalse({"HTTP_PROXY", "HTTPS_PROXY"} & set(env))
            settings.setValue("proxy/proxyType", "HttpProxy")
            self.assertEqual(venv._get_clean_env_for_venv()["HTTPS_PROXY"], "http://127.0.0.1:1080")
            self.assertNotIn("HTTPS_PROXY", process.tool_environment())
        finally:
            os.environ.update(kept)
            for name, value in before.items():
                if value is None:
                    settings.remove(name)
                else:
                    settings.setValue(name, value)


class _PackageIndex:
    """PyTorch's index in small, on this computer: three wheels, served as the
    real one does (metadata beside each wheel, an ETag). ``served`` counts how
    often each wheel was sent."""

    def __init__(self):
        import hashlib
        import io

        files = self.files = {}
        served = self.served = {}

        def add(project, version, requires=(), size=0):
            name = f"{project}-{version}-py3-none-any.whl"
            info = f"{project}-{version}.dist-info"
            metadata = (f"Metadata-Version: 2.1\nName: {project}\nVersion: {version}\n"
                        + "".join(f"Requires-Dist: {item}\n" for item in requires)).encode()
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as wheel:
                wheel.writestr(f"{project}/__init__.py", "")
                wheel.writestr(f"{project}/data.bin", os.urandom(size))
                wheel.writestr(f"{info}/METADATA", metadata)
                wheel.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\n"
                                                "Root-Is-Purelib: true\nTag: py3-none-any\n")
                wheel.writestr(f"{info}/RECORD", "".join(f"{item},,\n" for item in (
                    f"{project}/__init__.py", f"{project}/data.bin", f"{info}/METADATA",
                    f"{info}/WHEEL", f"{info}/RECORD")))
            data = data.getvalue()
            base, url_name = f"/whl/cu126/{project}/", name.replace("+", "%2B")
            files[base + url_name] = data
            files[base + url_name + ".metadata"] = metadata
            files[base] = (f'<a href="{url_name}#sha256={hashlib.sha256(data).hexdigest()}" '
                           f'data-dist-info-metadata="sha256={hashlib.sha256(metadata).hexdigest()}">'
                           f'{name}</a>').encode()
        add("torch", "2.14.0+cu126", size=300000)
        add("torchvision", "0.29.0+cu126", ("numpy", "torch==2.14.0"))
        add("numpy", "2.2.6")

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                data = files.get(self.path)
                if data is None:
                    self.send_error(404)
                    return
                tag = '"' + hashlib.sha256(data).hexdigest()[:20] + '"'
                same = self.headers.get("If-None-Match") == tag
                self.send_response(304 if same else 200)
                self.send_header("ETag", tag)
                if not same:
                    self.send_header("Content-Type", "text/html" if self.path.endswith("/")
                                     else "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if not same:
                    if self.path.endswith(".whl"):
                        project = self.path.split("/")[-2]
                        served[project] = served.get(project, 0) + 1
                    self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/whl/"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class SlowLineChecks(unittest.TestCase):
    """The GPU version of PyTorch (2.5 GB) was stopped after 40 minutes, however
    far it was, and the next Setup started from its first byte."""

    WRITER = ("import sys, time\n"
              "with open(sys.argv[1], 'wb', buffering=0) as f:\n"
              "    for _ in range(int(sys.argv[2])):\n"
              "        f.write(b'x' * 1000); time.sleep(0.25)\n"
              "    time.sleep(float(sys.argv[3]))\n")

    def _write(self, folder, pieces, then_silent, watch=True):
        python = _base_python() or sys.executable
        with patch.object(venv, "_SILENCE_LIMIT_S", 5.0), patch.object(venv, "_SILENCE_LOOK_S", 0.5):
            return venv._run_pip_install(
                [python, "-c", self.WRITER, os.path.join(folder, "part"), str(pieces), str(then_silent)],
                timeout=3, env=venv._get_clean_env_for_venv(), subprocess_kwargs={},
                label="x", progress_start=0, progress_end=1,
                **({"watch": (folder,)} if watch else {}))

    def test_90_a_slow_download_goes_on_while_something_arrives(self):
        with tempfile.TemporaryDirectory() as folder:
            start = time.monotonic()
            result = self._write(folder, 36, 0)         # 9 s, three times the limit in ``timeout``
            print(f"MEASURE slow writer ended after {time.monotonic() - start:.1f} s", flush=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(os.path.getsize(os.path.join(folder, "part")), 36000)

    def test_91_a_download_that_stands_still_is_stopped(self):
        with tempfile.TemporaryDirectory() as folder:
            start = time.monotonic()
            with self.assertRaises(proc.TimeoutExpired):
                self._write(folder, 4, 300)
            self.assertLess(time.monotonic() - start, 60)

    def test_92_what_arrived_is_not_downloaded_again(self):
        """The plugin's own commands and its real uv, against an index on this
        computer: a setup that fails after PyTorch, then a second one."""
        python = _base_python()
        if python is None or not uv.uv_exists():
            self.skipTest("the plugin's portable Python or uv is not installed on this computer")
        clean, real_pip = venv._get_clean_env_for_venv, venv._run_pip_install
        index = _PackageIndex()
        try:
            with tempfile.TemporaryDirectory() as cache:
                def pip(cmd, **kwargs):
                    if "--index-url" not in cmd:        # the packages that follow, from PyPI
                        return types.SimpleNamespace(returncode=1, stdout="",
                                                     stderr="invalid peer certificate: UnknownIssuer")
                    cmd = [a.replace("https://download.pytorch.org/whl/", index.url) for a in cmd]
                    return real_pip(cmd, **kwargs)

                def env(*_args, **_kwargs):
                    values = clean(False)
                    values.update(UV_NO_CONFIG="1", UV_PYTHON_DOWNLOADS="never",
                                  UV_CACHE_DIR=os.path.join(cache, "the_cache_of_uv"),
                                  NO_PROXY="127.0.0.1")
                    return values
                with patch.object(venv, "CACHE_DIR", cache), \
                        patch.object(venv, "_host_numpy_version", return_value=None), \
                        patch.object(venv, "_get_clean_env_for_venv", env), \
                        patch.object(venv, "_run_pip_install", side_effect=pip), \
                        patch.object(venv, "detect_nvidia_gpu", return_value=(True, {"name": "A10"})), \
                        patch.object(venv, "_select_cuda_index", return_value="cu126"):
                    for number in (1, 2):
                        folder = os.path.join(cache, f"venv_{number}")
                        made = proc.run([uv.get_uv_path(), "venv", "--python", python, folder],
                                        timeout=120, env=env())
                        self.assertEqual(made.returncode, 0, made.stderr)
                        ok, message = venv.install_dependencies(venv_dir=folder, cuda_enabled=True)
                        self.assertFalse(ok)
                        self.assertIn("SSL certificate error", message)
                        got = venv._get_installed_versions(
                            venv.get_venv_python_path(folder), ("torch", "torchvision"), env(), {})
                        print(f"MEASURE setup {number}: {got}, sent so far: {index.served}", flush=True)
                        self.assertEqual(got, {"torch": "2.14.0+cu126", "torchvision": "0.29.0+cu126"})
                    self.assertEqual(index.served["torch"], 1, "PyTorch was downloaded again")
                    kept = getattr(venv, "_download_cache_dir", lambda: "")()
                    self.assertTrue(os.path.isdir(kept))
                    venv._forget_downloads()            # as a setup that succeeds does
                    self.assertFalse(os.path.exists(kept))
                    self.assertTrue(os.path.getsize(os.path.join(
                        venv.get_venv_site_packages(folder), "torch", "data.bin")) == 300000)
        finally:
            index.close()

    def test_93_downloads_are_removed_with_success_and_kept_after_a_network_failure(self):
        python_manager = module("utils.python_manager")

        def setup(install, verified=(True, "ready")):
            with tempfile.TemporaryDirectory() as cache, patch.object(venv, "CACHE_DIR", cache), \
                    patch.object(venv, "VENV_DIR", os.path.join(cache, "venv_py3.97")), \
                    patch.object(python_manager, "standalone_python_exists", return_value=True), \
                    patch.object(uv, "uv_exists", return_value=True), \
                    patch.object(venv, "_log_system_info"), \
                    patch.object(venv, "venv_exists", return_value=True), \
                    patch.object(venv, "install_dependencies", return_value=install), \
                    patch.object(venv, "verify_venv", return_value=verified), \
                    patch.object(venv, "_quick_check_packages", return_value=(True, "")), \
                    patch.object(venv, "_get_installed_versions", return_value={}), \
                    patch.object(venv, "_write_install_marker"), \
                    patch.object(venv, "_write_deps_hash"), patch.object(venv, "_write_cuda_flag"):
                kept = Path(venv._download_cache_dir())
                (kept / "archive-v0").mkdir(parents=True)
                (kept / ".tmpAbC").mkdir()
                result = venv._create_venv_and_install()
                return result[0], sorted(p.name for p in kept.iterdir()) if kept.is_dir() else None
        self.assertEqual(setup((True, "ok")), (True, None))
        self.assertEqual(setup((False, venv._format_network_help("timm"))), (False, ["archive-v0"]))
        self.assertEqual(setup((True, "ok"), (False, "Package torch is broken")), (False, None))

    def test_94_network_failures_say_what_to_check(self):
        for text in ("error: Failed to fetch: `https://pypi.org/simple/timm/`\n  Caused by: Request failed "
                     "after 3 retries\n  Caused by: error sending request for url (https://pypi.org/simple/timm/)"
                     "\n  Caused by: operation timed out",
                     "Failed to download distribution due to network timeout. Try increasing UV_HTTP_TIMEOUT"):
            self.assertTrue(venv._is_network_error(text), text)
        refused = ("error sending request for url (https://download.pytorch.org/whl/cu126/torch/)\n"
                   "  Caused by: client error (Connect)\n  Caused by: proxy authorization required")
        self.assertTrue(venv._is_proxy_auth_error(refused))
        self.assertFalse(venv._is_network_error(refused))
        for text in (venv._format_network_help("torch"), venv._format_proxy_login_help("torch")):
            self.assertIn("Settings > Options > Network", text)
            self.assertIn("click Reinstall Dependencies", text)


class ProxyOfQgisChecks(unittest.TestCase):
    """Setup downloads through the proxy QGIS itself uses."""

    # The names of the settings up to QGIS 4.1, and those of QGIS 4.2.
    OLD = {"proxyEnabled": "proxy-enabled", "proxyType": "proxy-type", "proxyHost": "proxy-host",
           "proxyPort": "proxy-port", "proxyUser": "proxy-user", "proxyPassword": "proxy-password",
           "authcfg": "auth-cfg"}
    NAMES = tuple("proxy/" + name for pair in OLD.items() for name in pair)

    def setUp(self):
        from qgis.core import QgsNetworkAccessManager, QgsSettings
        self.settings = QgsSettings()
        self.manager = QgsNetworkAccessManager.instance()
        self.before = {name: self.settings.value(name) for name in self.NAMES}
        self.kept = {name: os.environ.pop(name) for name in list(os.environ)
                     if name.upper() in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")}
        getattr(venv, "_system_proxy_answer", {}).clear()

    def tearDown(self):
        os.environ.update(self.kept)
        for name, value in self.before.items():
            if value is None:
                self.settings.remove(name)
            else:
                self.settings.setValue(name, value)
        self.manager.setupDefaultProxyAndCache()
        getattr(venv, "_system_proxy_answer", {}).clear()

    def use(self, renamed=None, **values):
        """The proxy as this QGIS keeps it (``renamed``: as QGIS 4.2 does)."""
        from qgis.core import Qgis
        renamed = Qgis.versionInt() >= 40200 if renamed is None else renamed
        for name in self.NAMES:
            self.settings.remove(name)
        for name, value in {"proxyEnabled": True, **values}.items():
            self.settings.setValue("proxy/" + (self.OLD[name] if renamed else name), value)

    def test_98_the_settings_are_read_under_both_their_names(self):
        for renamed in (False, True):
            self.use(renamed, proxyType="HttpProxy", proxyHost="proxy.example", proxyPort="8080",
                     proxyUser="anna", proxyPassword="x")
            self.assertEqual(venv._get_qgis_proxy_settings(), "http://anna:x@proxy.example:8080")
        # Those of this QGIS are the ones its own network manager follows.
        self.use(proxyType="HttpProxy", proxyHost="proxy.example", proxyPort="8080")
        self.manager.setupDefaultProxyAndCache()
        self.assertEqual(self.manager.fallbackProxy().hostName(), "proxy.example")
        self.assertEqual(venv._get_qgis_proxy_settings(), "http://proxy.example:8080")
        # Switched off in QGIS 4.2 while the names of before are still there.
        self.settings.setValue("proxy/proxyEnabled", True)
        self.settings.setValue("proxy/proxyHost", "an-old-host")
        self.settings.setValue("proxy/proxy-enabled", False)
        self.assertIsNone(venv._get_qgis_proxy_settings())

    def test_95_the_proxy_of_the_system_is_asked_from_qt(self):
        from qgis.PyQt.QtNetwork import QNetworkProxy, QNetworkProxyFactory
        kinds = getattr(QNetworkProxy, "ProxyType", QNetworkProxy)
        asked = []

        def script(query):          # an automatic configuration script
            asked.append(query.url().host())
            return [QNetworkProxy(kinds.HttpProxy, "proxy.example", 3128)]
        self.use(proxyType="DefaultProxy", proxyHost="an-old-host", proxyPort="1")
        with patch.object(QNetworkProxyFactory, "systemProxyForQuery", script):
            for _ in range(3):
                env = venv._get_clean_env_for_venv()
                self.assertEqual(env.get("HTTPS_PROXY"), "http://proxy.example:3128")
        self.assertEqual(asked, ["download.pytorch.org"])       # a script can take seconds
        venv._system_proxy_answer.clear()
        # The real one, on this computer: no error, whatever it answers.
        host, port, user, password = venv._system_proxy()
        self.assertTrue(all(isinstance(part, str) for part in (host, port, user, password)))
        venv._system_proxy_answer.clear()
        with patch.object(QNetworkProxyFactory, "systemProxyForQuery",
                          lambda _query: [QNetworkProxy(kinds.NoProxy)]):
            self.assertNotIn("HTTPS_PROXY", venv._get_clean_env_for_venv())

    def test_96_a_login_in_an_authentication_configuration_is_used(self):
        from qgis.core import QgsAuthMethodConfig
        auth = QgsApplication.authManager()
        self.assertTrue(auth.setMasterPassword("only-for-this-check", True))
        config = QgsAuthMethodConfig("Basic")
        config.setName("proxy")
        config.setConfig("username", "anna")
        config.setConfig("password", "a:b@c")
        stored = auth.storeAuthenticationConfig(config)
        self.assertTrue(stored[0] if isinstance(stored, tuple) else stored)
        config_id = (stored[1] if isinstance(stored, tuple) else config).id()
        try:
            self.use(proxyType="HttpProxy", proxyHost="proxy.example", proxyPort="8080",
                     authcfg=config_id)
            self.manager.setupDefaultProxyAndCache()            # as QGIS does when it starts
            self.assertEqual(venv._get_qgis_proxy_settings(), "http://anna:a%3Ab%40c@proxy.example:8080")
        finally:
            auth.removeAuthenticationConfig(config_id)

    def test_97_the_password_is_never_on_a_command_line(self):
        self.use(proxyType="HttpProxy", proxyHost="proxy.example", proxyPort="8080",
                 proxyUser="anna", proxyPassword="test-secret")
        self.assertEqual(venv._get_pip_proxy_args(), [])
        # pip finds it in its environment.
        self.assertEqual(venv._get_clean_env_for_venv()["HTTPS_PROXY"],
                         "http://anna:test-secret@proxy.example:8080")
        # The proxy of QGIS stays the one pip uses when the user has set another.
        with patch.dict(os.environ, {"HTTPS_PROXY": "http://another.example:1"}):
            self.assertEqual(venv._get_clean_env_for_venv()["PIP_PROXY"],
                             "http://anna:test-secret@proxy.example:8080")


class UnsupportedComputerChecks(unittest.TestCase):
    """What cannot work is said before anything is downloaded."""

    def _install(self, version):
        """install_dependencies for an NVIDIA GPU in a QGIS with Python
        ``version``, every external step replaced: (ok, message, commands)."""
        commands = []

        def pip(cmd, **_kwargs):
            commands.append(list(cmd))
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(venv, "sys", _HostPython(version)), \
                patch.object(venv, "_host_numpy_version", return_value=None), \
                patch.object(venv, "venv_exists", return_value=True), \
                patch.object(uv, "uv_exists", return_value=True), \
                patch.object(uv, "get_uv_path", return_value="uv"), \
                patch.object(venv, "_is_cpu_torch_installed", return_value=False), \
                patch.object(venv, "detect_nvidia_gpu", return_value=(True, {"name": "A10"})), \
                patch.object(venv, "_select_cuda_index", return_value="cu126"), \
                patch.object(venv, "_get_installed_versions", return_value={"torch": "2.14.0+cu126"}), \
                patch.object(venv, "_run_pip_install", side_effect=pip), \
                patch.object(venv.proc, "run", return_value=proc.CompletedProcess([], 0, "", "")):
            ok, message = venv.install_dependencies(venv_dir=folder, cuda_enabled=True)
        return ok, message, [cmd[-1] for cmd in commands]

    def test_a0_python_3_14_is_set_up_without_spconv(self):
        ok, message, last = self._install((3, 14))
        self.assertTrue(ok, message)
        self.assertNotIn("spconv-cu126", last)
        with patch.object(venv, "sys", _HostPython((3, 14))):
            self.assertEqual(venv._spconv_extra_for("cu126"), [])       # not asked for by the check either
            self.assertEqual(venv._spconv_extra_for("cu128"), [])
            text = venv.newer_python_text()
        self.assertIn("runs Python 3.14", text)
        self.assertIn("Python 3.9 to 3.13", text)
        # Every Python that worked installs what it did.
        for version in ((3, 9), (3, 12), (3, 13)):
            ok, message, last = self._install(version)
            self.assertTrue(ok, message)
            self.assertIn("spconv-cu126", last)
            with patch.object(venv, "sys", _HostPython(version)):
                self.assertEqual(venv._spconv_extra_for("cu128"), ["spconv-cu126"])

    def test_a1_the_panel_says_so_before_the_setup(self):
        dialogs = module("dialogs.deps_install_dialog")
        gpu = {"name": "NVIDIA RTX A4000", "driver_version": "580.1", "compute_cap": 8.6}
        with patch.object(venv, "detect_nvidia_gpu", return_value=(True, gpu)):
            dock = dialogs.DepsInstallDockWidget(None)
            try:
                dock._gpu_probe.wait(10000)
                app.processEvents()
                self.assertIn("every model of the plugin can run", dock.gpu_label.text())
                with patch.object(venv, "sys", _HostPython((3, 14))):
                    dock._show_gpu(True, gpu)
                text = dock.gpu_label.text()
                print("MEASURE panel on Python 3.14:", text, flush=True)
                self.assertNotIn("every model of the plugin can run", text)
                self.assertIn("runs Python 3.14", text)
            finally:
                dock.close()
                dock.deleteLater()
                app.processEvents()

    def test_a2_intel_mac_with_numpy_2_stops_before_any_download(self):
        class Mac(_HostPython):
            def __init__(self, version):
                super().__init__(version)
                self.platform = "darwin"
        cases = (((3, 12), "x86_64", "2.1.0", "NumPy 2.1.0"), ((3, 13), "x86_64", "1.26.4", "Python 3.13"),
                 ((3, 12), "x86_64", "1.26.4", ""), ((3, 9), "x86_64", "1.20.2", ""),
                 ((3, 13), "arm64", "2.1.0", ""), ((3, 12), "x86_64", None, ""))
        for version, machine, numpy_version, why in cases:
            with self.subTest(case=(version, machine, numpy_version)), \
                    patch.object(venv, "sys", Mac(version)), \
                    patch.object(venv.platform, "machine", return_value=machine), \
                    patch.object(venv, "_host_numpy_version", return_value=numpy_version):
                text = venv.intel_mac_problem()
                self.assertEqual(bool(text), bool(why), text)
                self.assertIn(why, text)
        with tempfile.TemporaryDirectory() as cache, patch.object(venv, "CACHE_DIR", cache), \
                patch.object(venv, "sys", Mac((3, 12))), \
                patch.object(venv.platform, "machine", return_value="x86_64"), \
                patch.object(venv, "_host_numpy_version", return_value="2.1.0"), \
                patch.object(venv, "_log_system_info"), \
                patch.object(venv, "_check_rosetta_warning", return_value=None), \
                patch.object(pm, "standalone_python_exists", return_value=False), \
                patch.object(pm, "download_python_standalone",
                             side_effect=AssertionError("downloaded for a QGIS that cannot use it")):
            ok, message = venv._create_venv_and_install()
        self.assertFalse(ok)
        self.assertIn("NumPy 2.1.0", message)
        # Nothing changes on this computer.
        self.assertEqual(venv.intel_mac_problem(), "")

    def test_a3_a_pytorch_that_cannot_use_numpy_is_not_called_ready(self):
        code = venv._get_verification_code("torch")

        def no_numpy(*_args):
            raise RuntimeError("Numpy is not available")
        import numpy
        torch = types.ModuleType("torch")
        torch.tensor = lambda values: numpy.array(values)
        torch.from_numpy = no_numpy
        with patch.dict(sys.modules, {"torch": torch}):
            with self.assertRaises(RuntimeError):
                exec(code, {})
            torch.from_numpy = lambda array: types.SimpleNamespace(numpy=lambda: array)
            exec(code, {})


class PolicyChecks(unittest.TestCase):
    """A policy of the organisation blocks programs in the user's folder: the
    user gets the text to send to IT, not advice about the antivirus or the
    internet connection."""

    BLOCKED = ("Could not start python: Process failed to start: This program is blocked by group "
               "policy. For more information, contact your system administrator.")

    def assert_for_it(self, message):
        self.assertIn("Send this exact request to IT", message)
        self.assertNotIn("Check the internet connection", message)
        self.assertNotIn("quarantine", message)

    def test_a5_every_program_that_does_not_start_gives_the_text_for_it(self):
        blocked = FileNotFoundError(self.BLOCKED)
        with tempfile.TemporaryDirectory() as folder, patch.object(proc, "run", side_effect=blocked), \
                patch.object(uv, "UV_DIR", folder):
            python = Path(venv.get_venv_python_path(folder))
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_bytes(b"")
            Path(uv.get_uv_path()).write_bytes(b"")
            for ok, message in (venv._verify_venv_python_runs(folder),
                                pm.verify_standalone_python(str(python)), uv.verify_uv()):
                self.assertFalse(ok)
                self.assert_for_it(message)
            with patch.object(venv, "_get_system_python", return_value=str(python)):
                ok, message = venv.create_venv(os.path.join(folder, "new"))
            self.assertFalse(ok)
            self.assert_for_it(message)

    def test_a6_a_tool_says_it_too(self):
        text = "Verification failed: " + venv._format_application_control_help()
        with tempfile.TemporaryDirectory() as cache, patch.object(venv, "CACHE_DIR", cache), \
                patch.object(pm, "standalone_python_exists", return_value=True), \
                patch.object(uv, "uv_exists", return_value=False), \
                patch.object(uv, "download_uv", return_value=(False, text)):
            with self.assertRaises(te.ToolSetupError) as raised:
                te._create(lambda _text: None, lambda: False)
        self.assert_for_it(str(raised.exception))

    def test_a7_the_words_of_windows_are_recognised_and_others_are_not(self):
        for words in ("Your organization used Device Guard to block this app.",
                      "Ce programme est bloqu\u00e9 par une strat\u00e9gie de groupe.",
                      "Dieses Programm wurde durch eine Gruppenrichtlinie geblockt."):
            self.assertTrue(venv._is_application_control_error("Could not start x: " + words), words)
        with tempfile.TemporaryDirectory() as folder:
            python = Path(venv.get_venv_python_path(folder))
            python.parent.mkdir(parents=True)
            python.write_bytes(b"")
            with patch.object(proc, "run", side_effect=FileNotFoundError("Could not start x: bad image")):
                ok, message = venv._verify_venv_python_runs(folder)
        self.assertFalse(ok)
        self.assertIn("bad image", message)
        self.assertNotIn("disappeared", message)        # the file is there


class LockScreenDeviceChecks(unittest.TestCase):
    """The lock screen offers a licence: it says first what the model needs
    and whether this computer has it."""

    def notice(self, known, answer=(False, {})):
        overlay = module("widgets.lock_overlay")
        registry = module("core.registry")
        notice = overlay.LockNotice()
        classifier = next(c for c in registry.CLASSIFIERS if c.access)
        with patch.object(venv, "_gpu_detect_cache", known), \
                patch.object(venv, "detect_nvidia_gpu", return_value=answer):
            notice.set_classifier(classifier)
            shown = [label.text() for label in notice.findChildren(type(notice.title))
                     if not label.isHidden()]
            probe = getattr(notice, "_probe", None)
            if probe is not None:
                probe.wait(10000)
                app.processEvents()
        later = [label.text() for label in notice.findChildren(type(notice.title)) if not label.isHidden()]
        notice.deleteLater()
        app.processEvents()
        return "\n".join(shown), "\n".join(later)

    def test_a8_the_gpu_is_named_before_the_licence_is_bought(self):
        shown, _later = self.notice((False, {}))
        print("MEASURE lock screen without a GPU:", shown.replace("\n", " | "), flush=True)
        self.assertIn("needs an NVIDIA GPU, and none was found on this computer", shown)
        shown, _later = self.notice((True, {"name": "NVIDIA RTX A4000"}))
        self.assertIn("needs an NVIDIA GPU. Found here: NVIDIA RTX A4000", shown)
        # Not asked yet: the window does not wait for the driver.
        shown, later = self.notice(None, (False, {}))
        self.assertIn("This model needs an NVIDIA GPU.", shown)
        self.assertNotIn("none was found", shown)
        self.assertIn("none was found on this computer", later)


class InterpreterMessageChecks(unittest.TestCase):

    def test_70_missing_interpreter_message_names_the_folder_only(self):
        with tempfile.TemporaryDirectory() as folder:
            ok, message = venv._verify_venv_python_runs(folder)
        print(message)
        self.assertFalse(ok)
        self.assertNotIn("licence", message.lower())
        self.assertIn(folder, message)
        self.assertIn("only that folder", message)

    def test_71_refused_access_names_permissions_before_antivirus(self):
        with tempfile.TemporaryDirectory() as folder:
            python = Path(venv.get_venv_python_path(folder))
            python.parent.mkdir(parents=True)
            python.write_bytes(b"")
            with patch.object(venv.proc, "run",
                              side_effect=PermissionError(13, "Access is denied")):
                ok, message = venv._verify_venv_python_runs(folder)
        print(message)
        self.assertFalse(ok)
        lower = message.lower()
        self.assertIn("permissions", lower)
        self.assertIn("antivirus", lower)
        self.assertLess(lower.index("permissions"), lower.index("antivirus"))
        self.assertIn("another possible cause", lower)
        self.assertNotIn("exclusion list and reinstall", lower)


def _fake_environment(cache, marker="absent", packages=True):
    """The classifiers' environment folder as a version of the plugin leaves
    it, made of empty files: only what the Setup panel and get_venv_status
    read (nothing is started). ``marker``: "absent" (1.0.0 wrote none) or the
    dict of the install marker."""
    venv_dir = Path(cache) / f"venv_{venv.PYTHON_VERSION}"
    python = Path(venv.get_venv_python_path(str(venv_dir)))
    python.parent.mkdir(parents=True)
    python.write_bytes(b"")
    (venv_dir / "pyvenv.cfg").write_text("home = .\n", encoding="utf-8")
    if packages:
        if sys.platform == "win32":
            site = venv_dir / "Lib" / "site-packages"
        else:
            site = venv_dir / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "site-packages"
        for name in ("torch", "torchvision"):
            (site / name).mkdir(parents=True)
    if marker != "absent":
        (venv_dir / ".plugin_install_marker.json").write_text(json.dumps(marker), encoding="utf-8")
    return str(venv_dir)


def _marker(**fields):
    marker = {"install_schema_version": venv._INSTALL_SCHEMA_VERSION, "plugin_version": "1.4.0",
              "cuda_mode": "cpu", "packages": ["torch", "torchvision"]}
    marker.update(fields)
    return marker


class SetupPanelStateChecks(unittest.TestCase):
    """1.4.0: the Setup panel says why an environment has to be installed again,
    and every message that sends the user to the panel names the button the
    panel shows for that environment (a 1.0.x environment showed the first
    install text with Install Dependencies while the messages said Reinstall
    Dependencies)."""

    LABELS = ("Install Dependencies", "Reinstall Dependencies", "Add missing packages")

    def setUp(self):
        self.dialogs = module("dialogs.deps_install_dialog")
        self.processing = module("processing.classify_algorithm")
        self.folder = tempfile.TemporaryDirectory()
        self.cache = self.folder.name
        self.venv_dir = os.path.join(self.cache, f"venv_{venv.PYTHON_VERSION}")
        self.patches = [patch.object(venv, "CACHE_DIR", self.cache),
                        patch.object(venv, "VENV_DIR", self.venv_dir),
                        patch.object(pm, "standalone_python_exists", return_value=True),
                        patch.object(venv, "detect_nvidia_gpu", return_value=(False, {}))]
        for p in self.patches:
            p.start()
        self.docks = []

    def tearDown(self):
        for dock in self.docks:
            dock._gpu_probe.wait(10000)
            dock.close()
            dock.deleteLater()
        app.processEvents()
        for p in reversed(self.patches):
            p.stop()
        self.folder.cleanup()

    def panel(self):
        dock = self.dialogs.DepsInstallDockWidget(None)
        self.docks.append(dock)
        dock._gpu_probe.wait(10000)
        app.processEvents()
        return dock

    def processing_message(self):
        """The message of the classification algorithm in this environment."""
        from qgis.core import QgsProcessingContext, QgsProcessingException, QgsProcessingFeedback
        algorithm = self.processing.ClassifyLidarAlgorithm()
        algorithm.initAlgorithm()
        with self.assertRaises(QgsProcessingException) as raised:
            algorithm.processAlgorithm({"INPUT": "input.las", "MODEL": 1, "DEVICE": 2,
                                        "OUTPUT_FOLDER": self.cache},
                                       QgsProcessingContext(), QgsProcessingFeedback())
        return str(raised.exception)

    def named(self, text):
        return [label for label in self.LABELS if label in text]

    def assert_install_again(self, older):
        dock = self.panel()
        ready, status = venv.get_venv_status()
        self.assertFalse(ready)
        # What the user sees first: the button the messages name.
        self.assertEqual(dock.install_button.text(), "Reinstall Dependencies")
        print(f"MEASURE status: {status}\nMEASURE panel: [{dock.welcome_group.title()}] "
              f"{dock.welcome_text.text()}\nMEASURE button: {dock.install_button.text()}", flush=True)
        self.assertFalse(dock.install_button.isHidden())
        self.assertEqual(dock.welcome_group.title(), "Install again")
        text = dock.welcome_text.text()
        self.assertNotIn("needs to install its AI dependencies before you can run it", text)
        self.assertIn("installed again" if older else "incomplete", text)
        if older:
            self.assertIn("older version", text)
            self.assertIn("older version of the plugin", status)
        self.assertIn("Click Reinstall Dependencies", text)
        # The reason (Processing and the log) and the Processing message name the
        # button the panel shows, and no other.
        if older:
            self.assertEqual(self.named(status), ["Reinstall Dependencies"])
        message = self.processing_message()
        print(f"MEASURE processing: {message}", flush=True)
        self.assertIn("click Reinstall Dependencies", message)
        self.assertEqual(self.named(message.replace(status, "")), ["Reinstall Dependencies"])
        return dock, status

    def test_80_environment_of_1_0_0_is_said_to_be_installed_again(self):
        _fake_environment(self.cache, marker="absent")
        dock, _status = self.assert_install_again(older=True)
        self.assertEqual(self.dialogs.setup_state(), "older")
        # A setup cancelled once the old environment was removed: the panel offers
        # the first installation again.
        import shutil
        shutil.rmtree(self.venv_dir)
        dock.show_install_ui()
        self.assertEqual(dock.install_button.text(), "Install Dependencies")
        self.assertIn("needs to install its AI dependencies", dock.welcome_text.text())

    def test_81_environment_of_1_0_1_and_1_0_2_is_said_to_be_installed_again(self):
        _fake_environment(self.cache, marker={"install_schema_version": "2", "plugin_version": "1.0.2",
                                              "cuda_mode": "cuda", "cuda_index": "cu126"})
        _dock, status = self.assert_install_again(older=True)
        self.assertIn("(1.0.2)", status)
        self.assertEqual(self.dialogs.setup_state(), "older")

    def test_82_incomplete_environment_of_this_version_is_installed_again(self):
        _fake_environment(self.cache, marker=_marker(), packages=False)
        self.assert_install_again(older=False)
        self.assertEqual(self.dialogs.setup_state(), "incomplete")

    def test_89_a_setup_that_did_not_finish_is_called_that(self):
        """It leaves no marker, as 1.0.0 did: stopped during PyTorch, or after it."""
        for packages in (False, True):
            folder = Path(_fake_environment(self.cache, marker="absent", packages=packages))
            if packages:
                (folder / "torch_constraints.txt").write_text("torch==2.9.0", encoding="utf-8")
            self.assert_install_again(older=False)
            self.assertEqual(self.dialogs.setup_state(), "incomplete")
            _ready, status = venv.get_venv_status()
            self.assertIn("The last Setup did not finish", status)
            self.assertEqual(self.named(status), ["Reinstall Dependencies"])
            import shutil
            shutil.rmtree(folder)

    def test_83_first_installation_keeps_its_text_and_button(self):
        dock = self.panel()
        self.assertEqual(dock.install_button.text(), "Install Dependencies")
        message = self.processing_message()
        self.assertIn("click Install Dependencies", message)
        self.assertEqual(self.named(message), ["Install Dependencies"])
        self.assertEqual(self.dialogs.setup_state(), "install")
        self.assertEqual(dock.welcome_group.title(), "Welcome")
        self.assertIn("needs to install its AI dependencies before you can run it",
                      dock.welcome_text.text())

    def test_86_a_complete_installation_is_said_to_be_there_and_is_not_removed_at_a_click(self):
        _fake_environment(self.cache, marker=_marker())
        self.assertTrue(venv.get_venv_status()[0])
        dock = self.panel()
        text = dock.welcome_text.text()
        print(f"MEASURE panel: [{dock.welcome_group.title()}] {text}", flush=True)
        self.assertNotIn("needs to install its AI dependencies", text)
        self.assertIn("installed and complete", text)
        self.assertIn("removes the present installation first", text)
        self.assertEqual(dock.install_button.text(), "Reinstall Dependencies")
        started, asked = [], []
        dock.install_requested.connect(lambda: started.append(True))
        answer = [False]
        with patch.object(self.dialogs, "_confirm_reinstall",
                          lambda parent: asked.append(parent) or answer[0], create=True):
            dock.install_button.click()
            self.assertEqual((len(asked), started), (1, []))
            # The buttons after a failed setup that left it as it was ask too.
            dock.show_complete_ui(False, "loaded in this QGIS session")
            dock.reinstall_button.click()
            self.assertEqual((len(asked), started), (2, []))
            self.assertFalse(dock.reinstall_button.isHidden())
            dock._on_cpu_retry_clicked()
            self.assertEqual((len(asked), started, dock.cpu_only.isChecked()), (3, [], False))
            answer[0] = True
            dock.reinstall_button.click()
            self.assertEqual((len(asked), started), (4, [True]))
            # Nothing that works is lost otherwise: no question.
            import shutil
            shutil.rmtree(self.venv_dir)
            dock.install_button.click()
            self.assertEqual((len(asked), started), (4, [True, True]))

    def test_87_the_question_names_what_happens(self):
        from qgis.PyQt.QtCore import QTimer
        from qgis.PyQt.QtWidgets import QApplication, QMessageBox
        seen = []

        def answer(label):
            def click():
                box = QApplication.activeModalWidget()
                seen.append((box.text(), box.informativeText(), box.defaultButton().text()))
                next(b for b in box.buttons() if b.text() == label).click()
            return click
        for label, expected in (("Keep the installation", False), ("Remove and reinstall", True)):
            QTimer.singleShot(200, answer(label))
            self.assertIs(self.dialogs._confirm_reinstall(None), expected)
        self.assertIsInstance(QMessageBox, type)
        for text, more, default in seen:
            self.assertIn("installed and complete", text)
            self.assertIn("removed first", more)
            self.assertEqual(default, "Keep the installation")

    def test_84_missing_packages_are_named_with_their_button(self):
        _fake_environment(self.cache, marker=_marker(cuda_mode="cuda", cuda_index="cu128"))
        self.assertTrue(venv.venv_completion_pending())
        dock = self.panel()
        # What the plugin does for this environment (plugin._ensure_dependencies).
        _ready, status = venv.get_venv_status()
        dock.show_completion_ui(status)
        self.assertEqual(dock.install_button.text(), "Add missing packages")
        self.assertEqual(self.named(status), ["Add missing packages"])
        self.assertEqual(self.dialogs.setup_state(), "complete")
        self.assertEqual(self.named(venv.completion_status_message()), ["Add missing packages"])
        message = self.processing_message()
        self.assertEqual(self.named(message.replace(status, "")), ["Add missing packages"])
        # Cancelled: the panel keeps offering the completion.
        dock.show_install_ui()
        self.assertEqual(dock.install_button.text(), "Add missing packages")

    def test_85_failure_messages_name_a_button_the_panel_shows_after_a_failure(self):
        dock = self.panel()
        dock.show_progress_ui()
        for message in (venv._format_corrupted_venv_help(), venv._linux_python_advice()):
            with self.subTest(message=message[:60]):
                dock.show_complete_ui(False, message)
                shown = [b.text() for b in (dock.install_button, dock.reinstall_button)
                         if not b.isHidden()]
                self.assertEqual(shown, ["Reinstall Dependencies"])
                self.assertTrue(self.named(message), message)
                for label in self.named(message):
                    self.assertIn(label, shown, message)


if __name__ == "__main__":
    # QGIS is closed before the process ends (qgis_exit.py: QGIS 4 crashes otherwise).
    import qgis_exit
    qgis_exit.leave(0 if unittest.main(verbosity=2, exit=False).result.wasSuccessful() else 1)
