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
    advice as damaged packages.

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
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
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
    def context():
        from importlib import import_module
        venv = import_module(ROOT.name + ".utils.venv_manager")
        env = venv._get_clean_env_for_venv()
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
                    patch.object(te.proc, "run", return_value=failed):
                self._broken_tools(folder)
                with self.assertRaises(te.ToolSetupError) as raised:
                    te.ensure(te.BASE_PACKAGES, "base")
        message = str(raised.exception)
        self.assertIn(tools, message)
        self.assertIn("init_fs_encoding", message)
        self.assertIn("Delete that folder and run the tool again", message)


if __name__ == "__main__":
    unittest.main(verbosity=2)
