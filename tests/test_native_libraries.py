"""A library of the models is never loaded in a thread that QGIS uses again.

spconv goes back to the Python state of the thread that loaded it first. QGIS
runs the files of a Processing batch in one thread, each with a state of its
own: loaded by the first file, spconv waited forever at the second one.
"""
import ast
import importlib
import sys
import textwrap
import threading
import types
from pathlib import Path

import pytest
from _load import PLUGIN_ROOT, load_plugin_module

native = load_plugin_module("core.native_libraries")


@pytest.fixture
def library(tmp_path, monkeypatch):
    """A stand-in library with a part of its own; it notes who loads it."""
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()

    def make(name, body=""):
        folder = tmp_path / name
        folder.mkdir()
        note = textwrap.dedent("""
            import threading
            loaded_in = threading.get_ident()
            loader = threading.current_thread()
        """)
        (folder / "__init__.py").write_text(note, encoding="utf-8")
        (folder / "part.py").write_text(note + textwrap.dedent(body), encoding="utf-8")
        for module in (name, f"{name}.part"):
            monkeypatch.delitem(sys.modules, module, raising=False)
        return name
    yield make
    for path in tmp_path.iterdir():
        for module in (path.name, f"{path.name}.part"):
            sys.modules.pop(module, None)


def in_a_task(work):
    """``work`` in a thread, as QGIS runs a task: (its result, the thread)."""
    out = {}

    def run():
        try:
            out["value"] = work()
        except BaseException as exc:  # noqa: B902 - looked at by the test
            out["error"] = exc
        out["thread"] = threading.get_ident()

    task = threading.Thread(target=run)
    task.start()
    task.join(30)
    assert not task.is_alive()
    return out


def test_a_task_loads_in_a_thread_that_is_over(library):
    name = library("alc_native_one")
    out = in_a_task(lambda: native.load_library(f"{name}.part"))
    module = out["value"]
    assert module is sys.modules[f"{name}.part"] and sys.modules[name].part is module
    assert module.loaded_in not in (out["thread"], threading.get_ident())
    assert module.loaded_in == sys.modules[name].loaded_in           # the package as well
    assert not module.loader.is_alive()


def test_the_main_thread_loads_directly(library):
    """The panels and qgis_process load as they always did."""
    module = native.load_library(f"{library('alc_native_two')}.part")
    assert module.loaded_in == threading.get_ident()


def test_a_loaded_library_starts_no_thread(library, monkeypatch):
    name = f"{library('alc_native_three')}.part"
    first = native.load_library(name)

    def refused(*_args, **_kwargs):
        raise AssertionError("a thread was started")

    task = threading.Thread
    monkeypatch.setattr(native, "threading", types.SimpleNamespace(
        get_ident=threading.get_ident, main_thread=threading.main_thread, Thread=refused))
    out = {}
    worker = task(target=lambda: out.update(value=native.load_library(name)))
    worker.start()
    worker.join(30)
    assert out["value"] is first


@pytest.mark.parametrize("body, kind, text", [
    ("raise ImportError('DLL load failed')", ImportError, "DLL load failed"),
    ("raise OSError('not a library')", OSError, "not a library"),
    ("import alc_no_such_library", ModuleNotFoundError, "alc_no_such_library")])
def test_a_failed_loading_is_told_and_tried_again(library, body, kind, text):
    """The caller gets the error itself, and a repaired library loads."""
    name = library("alc_native_four", body)
    out = in_a_task(lambda: native.load_library(f"{name}.part"))
    assert type(out["error"]) is kind and text in str(out["error"])
    part = Path(sys.modules[name].__file__).with_name("part.py")
    part.write_text("ready = True\n", encoding="utf-8")
    importlib.invalidate_caches()
    assert in_a_task(lambda: native.load_library(f"{name}.part"))["value"].ready


def test_two_tasks_at_once_load_it_once(library):
    name = library("alc_native_five", """
        import time
        time.sleep(0.3)
        loads = globals().get("loads", 0) + 1
    """)
    found = []
    tasks = [threading.Thread(target=lambda: found.append(native.load_library(f"{name}.part"))) for _ in range(4)]
    for task in tasks:
        task.start()
    for task in tasks:
        task.join(30)
    assert len(found) == 4 and len({id(module) for module in found}) == 1
    assert found[0].loads == 1 and found[0].loaded_in not in {task.ident for task in tasks}


def test_a_blocked_module_is_an_import_error(monkeypatch):
    """What an environment without spconv looks like to the caller."""
    monkeypatch.setitem(sys.modules, "alc_native_six", None)
    assert isinstance(in_a_task(lambda: native.load_library("alc_native_six"))["error"], ImportError)


def _first_import_lines(path, names):
    """(line of the first plain import of one of ``names``, line of the first
    call of load_library) per function of a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for function in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        plain = [n.lineno for n in ast.walk(function)
                 if (isinstance(n, ast.Import) and any(a.name.split(".")[0] in names for a in n.names))
                 or (isinstance(n, ast.ImportFrom) and not n.level and (n.module or "").split(".")[0] in names)]
        safe = [n.lineno for n in ast.walk(function)
                if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "load_library"]
        yield function.name, min(plain, default=None), min(safe, default=None)


@pytest.mark.parametrize("file, function", [
    ("processing/classify_algorithm.py", "_process_algorithm"), ("workers/classifier_task.py", "_get_torch"),
    ("utils/backend_readiness.py", "_check_imports"), ("core/backends/litept.py", "load")])
def test_the_runs_load_through_it(file, function):
    """The places where a run can be the first to load torch or spconv."""
    found = {name: (plain, safe) for name, plain, safe in _first_import_lines(Path(PLUGIN_ROOT) / file, {"spconv", "cumm"})}
    plain, safe = found[function]
    assert safe is not None and plain is None
    if function in ("_process_algorithm", "_get_torch"):
        found = {name: plain for name, plain, _safe in _first_import_lines(Path(PLUGIN_ROOT) / file, {"torch"})}
        assert found[function] is None
