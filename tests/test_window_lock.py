"""The lock between QGIS windows (utils/window_lock.py).

Two QGIS windows are two processes: installing the forest engine and
writing one output must not happen in both at once. The lock is a file the
operating system releases when its process ends. Where no lock can be had,
the work is not refused: it goes on and the caller is told.
"""
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
from _load import load_plugin_module  # noqa: E402

window_lock = load_plugin_module("utils.window_lock")

HOLDER = """
import sys, time
sys.path.insert(0, sys.argv[1])
from _load import load_plugin_module
lock = load_plugin_module("utils.window_lock")
with lock.window_lock(sys.argv[2], sys.argv[3]) as held:
    print("held" if held else "not held", flush=True)
    sys.stdin.readline()
"""


def _holder(folder, name):
    # The interpreter itself, not the launcher of a virtual environment:
    # ending a launcher would leave the interpreter, and its lock, alive.
    python = getattr(sys, "_base_executable", None) or sys.executable
    process = subprocess.Popen(
        [python, "-B", "-c", HOLDER, str(TESTS), str(folder), name],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert process.stdout.readline().strip() == "held"
    return process


def _release(process):
    process.stdin.write("\n")
    process.stdin.flush()
    process.wait(timeout=30)


def test_a_lock_held_by_another_process_is_seen_and_freed_when_it_ends(tmp_path):
    other = _holder(tmp_path, "output_x")
    try:
        with pytest.raises(window_lock.LockBusy):
            with window_lock.window_lock(tmp_path, "output_x", wait=False):
                pytest.fail("two holders of one lock")
        # another name is another lock
        with window_lock.window_lock(tmp_path, "output_y", wait=False) as held:
            assert held
    finally:
        _release(other)
    with window_lock.window_lock(tmp_path, "output_x", wait=False) as held:
        assert held


def test_a_killed_holder_leaves_no_lock_behind(tmp_path):
    other = _holder(tmp_path, "install")
    other.kill()
    other.wait(timeout=30)
    with window_lock.window_lock(tmp_path, "install", wait=False) as held:
        assert held


def test_waiting_says_so_once_and_stops_on_cancel(tmp_path):
    other = _holder(tmp_path, "install")
    said = []
    started = time.monotonic()
    try:
        with pytest.raises(window_lock.LockWaitCancelled):
            with window_lock.window_lock(tmp_path, "install",
                                         cancelled=lambda: time.monotonic() - started > 1.5,
                                         on_wait=lambda: said.append("waiting")):
                pytest.fail("two holders of one lock")
    finally:
        _release(other)
    assert said == ["waiting"]
    assert time.monotonic() - started < 10


def test_the_waiter_gets_the_lock_when_the_holder_is_done(tmp_path):
    other = _holder(tmp_path, "install")
    threading.Timer(1.0, _release, args=(other,)).start()
    started = time.monotonic()
    with window_lock.window_lock(tmp_path, "install") as held:
        assert held
    assert 0.5 < time.monotonic() - started < 20


def test_two_threads_of_one_process_do_not_hold_it_together(tmp_path):
    inside, overlaps = [], []

    def work():
        with window_lock.window_lock(tmp_path, "output_x"):
            inside.append(1)
            overlaps.append(len(inside))
            time.sleep(0.3)
            inside.pop()

    threads = [threading.Thread(target=work) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert overlaps == [1, 1, 1]


def test_the_lock_file_is_removed_unless_it_is_kept(tmp_path):
    with window_lock.window_lock(tmp_path, "output_x"):
        assert (tmp_path / "output_x.lock").is_file()
    assert not (tmp_path / "output_x.lock").exists()
    with window_lock.window_lock(tmp_path, "install", keep_file=True):
        pass
    assert (tmp_path / "install.lock").is_file()


def test_without_a_usable_folder_the_work_goes_on_and_it_is_said(tmp_path):
    not_a_folder = tmp_path / "file"
    not_a_folder.write_text("x", encoding="utf-8")
    told = []
    with window_lock.window_lock(not_a_folder / "locks", "install",
                                 on_unavailable=told.append) as held:
        assert held is False
    assert len(told) == 1 and isinstance(told[0], OSError)


def test_one_result_has_one_lock_name_however_its_path_is_written(tmp_path, monkeypatch):
    folder = tmp_path / "Out"
    folder.mkdir()
    monkeypatch.chdir(tmp_path)
    name = window_lock.lock_name("output", folder, "tile_1")
    assert window_lock.lock_name("output", "Out", "tile_1") == name
    assert window_lock.lock_name("output", folder / "." , "tile_1") == name
    assert window_lock.lock_name("output", folder, "tile_2") != name
    assert name.startswith("output_") and len(name) == len("output_") + 20
    if sys.platform == "win32":
        assert window_lock.lock_name("output", str(folder).upper(), "tile_1") == name


def test_a_result_named_inside_a_folder_has_the_same_lock_from_any_working_folder(
        tmp_path, monkeypatch):
    # 3D buildings names its result (folder, tile name): the name is inside
    # the folder, wherever QGIS was started.
    folder = tmp_path / "Out"
    for start in ("a", "b"):
        (tmp_path / start).mkdir()
    folder.mkdir()
    names = set()
    for start in ("a", "b"):
        monkeypatch.chdir(tmp_path / start)
        names.add(window_lock.lock_name("output", folder, "tile_1"))
    assert len(names) == 1
    assert names == {window_lock.lock_name("output", folder / "tile_1")}


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are a Windows feature")
def test_a_folder_reached_through_a_junction_has_the_lock_of_the_folder(tmp_path):
    folder = tmp_path / "Out"
    folder.mkdir()
    alias = tmp_path / "Alias"
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(alias), str(folder)],
                          capture_output=True)
    assert made.returncode == 0, made.stderr
    try:
        assert window_lock.lock_name("output", alias, "tile_1") == \
            window_lock.lock_name("output", folder, "tile_1")
        assert window_lock.lock_name("output", alias / "plot.laz") == \
            window_lock.lock_name("output", folder / "plot.laz")
    finally:
        alias.rmdir()   # removes the junction, never its target
