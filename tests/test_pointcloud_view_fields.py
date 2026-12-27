"""The fields of the QGIS viewing copy (utils/pointcloud_view.prepare_qgis_view).

The converter (QGIS's untwine) gives some fields its own names, as QGIS
3.44's untwine was seen to do: "hag" becomes "HeightAboveGround", "flag"
becomes "Flag", an array "triple" becomes "triple0" to "triple2". A field
with both "hag" and "HeightAboveGround" in the input keeps only one of them.
A view is accepted only when every field of the input is in it, under its
name or a name the converter gives, with its type. A stand-in converter
writes the view here: no QGIS, no untwine.
"""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

laspy = pytest.importorskip("laspy")
TESTS = Path(__file__).resolve().parent


@pytest.fixture
def view_module(monkeypatch):
    core = types.ModuleType("qgis.core")

    class Anything:
        def __getattr__(self, name):
            return Anything()

        def __call__(self, *args, **kwargs):
            return Anything()

    core.QgsMessageLog = core.Qgis = core.QgsApplication = Anything()
    qgis = types.ModuleType("qgis")
    qgis.core = core
    monkeypatch.setitem(sys.modules, "qgis", qgis)
    monkeypatch.setitem(sys.modules, "qgis.core", core)
    monkeypatch.syspath_prepend(str(TESTS))
    from _load import load_plugin_module
    module = load_plugin_module("utils.pointcloud_view")
    module._untwine_path = lambda: Path(sys.executable)     # any file that exists
    return module


def _cloud(path, fields, n=200):
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales, header.offsets = [0.01] * 3, [0.0] * 3
    for name, dtype in fields:
        header.add_extra_dim(laspy.ExtraBytesParams(name=name, type=dtype))
    las = laspy.LasData(header)
    rng = np.random.default_rng(3)
    las.x, las.y, las.z = rng.uniform(0, 50, n), rng.uniform(0, 50, n), rng.uniform(0, 9, n)
    las.classification = rng.integers(1, 6, n).astype(np.uint8)
    if "copc" in str(path):
        las.header.vlrs.append(laspy.VLR(user_id="copc", record_id=1, record_data=b"\0" * 160))
    las.write(str(path))
    return path


def _with_converter(module, monkeypatch, view_fields):
    class Background:                              # writes the view untwine would write
        def __init__(self, command, stdout, stderr, cwd=None):
            source = Path(command[command.index("--files") + 1])
            output = Path(command[command.index("--output_dir") + 1])
            _cloud(output, view_fields, n=int(laspy.open(str(source)).header.point_count))
            self.returncode = 0

        def wait(self, timeout):
            return True

        def running(self):
            return False

        def stop(self):
            pass

    proc = types.ModuleType(module.__package__ + ".proc")
    proc.Background = Background
    monkeypatch.setitem(sys.modules, proc.__name__, proc)
    monkeypatch.setattr(sys.modules[module.__package__], "proc", proc, raising=False)


def _prepare(module, monkeypatch, tmp_path, input_fields, view_fields):
    source = _cloud(tmp_path / "classified.las", input_fields)
    before = source.read_bytes()
    _with_converter(module, monkeypatch, view_fields)
    said = []
    out = module.prepare_qgis_view(source, info_callback=said.append,
                                   warning_callback=lambda text: said.append("WARNING " + text))
    assert source.read_bytes() == before                    # the result itself is never touched
    return Path(out) != source, " ".join(said)


FOREST = [("treeID", np.uint32), ("tree_score", np.float32), ("hag", np.float32)]


def test_the_forest_fields_renamed_by_the_converter_give_a_view(view_module, monkeypatch, tmp_path):
    made, said = _prepare(view_module, monkeypatch, tmp_path, FOREST,
                          [("treeID", np.uint32), ("tree_score", np.float32),
                           ("HeightAboveGround", np.float32)])
    assert made and "HeightAboveGround" in said


def test_case_and_array_names_of_the_converter_give_a_view(view_module, monkeypatch, tmp_path):
    made, said = _prepare(view_module, monkeypatch, tmp_path,
                          [("flag", np.uint8), ("triple", "3u2")],
                          [("Flag", np.uint8), ("triple0", np.uint16), ("triple1", np.uint16),
                           ("triple2", np.uint16)])
    assert made, said


def test_hag_and_height_above_ground_together_lose_one_field_and_give_no_view(
        view_module, monkeypatch, tmp_path):
    # What QGIS 3.44's untwine does with both fields: one HeightAboveGround.
    made, said = _prepare(view_module, monkeypatch, tmp_path,
                          [("hag", np.float32), ("HeightAboveGround", np.float64),
                           ("flag", np.uint8), ("triple", "3u2")],
                          [("HeightAboveGround", np.float64), ("Flag", np.uint8),
                           ("triple0", np.uint16), ("triple1", np.uint16), ("triple2", np.uint16)])
    assert not made and "WARNING" in said


def test_a_lost_field_replaced_by_another_one_gives_no_view(view_module, monkeypatch, tmp_path):
    made, said = _prepare(view_module, monkeypatch, tmp_path, FOREST,
                          [("treeID", np.uint32), ("tree_score", np.float32),
                           ("unrelated", np.float32)])
    assert not made and "WARNING" in said


def test_a_field_whose_type_changed_gives_no_view(view_module, monkeypatch, tmp_path):
    made, said = _prepare(view_module, monkeypatch, tmp_path, FOREST,
                          [("treeID", np.uint32), ("tree_score", np.float32),
                           ("HeightAboveGround", np.uint8)])
    assert not made


def test_a_lost_field_gives_no_view(view_module, monkeypatch, tmp_path):
    made, said = _prepare(view_module, monkeypatch, tmp_path, FOREST,
                          [("treeID", np.uint32), ("tree_score", np.float32)])
    assert not made
