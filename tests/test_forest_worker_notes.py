"""What the worker of the Forest inventory tool says about the input file
before the engine is used (tools/forest_worker.py): what the forest engine
does not carry into the result, a record cut after the points, and a file
that cannot be read to its end. No engine, no model, no QGIS.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

laspy = pytest.importorskip("laspy")
from laspy.vlrs.vlrlist import VLRList  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("alc_forest_worker_notes",
                                              str(ROOT / "tools" / "forest_worker.py"))
worker = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = worker
spec.loader.exec_module(worker)


def _cloud(point_format=6, version="1.4", points=50):
    data = laspy.LasData(laspy.LasHeader(point_format=point_format, version=version))
    data.x = np.linspace(0.0, 10.0, points)
    data.y = np.linspace(0.0, 5.0, points)
    data.z = np.zeros(points)
    return data


def _said(capsys) -> list:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]


def test_a_file_without_extra_records_gives_no_warning(capsys):
    found = worker.records_not_copied(_cloud())
    assert found == {"evlrs": 0, "crs": False}
    assert _said(capsys) == []
    assert worker.records_not_copied(_cloud(point_format=3, version="1.2")) == found
    assert _said(capsys) == []


def test_records_after_the_points_are_copied_by_the_engine_and_not_warned(tmp_path, capsys):
    # Since forest engine 1.5.1 every record of the file (VLR and EVLR) is
    # copied into the result point cloud: nothing to warn, no CRS lost.
    from laspy.vlrs.known import WktCoordinateSystemVlr

    data = _cloud()
    data.evlrs = VLRList([laspy.VLR(user_id="example", record_id=7, description="notes",
                                    record_data=b"twenty bytes of data"),
                          WktCoordinateSystemVlr('PROJCS["x",UNIT["metre",1]]')])
    path = tmp_path / "with_records.las"
    data.write(str(path))
    found = worker.records_not_copied(laspy.read(str(path)))
    assert found == {"evlrs": 2, "crs": False}
    assert _said(capsys) == []


def _run_without_engine(job_path):
    original = worker.use_engine
    worker.use_engine = lambda _job: (None, None)

    class Settings:                            # the engine's own module, not needed here
        pass

    sys.modules.setdefault("tree_dbh", type(sys)("tree_dbh"))
    had = getattr(sys.modules["tree_dbh"], "Settings", None)
    sys.modules["tree_dbh"].Settings = Settings
    try:
        return worker.main(["run", str(job_path)])
    finally:
        worker.use_engine = original
        if had is None:
            del sys.modules["tree_dbh"]
        else:
            sys.modules["tree_dbh"].Settings = had


def test_a_record_cut_after_the_points_is_named_and_the_points_are_read(tmp_path, capsys):
    data = _cloud(points=60)
    data.evlrs = VLRList([laspy.VLR(user_id="example", record_id=7, description="notes",
                                    record_data=b"forty bytes of data in the last record.")])
    whole = tmp_path / "whole.las"
    data.write(str(whole))
    cut = tmp_path / "cut_record.las"
    cut.write_bytes(whole.read_bytes()[:-5])
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"input": str(cut), "platform": "TLS", "engine": str(tmp_path),
                               "weights": str(tmp_path)}), encoding="utf-8")
    _run_without_engine(job)        # stops later, at the engine that is not there
    warnings = [m["warning"] for m in _said(capsys) if "warning" in m]
    cut_said = [text for text in warnings if "cut short after its points" in text]
    assert len(cut_said) == 1, warnings
    assert "cut_record.las: an EVLR payload is incomplete" in cut_said[0]
    assert "Every point is read" in cut_said[0]

def test_points_that_refer_to_waveforms_are_said(capsys):
    data = _cloud(point_format=9)
    assert worker.records_not_copied(data) == {"evlrs": 0, "crs": False}
    assert _said(capsys) == []                 # the format alone says nothing
    data["wavepacket_index"] = np.ones(len(data.x), dtype=np.uint8)
    worker.records_not_copied(data)
    text = _said(capsys)[0]["warning"]
    assert "refer to waveform data" in text


def test_a_file_cut_inside_a_point_is_a_damaged_file_not_an_engine_error(tmp_path, capsys):
    whole = tmp_path / "whole.las"
    _cloud(point_format=3, version="1.2", points=400).write(str(whole))
    cut = tmp_path / "cut.las"
    cut.write_bytes(whole.read_bytes()[:-7])
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"input": str(cut), "platform": "TLS", "engine": str(tmp_path),
                               "weights": str(tmp_path)}), encoding="utf-8")
    code = _run_without_engine(job)
    assert code == 1
    messages = [m for m in _said(capsys) if "error" in m]
    assert len(messages) == 1
    text = messages[0]["error"]
    assert "cut.las" in text
    assert "truncated or damaged" in text
    assert "Nothing was written" in text
    assert "The forest engine stopped" not in text
