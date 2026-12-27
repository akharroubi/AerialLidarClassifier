"""Point clouds whose header laspy reads and cannot write (utils/output_safety.make_writable,
open_writer, write_las): LAS 1.0, and texts that are not plain ASCII.

An accent in the name of a program or a company, and the LAS version of 2003, stopped the writer
after the whole run of a model, and the result was lost.

    python -m pytest tests/test_awkward_headers.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

laspy = pytest.importorskip("laspy")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load import load_plugin_module  # noqa: E402

safety = load_plugin_module("utils.output_safety")
SYSTEM, SOFTWARE, DESCRIPTION = "Télédétection Île-de-France", "Programme à façon", "Géoréférencement"
POINTS = 500


def _awkward(path, version=(1, 2), user_id=b"Bureau", accents=True, point_format=1):
    """A small file with accents in the two texts of its header and in a record, and the
    version ``version`` in its header."""
    header = laspy.LasHeader(point_format=point_format, version="1.4" if version == (1, 4) else "1.2")
    header.scales, header.offsets = [0.01] * 3, [650000.0, 6860000.0, 0.0]
    header.vlrs.append(laspy.VLR(user_id="Bureau", record_id=7, description="Georeferencement",
                                 record_data=b"contents"))
    las = laspy.LasData(header)
    step = np.arange(POINTS)
    las.x, las.y, las.z = 650000 + step % 25, 6860000 + step // 25, 40 + (step % 7) * 0.1
    las.intensity, las.classification = step, np.ones(POINTS, np.uint8)
    las.gps_time = step * 0.25
    las.write(str(path))
    raw = bytearray(path.read_bytes())
    raw[24:26] = bytes(version)
    if accents:
        raw[26:58] = SYSTEM.encode("latin-1").ljust(32, b"\0")
        raw[58:90] = SOFTWARE.encode("latin-1").ljust(32, b"\0")
        size = int.from_bytes(raw[94:96], "little")                 # the first record follows the header
        assert raw[size + 2:size + 8] == b"Bureau"
        raw[size + 2:size + 18] = user_id.ljust(16, b"\0")
        raw[size + 22:size + 54] = DESCRIPTION.encode("latin-1").ljust(32, b"\0")
    path.write_bytes(bytes(raw))
    return path


def _texts(path):
    raw = path.read_bytes()
    size = int.from_bytes(raw[94:96], "little")
    return [bytes(part).rstrip(b"\0").decode("latin-1") for part in
            (raw[26:58], raw[58:90], raw[size + 2:size + 18], raw[size + 22:size + 54])]


@pytest.mark.parametrize("ending", [".las", ".laz"])
@pytest.mark.parametrize("version", [(1, 0), (1, 2), (1, 4)])
def test_the_bytes_of_every_text_are_kept(tmp_path, version, ending):
    source = _awkward(tmp_path / "source.las", version, point_format=6 if version == (1, 4) else 1)
    las = laspy.read(str(source))
    before = las.points.array.copy()
    if version != (1, 4):
        with pytest.raises(Exception):                                # what laspy does by itself
            laspy.read(str(source)).write(str(tmp_path / "plain.las"))
    notes = safety.make_writable(las.header)
    assert len(notes) == (version == (1, 0)), notes
    out = tmp_path / f"out{ending}"
    safety.write_las(las, out, laspy)
    assert _texts(out)[:2] == [SYSTEM, SOFTWARE]
    again = laspy.read(str(out))
    assert str(again.header.version) == ("1.4" if version == (1, 4) else "1.2")
    assert np.array_equal(again.points.array, before)
    kept = next(record for record in again.header.vlrs if record.record_id == 7)
    assert bytes(kept.record_data) == b"contents"
    if ending == ".las":
        assert _texts(out) == [SYSTEM, SOFTWARE, "Bureau", DESCRIPTION]


def test_a_name_that_laspy_cannot_write_is_changed_and_said(tmp_path):
    source = _awkward(tmp_path / "source.las", user_id="Géomètre".encode("utf-8"))
    las = laspy.read(str(source))
    note, = safety.make_writable(las.header)
    assert "'Géomètre'" in note and "'G??om??tre'" in note
    safety.write_las(las, tmp_path / "out.las", laspy)
    assert _texts(tmp_path / "out.las")[2] == "G??om??tre"


def test_a_writer_that_takes_ascii_only_gets_ascii_only(tmp_path):
    """The forest engine writes its result by itself."""
    las = laspy.read(str(_awkward(tmp_path / "source.las", (1, 0))))
    notes = safety.make_writable(las.header, records_in_ascii=True, texts_in_ascii=True)
    assert len(notes) == 2 and "LAS 1.0" in notes[0]
    las.write(str(tmp_path / "out.laz"))
    assert len(laspy.read(str(tmp_path / "out.laz")).points) == POINTS


def test_a_work_folder_has_the_rights_of_the_folder_it_is_in(tmp_path):
    """A result that is moved out of a private folder stays private, in a folder shared with
    colleagues too (tempfile.mkdtemp since Python 3.12.4 on Windows)."""
    import os
    import subprocess
    folder = safety.new_folder(tmp_path, ".staging_")
    result = folder / "result.gpkg"
    result.write_bytes(b"x")
    os.replace(result, tmp_path / "result.gpkg")
    if os.name == "nt":
        for path in (folder, tmp_path / "result.gpkg"):
            rights = subprocess.run(["icacls", str(path)], capture_output=True, text=True, errors="replace").stdout
            listed = [line for line in rights.splitlines() if ":(" in line]
            assert listed and all("(I)" in line for line in listed), rights       # all inherited
    else:
        mask = os.umask(0)
        os.umask(mask)
        assert folder.stat().st_mode & 0o777 == 0o777 & ~mask
    for path in ("tools/footprints/io_out.py", "tools/footprint_tools/_bundle.py", "processing/powerline_algorithm.py",
                 "processing/profiles_algorithm.py", "utils/pointcloud_view.py"):
        text = (Path(__file__).resolve().parents[1] / path).read_text(encoding="utf-8")
        assert "tempfile.mkdtemp(" not in text, path


def test_an_ordinary_file_is_not_touched(tmp_path):
    source = _awkward(tmp_path / "source.las", accents=False)
    las = laspy.read(str(source))
    assert safety.make_writable(las.header, records_in_ascii=True, texts_in_ascii=True) == []
    safety.write_las(las, tmp_path / "one.las", laspy)
    laspy.read(str(source)).write(str(tmp_path / "two.las"))
    assert (tmp_path / "one.las").read_bytes() == (tmp_path / "two.las").read_bytes()


@pytest.mark.parametrize("version", [(1, 0), (1, 2)])
def test_class_from_polygons_writes_such_a_file(tmp_path, version):
    pytest.importorskip("shapely")
    from importlib import util
    spec = util.spec_from_file_location("alc_polygon_classify",
                                        Path(__file__).resolve().parents[1] / "tools" / "polygon_classify.py")
    tool = util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    source = _awkward(tmp_path / "source.las", version)
    from shapely.geometry import box
    said = []
    job = {"input": str(source), "output": str(tmp_path / "out.las"),
           "polygons": [{"wkb": box(649999, 6859999, 650010.5, 6860030).wkb_hex, "class": 9}]}
    tool.classify(job, report=lambda kind, text: said.append((kind, text)))
    out = laspy.read(str(tmp_path / "out.las"))
    assert (np.asarray(out.classification) == 9).sum() == 11 * 20
    assert _texts(tmp_path / "out.las")[:2] == [SYSTEM, SOFTWARE]
    assert any("LAS 1.0" in str(text) for _kind, text in said) == (version == (1, 0))
