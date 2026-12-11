"""Crown volume of the Forest inventory tool (tools/forest_worker.py):
the canopy height above the crown base, summed over the 0.5 m cells whose
centre is inside the crown polygon. No engine, no QGIS."""
import csv
import importlib.util
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("laspy")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("alc_forest_worker_volume",
                                              str(ROOT / "tools" / "forest_worker.py"))
worker = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = worker
spec.loader.exec_module(worker)


def _scene(height=6.0):
    # points every 0.25 m on a 10 m square, all at `height` above ground
    g = np.arange(0.125, 10.0, 0.25)
    x, y = np.meshgrid(g, g)
    xyz = np.c_[x.ravel(), y.ravel(), np.full(x.size, height)]
    return xyz, np.full(len(xyz), height)


SQUARE = [(2.0, 2.0), (8.0, 2.0), (8.0, 8.0), (2.0, 8.0), (2.0, 2.0)]


def test_a_known_crown_has_the_known_volume():
    xyz, hag = _scene(6.0)
    rows = [{"tree_id": 7, "crown": SQUARE, "crown_base_m": 2.0},
            {"tree_id": 8, "crown": SQUARE, "crown_base_m": None},       # no base: from the ground
            {"tree_id": 9, "crown": SQUARE, "crown_base_m": 7.0},        # base above the top
            {"tree_id": -3, "crown": None, "crown_base_m": None}]        # stem without a tree
    volumes = worker.crown_volumes(np, rows, xyz, hag)
    cells = (6.0 / 0.5) ** 2                                             # 144 cells of 0.25 m2
    assert volumes[7] == pytest.approx(cells * 0.25 * (6.0 - 2.0))
    assert volumes[8] == pytest.approx(cells * 0.25 * 6.0)
    assert volumes[9] == 0.0
    assert -3 not in volumes


def test_a_gap_in_the_crown_adds_nothing():
    xyz, hag = _scene(6.0)
    hole = (xyz[:, 0] > 4) & (xyz[:, 0] < 6) & (xyz[:, 1] > 4) & (xyz[:, 1] < 6)
    hag[hole] = 0.5                                                      # below the base
    volume = worker.crown_volumes(np, [{"tree_id": 1, "crown": SQUARE, "crown_base_m": 2.0}],
                                  xyz, hag)[1]
    assert volume == pytest.approx((144 - 16) * 0.25 * 4.0)


def _gpkg(path):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE gpkg_contents (table_name TEXT PRIMARY KEY)")
    for name in ("trees", "crowns", "stem_circles"):
        con.execute("INSERT INTO gpkg_contents VALUES (?)", (name,))
        con.execute(f'CREATE TABLE "{name}" (fid INTEGER PRIMARY KEY, tree_id INTEGER)')
        con.executemany(f'INSERT INTO "{name}" (tree_id) VALUES (?)', [(7,), (8,)])
    con.commit()
    con.close()


def test_the_columns_are_added_to_the_layers_and_the_table(tmp_path):
    xyz, hag = _scene(6.0)
    gpkg, table = tmp_path / "plot_trees.gpkg", tmp_path / "plot_trees.csv"
    _gpkg(gpkg)
    with open(table, "w", newline="", encoding="utf-8") as handle:
        handle.write("tree_id,crown_area_m2,crown_diameter_m,flags\n7,36,6.77,\n8,36,6.77,\n-3,,,x\n")
    rows = [{"tree_id": 7, "crown": SQUARE, "crown_base_m": 2.0},
            {"tree_id": 8, "crown": SQUARE, "crown_base_m": None}]
    worker.add_crown_volume(np, {"gpkg": str(gpkg), "csv": str(table)}, rows, xyz, hag)
    con = sqlite3.connect(gpkg)
    for layer in ("trees", "crowns"):
        got = dict(con.execute(f'SELECT tree_id, crown_volume_m3 FROM "{layer}"').fetchall())
        assert got == {7: 144.0, 8: 216.0}
        ft3 = dict(con.execute(f'SELECT tree_id, crown_volume_ft3 FROM "{layer}"').fetchall())
        assert ft3[7] == round(144.0 / 0.3048 ** 3)
    columns = [c[1] for c in con.execute('PRAGMA table_info("stem_circles")')]
    assert "crown_volume_m3" not in columns
    con.close()
    with open(table, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["tree_id", "crown_area_m2", "crown_diameter_m",
                                     "crown_volume_m3", "crown_volume_ft3", "flags"]
        lines = list(reader)
    assert [line["crown_volume_m3"] for line in lines] == ["144.0", "216.0", ""]
    assert lines[2]["flags"] == "x"
    assert not list(tmp_path.glob("*.part"))
