"""Forest inventory: only the ticked results are delivered.

The forest engine writes every result in one call; the worker keeps the
GeoPackage layers of the ticked results (tools/forest_worker.keep_layers) and
moves the ticked files into the output folder together
(tools/forest_worker.publish), leaving the other files of the folder alone.
"""
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
sys.path.insert(0, str(TESTS))
from _load import load_plugin_module  # noqa: E402

spec = importlib.util.spec_from_file_location("alc_forest_worker_ticked",
                                              ROOT / "tools" / "forest_worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
config = load_plugin_module("core.forest_config")


def test_the_record_names_the_files_of_earlier_runs(tmp_path):
    """A run with fewer products ticked leaves the files of the earlier one: the tool must know
    them as its own (processing/forest_algorithm._refuse_other_files)."""
    kept = worker.files_kept
    assert kept(tmp_path, "plot_run.json", ["plot_chm.tif"]) == []
    for name in ("plot_trees.csv", "plot_trees.laz", "plot_chm.tif", "plot_report.html"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    record = {"files": {"csv": str(tmp_path / "plot_trees.csv"), "chm": "elsewhere/plot_chm.tif"},
              "files_kept": ["plot_trees.laz", "plot_gone.gpkg"]}
    (tmp_path / "plot_run.json").write_text(json.dumps(record), encoding="utf-8")
    assert kept(tmp_path, "plot_run.json", ["plot_chm.tif", "plot_run.json"]) == ["plot_trees.csv", "plot_trees.laz"]
    (tmp_path / "plot_run.json").write_text("[]", encoding="utf-8")
    assert kept(tmp_path, "plot_run.json", []) == []


def _engine_geopackage(path):
    """A GeoPackage laid out as the forest engine writes it (its own tables only)."""
    spec_products = importlib.util.spec_from_file_location(
        "alc_forest_products_ticked",
        ROOT / "forest_engine" / "plugin_ready" / "forest_products.py")
    products = importlib.util.module_from_spec(spec_products)
    try:
        spec_products.loader.exec_module(products)
    except ImportError as exc:                 # scipy is in the plugin's environment
        pytest.skip(f"forest engine products need {exc.name}")
    rows = [{"tree_id": 1, "x": 10.0, "y": 20.0, "dbh_cm": 30.0, "tree_height_m": 18.0,
             "crown": [[9, 19], [11, 19], [11, 21], [9, 21], [9, 19]], "stem": 1,
             "role": "main", "counted": 1, "dbh_status": "measured", "quality": "A",
             "doubtful": 0, "crown_area_m2": 4.0, "crown_diameter_m": 2.26,
             "crown_base_m": 3.0, "edge": 0}]
    products.write_gpkg(path, products.tree_layers(rows, "test"), epsg=32631)


def _layers(path):
    with sqlite3.connect(str(path)) as connection:
        contents = {name for (name,) in connection.execute(
            "SELECT table_name FROM gpkg_contents")}
        columns = {name for (name,) in connection.execute(
            "SELECT table_name FROM gpkg_geometry_columns")}
        tables = {name for (name,) in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
    return contents, columns, tables


@pytest.mark.parametrize("products, kept", [
    (["trees"], {"trees", "stem_circles"}),
    (["crowns"], {"crowns"}),
    (["trees", "crowns"], {"trees", "stem_circles", "crowns"}),
])
def test_only_the_layers_of_the_ticked_results_stay(tmp_path, products, kept):
    path = tmp_path / "plot_trees.gpkg"
    _engine_geopackage(path)
    worker.keep_layers(path, config.product_layers(products))
    contents, columns, tables = _layers(path)
    assert contents == kept and columns == kept
    assert not ({"trees", "stem_circles", "crowns"} - kept) & tables


def test_the_files_of_each_tick():
    assert config.product_files(["cloud"]) == {"laz", "run"}
    assert config.product_files(["trees"]) == {"gpkg", "csv", "run"}
    assert config.product_files(["crowns"]) == {"gpkg", "run"}
    assert config.product_files(["terrain"]) == {"dtm", "dsm", "run"}
    assert config.product_files(["report"]) == {"stand", "report", "run"}
    every = config.product_files(config.PRODUCT_KEYS)
    assert every == {"laz", "gpkg", "csv", "stand", "dtm", "dsm", "chm", "report", "run"}
    defaults = [key for key, _f, _l, default in config.PRODUCTS if default]
    assert defaults == ["cloud", "trees", "crowns", "chm", "report"]


def test_publish_moves_the_ticked_files_and_leaves_the_others(tmp_path):
    stage, folder = tmp_path / "stage", tmp_path / "out"
    stage.mkdir()
    folder.mkdir()
    for name in ("a_run.json", "a_chm.tif"):
        (stage / name).write_text("new " + name)
    (folder / "a_chm.tif").write_text("old chm")
    (folder / "a_dtm.tif").write_text("old dtm, not ticked")
    worker.publish(stage, folder, ["a_chm.tif", "a_run.json"])
    assert (folder / "a_chm.tif").read_text() == "new a_chm.tif"
    assert (folder / "a_run.json").read_text() == "new a_run.json"
    assert (folder / "a_dtm.tif").read_text() == "old dtm, not ticked"
    assert sorted(p.name for p in folder.iterdir()) == ["a_chm.tif", "a_dtm.tif", "a_run.json"]


def test_publish_puts_everything_back_when_one_file_cannot_be_placed(tmp_path):
    stage, folder = tmp_path / "stage", tmp_path / "out"
    stage.mkdir()
    folder.mkdir()
    (stage / "a_run.json").write_text("new run")
    (folder / "a_run.json").write_text("old run")
    # "a_chm.tif" is missing from the stage: placing it fails.
    with pytest.raises(PermissionError):
        worker.publish(stage, folder, ["a_run.json", "a_chm.tif"])
    assert (folder / "a_run.json").read_text() == "old run"
    assert sorted(p.name for p in folder.iterdir()) == ["a_run.json"]
