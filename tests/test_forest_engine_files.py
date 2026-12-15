"""The forest engine in the repository: recorded code, pinned package, nothing of it in the ZIP.

``forest_engine/`` holds the forest tools of the pinned engine version. They
must stay byte-identical to ``MANIFEST.json`` (a change is a new engine
version, with its CHANGES file, manifest and pins), the package built from
them must be the one ``core/forest_config.py`` pins, and the plugin ZIP must
hold none of them: the engine is a separate download with its own licence.
"""
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "forest_engine"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load import load_plugin_module  # noqa: E402

forest_config = load_plugin_module("core.forest_config")


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_every_copied_file_is_byte_identical_to_its_record():
    manifest = json.loads((ENGINE / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    assert len(manifest) == 23
    changed = []
    for name, record in manifest.items():
        path = ENGINE / name
        assert path.is_file(), name
        if path.stat().st_size != record["bytes"] or _sha256(path) != record["sha256"]:
            changed.append(name)
    assert changed == [], (
        f"edited after they were recorded: {changed}. A change of the forest tools is a new "
        "engine version: CHANGES_<version>.md, MANIFEST.json and the pins of core/forest_config.py.")


def test_no_file_was_added_to_the_copied_code():
    manifest = json.loads((ENGINE / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    found = sorted(path.relative_to(ENGINE).as_posix() for path in ENGINE.rglob("*")
                   if path.is_file() and "__pycache__" not in path.parts)
    extra = sorted(set(found) - set(manifest) - {
        "MANIFEST.json", "NOTICE.md", "README.md", f"CHANGES_{forest_config.ENGINE_VERSION}.md",
        "licenses/LICENSE-Apache-2.0-matrix-nms", "licenses/LICENSE-MIT-sparse-unet"})
    assert extra == []


def test_the_package_built_from_the_copies_is_the_pinned_one(tmp_path):
    builder = _module("build_forest_engine", ROOT / "build_forest_engine.py")
    built = builder.build(tmp_path / forest_config.ENGINE_ARCHIVE.file)
    assert built["size"] == forest_config.ENGINE_ARCHIVE.size
    assert built["sha256"] == forest_config.ENGINE_ARCHIVE.sha256
    assert built["tree_sha256"] == forest_config.ENGINE_TREE_SHA256
    assert builder.engine_version() == forest_config.ENGINE_VERSION


def test_the_model_checksums_are_those_of_the_engine_list():
    listed = json.loads((ENGINE / "port" / "weights" / "SHA256SUMS.json").read_text(
        encoding="utf-8"))["files"]
    assert len(forest_config.WEIGHTS) == 2
    for asset in forest_config.WEIGHTS:
        assert listed[asset.file]["sha256"] == asset.sha256
        assert listed[asset.file]["bytes"] == asset.size
        assert listed[asset.file]["weights"] == "dense"
    # The engine's loader pins the same values.
    text = (ENGINE / "port" / "forest_its" / "checkpoint.py").read_text(encoding="utf-8")
    for asset in forest_config.WEIGHTS:
        assert f'"{asset.file}": "{asset.sha256}"' in text


def test_the_plugin_zip_holds_nothing_of_the_engine():
    builder = _module("build_zip", ROOT / "build_zip.py")
    assert "forest_engine" not in builder.DIRS
    packed = [path.relative_to(ROOT).as_posix() for path in builder.collect()]
    assert [name for name in packed if name.startswith("forest_engine/")] == []
    names = {Path(name).name for name in packed}
    for engine_file in ("forest_tools.py", "forest_products.py", "crs_units.py", "stems.py",
                        "scatr.py", "spgen.py", "checkpoint.py"):
        assert engine_file not in names
    for needed in ("tools/forest_worker.py", "processing/forest_algorithm.py",
                   "utils/forest_engine.py", "core/forest_config.py", "assets/icons/forest.svg"):
        assert needed in packed


def test_the_worker_imports_nothing_of_qgis_and_calls_the_engine_as_documented():
    text = (ROOT / "tools" / "forest_worker.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from|import)\s+qgis", text, re.MULTILINE)
    resolve = text.index("crs_units.resolve(las, epsg, wkt, given)")
    run_dense = text.index("ground_model = forest_tools.run_dense(")
    products = text.index("result = forest_tools.write_products(")
    assert resolve < run_dense < products
    # The points go to the engine as they are: no thinning, no working grid of our own.
    assert "work_grid" not in text
    for word in ("decimate", "subsample", "voxel_down", "[::"):
        assert word not in text


def test_the_platform_list_is_the_engine_s():
    text = (ENGINE / "plugin_ready" / "forest_tools.py").read_text(encoding="utf-8")
    assert 'DENSE = ("TLS", "MLS", "ULS")' in text
    handled = [key for key, _label, runs in forest_config.PLATFORMS if runs]
    assert handled == ["TLS", "MLS"]
    assert [key for key, _label, runs in forest_config.PLATFORMS if key and not runs] == [
        "ULS", "ALS_dense", "ALS_standard"]
    for key, label, runs in forest_config.PLATFORMS:
        assert key in forest_config.PLATFORM_PRODUCTS
        assert runs or not key or label.endswith("(coming)")
    assert forest_config.PLATFORMS[0][0] == ""          # no default platform
    assert f'forest_tools {forest_config.ENGINE_VERSION} ' in text


def test_no_release_address_is_guessed():
    """The files are published where the author decides: until then the
    tool says they are not published, and never tries an address."""
    assert forest_config.RELEASE_URL == "" or forest_config.RELEASE_URL.startswith("https://")
    assert forest_config.RELEASE_URL == "" or forest_config.RELEASE_URL.endswith("/")
