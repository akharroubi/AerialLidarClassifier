"""A computer that already ran the Forest inventory tool with another engine.

The plugin 1.5.0 installed the forest engine 1.5.0 into ``forest/v1.5.0``
and the two files of the tree model into ``forest/weights``. A later plugin
pins another engine: it must fetch that engine alone, keep the tree model
and the accepted licence, leave the other engine's folder as it is, and say
what it does with the real size (not "first use", not "0 MB").
"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load import load_plugin_module  # noqa: E402

forest_config = load_plugin_module("core.forest_config")

# The engine of the plugin 1.5.0 as published, and its licence record.
PUBLISHED_ENGINE = "1.5.0"
PUBLISHED_LICENCE_ID = "forest-engine-1.5.0"


def _builder():
    spec = importlib.util.spec_from_file_location("build_forest_engine",
                                                  str(ROOT / "build_forest_engine.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def computer_with_the_published_engine(tmp_path, monkeypatch):
    module = load_plugin_module("utils.forest_engine")
    root = tmp_path / "data" / "forest"
    monkeypatch.setattr(module, "root_dir", lambda: root)
    monkeypatch.delenv(forest_config.LOCAL_ASSETS_VARIABLE, raising=False)
    # The two model files are 114 MB: stand-ins, checked by their presence.
    monkeypatch.setattr(module, "weight_installed",
                        lambda asset: (module.weights_dir() / asset.file).is_file())
    old = root / f"v{PUBLISHED_ENGINE}"
    (old / "plugin_ready").mkdir(parents=True)
    (old / "plugin_ready" / "forest_tools.py").write_text("# engine 1.5.0\n", encoding="utf-8")
    (old / "installed.json").write_text(json.dumps({"version": PUBLISHED_ENGINE}),
                                        encoding="utf-8")
    module.weights_dir().mkdir(parents=True)
    for asset in forest_config.WEIGHTS:
        (module.weights_dir() / asset.file).write_bytes(b"tensors of " + asset.file.encode())
    (root / "licence_accepted.json").write_text(
        json.dumps({"licence": PUBLISHED_LICENCE_ID, "accepted": "2026-12-14T10:00:00"}),
        encoding="utf-8")
    archive = tmp_path / forest_config.ENGINE_ARCHIVE.file
    _builder().build(archive)
    return module, root, archive


def _snapshot(folder: Path) -> dict:
    return {str(path.relative_to(folder)): path.read_bytes()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def test_the_licence_accepted_for_the_published_engine_is_still_the_one_asked():
    assert forest_config.LICENCE_ID == PUBLISHED_LICENCE_ID


def test_only_the_engine_is_fetched_and_the_rest_is_kept(computer_with_the_published_engine):
    module, root, archive = computer_with_the_published_engine
    assert forest_config.ENGINE_VERSION != PUBLISHED_ENGINE
    assert module.licence_accepted()
    assert module.missing_assets() == [forest_config.ENGINE_ARCHIVE]
    old_before = _snapshot(root / f"v{PUBLISHED_ENGINE}")
    weights_before = _snapshot(module.weights_dir())
    licence_before = (root / "licence_accepted.json").read_bytes()
    fetched, said = [], []

    def download(asset, target, report, cancelled):
        fetched.append(asset.file)
        shutil.copyfile(archive, target)

    installation = module.ensure(said.append, download=download)

    assert fetched == [forest_config.ENGINE_ARCHIVE.file]
    assert installation.engine == root / f"v{forest_config.ENGINE_VERSION}"
    assert installation.weights == module.weights_dir()
    assert module.engine_installed() and not module.missing_assets()
    assert _snapshot(root / f"v{PUBLISHED_ENGINE}") == old_before
    assert _snapshot(module.weights_dir()) == weights_before
    assert (root / "licence_accepted.json").read_bytes() == licence_before
    assert not list(root.glob("*.part")) and not list(root.glob("*.partial"))
    first = said[0]
    assert f"forest engine {forest_config.ENGINE_VERSION}" in first
    assert "283 KB" in first and "tree model is already on this computer" in first
    assert "First use" not in first and "0 MB" not in first
    # Installed: a second run fetches nothing and says nothing about installing.
    fetched.clear()
    again = []
    assert module.ensure(again.append, download=download) == installation
    assert fetched == [] and not any("nstalling" in text for text in again)


def test_a_first_use_is_still_announced_with_the_whole_download(tmp_path):
    module = load_plugin_module("utils.forest_engine")
    text = module.install_message(list(forest_config.ASSETS), tmp_path)
    megabytes = f"{forest_config.DOWNLOAD_BYTES / 1e6:.0f} MB"
    assert text == ("First use of the Forest inventory tool: installing the forest engine "
                    f"{forest_config.ENGINE_VERSION} ({megabytes}, once) into {tmp_path}.")
    # A model file missing as well (deleted by hand): the whole wording, its size.
    partly = module.install_message([forest_config.ENGINE_ARCHIVE, forest_config.WEIGHTS[0]],
                                    tmp_path)
    assert partly.startswith("First use of the Forest inventory tool") and "44 MB" in partly
