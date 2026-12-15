"""The forest engine the Forest inventory tool runs, and where it comes from.

The forest engine is not part of the plugin. It is a separate package with
its own licence: the tree segmentation program and its model (two weight
files), and the stem, product and unit modules that go with them. The
plugin holds only what starts it (tools/forest_worker.py) and what installs
it (utils/forest_engine.py). At the first run of the tool, once the user
has accepted the engine's licence, the files below are downloaded, each
checked against its size and SHA-256, and put next to the plugin's
environments. The engine then runs as a separate process, in the Python
environment of the classifiers (torch, spconv, numpy, scipy, laspy).

One version is pinned on purpose: users never get an engine the plugin was
not tested with. A newer engine is adopted by changing this file in a new
version of the plugin, after the tool's checks have run against it.

No QGIS imports (unit-testable anywhere).
"""

from __future__ import annotations

from typing import NamedTuple, Tuple

ENGINE_VERSION = "1.5.1"

# The licence terms the user accepts once (utils/forest_engine.py keeps the
# record). Another identifier here asks every user again.
LICENCE_ID = "forest-engine-1.5.0"

# Where the files are published: the address of the folder that holds them,
# ending with "/" (a release of the plugin's repository, like the model
# files of the classifiers). When it is empty the tool says the files are
# not published instead of trying a download. ``ALC_FOREST_ASSETS`` (a
# folder on this computer holding the same files) replaces it for tests and
# for computers without internet.
RELEASE_URL = "https://github.com/akharroubi/AerialLidarClassifier/releases/download/v1.5/"
LOCAL_ASSETS_VARIABLE = "ALC_FOREST_ASSETS"


class Asset(NamedTuple):
    key: str        # what it is for the installer: "engine" or "weights"
    file: str       # file name, at RELEASE_URL and in the local folder
    size: int       # bytes
    sha256: str
    label: str      # how messages name it (never the file name)


ENGINE_ARCHIVE = Asset(
    "engine", f"forest_engine_v{ENGINE_VERSION}.zip", 283409,
    "f7e93d067e56dbb3d85c0be65e9100bd64d13758f7c9e047ade4e3a76ef5db54",  # noqa: E501  # pragma: allowlist secret
    "forest engine")

# The two files of the tree model. Their SHA-256 are those of the engine's
# own list (SHA256SUMS.json of its weights); the engine checks them again
# each time it loads them and refuses any other file.
WEIGHTS: Tuple[Asset, ...] = (
    Asset("weights", "spgen_FIV2_las.pt", 43969656,
          "fdb54d3f2a643ffa5be680a0a61b30113f7aa705e129f2ab9d205fb63767fde8",  # noqa: E501  # pragma: allowlist secret
          "tree model, part 1 of 2"),
    Asset("weights", "model_FIV2_las.pt", 70276699,
          "29eae3c53e7bcacdad96dad90ed9855b0621d9467549a9cf4b0f48ab9af44869",  # noqa: E501  # pragma: allowlist secret
          "tree model, part 2 of 2"),
)

ASSETS: Tuple[Asset, ...] = (ENGINE_ARCHIVE,) + WEIGHTS
DOWNLOAD_BYTES = sum(asset.size for asset in ASSETS)

# SHA-256 over the list "<path> <sha256 of the file>" of every file of the
# unpacked engine, sorted by path: checked before each run, so an engine
# changed after its installation is installed again, never run.
ENGINE_TREE_SHA256 = (
    "b88ceb838f7971127a55dd800c57fcb3691a633f4d4e48aa024d2113b0731b7e")  # noqa: E501  # pragma: allowlist secret

# Platforms, in the order of the tool's list. The first entry is no
# platform: the choice is mandatory and has no default.
#   (key given to the engine, label, handled by the engine)
PLATFORMS = (
    ("", "Choose the platform...", False),
    ("TLS", "TLS: scanner on a tripod", True),
    ("MLS", "MLS: mobile or handheld scanner", True),
    ("ULS", "ULS: drone scanner (coming)", False),
    ("ALS_dense", "ALS dense: airborne, many points per m² (coming)", False),
    ("ALS_standard", "ALS standard: airborne, national survey density (coming)", False),
)
# What a run gives for each platform, shown under the list in the tool panel.
PLATFORM_PRODUCTS = {
    "": "Choose how the point cloud was scanned. Tripod (TLS) and mobile or handheld (MLS) "
        "scans are ready; drone and airborne scans are coming.",
    "TLS": "Gives: the tree number of every point; for every tree its position, height, crown "
           "area, outline and volume, and the stem diameter at breast height (DBH) where the stem is "
           "visible; stems and basal area per hectare; terrain, surface and canopy height "
           "rasters; a report.",
    "MLS": "Gives: the tree number of every point; for every tree its position, height, crown "
           "area, outline and volume, and the stem diameter at breast height (DBH) where the stem is "
           "visible; stems and basal area per hectare; terrain, surface and canopy height "
           "rasters; a report.",
    "ULS": "Coming in a later version.",
    "ALS_dense": "Coming in a later version.",
    "ALS_standard": "Coming in a later version.",
}
# Stem diameters from drone data are experimental (the engine's own status).
EXPERIMENTAL_DBH = ("ULS",)

# ---- Products ---------------------------------------------------------------
# What the user ticks, in the order of the panel:
#   (key, files of the result, layers of the GeoPackage, written by default)
# File keys: laz (_trees.laz), gpkg (_trees.gpkg), csv (_trees.csv),
# stand (_stand.csv), report (_report.html), dtm, dsm, chm (.tif). The engine
# writes every file in one call; the worker then delivers the ticked ones,
# with the record of the run (_run.json), which is always written. The
# GeoPackage holds the layers of the products ticked among trees and crowns.
PRODUCTS = (
    ("cloud", ("laz",), (), True),
    ("trees", ("gpkg", "csv"), ("trees", "stem_circles"), True),
    ("crowns", ("gpkg",), ("crowns",), True),
    ("chm", ("chm",), (), True),
    ("terrain", ("dtm", "dsm"), (), False),
    ("report", ("stand", "report"), (), True),
)
PRODUCT_KEYS = tuple(key for key, _files, _layers, _default in PRODUCTS)
GPKG_LAYERS = ("trees", "stem_circles", "crowns")


def product_files(products) -> set:
    """The file keys delivered for the product keys ``products``, the
    record of the run included."""
    wanted = set(products)
    keys = {"run"}
    for key, files, _layers, _default in PRODUCTS:
        if key in wanted:
            keys.update(files)
    return keys


def product_layers(products) -> set:
    """The GeoPackage layers delivered for the product keys ``products``."""
    wanted = set(products)
    return {layer for key, _files, layers, _default in PRODUCTS if key in wanted
            for layer in layers}


# Breast height: 1.3 m, or 4.5 ft for inventories that follow that rule.
DBH_HEIGHT_M = 1.3
DBH_HEIGHT_FT_RULE_M = 1.3716

# ---- Resources ------------------------------------------------------------
# GPU memory of the tree model, per million points. Measured with the
# engine on a 24 GB card (peak reserved): 6,626 MiB for 48.3 million points
# and 7,798 MiB for 54.2 million, that is 0.134 and 0.140 GiB per million.
# 0.15 leaves a margin. Above ENGINE_GRID_POINTS the engine works on its
# own working grid and needs far less (1,374 MiB for 73.9 million points).
# These figures only word a warning before the run: the tool never thins
# the points and never changes the engine's settings by itself.
GPU_GIB_PER_MILLION_POINTS = 0.15
ENGINE_GRID_POINTS = 60_000_000
# Memory the worker asks of the computer, per million points, with the
# input in memory. Measured on the 48.3 million point reference run: peak
# working set 8.57 GiB, peak commit 13.51 GiB, that is 0.28 GiB of commit
# per million points (on Windows an allocation fails when the commit limit
# is reached). 0.30 leaves a margin.
HOST_GIB_PER_MILLION_POINTS = 0.30
# The output LAZ is about the size of the input; it is written once in a
# staging folder next to its final place, then moved (also when the point
# cloud is not ticked: the engine writes every product).
DISK_FACTOR = 1.2
