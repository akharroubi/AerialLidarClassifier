"""The wood and leaf model of the Wood and leaf separation tool.

The tool gives every point of a dense forest point cloud one of three
classes: ground, wood (stems and branches) or leaf (foliage and fine
twigs). The network is the LitePT v1m2 backbone of core/litept/model_v1m2.py
with a linear head, run on XYZ alone.

Its weights are one file, pinned below by size and SHA-256 like the model
files of the classifiers, and installed into the plugin's folder at the
first run of the tool (utils/woodleaf_model.py), from the folder named by
``ALC_WOODLEAF_ASSETS``. They are not published yet: the licence of the
original weights does not say whether they may be redistributed, so the
plugin has no public address for them (``RELEASE_URL`` empty) and the tool
says so instead of downloading anything.

The inference follows the reference pipeline of the model exactly (checked
point by point against it): one point per 5 cm voxel (the first one, on a
grid anchored at the minimum of the cloud), square tiles of 20 m with a
5 m buffer on each side, each tile centred in plan and floored in height,
the class of a voxel given to every point of the voxel, the buffer's
predictions discarded.

No QGIS imports (unit-testable anywhere, and loaded by file in the worker).
"""

from __future__ import annotations

from typing import NamedTuple

MODEL_VERSION = "1"


class Asset(NamedTuple):
    file: str       # file name, in the local folder and in the plugin's folder
    size: int       # bytes
    sha256: str
    label: str      # how messages name it (never the file name)


WEIGHTS = Asset(
    "woodleaf_v1_fp16.pth", 32006907,
    "1f0626e87848919e8286c2536b7de6282aea9e0d158b202798a3c12552375b23",  # noqa: E501  # pragma: allowlist secret
    "wood and leaf model")

# Where the weights are published: the address of the folder that holds
# them, ending with "/". Empty: not published (see the module text).
RELEASE_URL = ""
LOCAL_ASSETS_VARIABLE = "ALC_WOODLEAF_ASSETS"

# ---- Network -----------------------------------------------------------------
NUM_CLASSES = 3
CLASS_NAMES = ("ground", "wood", "leaf")
ARCHITECTURE = dict(
    in_channels=3,
    order=("z", "z-trans", "hilbert", "hilbert-trans"),
    stride=(2, 2, 2, 2),
    enc_depths=(2, 2, 2, 6, 2),
    enc_channels=(36, 72, 144, 252, 504),
    enc_num_head=(2, 4, 8, 14, 28),
    enc_patch_size=(1024, 1024, 1024, 1024, 1024),
    enc_conv=(True, True, True, False, False),
    enc_attn=(False, False, False, True, True),
    enc_rope_freq=(100.0, 100.0, 100.0, 100.0, 100.0),
    dec_depths=(2, 2, 2, 2),
    dec_channels=(72, 72, 144, 252),
    dec_num_head=(4, 4, 8, 14),
    dec_patch_size=(1024, 1024, 1024, 1024),
    dec_conv=(True, True, True, False),
    dec_attn=(False, False, False, True),
    dec_rope_freq=(100.0, 100.0, 100.0, 100.0),
    mlp_ratio=4,
    qkv_bias=True,
    qk_scale=None,
    attn_drop=0.0,
    proj_drop=0.0,
    drop_path=0.3,
    pre_norm=True,
    shuffle_orders=False,
    enc_mode=False,
)
HEAD_CHANNELS = 72

# ---- Inference geometry (metres) ---------------------------------------------
GRID_M = 0.05
TILE_CORE_M = 20.0
TILE_BUFFER_M = 5.0
# When a tile does not fit in the GPU memory, its core is cut in four
# (20 m, 10 m, 5 m), with the same buffer. Labels can then differ slightly
# from a run with whole tiles: the run says so.
MIN_TILE_CORE_M = 5.0

# ---- Output -------------------------------------------------------------------
# LAS classification codes written for ground, wood and leaf. Ground is the
# ASPRS ground class. Wood and leaf have no ASPRS class: they take user
# codes (64 and above), after those of the other models of the plugin
# (Mobile mapping 64 to 66, Railway 64), so that results of different tools
# never share a code.
CODES = (2, 67, 68)
COLOURS = ("#A87E55", "#8B4513", "#3CB043")
LABELS = ("Ground", "Wood", "Leaf")
# The classification of the input is kept in this field of the output.
INPUT_CLASS_FIELD = "input_class"
INPUT_CLASS_DESCRIPTION = "Classification before the run"

# ---- Data suitability ---------------------------------------------------------
# Typical point spacing on the scanned surfaces, estimated from the points
# per occupied 0.5 m cell (see core/woodleaf.py). The model needs stems that
# are drawn by points a few centimetres apart; above this spacing the result
# is not reliable and the run warns.
COARSE_SPACING_M = 0.10

# ---- Resources ----------------------------------------------------------------
# Memory the worker asks of the computer, per million points (the points,
# the voxels and the output in memory). Measured on a GPU run of a 46.5
# million point file in point format 3 (converted to 7 for the output):
# peak commit 29.65 GiB, against 10.79 GiB for 4.5 million points of the
# same file, that is 0.45 GiB per million above a fixed part (PyTorch and
# CUDA); peak working set 8.15 GiB. On Windows an allocation fails at the
# commit limit. 0.5 leaves a margin. Only words a warning before the run.
HOST_GIB_PER_MILLION_POINTS = 0.5
