"""The tree model of the Tree segmentation tool.

The tool separates the individual trees of a forest point cloud: every
point gets the number of its tree (0 for the points of no tree) and one of
three classes, ground, wood (stems and branches) or leaf
(foliage and fine twigs). The network is the LitePT v1m2 backbone of
core/litept/model_v1m2.py with the tree instance head of core/treeseg.py,
run on XYZ alone.

Its weights are one file, pinned below by size and SHA-256 like the other
model files of the plugin, and installed into the plugin's folder at the
first run of the tool (utils/treeseg_model.py): downloaded from where its
authors publish it (``SOURCE_URL``), or copied from the folder named by
``ALC_TREESEG_ASSETS`` (tests, offline installs). The plugin does not
redistribute the file.

The inference follows the reference pipeline of the model (checked against
it on its benchmark): the plot is shifted by the mean of its plan
coordinates and the lowest height, cut into overlapping vertical cylinders
of 16 m radius every 4 m, each cylinder averaged on a 20 cm grid, and the
trees found in the cylinders merged by their score.

No QGIS imports (unit-testable anywhere, and loaded by file in the worker).
"""

from __future__ import annotations

from typing import NamedTuple

MODEL_VERSION = "1"


class Asset(NamedTuple):
    file: str       # file name in the plugin's folder (and in a local folder)
    size: int       # bytes
    sha256: str
    label: str      # how messages name it (never the file name)
    source: str     # address of the file where its authors publish it


WEIGHTS = Asset(
    "treeseg_v1.pth", 90291332,
    "a1e50b26790fed1dcd972b0db84695d655b2bf2f80c886003d7a4e803ed7e1e7",  # noqa: E501  # pragma: allowlist secret
    "tree model",
    "https://huggingface.co/prs-eth/ForPT/resolve/main/02_forinstancev2_ins/"
    "insseg-litepts-scratch-p100/model/model_last.pth")

LOCAL_ASSETS_VARIABLE = "ALC_TREESEG_ASSETS"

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
BACKBONE_OUT_CHANNELS = 72
HEAD_CHANNELS = 32
EMBED_CHANNELS = 5
NUM_QUERIES = 300
DECODER = dict(
    num_layers=6,
    d_model=256,
    num_heads=8,
    hidden_dim=1024,
    dropout=0.0,
    activation_fn="gelu",
    iter_pred=True,
    attn_mask=True,
    fix_attention=True,
    objectness_flag=True,
)

# ---- Inference (metres) -------------------------------------------------------
VOXEL_M = 0.2
TEST = dict(
    radius=16.0,
    max_points=640000,
    topk_insts=300,
    inst_score_thr=0.0,
    npoint_thr=10,
    obj_normalization_thr=0.01,
    sp_score_thr=0.15,
    stuff_classes=(0,),
    score_thr=0.4,
    edge_margin=0.5,
    merge_overlap_thr=0.3,
    min_instance_points=10,
    chunk=20000,
)
# Distance between neighbouring cylinder centres. 4 m is the setting of the
# model's benchmark; a larger step runs fewer cylinders (faster), each tree
# then being seen by fewer of them.
STEP_M = 4.0
STEP_CHOICES_M = (4.0, 6.0, 8.0)

# ---- Output -------------------------------------------------------------------
# The classes use the codes of the Wood and leaf separation tool, so that
# the results of both tools read the same: ground is the ASPRS ground class,
# wood and leaf take user codes (64 and above).
CODES = (2, 67, 68)
COLOURS = ("#A87E55", "#8B4513", "#3CB043")
LABELS = ("Ground", "Wood", "Leaf")
# Points that no cylinder saw keep their input class (none in practice).
INPUT_CLASS_FIELD = "input_class"
INPUT_CLASS_DESCRIPTION = "Classification before the run"
TREE_FIELD = "tree_id"
TREE_DESCRIPTION = "Tree number (0: no tree)"

# ---- Data suitability ---------------------------------------------------------
# The model was made for terrestrial, mobile and drone scans of forest plots.
# Above this typical spacing between neighbouring points the trees are drawn
# by too few points and the run warns.
COARSE_SPACING_M = 0.30
# The heights the model was made for: plots of a few hectares, cut to the
# lowest point. Above this range of heights (steep ground) the run warns.
HIGH_RELIEF_M = 60.0
# A plot larger than this (in plan) is warned: the model was made for plots of
# a few hectares, and the run looks at every cylinder of the area.
LARGE_AREA_HA = 5.0
# More cylinders than this are never a plot (18 km x 18 km at the step of 4 m): a few points lie
# far from all the others, and the list of the cylinders alone would fill the memory.
MAX_CYLINDERS = 20_000_000

# ---- Resources ----------------------------------------------------------------
# Memory the worker asks of the computer per million points (points, votes,
# tree numbers, output), measured on the tool's own runs. Only words a
# warning before the run.
HOST_GIB_PER_MILLION_POINTS = 0.5
