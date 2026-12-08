# Forest engine 1.5.0: notices

DRAFT. The licence of the engine as a whole, the terms of the model files
and the upstream address marked "to fill in" below are the decisions of
the plugin's author and are not settled in this file yet.

The forest engine is a separate package. The LiDAR AI Classifier plugin
downloads it at the first run of its Forest inventory tool, after the user
has accepted the terms below, and runs it as a separate program. It is
not part of the plugin and is not covered by the plugin's licence.

## What the user accepts

- The tree segmentation program and its model are for **non-commercial
  use only**: parts of the program are under the Creative Commons
  Attribution-NonCommercial 4.0 International licence (CC BY-NC 4.0).
- The works listed below must be credited when results are published.

## Tree segmentation (`port/forest_its/`)

- SCATR-ITS, by Lassi Ruoppa, Verneri Seppänen, Antero Kukko and Juha
  Hyyppä: "SCATR-ITS: a scalable transformer for large-area individual tree
  segmentation from LiDAR point clouds", preprint arXiv:2611.26715
  (https://doi.org/10.48550/arXiv.2611.26715).
  - Licence: MIT (copyright 2026 Lassi Ruoppa), except the code derived
    from ForestFormer3D, which is under CC BY-NC 4.0. Both texts are in
    `port/forest_its/licenses/` (`LICENSE-SCATR-ITS-MIT`,
    `LICENSE-SCATR-ITS-CC-BY-NC-4.0`).
  - Source: upstream repository (address: to fill in), commit b58cd52.
  - Changes: the code was ported on 8 December 2026 to run for inference
    only with PyTorch and spconv 2.x, without MinkowskiEngine, mmcv,
    mmdet3d, torch_scatter or torch_cluster. The network modules, their
    parameters and the test-time settings are those of the upstream code.
    The model files were converted once from the upstream checkpoints to
    files that hold tensors only (same values, sparse convolution kernels
    stored in the spconv 2.x layout).
- ForestFormer3D (https://github.com/SmartForest-no/ForestFormer3D) and
  OneFormer3D (https://github.com/filaPro/oneformer3d): SCATR-ITS builds on
  their code; the parts derived from ForestFormer3D are under CC BY-NC 4.0.
- torch-graph-components (`graph.py`): MIT, copyright 2026 Damien Robert,
  Louis Geist and Loic Landrieu. Text in
  `port/forest_its/licenses/LICENSE-torch-graph-components`.
- Matrix NMS (`scatr.py`, `mask_matrix_nms`): from MMDetection, Apache
  License 2.0 (https://github.com/open-mmlab/mmdetection). Licence text and
  NOTICE of MMDetection: to add.
- Sparse U-Net (`models.py`): adapted by SCATR-ITS from SPFormer
  (https://github.com/sunjiahao1999/SPFormer). Its notice: to check.

## Model files

`spgen_FIV2_las.pt` and `model_FIV2_las.pt` are the released SCATR-ITS
weights, converted as described above. Upstream publishes them without a
separate licence statement. Their terms and where they are hosted: to
confirm with the authors.

## Stems and diameters (`plugin_ready/tree_dbh/engine/`)

The stem detection engine (`stems.py`, `ground.py`) is copied unchanged
from the forest module of its author's delivery. Its notices: to add.

## Adapters, products and units

`plugin_ready/forest_tools.py`, `forest_products.py`, `crs_units.py` and
`tree_dbh/__init__.py`: copyright 2026 Abderrazzaq Kharroubi. Licence: to
choose.
