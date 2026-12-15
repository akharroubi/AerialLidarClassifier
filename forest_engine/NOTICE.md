# Forest engine 1.5.1: notices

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
  Hyyppä (Department of Remote Sensing and Photogrammetry, Finnish
  Geospatial Research Institute FGI; Department of Computer Science, Aalto
  University): "SCATR-ITS: a scalable transformer for large-area individual
  tree segmentation from LiDAR point clouds", preprint arXiv:2611.26715
  (https://doi.org/10.48550/arXiv.2611.26715).
  - Licence: MIT (copyright 2026 Lassi Ruoppa), except the code derived
    from ForestFormer3D, which is under CC BY-NC 4.0. Both texts are in
    `port/forest_its/licenses/` (`LICENSE-SCATR-ITS-MIT`,
    `LICENSE-SCATR-ITS-CC-BY-NC-4.0`).
  - Source: https://github.com/ruoppa/scatr_its, commit b58cd52.
  - Changes: the code was ported on 8 December 2026 to run for inference
    only with PyTorch and spconv 2.x, without MinkowskiEngine, mmcv,
    mmdet3d, torch_scatter or torch_cluster. The network modules, their
    parameters and the test-time settings are those of the upstream code.
- ForestFormer3D (https://github.com/SmartForest-no/ForestFormer3D), by
  Binbin Xiang, Maciej Wielgosz, Stefano Puliti, Kamil Král, Martin Krůček,
  Azim Missarov and Rasmus Astrup (ICCV 2025,
  https://doi.org/10.1109/ICCV51701.2025.02292), and OneFormer3D
  (https://github.com/filaPro/oneformer3d): SCATR-ITS builds on their code;
  the parts derived from ForestFormer3D are under CC BY-NC 4.0.
- torch-graph-components (`graph.py`): MIT, copyright 2026 Damien Robert,
  Louis Geist and Loic Landrieu. Text in
  `port/forest_its/licenses/LICENSE-torch-graph-components`.
- Matrix NMS (`scatr.py`, `mask_matrix_nms`): from MMDetection
  (https://github.com/open-mmlab/mmdetection), Apache License 2.0,
  copyright 2018-2023 OpenMMLab; adapted by SCATR-ITS and ported with it.
  Text in `licenses/LICENSE-Apache-2.0-matrix-nms`. MMDetection has no
  separate NOTICE file.
- Sparse U-Net (`models.py`): adapted by SCATR-ITS from SPFormer
  (https://github.com/sunjiahao1999/SPFormer), MIT, copyright 2022 Jiahao
  Sun. Text in `licenses/LICENSE-MIT-sparse-unet`.

## Model files

`spgen_FIV2_las.pt` (superpoint generator) and `model_FIV2_las.pt` (tree
segmentation model) are not in this package; the plugin downloads them
with it.

- Authors: the authors of SCATR-ITS (above). They trained these weights
  and published them with their code: https://github.com/ruoppa/scatr_its,
  section "Pretrained weights", rows "FOR-InstanceV2 (las)".
- Changes: converted once from the authors' checkpoints to files that hold
  tensors only, with the sparse convolution kernels stored in the spconv
  2.x layout. Same values; not retrained.
- Hosted, with these credits, at
  https://github.com/akharroubi/AerialLidarClassifier/releases/tag/v1.5.
  Their SHA-256 are in `port/weights/SHA256SUMS.json`.
- Terms: the authors publish them without a separate licence statement.
  They are offered here for non-commercial use only; all rights in the
  model stay with its authors.
- Works to cite: the SCATR-ITS preprint and, for the data the weights were
  trained on, ForestFormer3D (both above).

## Stems and diameters, adapters, products and units

- `plugin_ready/tree_dbh/engine/stems.py` and `ground.py` (stem detection
  engine), unchanged from the forest module of their author;
- `plugin_ready/forest_tools.py`, `forest_products.py`, `crs_units.py` and
  `plugin_ready/tree_dbh/__init__.py` (adapters, products and units). The
  changes of version 1.5.1 are listed in `CHANGES_1.5.1.md`.

Copyright 2026 Abderrazzaq Kharroubi. All rights reserved. These files may
be used, with this package, through the LiDAR AI Classifier plugin for
non-commercial purposes. Any other use needs the author's written
permission.
