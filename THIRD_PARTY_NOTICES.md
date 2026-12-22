# Third-party notices and licences

The plugin's original source is GPL-3.0-or-later; see LICENSE. Model weights
are separate downloads and are not included in the plugin ZIP.

## LitePT

Architecture and vendored implementation: Photogrammetry and Remote Sensing
Lab, ETH Zurich, https://github.com/prs-eth/LitePT. The upstream MIT notice is
retained in `core/litept/LICENSE.upstream`.

Reference: Yue, Y., Robert, D., Wang, J., Hong, S., Wegner, J. D., Rupprecht, C. and Schindler, K., "LitePT: Lighter Yet Stronger Point Transformer", IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2026.

## Model weights

### Airborne (NVIDIA GPU engine)

The Airborne (NVIDIA GPU engine) weights are © 2026 Abderrazzaq Kharroubi. The release retains the maintainer's
existing CC BY-NC 4.0 designation for these weights (research and other
non-commercial use).

SHA-256: starts with `849ba5089e62` (full value in `core/registry.py`).

### Mobile mapping

The Mobile mapping weights are © 2026 Abderrazzaq Kharroubi. They are released under CC BY-NC 4.0
(research and other non-commercial use).

SHA-256: starts with `d2fd555c9147` (full value in `core/registry.py`).

### Railway

The Railway weights are © 2026 Abderrazzaq Kharroubi. Since plugin version 1.4.0 they are
delivered to the holders of a licence key under the licence of the members'
models (MEMBERS_MODELS_LICENCE.md): use through the plugin, for any purpose,
commercial work included, no redistribution. The file once published with plugin version 1.3 was released
under CC BY-NC-SA 4.0, and that grant stays valid for that file.

SHA-256: starts with `bd3356898bcf` (full value in `core/registry.py`).

### Power lines

The Power lines weights are © 2026 Abderrazzaq Kharroubi. They are
delivered to the holders of a licence key under the licence of the members'
models (MEMBERS_MODELS_LICENCE.md): use through the plugin, for any purpose,
commercial work included, no redistribution.

SHA-256: starts with `e63bf9c8af8e` (full value in `core/registry.py`).

## TreeAIBox, UrbanFiltering 3D SegFormer

Model and reference implementation: Zhouxin Xi, Natural Resources Canada,
TreeAIBox, https://github.com/NRCan/TreeAIBox. Crown Copyright, Government of
Canada. Existing upstream attribution is retained. Downloaded weights remain
unchanged and are designated CC BY-NC 4.0 in the model registry.

`core/segformer3d.py` and the voxel pipeline in `core/classifier_core.py` are
adapted (modified) from the UrbanFiltering code of TreeAIBox, which its
repository distributes under CC BY-NC 4.0 (source code under Crown Copyright,
Government of Canada). The model was tested by Charumitha Selvaraj.

On 25 September 2026, the plugin maintainer confirmed that the authors had
permitted the use of the UrbanFiltering 3D SegFormer in this plugin, which was already publicly available
on the QGIS repository. This records the maintainer's confirmation; it does
not reproduce a permission document, assert a broader grant, or change the
upstream model licence. The maintainer is the custodian of the permission
record. QGIS publication alone is not evidence of a licence grant.

Weight file: `urbanfiltering_als_esegformer3D_112_30cm_GPU3GB.pth`

SHA-256: starts with `cddb791041d4` (full value in `core/registry.py`).

## Runtime dependencies

Python, PyTorch, torchvision, laspy, lazrs, scipy, NumPy, timm, numpy_indexed,
spconv and their dependencies retain their own licences. They are installed
separately into a per-user environment; they are not relicensed by this file.

## Tools (since 1.3.5)

The two tools run in a separate per-user environment, which receives NumPy,
laspy, lazrs and Shapely and, for the Building footprints tool, SciPy,
GeoPandas, pandas, pyogrio, pyproj, NetworkX, scikit-image and Numba with
their dependencies. They retain their own licences and are not relicensed by
this file.

## roofer (3D buildings tool, since 1.4.0)

The 3D buildings tool runs roofer 1.1.0-beta.2 (https://github.com/3DBAG/roofer),
the building reconstruction program of the 3DBAG project, developed by 3DGI
and the 3D geoinformation research group of TU Delft. roofer is licensed
under the GNU General Public License, version 3.

roofer is not included in this plugin and is not modified by it. The plugin
downloads the unmodified official release archive for the user's system from
the roofer repository at the first run of the tool
(`roofer-windows-x86_64-v1.1.0-beta.2.zip`, `roofer-linux-x86_64-v1.1.0-beta.2.tar.gz`
or `roofer-macOS-arm64-v1.1.0-beta.2.tar.gz`), checks its SHA-256 against the value
recorded in `core/roofer_config.py`, and runs it as a separate program. Its
source code, licence and the notices of the libraries it contains are those
of its repository at tag `v1.1.0-beta.2`.

The step that turns roofer's output into the CityJSON and GeoPackage files
runs in the tools environment with NumPy, Shapely and pyogrio, which retain
their own licences.

## Forest engine (Forest inventory tool, since 1.5.0)

The Forest inventory tool runs the forest engine 1.5.1. The forest engine is
not included in this plugin and is not covered by the plugin's licence. The
plugin downloads it at the first run of the tool, once the user has accepted
its terms, checks every file against the size and SHA-256 recorded in
`core/forest_config.py`, and runs it as a separate program in the Python
environment of the classifiers. The engine carries its own notices
(`NOTICE.md`) and licence texts (`port/forest_its/licenses/` and
`licenses/`); they are
installed with it in the plugin's per-user folder (`forest/v1.5.1`).

Its tree segmentation program and its tree model are for non-commercial use
only.

- **SCATR-ITS.** Lassi Ruoppa, Verneri Seppänen, Antero Kukko and Juha
  Hyyppä (Department of Remote Sensing and Photogrammetry, Finnish
  Geospatial Research Institute FGI; Department of Computer Science, Aalto
  University), "SCATR-ITS: a scalable transformer for large-area individual
  tree segmentation from LiDAR point clouds", preprint arXiv:2611.26715
  (https://doi.org/10.48550/arXiv.2611.26715). Source:
  https://github.com/ruoppa/scatr_its. MIT licence (copyright 2026
  Lassi Ruoppa), except the code derived from ForestFormer3D, which is under
  the Creative Commons Attribution-NonCommercial 4.0 International licence.
  The engine holds both licence texts in full. Upstream commit b58cd52. The
  code was ported on 8 December 2026 to run for inference only with PyTorch
  and spconv 2.x, without MinkowskiEngine, mmcv, mmdet3d, torch_scatter or
  torch_cluster; the network modules, their parameters and the test-time
  settings are those of the upstream code.
- **ForestFormer3D** (https://github.com/SmartForest-no/ForestFormer3D),
  Binbin Xiang, Maciej Wielgosz, Stefano Puliti, Kamil Král, Martin Krůček,
  Azim Missarov and Rasmus Astrup, ICCV 2025, and **OneFormer3D**
  (https://github.com/filaPro/oneformer3d), Maxim Kolodiazhnyi, Anna
  Vorontsova, Anton Konushin and Danila Rukhovich, CVPR 2024, under
  CC BY-NC 4.0: SCATR-ITS builds on their code.
- **torch-graph-components**: MIT licence, copyright 2026 Damien Robert,
  Louis Geist and Loic Landrieu (graph functions of the tree segmentation).
- **MMDetection** (https://github.com/open-mmlab/mmdetection): Apache License
  2.0, copyright 2018-2023 OpenMMLab (the matrix NMS function of the tree
  segmentation). The engine holds the licence text.
- **SPFormer** (https://github.com/sunjiahao1999/SPFormer): MIT licence,
  copyright 2022 Jiahao Sun. The sparse U-Net of SCATR-ITS is adapted from
  it. The engine holds the licence text.
- **Tree model.** The two model files (`spgen_FIV2_las.pt`,
  `model_FIV2_las.pt`) are the weights the authors of SCATR-ITS trained and
  published with their code (https://github.com/ruoppa/scatr_its, section
  "Pretrained weights", rows "FOR-InstanceV2 (las)"). They were converted
  once to files that hold tensors only (same values, not retrained). They
  are hosted, with their authors and sources, in the release `v1.5` of the
  plugin's repository
  (https://github.com/akharroubi/AerialLidarClassifier/releases/tag/v1.5).
  The authors publish them without a separate licence statement; the plugin
  offers them for non-commercial use only, and all rights in the model stay
  with its authors. Works to cite with them: the SCATR-ITS preprint above
  and ForestFormer3D (ICCV 2025, https://doi.org/10.1109/ICCV51701.2025.02292),
  whose data they were trained on.
- **Stems and diameters, adapters, products and units** of the engine:
  copyright 2026 Abderrazzaq Kharroubi, all rights reserved. They may be
  used, with the engine, through the plugin for non-commercial purposes; any
  other use needs the author's written permission.
- **Ground.** When a file has fewer than three class-2 points, the ground
  comes from the plugin's own ground filter (`core/ground.py`,
  GPL-3.0-or-later).

Validation data of the forest tools (used to check them, not distributed):
the LAUT terrestrial laser scanning plots (CC BY 4.0,
https://doi.org/10.5281/zenodo.3698956) and FOR-instance (CC BY 4.0,
https://doi.org/10.5281/zenodo.8287792).

## Wood and leaf model (Wood and leaf separation tool, since 1.5.0)

- **ForPT** (https://github.com/prs-eth/ForPT), Photogrammetry and Remote
  Sensing Lab, ETH Zurich, preprint arXiv:2609.24787. MIT licence (copyright
  2026 Photogrammetry and Remote Sensing Lab). The backbone of its ground,
  wood and leaf model (`forpt/models/litept/litept_v1m2_pretrain.py`) is
  ported in `core/litept/model_v1m2.py` for inference with PyTorch and
  spconv alone; it reuses the LitePT port above. The full text of the ForPT
  licence is in `core/LICENSE.forpt`. The inference steps of
  `core/woodleaf.py` (5 cm voxels, 20 m tiles with a 5 m buffer, XYZ input)
  follow the test settings of its configuration
  `configs/01_forinstancev2_sem/semseg-forpt-ft-p100.py`.
- **Wood and leaf weights.** The weights of that configuration, published by
  its authors on https://huggingface.co/prs-eth/ForPT
  (`01_forinstancev2_sem/semseg-forpt-ft-p100/model/model_best.pth`),
  converted once to a file that holds tensors only, in half precision (same
  network, not retrained), pinned by size and SHA-256 in
  `core/woodleaf_config.py`. The authors publish them without a licence
  statement. The plugin does not include them: the tool downloads the
  converted file at its first run from the release `v1.5` of the plugin's
  repository, where it is published with the authors' credits for
  non-commercial use only. All rights in the model stay with its authors.
- **Tree segmentation model.** The tree instance model of ForPT
  (`forpt/models/forestformer3d_forpt/`, MIT licence, the authors'
  adaptation of the ForestFormer3D head to the LitePT backbone) is ported in
  `core/treeseg.py` for inference with PyTorch and spconv alone: its query
  decoder, its heads, its matrix NMS and its whole-plot inference with
  overlapping cylinders, following the test settings of its configuration
  `configs/02_forinstancev2_ins/insseg-litepts-scratch-p100.py`. Two parts of
  that code come from compiled packages (torch_scatter, torch_cluster): they
  are written in plain PyTorch with the same results; the farthest point
  sampling starts at the first point instead of a random one.
  ForestFormer3D itself (https://github.com/SmartForest-no/ForestFormer3D,
  Xiang et al., ICCV 2025) is published under CC BY-NC 4.0; the code ported
  here is the ForPT adaptation, which its authors publish under the MIT
  licence above.
- **Tree segmentation weights.** The weights of that configuration, published
  by its authors on https://huggingface.co/prs-eth/ForPT
  (`02_forinstancev2_ins/insseg-litepts-scratch-p100/model/model_last.pth`),
  pinned by size and SHA-256 in `core/treeseg_config.py`. The plugin does
  not include or redistribute them: the tool downloads that file, unchanged,
  from the authors' page at its first run. The authors publish them without
  a licence statement; the plugin uses them for non-commercial use only. All
  rights in the model stay with its authors.
- **FOR-instanceV2**, the training data of both models: the ForestFormer3D data
  (Xiang et al., ICCV 2025), https://zenodo.org/records/16742708, published
  under GPL-3.0-or-later.
