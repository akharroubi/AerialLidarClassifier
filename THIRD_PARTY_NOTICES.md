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
