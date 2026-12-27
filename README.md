# LiDAR AI Classifier

<p align="center"><img src="assets/logo_128.png" alt="LiDAR AI Classifier logo" width="128" height="128"></p>

Deep-learning semantic segmentation of airborne, mobile mapping, railway and
power line LiDAR (LAS / LAZ / COPC) inside QGIS 3.34+ and QGIS 4. Two classifiers are
free; the railway and power line models are members' models, each unlocked by
a licence key (see *Members' models* below):

- **Airborne classifier**: eight classes on NVIDIA GPUs, with its NVIDIA
  GPU engine. On computers where that engine cannot run (no
  NVIDIA GPU, Apple Silicon) it uses its second engine,
  the standard engine, which also runs on the
  CPU. The dock and the log say which engine runs.
- **Mobile mapping classifier**: nine classes (ground, low vegetation,
  high vegetation, building, pole-like, vehicle, fence/barrier, wire, unknown),
  XYZ only, with editable output codes. NVIDIA GPU required.
- **Railway classifier** (since 1.3, a members' model since 1.3.4):
  seven classes (ground and track bed, rail,
  pole, wire, vegetation, fence, other), XYZ only, editable output codes,
  NVIDIA GPU required. Unlocked by a licence key.
- **Power lines classifier** (a members' model, run by the plugin since 1.4):
  for airborne or drone LiDAR of power
  line corridors. Six classes (ground, vegetation, building, wire, pole,
  other), XYZ only, editable output codes, NVIDIA GPU required. Not meant for
  city centres: the upper parts of towers higher than about 60 m can be
  labelled as wire. Unlocked by a licence key.

Since 1.3.5 each classifier has its own toolbar button, and three tools work
on the classified result: **Building footprints** (wall footprint, roof
outline and a review worklist from an airborne point cloud, one tile or
several tiles as one mosaic), **Class from polygons** (water or any other
class from a polygon layer) and, since 1.4, **3D buildings** (LoD2 models
from the point cloud and footprints). Since 1.5 two forest tools follow:
**Forest inventory** segments the trees of a forest point cloud scanned from
a tripod or a mobile scanner and measures stems, heights, crowns and stand
figures, and **Wood and leaf separation** gives every point of a dense forest
point cloud the class ground, wood or leaf. See [Tools](#tools).

### Members' models

The Railway and Power lines classifiers are members' models: they are not
part of the free plugin, and each is unlocked by its own licence key. (The tool
[Power line clearance](#power-line-clearance) is free and needs none.) Without
a key, their toolbar button opens the panel behind a lock screen: the
controls are greyed out under a veil, with a padlock and two steps:

1. *Buy a licence* opens the checkout of that licence in the browser (what it
   includes, its terms and its price). The key is shown after the payment and
   stays in your customer page of the store.
2. *Enter your key* opens the licence window, where the key is entered.

- A licence is one payment for one year, counted from the purchase, and for
  two installations (one installation is normally one user account on one
  computer; see the licence folder below). Nothing renews by itself and
  nothing more is charged.
- The key is entered once, in *Plugins > LiDAR AI Classifier > Licence of the
  members' models* (or with *Enter your key* on the lock screen). The model then downloads by
  itself at the first run, and its SHA-256 is verified.
- The internet is needed to activate the key and for the first run of the
  model in each QGIS profile (its download, about 172 MB; a download that
  stops goes on from where it stopped at the next run, also when QGIS was
  closed or killed during it, and the model file can also be imported from
  another profile with the folder button). After that
  the licence works without any contact until its end date, which is one
  year after the purchase (not after the activation), and stops at the
  latest 14 days after that date, so a key first activated late in its
  year has less time without contact. When the internet is
  there, the plugin asks the licence service about once a month, quietly,
  when a members' classifier is opened or run. A key stays usable for 14 days
  past its end date on the installations already activated, which can still
  download the model during those days; a new installation cannot be
  activated after the end date.
- The licence window opens with the *Licence key* button at the top of the
  Railway or Power lines panel once the model is unlocked, or from the
  Plugins menu: *LiDAR AI Classifier*, *Licence of the members' models...*.
  It lists the keys of the computer with what each unlocks.
  *Remove this key from this computer* frees the computer's place for the
  selected key, after a confirmation, so that the key can be activated on
  another computer. Without internet the key still leaves the computer, and
  its place is freed the next time QGIS starts with internet (*Check now* in
  the licence window does it at once, and says so when the service still
  could not be reached); the window says so. If the licence file cannot be
  written (a read-only file, for example), nothing is removed: the key stays
  usable on this computer, keeps its place, and the window says why.
- The licence service is asked in the background: QGIS stays usable during
  an activation, a removal or a check, and the licence window can be closed
  meanwhile (the answer then appears in the QGIS message bar).
- When a computer that had the key is lost, replaced or reinstalled without
  removing it, its place stays taken. If the key is then refused because both
  places are taken, the licence window offers *Free the places of my other
  computers*: every computer that has the key will have to activate it again.
  This can be done twice a year per key; beyond that, the author frees places
  on request (the window gives the address).
- The licence file is kept apart from the plugin's environment folder, in
  `%LOCALAPPDATA%\LiDAR AI Classifier\` (Windows), `~/Library/Application
  Support/LiDAR AI Classifier/` (macOS) or `$XDG_CONFIG_HOME/lidar-ai-classifier/`
  (Linux: `~/.config/lidar-ai-classifier/` by default; for the Flathub QGIS
  `~/.var/app/org.qgis.qgis/config/lidar-ai-classifier/`), so removing or
  moving that folder leaves the licence in place. Each of these folders is
  one installation for the licence: two user accounts, or a Flathub and a
  native QGIS on one Linux computer, take two places.
- QGIS 3 and QGIS 4, or two QGIS windows, can be open together. They share
  the licence file, and each change is written under a lock
  (`licence.json.lock` next to the file), so a key added in one is never lost
  by a change made in the other at the same moment. A key that ends, is
  added or is removed in one window is followed by the other within a few
  seconds, without a request to the licence service. The folder also holds
  `licence.moved`, the mark that an older licence file was moved there.
- A damaged licence file is never treated as "no licence" and never
  overwritten. The members' classifiers stay locked, QGIS says so at start,
  and the licence window gives the ways to recover: put the file back from a
  backup, or press *Start again with an empty licence file* and enter each
  key again. The damaged file is kept in the same folder as
  `licence.damaged-<date>.json`.
- If you make a new key in the customer page of the store (key rotation),
  the licence service refuses the former key from that moment. Each
  computer keeps using the former key until its next check with the
  licence service: about once a month when it is online, or at once with
  *Check now* in the licence window. A computer that stays offline keeps it
  until its end date and 14 days of grace at the latest. Enter the new key
  on each computer that had the former one: the plugin then removes the
  former key from that computer, whether or not it was checked first. A
  computer that had the former key can still enter the new key during the
  14 days of grace after the end date.
- The Railway and Power lines weights come with the key under the
  [licence of the members' models](MEMBERS_MODELS_LICENCE.md): any use
  through the plugin, commercial work included, on the key's installations
  for its year; the weights file may not be passed on. *About* shows the
  terms shipped with the installed version and links the same file at its
  release tag. Results stay yours after the key ends. A full refund, or the withdrawal of the licence by the
  store, ends the key: the plugin applies it at its next check with the
  licence service, or at once when it asks for the model, and the classifier
  locks again.
- Sent to the licence service of the plugin author: the key (with the proof
  of its activation on this computer), a random label for the installation
  (for example "QGIS a1b2c3d4"), and the name and version of the model to
  download. When a key is entered, the plugin also sends the other keys
  stored on this computer, each with the proof and the identifier of its
  activation here (16 per request and at most two requests, so up to 32
  keys), so that the service can recognise a key that replaces one of them.
  On a computer that holds more than 32 other keys, a replacing key can be
  refused at first: press *Check now*, then enter the new key again. The plugin does not send the user name, the computer name, file
  names or usage data. As for any request on the internet, the service sees
  the address the request comes from; it does not record it. The payment is
  handled by the store that issues the key, which is the merchant of record;
  the plugin takes no part in it.

Without a key, in Processing, `CLASSIFIER=2` or `3` (and `MODEL=3` or `4` in
the 1.0 to 1.2 algorithm) stop with a message that names the page of the
licence. Saved output codes keep their meaning and the parameter indexes do
not move. The Airborne and Mobile mapping classifiers are free and unaffected.

Until version 1.1 the plugin was called **Aerial LiDAR Classifier**. The
installation folder is still `Aerial_LiDAR_Classifier`, so an update keeps
saved settings, downloaded weights and Processing models.

[![QGIS](https://img.shields.io/badge/QGIS-3.34%20to%204.x-1f9b4e)](https://qgis.org)
[![Python](https://img.shields.io/badge/python-3.9%E2%80%933.13-3776AB)](https://www.python.org)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)
[![Models: free CC BY-NC 4.0 / members' licence](https://img.shields.io/badge/models-free%20CC%20BY--NC%204.0%20%2F%20members'%20licence-lightgrey)](#model-weights)
[![Platforms](https://img.shields.io/badge/platforms-Windows%20%7C%20Linux%20%7C%20macOS-555)](#hardware-and-platform-support)

Every input point is written back with a LAS classification code. The airborne
classifier uses the [ASPRS LAS 1.4](https://www.asprs.org/divisions-committees/lidar-division/laser-las-file-format-exchange-activities)
codes. The mobile mapping and railway classifiers use ASPRS codes where they
exist (rails get the ASPRS *Rail* code 10) and the first user-definable codes,
from 64 up, for the rest; every code is editable.
The classified output is an ordinary LAS or LAZ file. For QGIS builds that
reject files with existing extra attributes, the plugin can prepare a COPC
viewing copy when loading the result.

> **Like the plugin? Help it grow.** The live Cohort funds the next models
> and releases: *LiDAR Point Clouds Processing in QGIS*, taught by the
> author (classification, terrain models, COPC and 3D editing).
> [See the Cohort](https://maven.com/geomatics/qgis3d?utm_source=github&utm_medium=readme&utm_campaign=qgis3d).
> Optional and paid; the plugin is and stays free.

---

## Table of contents

- [Features](#features)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Tools](#tools)
- [Hardware and platform support](#hardware-and-platform-support)
- [Classification output](#classification-output)
- [Coordinate units](#coordinate-units)
- [Tiling, streaming and large files](#tiling-streaming-and-large-files)
- [How it works](#how-it-works)
- [Troubleshooting](#troubleshooting)
- [Model weights](#model-weights)
- [Citation](#citation)
- [License](#license)
- [Credits](#credits)
- [Development](#development)

---

## Features

- **One toolbar button per classifier.** Click Airborne or Mobile mapping in
  the plugin toolbar (or use the `CLASSIFIER` parameter in Processing): the
  panel opens on that classifier. If it cannot run on the computer, the panel
  says why; the Airborne classifier then runs its standard engine and says
  so. The Railway and Power lines buttons carry a padlock until a licence
  key unlocks them (see *Members' models*).
- **Building footprints.** Wall footprint, roof outline and an ordered review
  worklist from an airborne point cloud. A file that is not classified is
  classified first. See [Tools](#building-footprints).
- **Class from polygons.** Gives a class (water, for example) to the points
  inside the polygons of a vector layer. See [Tools](#class-from-polygons).
- **3D buildings (LoD2).** A 3D model of each building, as CityJSON and
  GeoPackage, from a classified point cloud and building footprints, with
  roofer. A building that cannot be modelled is delivered with a review
  flag that says why. See [Tools](#3d-buildings-lod2).
- **Forest inventory.** The trees of a forest point cloud, one by one: tree
  number on every point, diameter at breast height, height, crown, stand
  figures per hectare, terrain and canopy rasters and a report. See
  [Tools](#forest-inventory).
- **Wood and leaf separation.** Ground, wood (stems and branches) or leaf for
  every point of a dense forest point cloud, every point and field kept. See
  [Tools](#wood-and-leaf-separation).
- **Profiles and cross-sections.** The ground along an axis and at
  cross-sections every few metres, from a classified point cloud: terrain
  lines as vector layers, a table of points and CAD drawings (DXF), with the
  places without ground marked. See [Tools](#profiles-and-cross-sections).
- **Power line clearance.** The conductors of overhead lines as 3D lines, their
  supports and spans, and what stands closer to them than your distances:
  vegetation, buildings, ground, and trees that could reach the line by
  falling. Every fit can be checked and corrected in profile and in
  cross-section. Free, on a point cloud classified by any program. See
  [Tools](#power-line-clearance).
- **Your class codes for mobile mapping (and railway).** Each class gets the
  code you choose (0 to 255), saved per classifier, or merged with another
  class by giving both the same code. The editor shows the ASPRS meaning of
  every code.
- **Nothing to install by hand.** On first use a Setup panel downloads a
  portable Python, PyTorch and the LiDAR libraries into a per-user folder
  (no admin rights), then the model weights. QGIS's own Python is left alone.
- **Weights download by themselves.** Setup fetches them; a model used for the
  first time (dock, Processing or `qgis_process`) fetches whatever is missing.
  Every file is checked against its published SHA-256 before each use.
- **Right PyTorch build for the GPU.** The NVIDIA driver and compute
  capability are read with `nvidia-smi` and the matching CUDA build of PyTorch
  is installed (`cu118` to `cu128`, `cu126` preferred), plus `spconv` for
  the NVIDIA GPU models (on RTX 50 series its CUDA 12.6 build, which the NVIDIA driver
  compiles for the GPU on first use). Without an NVIDIA GPU the CPU build is
  installed. Apple Silicon
  uses MPS (the Airborne classifier's standard engine).
- **Units handled.** Files in feet are converted from their CRS before
  inference; see [Coordinate units](#coordinate-units).
- **Large files.** Spatial tiling with a context buffer, and a streaming mode
  for files larger than RAM.
- **Processing algorithm** usable from the Toolbox, the Graphical Modeler and
  the `qgis_process` command line.
- **Safe output.** Results are written to a temporary file and published only
  when complete; a batch can never overwrite one of its own inputs.
- **Background execution** with progress, cancel and optional loading of the
  results as point-cloud layers.

---

## Installation

### From the QGIS plugin repository (recommended)

1. *Plugins > Manage and Install Plugins...*
2. Search for **LiDAR** and choose **LiDAR AI Classifier** (the list may still
   show its first name, *Aerial LiDAR Classifier*).
3. Click **Install Plugin**.

### From source

```bash
git clone https://github.com/akharroubi/AerialLidarClassifier.git Aerial_LiDAR_Classifier
```

The folder must be named `Aerial_LiDAR_Classifier` (the plugin's package name).
Copy it into your QGIS plugins directory, restart QGIS and enable it in the
plugin manager:

| OS      | QGIS 3 plugins directory |
|---------|--------------------------|
| Windows | `%APPDATA%\QGIS\QGIS3\profiles\default\python\plugins\` |
| macOS   | `~/Library/Application Support/QGIS/QGIS3/profiles/default/python/plugins/` |
| Linux   | `~/.local/share/QGIS/QGIS3/profiles/default/python/plugins/` |

QGIS 4 uses the same paths with `QGIS4` in place of `QGIS3`.

### First launch

The first time you open the plugin, a **Setup** panel shows what it will do
and which models the computer will get. One click on *Install Dependencies*
downloads:

- a standalone Python interpreter (~30 MB) and
  [`uv`](https://github.com/astral-sh/uv), a fast package installer,
- PyTorch and the LiDAR packages (~1 to 3 GB depending on CUDA), plus `spconv`
  (~100 MB) on NVIDIA GPUs,
- the model weights: Airborne (NVIDIA GPU engine) and Mobile mapping
  (~172 MB each) on NVIDIA GPUs, Airborne (standard engine) (~18 MB)
  everywhere. The Railway and Power lines weights (~172 MB each) are
  downloaded by Setup only when a licence key unlocks them on this computer;
  without a key they are left out.

It usually takes 5 to 15 minutes, and QGIS stays usable meanwhile. Everything
is stored under `~/.qgis_aerial_lidar_classifier/` (the weights under the
QGIS profile) and can be removed at any time. The licence file of the
members' models is not in that folder (see *Members' models*). The package
installer `uv` also keeps the packages it downloaded in a cache of its own, on
the drive of your user profile: `AppData\Local\uv\cache` on Windows,
`~/.cache/uv` on Linux and macOS. It can be deleted too; to keep it on another
drive, set the environment variable `UV_CACHE_DIR` before starting QGIS.

On a slow line the download of PyTorch for an NVIDIA GPU (about 2.5 GB) can
take hours. Setup goes on as long as something arrives and stops when nothing
has arrived for 30 minutes. Packages that had arrived completely are kept for
the next try, in the plugin's folder, and removed once Setup has succeeded.

If the GPU installation fails, the Setup panel offers **Install the CPU version
instead** (the Airborne classifier with its standard engine on the CPU). The plugin
never switches from GPU to CPU by itself.

---

## Quick start

1. In the plugin toolbar (or *Plugins > LiDAR AI Classifier*), click the
   button of the classifier for the acquisition: **Airborne** for aerial
   LiDAR, **Mobile mapping** for street mobile mapping (vehicle, backpack)
   data. **Railway** and **Power lines** show a lock screen until a licence
   key unlocks them (see *Members' models*).
2. Drag `.las` / `.laz` / `.copc.laz` files into the input list, or pick point
   cloud layers already loaded in the project.
3. For mobile mapping, *Class codes: Edit output codes...* sets the code of
   each class.
4. Choose an output folder (it defaults to the folder of the first file).
5. Click **Run classification**.

The line above the progress bar always says what is still missing before Run,
or what Run will do. When a run ends, the QGIS message bar shows the elapsed
time and an *Open folder* button.

---

## Usage

### Dock panel

- **Classifier strip** (top): the name of the classifier chosen with the
  toolbar button (click another button to change it; the buttons are inactive
  for that while a classification runs), its status (ready,
  weights download on first run, needs an NVIDIA GPU, GPU dependencies
  missing, or the engine in use when the Airborne classifier runs its
  standard engine),
  the compute device, and a folder icon to import a weights file on offline
  machines.
- **Input files**: drop list, *Add files*, *Add folder*, and the loaded-layer
  pickers.
- **Output**: folder, filename suffix (default `_classified`), label field
  (default `classification`; Airborne only), *Class codes: Edit output
  codes...* (Mobile mapping, Railway and Power lines), and *Load classified
  files in QGIS*.
- **Advanced parameters** (collapsed): *Use GPU*, *Clear GPU memory*, *GPU
  memory allocator* (automatic, expandable segments or standard; see
  [Troubleshooting](#cuda-driver-error-at-the-first-gpu-allocation)), *Tile
  large files* (auto size or tile size in metres, buffer in metres; files
  larger than the free memory are streamed from disk automatically), and
  *Input units*.
- The footer with progress, *Cancel*, *Log* and *Run*. The log is hidden until
  you click *Log*; a run that fails opens it.

### Processing algorithm

The algorithm *Classify LiDAR point cloud*, `aeriallidar:classify_point_cloud`,
is available from the **Processing Toolbox**, the **Graphical Modeler** (the
classified file is the `OUTPUT_FILE` output, ready to chain) and the
`qgis_process` command line:

```bash
qgis_process run aeriallidar:classify_point_cloud -- \
  INPUT=/data/tile.laz OUTPUT_FOLDER=/data/classified \
  CLASSIFIER=0 TILE_ENABLED=true TILE_SIZE_M=0 TILE_BUFFER_M=50
```

| Parameter | Values |
|-----------|--------|
| `INPUT` | LAS, LAZ or COPC file |
| `CLASSIFIER` | `0` Airborne, `1` Mobile mapping. `2` Railway and `3` Power lines need a licence key and stop without one (see *Members' models*) |
| `OUTPUT_FOLDER`, `SUFFIX` | output location, default suffix `_classified` |
| `DEVICE` | `0` Auto, `1` GPU (CUDA), `2` CPU, `3` GPU (Apple MPS) |
| `FIELD_NAME` | `classification` (default). The Airborne classifier also accepts a new name (raw model classes in an extra field) |
| `OUTPUT_CODES_JSON` | mobile mapping (IDs 1-9), railway (1-7) and power lines (1-6), optional: codes keyed by model class ID, e.g. `{"5":70,"6":71,"7":72}`; blank keeps the defaults |
| `LOAD_AS_LAYER` | add the result to the project |
| `TILE_ENABLED`, `TILE_SIZE_M`, `TILE_BUFFER_M` | tiling; size `0` is automatic (about 10 M points per tile); buffer `0` (default) is the context the model needs (see *Tiling, streaming and large files*) |
| `TILE_STREAMING` | always stream from disk (with or without `TILE_ENABLED`). Without it, a file that does not fit in RAM is streamed automatically when `TILE_ENABLED` is on, and refused with that advice when it is off |
| `UNITS` | `0` auto-detect, `1` metres, `2` international feet, `3` US survey feet |

For example, mobile mapping with your own user-defined codes for poles,
vehicles and fences:

```bash
qgis_process run aeriallidar:classify_point_cloud -- \
  INPUT=/data/street.laz OUTPUT_FOLDER=/data/classified CLASSIFIER=1 \
  'OUTPUT_CODES_JSON={"5":70,"6":71,"7":72}'
```

or railway, with fences written as 70 and other objects as 71 (both
user-defined codes):

```bash
qgis_process run aeriallidar:classify_point_cloud -- \
  INPUT=/data/line.laz OUTPUT_FOLDER=/data/classified CLASSIFIER=2 \
  'OUTPUT_CODES_JSON={"6":70,"7":71}'
```

With the Airborne classifier the log names the engine that ran, and why when
it is the standard engine. The weights download automatically on the first run of a
model. The dependencies themselves are installed once from the dock's Setup
panel.

**Scripts and models from versions 1.0 to 1.2** keep working: they use the
algorithm `aeriallidar:classify_lidar`, whose `MODEL` parameter selects one
model by index (`0` Airborne (NVIDIA GPU engine), `1` Airborne (standard
engine), `2` Mobile mapping model, `3` Railway model, `4` Power lines model);
`3` and `4`
need a licence key and stop without one. `0` needs an NVIDIA CUDA GPU:
elsewhere the run uses the Airborne standard engine, as the Airborne
classifier does,
with a warning. A call without `MODEL`, as written for 1.0, gives the labels of
1.0 on the CPU; on a CUDA GPU it runs the Airborne NVIDIA GPU engine (the
default since
1.1) and says which model ran and how to keep the 1.0 one (`MODEL=1`). It is
hidden from the Toolbox but still runs from saved models, Python and
`qgis_process`, and a saved model step keeps its model when edited.

---

## Tools

Since 1.3.5 the toolbar has tools next to the classifiers (three since 1.4.0,
five since 1.5.0, six since 1.6.0, seven since 1.7.0, eight since 1.8.0). Each opens a
panel, and each is also a Processing algorithm (Toolbox, Graphical Modeler,
batch mode, `qgis_process`) with the same parameters, because the panel is
built from the algorithm. The first three tools, Profiles and cross-sections
and Power line clearance need neither PyTorch nor a GPU;
Building footprints runs the Airborne classifier first on a file that is not
classified. Forest inventory, Wood and leaf separation and Tree segmentation
run deep-learning
models: they use the AI environment of the classifiers and, when there is one,
the NVIDIA GPU. On Windows the process of a tool, and any process it started,
ends when QGIS ends, even after a crash of QGIS: a tool that runs in Python
starts its work only once its process is tied to QGIS. Where Windows refuses
that tie, the tool runs and the log warns that its processes may outlive an
abrupt end of QGIS. On Linux and macOS the Forest inventory and Wood and leaf
workers stop when QGIS is gone.

### Class from polygons

`aeriallidar:classfrompolygons` writes a copy of a LAS / LAZ file in which the
points inside the polygons of a vector layer have the class you choose: water
(9) from a hydrography layer, buildings (6) from footprints, or the classes of
a land-cover layer read from one of its fields.

| Parameter | Meaning |
|---|---|
| `INPUT` | The LAS / LAZ file. In the panel, one row lists the point clouds loaded in the project and the files browsed for; the button next to it opens a file, and a file can be dropped on the row. |
| `POLYGONS` | The polygon layer. Tick *Selected features only* to use the selection. |
| `TARGET_CLASS` | The class to give (0 to 255; 9 by default). |
| `CLASS_FIELD` | Optional: a field holding the class of each polygon. Polygons with an empty value change nothing. |
| `SOURCE_CLASSES` | The classes that may change, for example `2` or `1, 2`. Empty means every class. |
| `MODE` | Points inside the polygons (default) or outside them. |
| `BUFFER` | Distance added around every polygon, in the units of the point cloud's CRS. A negative value shrinks them. |
| `CRS` | Only for a point cloud that has no CRS. |
| `OUTPUT` | The file to write. The panel proposes `<name>_classes.laz` next to the input. |

How it decides:

- The test is in plan (X, Y), as in LAStools `lasclip`, TerraScan *By polygons*
  and PDAL `filters.overlay`. Heights are not used. For water, set
  `SOURCE_CLASSES` to `2` (ground) or `1, 2`: with every class, the points of a
  bridge or of trees over the water also become water.
- A point exactly on an edge is inside. Holes are respected, so an island drawn
  as a hole in a lake keeps its classes.
- Where polygons with different classes overlap, a point takes the class of
  the first of them in the layer order. The log lists such overlaps.
- Polygons in another CRS are reprojected to the CRS of the point cloud; the
  points are never moved. A point cloud without a CRS is refused unless you
  give its CRS.
- Invalid polygons are repaired and reported.

What is guaranteed: the output has exactly the points of the input, in the
same order, with every field unchanged except the class of the selected
points. It is written under a temporary name and published only when complete.
The input is never modified, and the output cannot be the input. A class above
31 needs a LAS 1.4 file (point format 6 or later); the tool says so instead of
truncating the value.

Speed: the file is read and written once, in blocks, and most points need no
geometric test (a grid over the polygons says at once which cells are entirely
inside or outside one). On a 25.9 million point LAZ tile with 676 polygons the
run takes about 7 s, of which 4.3 s is reading and writing the LAZ file
itself.

The log gives the number of points inside the polygons and the number that
changed class, by former class. A run in which no point changed ends with a
warning: it usually means the polygons do not cover the file.

### Building footprints

`aeriallidar:buildingfootprints` vectorises buildings from an airborne point
cloud. The result is a **draft for expert review with an ordered worklist**,
not a finished product.

It writes one GeoPackage, `<name>_delivery.gpkg`, in the CRS of the point
cloud:

| Layer | Content |
|---|---|
| `wall_footprint` | The estimated facade line: the main product. |
| `roof_outline` | The roof edge, eaves included. |
| `rejected_groups` | Building points that gave no building, each with its reason. |
| `review_queue` | One row per task, in the order to review them. |

Objects with `review = 1` are drawn in orange; `review_why` and `review_hint`
say why and what to check. The other objects have **no automatic flag; they are
not verified**.

| Parameter | Meaning |
|---|---|
| `INPUT` | The LAS / LAZ file (airborne). May stay empty when `TILES` is given. |
| `TILES` | Since 1.4: more tiles of the same survey (loaded point cloud layers or files). All the tiles are processed as one mosaic and give one delivery. |
| `CLASSIFICATION` | *Automatic* uses the classes of the file and classifies it first with the Airborne classifier only when it has none (every point in class 0 or 1). *Use the classes of the file* never classifies. *Classify first* always does: choose it for a file with partial classes (ground only, for example). |
| `OUTPUT` | The output folder. The panel proposes `<name>_footprints` next to the input. |
| `SHAPEFILES` | Also writes `wall_footprint` and `roof_outline` as Shapefiles, for programs that do not read GeoPackage (off by default). An advanced parameter before 1.5.0, with the same name and default. |
| `AUDIT` | Checks that no building points were left without output and adds what it finds to the worklist as possible misses (on by default). |
| `LOAD_AS_LAYER` | Loads the result in QGIS when finished (on by default), in one layer group named `<name>: building footprints`. |
| `LOAD_WALL`, `LOAD_ROOF`, `LOAD_REVIEW` | Since 1.5.0: which layers are loaded, the wall footprints, the roof outlines and the two review layers (review worklist, building points without a building). All on by default, as before 1.5.0. They change no result. |
| `LOAD_CLASSIFIED` | Since 1.5.0: also loads the classified point cloud, when the tool classified the file first (off by default). QGIS then writes an index file for its display next to the point cloud. |
| `WORKERS` | Worker processes. 0 (default) chooses from the free memory: one per 5 GB, at most 8. The result does not depend on it. |
| `CORE`, `CRS`, `CRS_OVERRIDE`, `PARAMS` | Advanced: the core extent of a mosaic tile (in any CRS; it is brought into the CRS of the point cloud), the CRS of a file that has none (asked for before a long classification, which then works in the units of that CRS), and parameter overrides of the extraction. |

A script, a `qgis_process` call or a saved model written for 1.4.2 runs
unchanged: no parameter or output of 1.4.2 was renamed or removed, and the
new parameters have defaults that write the same files as before.

Things to know before relying on the result:

- **The classification decides the result.** The tool reads the ASPRS standard
  codes: it outlines the points of the building class (6) and uses the ground
  class (2) for heights. A roof classified as something else is not extracted, and
  a bridge deck in the building class becomes a footprint. The tool cannot
  correct the classification.
- **What was checked.** The method was checked against official building
  registries on a limited number of areas. Your data may behave differently.
  On one airborne tile, the footprints obtained from the plugin's own
  classification were compared with those from the classification delivered
  with the data; the figures are in the release notes of 1.3.5.
- **The file must be in a projected CRS, in metres or in feet.** The CRS is
  read from the file; nothing is reprojected. A CRS that contradicts the file
  is refused, and so are coordinates in degrees.
- **Files in feet.** The extraction measures in metres. Coordinates in US
  survey feet or international feet (X and Y, Z, or both) are converted when
  the file is read; the log and the run record give the units found and the
  factors. The layers are written in the CRS of the file, in its own unit.
  The attributes are in metres whatever the unit of the file: areas in square
  metres, lengths and heights in metres, `z_*` elevations in metres above the
  vertical datum of the file. A file whose CRS says nothing about Z has Z in
  the unit of X and Y. A unit that is declared but cannot be determined is
  refused.
- A LAS / LAZ file that holds fewer points than its header declares is
  refused, with both numbers.
- **Several tiles (since 1.4).** Give every tile of the area, as loaded layers
  or files. Each tile is extracted with the points of its neighbours, so a
  building on a tile edge or in an overlap between tiles is completed and
  exported once, by one tile (a building that cannot be completed across
  the tiles is flagged `SEAM_INCOMPLETE` and listed in the worklist, as its
  outline may be cut); overlaps between tiles are split at their
  middle. The tiles' results are then assembled into one
  `<first tile>_mosaic_delivery.gpkg`, and the audit and the worklist cover
  the whole set; the run records of each tile are kept in
  `<first tile>_mosaic_tiles`. The tiles must be in one horizontal CRS and
  lie side by side in rows and columns, with or without overlap; where tiles
  overlap, their data must end at the same line along the outer edge of the
  area. A tile given twice is used once; a copy of a tile, a tile lying
  mostly inside another, tiles in different CRSs and irregular overlaps are
  refused, with the tiles named. Buildings cut by the outer edge of the area
  are flagged `TILE_EDGE` for review. Tiles that leave a place without points
  between them are extracted, with a warning naming them. Cancel, or an
  error, leaves the previous result as it was. `CORE` (one tile of a mosaic
  given with its own margin) is for one file only.
- **Heights of several tiles.** The heights of the tiles may be in different
  units (metres in one tile, feet in another) on one vertical datum: each
  tile is read with its own unit. Tiles without a vertical CRS, next to tiles
  that have one, are read in the unit of their X and Y and taken to be on the
  same vertical datum, with a warning naming them. Tiles on different
  vertical datums are refused with the tiles named, since heights are not
  brought from one datum to another; when the vertical CRS written in a file
  is wrong, give `CRS` with `CRS_OVERRIDE`.
- **Running again into the same folder.** Remove the layers of the previous
  result from the project first. On Windows a file still loaded in QGIS
  cannot be replaced; on every system a layer that is being edited is not
  replaced, so that no edit is lost. The run then stops before it starts,
  with nothing written.
  The `status` and `note` written in `review_queue` are kept for the tasks
  that still exist; tasks that no longer exist go to `review_queue_closed`
  with their notes. When the earlier delivery was changed by hand since it
  was written, a copy of it is kept as `<name>_delivery_<date>.gpkg`:
  outlines you corrected are not carried over to the new delivery. Shapefile copies of an earlier run are removed when the
  new run does not write them. One run at a time writes into an output
  folder.
- **Time and memory.** A dense 1 km tile takes minutes to more than an hour.
  Each worker can use several GB. On the tile measured for 1.3.5 (25.9 million
  points, 650 buildings) the whole run takes 81 s with 8 workers, and 12 or 16
  workers bring nothing more, which is why the automatic choice stops at 8.
- Terraced houses under one roof come out as one block. Structures lower than
  1 m are listed, not outlined.
- The tool needs Python 3.10 or later in QGIS.

### 3D buildings (LoD2)

`aeriallidar:buildings3d`, since 1.4.0. Reconstructs a 3D model of every
building from a classified airborne LAS / LAZ file and a polygon layer of
building footprints, and writes a CityJSON file and a GeoPackage. The result
is a **draft for expert review**: every building carries a review flag and the
reason for it.

The reconstruction is done by [roofer](https://github.com/3DBAG/roofer)
1.1.0-beta.2, the building reconstruction program of the 3DBAG project,
developed by 3DGI and the 3D geoinformation group of TU Delft and published
under the GNU GPL version 3. This beta release of roofer 1.1.0 is used rather
than roofer 1.0.0 because it corrects faults of 1.0.0 that changed the result
from one run to the next and left solids with geometry errors (see *Limits to
know*). roofer is not part of the plugin. Its official release for your
system is downloaded once, at the first run of the tool (17 to 26 MB), its
SHA-256 is checked against the published one, and it is kept in the plugin's
per-user folder (`roofer/v1.1.0-beta.2`). It runs as a separate program. The
plugin pins this one version: a newer roofer arrives with a new version of
the plugin, after the tool has been checked against it.

**What it needs**

- A LAS / LAZ file with ground points in class 2 and building points in class
  6 (ASPRS codes), in a projected CRS in metres or in feet. Classify it first
  with the Airborne classifier if it is not.
- A point cloud in feet (horizontal, vertical or both) is modelled in metres
  on a private copy whose header alone is changed, and the result is
  delivered in the units and the CRS of the file. When the file declares no
  unit for its heights, they are taken as metres for a CRS in metres and as
  the horizontal unit otherwise; the log says which. A unit of length that is
  declared but not known is refused.
- A polygon layer with one outline per building: the *wall footprint* or the
  *roof outline* of the Building footprints tool, a cadastre, or any other
  source. Footprints in another CRS are reprojected to the point cloud; a
  multi-part outline becomes one building per part.

**Parameters**

| Parameter | What it does |
|---|---|
| `INPUT` | The LAS / LAZ file (airborne, classified). |
| `FOOTPRINTS` | The polygon layer of building outlines (or its selection). |
| `ID_FIELD` | Field used as building identifier. Empty: the feature number. |
| `LOD` | `0` LoD 2.2, detailed roofs (default); `1` LoD 1.3; `2` LoD 1.2; `3` the three together. |
| `OUTPUT` | Output folder. |
| `LOAD_AS_LAYER` | Loads the two layers of the GeoPackage when finished. |
| `JOBS` (advanced) | Parallel jobs of roofer. `0`: the cores of the computer, 8 at most. |
| `COMPLEXITY`, `PLANE_EPSILON`, `PLANE_MIN_POINTS`, `DENSITY_CAP`, `CLIP_TERRAIN` (advanced) | Reconstruction settings of roofer, at its defaults. |
| `CRS` (advanced) | Only for a point cloud that has no CRS. |
| `ROOFER` (advanced) | Another roofer program to run instead of the pinned one. |
| `KEEP_RAW` (advanced) | Keeps roofer's own output (CityJSONSeq) in `<name>_roofer_raw`. It is replaced only by a run that succeeds; a cancelled or failed run leaves the earlier one. roofer works with numbers of the tool (`f0000001`...); `footprints.gpkg` there gives your identifier next to each. For a point cloud in feet this raw output is in metres and has no CRS. |

**What it writes** (output folder, names from the input file)

- `<name>_buildings.city.json`: every building as CityJSON 2.0.
- `<name>_buildings.gpkg`, layer `buildings`: the outline used for each
  building, with `modelled`, the review fields, `roof_type`, heights (floor,
  roof percentiles, ridge), `height`, `volume`, `roof_planes`, `pt_density`,
  `nodata_frac` and `rmse` (distance between the model and the points of the
  building),
  `lod` (the level of the model delivered: 1.1 for a simple block) and
  `lod_requested` (the level asked for).
- Same file, layer `surfaces_3d`: each roof, wall and ground surface as a 3D
  polygon, with `slope` and `aspect` for the roof planes.
- `<name>_buildings_run.json`: what was run and what came out.

**Units.** The geometry and the elevations (`h_ground`, `h_roof_*`,
`h_ridge`, `z_min`, `z_max`, every `rf_h_*` of the CityJSON) are in the units
of the point cloud. The measures are metric whatever these units: `height`,
`height_max`, `rmse` in metres, `area` in square metres, `volume` in cubic
metres, `pt_density` in points per square metre, `slope` and `aspect` in
degrees. The run record states the units and their lengths. When the
vertical CRS of the point cloud measures depth (its axis points down, as
EPSG:5715 does), the heights are computed pointing up and the elevations are
delivered as depths, like the Z of the file. The GeoPackage keeps the whole
CRS of the point cloud, its vertical part included, also for a LAS 1.2 file
that names its vertical system by a GeoTIFF key alone. The CityJSON file
gives in `referenceSystem` the EPSG code of the CRS (for a CRS made of a
horizontal and a vertical system, the code of the whole if it has one,
otherwise the horizontal code, as the CityJSON 2.0.2 schema allows one
address there) and, when the CRS has a vertical EPSG system, two added
metadata members: `+verticalReferenceSystem` (its address) and
`+verticalAxis` (`up` for heights, `down` for depths).

**Reading the result**

- `modelled = 0`: no 3D model could be built; `roof_type` says why (no points,
  no planes, too few points, or reconstruction error when roofer found roof
  planes but returned no solid). These buildings stay in the layer, hatched in
  red, and are counted in the message at the end of the run. They have no
  volume.
- `review = 1`: check the model. `review_why` gives the reason: `NOT_MODELLED`,
  `SIMPLE_EXTRUSION` (the detailed model was replaced by a block), `HIGH_RMSE`
  (more than 1 m from the roof points), `FEW_POINTS` (more than half of the
  outline has no points), `INVALID_SOLID` (given only by a roofer built with
  its val3dity option: the official builds do not validate their solids),
  `GLASS_ROOF`, `INCOMPLETE_MODEL`
  (the 3D model has no roof surface or no wall surface; it is delivered as
  roofer made it and counted with the modelled buildings), `NO_OUTLINE`
  (roofer returned no outline; the footprint given for the building is shown
  instead).
- One odd building never stops the run: it is delivered with its flag,
  counted in the run record and named in a warning at the end.
- The other buildings have no automatic flag. They are **not verified**.

**Limits to know**

- The model can be no better than the classification and the footprints it is
  given: a wrong outline or a roof classified as vegetation gives a wrong model.
- roofer's official builds exist for 64-bit Windows, Linux x86_64 and macOS on
  Apple silicon. On another system the tool says so; an expert can give the
  path of a roofer built there.
- Two runs on the same data give the same result. On test data of about
  2,400 buildings (a tile of 1,070 buildings, a dense block of 1,299 attached
  buildings and a file in feet), five runs of each gave identical models and
  attributes, to the millimetre. With roofer 1.0.0 they did not: in some runs
  the ground points around the buildings were left out, which changed the
  height of 374 of the 1,070 buildings, and on the dense block they were left
  out in every run. roofer 1.0.0 also left about 4 percent of the solids with
  geometry errors, gave four buildings a height of about -47 m and four a
  volume far from that of their solid; checks of the same kind found none of
  these with 1.1.0-beta.2.
- A building in which roofer finds roof planes but for which it returns no
  solid is delivered without a model (`roof_type` reconstruction error). It
  happened to 9 of these 2,400 buildings.
- A building in whose points roofer finds no roof plane gets a simple block
  (LoD 1.1, flagged `SIMPLE_EXTRUSION`). Its roof is the 70th percentile of
  the highest point of each 0.5 m cell of the outline, which the tool reads
  from the point cloud before roofer runs (about a tenth of the run time). An
  outline with fewer than 1 building point per square metre stays without a
  model.
- A result whose layers are loaded in QGIS cannot be replaced on Windows, and
  one that is being edited on no system: the tool says so before it runs.
  Remove the layers or choose another folder.
- The result replaces an earlier one as a whole or not at all. The metric
  copy of a point cloud in feet needs free space of the size of the file in
  the plugin's work folder during the run.
- The tool was tested on Windows with QGIS 3.44.10 and 4.2.2.

### Forest inventory

`aeriallidar:forestinventory`, since 1.5.0. Finds the individual trees of a
forest point cloud and writes a forest inventory: every point gets the number
of its tree, and every tree its position, height, crown and, where the stem is
visible, its diameter at breast height (DBH).

The work is done by the **forest engine**, a separate package that is not
part of the plugin and has its own licence: its tree segmentation program and
its tree model are for **non-commercial use only** (see [License](#license)).
At the first run the tool asks you to accept these terms, then downloads the
engine once (about 114 MB), checks every file against its SHA-256, and keeps
it in the plugin's per-user folder (`forest/v1.5.1`). It runs as a separate
process in the AI environment of the classifiers, so their Setup must have
run once. The plugin pins this one version of the engine: a newer one arrives
with a new version of the plugin.

**Parameters**

| Parameter | Meaning |
|---|---|
| Point cloud | A LAS / LAZ file. Every point is written back; the tool never thins the point cloud. Above 60 million points the tree model works on a working grid (one point per small cell) and every point takes the tree of its cell; the run says so. |
| Platform | How the point cloud was scanned. There is no default: choose TLS (scanner on a tripod) or MLS (mobile or handheld scanner). Drone (ULS) and airborne (ALS) scans are coming: they are greyed out in the panel, and Processing refuses them. See the table below for what each platform gives. |
| Process only the points inside the plot boundary | Off by default. Tick it when the file holds more than the plot (buildings, roads). The trees and stems are then looked for among the points inside the boundary alone; every point of the file is still written back, those outside with the tree number 0. |
| Plot boundary, plot area | Optional. One polygon, or an area in hectares, for the figures per hectare. Without them the area is the ground covered by the data, labelled as an estimate. With a boundary, only the trees whose stem is inside its outer line enter the stand figures; holes of the polygon are ignored, with a warning. When both are given, the area given is used for the figures per hectare. |
| Output folder | Where the results go, named after the input file. |
| I accept the licence of the forest engine | Needed before the first download. The acceptance is kept for your user account on this computer, and asked again when a new engine comes with other terms. |
| Device (advanced) | Automatic, NVIDIA GPU or processor. The processor is much slower, and it works only on a computer whose Setup installed the library of the tree model (see *What it needs*). |
| Units of the point cloud (advanced) | Read from the CRS by default. Set them by hand when the file has no CRS or its CRS gives the wrong units; the run warns when they contradict the CRS. |
| CRS of the point cloud (advanced) | Only for a file that has none. |
| Diameter at 4.5 ft (advanced) | Measures the diameter at 4.5 ft (1.37 m) instead of 1.3 m. |

**What each platform gives**

| Platform | Status | Products |
|---|---|---|
| TLS: scanner on a tripod | ready | tree number of every point; position, height, crown area, outline and volume of every tree; stem diameter at breast height (DBH) where the stem is visible; stems and basal area per hectare; terrain, surface and canopy height rasters; report |
| MLS: mobile or handheld scanner | ready | the same as TLS |
| ULS: drone scanner | coming | not available yet: greyed out in the panel, and the tool stops and says so |
| ALS dense and ALS standard: airborne | coming | not available yet: greyed out in the panel, and the tool stops and says so |

**A file that holds more than the plot.** By itself the plot boundary does
not cut the point cloud: the whole file is processed, only the trees whose
stem is inside the boundary enter the stand figures, and trees found outside
it, or objects taken for trees such as parts of buildings, stay in the point
cloud and in the layers. Tick **Process only the points inside the plot
boundary** to look for trees and stems among the points inside it alone (also
faster). Every point of the file is still written back, those outside with
the tree number 0, and the rasters cover the whole file. Trees are cut at the
boundary: a crown that reaches over it is measured on the part inside, and
the run says so.

**What the run tells you.** The conditions the tool detects that can change
the result are shown as warnings in the panel, the QGIS message bar and the
Processing log, among them:

- the file has fewer than three ground points (class 2), so the ground comes
  from the plugin's ground filter instead;
- the file is in feet (it is measured in metres; coordinates, rasters and the
  height above ground are written back in feet, and the tables give both
  units), or has no CRS (its coordinates are taken as metres). The units are
  read as for the classifiers: heights in another unit than the coordinates,
  the Esri way of writing a vertical CRS and a CRS named by its EPSG code alone
  are read exactly;
- the vertical axis of the CRS points down (Z is a depth): the trees are
  measured with heights pointing up, and the height above ground of the points
  and the rasters follow the axis of the file (negative above the ground);
- the units were set by hand against the CRS;
- no plot boundary or area was given, so the area is an estimate;
- the points on the stems are too far apart for reliable diameters;
- the memory, GPU memory or disk space the run is estimated to need is more
  than the computer has free (an estimate: a run can still stop for lack of
  memory without this warning);
- a record stored after the points of a LAS 1.4 file is cut (a copy that did
  not finish): every point is read, and the record is copied as it was read;
- the points refer to waveform data, which the result point cloud does not
  hold;
- the CRS of the file has no EPSG code of its own, so the rasters and the
  GeoPackage are written without the right CRS; the layers loaded in QGIS get
  it.

**Results.** One tick per result says which ones are written into the output
folder and loaded, all ticked by default except the terrain and surface
rasters:

| Tick (parameter) | Files | Layers loaded |
|---|---|---|
| Point cloud with tree numbers (`WRITE_POINT_CLOUD`) | `<name>_trees.laz` | the point cloud |
| Trees and stems (`WRITE_TREES`) | layers `trees` and `stem_circles` of `<name>_trees.gpkg`, `<name>_trees.csv` | trees, stem circles |
| Crowns (`WRITE_CROWNS`) | layer `crowns` of `<name>_trees.gpkg` | crowns |
| Canopy height (`WRITE_CHM`) | `<name>_chm.tif` | canopy height |
| Terrain and surface (`WRITE_TERRAIN`, off by default) | `<name>_dtm.tif`, `<name>_dsm.tif` | terrain, surface |
| Stand figures and report (`WRITE_REPORT`) | `<name>_stand.csv`, `<name>_report.html` | none: the report opens at the end when *Open the report* is ticked |

The record of the run, `<name>_run.json`, is always written; it lists the
results written and those not ticked. A run with nothing ticked is refused
before any work. The tool computes every result in any case (the forest
engine writes them in one step), so the ticks save disk space and layers, not
time. The layers go into one group named `<name>: forest inventory`; the CSV
tables are not loaded, since the layer `trees` has the columns of the trees
table. Files of an earlier run whose results are not ticked are left in the
folder, and the run warns that they do not match it. In Processing, the
outputs of the results not ticked are not returned, so a model that reads one
of them gets no value.

| File | Content |
|---|---|
| `<name>_trees.laz` | Every input point and field, plus three fields stored with each point: `treeID` (the number of its tree, a whole number; 0 = no tree), `tree_score` (how sure the tree is, 0 to 1) and `hag` (height above ground, in the file's unit). A field of the input with one of these names is kept and the new one gets a suffix (`_1`). The same tree number is the column `tree_id` of the tables and layers; a stem measured in points that belong to no tree has a negative number there. |
| `<name>_trees.gpkg` | Layers `trees` (points at the stems, all attributes), `crowns` (polygons) and `stem_circles` (the stem diameters at breast height; the field `dbh_status` says whether each one is measured, extrapolated or predicted). `trees`, `crowns` and the trees table also carry `crown_volume_m3` and `crown_volume_ft3`: over the 0.5 m cells of the canopy height raster inside the crown polygon, the canopy height above the crown base (from the ground when the tree has none) times the cell area. It is the volume under the top of the canopy, so a tree under the crown of another gets the canopy above it: read it for the trees of the upper canopy. The heights are in metres whatever the unit of the file, and a cell below the crown base counts as zero. A check in QGIS, for a point cloud in metres: Zonal statistics (Sum, Count) on the CHM with the layer `crowns`, then `max(0, "chm_sum" - coalesce("crown_base_m", 0) * "chm_count") * 0.25`. It gives the same value when no cell of the crown is below the crown base. For a point cloud in feet, the CHM values are in feet: convert them to metres (international foot 0.3048 m, US survey foot 1200/3937 m) before such a check. |
| `<name>_trees.csv`, `<name>_stand.csv` | The trees as a table; the stand figures with diameter and height classes. |
| `<name>_dtm.tif`, `_dsm.tif`, `_chm.tif` | Terrain, surface and canopy height rasters. |
| `<name>_report.html`, `<name>_run.json` | A one-page report, and the record of the run (inputs, units, ground, settings, versions, timings). |

The results of a run appear together at its end, after they were checked
(the number of points of the point cloud above all). **Cancel** before that
point stops the worker process and puts the output folder back as it was,
with the results of a previous run. A previous result that cannot be put back is kept (see *What it
needs*). A Cancel that arrives once the results are complete keeps them, and
a run that stops while its written results are being checked says that the
files in the folder are the new ones. Before a rerun into the same folder,
the layers of the previous results are taken out of the project so that their
files can be replaced, and come back with the new results, or with their
style and place in the layer list if the run does not finish. A layer whose
style cannot be read back returns without it, and the log says so. A result
layer that is being edited stops the rerun before anything is removed.

**How to read the figures**

- The stand figures (stems per hectare, basal area, mean and dominant height)
  are computed on one population: the *counted stems*, which have a diameter
  and are not doubtful. The report and `_stand.csv` state that population and
  the area behind every figure.
- A tree for which no stem diameter can be measured or derived keeps its
  height and crown and has an **empty DBH**. When breast height is hidden, the
  diameter of an accepted stem is extrapolated or predicted from the taper of
  the stem above it instead of measured; the field `dbh_status` (measured,
  extrapolated, predicted) tells them apart.
- Doubtful stems (low grade, outside every tree) are listed apart, and the
  totals with them are given next to the main figures.
- The column `flags` says what to review: no stem found, second stem in a
  tree, fork above breast height, crown near the edge of the data, and so on.
- Two runs on the same file can differ slightly in which points belong to
  which tree, on any GPU: the tree model is not strictly repeatable. On a
  plot of 48 million points, 19 runs gave 78 to 81 trees, and the same 63
  stems with the same diameters each time. A stem counts in the stand figures
  when its tree was segmented. When a tree scores right at the limit of the
  model, its stem can count in one run and be listed as doubtful in the next:
  on this plot, 28 counted stems instead of 27 in 2 of the 19 runs.

**What it needs**

- A projected CRS in metres, international feet or US survey feet. Geographic
  coordinates (degrees) are refused with the way out: reproject the file.
- Ground points in class 2 for the best result. The classifiers of the plugin
  write them.
- The setup of a computer with an NVIDIA GPU: the tree model needs a library
  (spconv) that the Setup of the plugin installs there. Without it the tool
  cannot run and says so before it reads the file. About 0.15 GB of GPU memory
  per million points (a file of 48 million points used 6.6 GB). Above 60 million points
  the engine's tree model works on its working grid by itself, which needs
  far less; the run says so. The tool does not change the engine's settings
  for a small GPU: it warns before the run.
- Memory of the computer: about 0.3 GB per million points, the whole file
  being in memory.
- One run at a time writes into an output folder. A second run into the same
  folder, from this or another QGIS window, waits for the first.
- A previous result that cannot be put back after a Cancel, because a program
  holds its file, is kept in a folder whose name starts with `.previous_`; the
  run names it. Close the program and move the file back.
- Time, measured on an RTX 3090 with a file of 48 million points: about five
  and a half minutes in all (reading the file and the tree model half a
  minute, the stems three and a half minutes, the results a minute and a
  quarter).

**Limits to know**

- Drone (ULS) and airborne (ALS) point clouds are not handled by this
  version.
- The tool was tested on Windows with QGIS 3.44.10 and 4.2.2, on an NVIDIA
  GPU and on the processor. Linux and macOS have not been tested. The tree
  model needs the sparse convolution library that the classifiers' Setup
  installs on computers with an NVIDIA GPU.
- A file is processed whole, in memory: there is no tiling for this tool yet.

### Wood and leaf separation

`aeriallidar:woodleafseparation`, since 1.5.0. Gives every point of a dense
forest point cloud one of three classes, with a deep-learning model that reads
the positions of the points only (X, Y, Z):

| Class | Code |
|---|---|
| Ground | 2 |
| Wood (stems and branches) | 67 |
| Leaf (foliage and fine twigs) | 68 |

Codes 67 and 68 are user codes of the LAS standard, apart from the codes of
the other models of the plugin.

**Parameters**

| Parameter | Meaning |
|---|---|
| Point cloud | A LAS / LAZ file. |
| Output point cloud | The LAS / LAZ file to write. It cannot be the input file. |
| Load the result in QGIS when finished | On by default; the result is loaded with one colour per class. |
| Device (advanced) | Automatic, NVIDIA GPU or processor. The processor works too, much slower, and a few points can get another class than on the GPU. |
| Units of the point cloud (advanced) | Read from the CRS by default, also when the file names its CRS by an EPSG code alone (QGIS reads the units of the code). Set them by hand when the file has no CRS; a file whose CRS gives no readable units is refused with that advice. The run warns when units set by hand contradict the CRS. |

**The result** is a copy of the input with every point, in the same order,
and every field. The classes are written in the classification field, and
the classification of the input is kept in the field `input_class` (a field
of the input with that name is kept, and the new one gets a suffix). Classes
above 31 need LAS 1.4: an input in an older format is written as LAS 1.4 with
the matching point format, every field kept, and its CRS written as WKT (as
LAS 1.4 requires; when it cannot be, the run says so). The output is first
written to a temporary file and its points are counted; it then replaces the
output file in one step. A run cancelled or failed before that step leaves an
existing output file as it was. After it, the output file holds the complete
new result, and a Cancel or failure that comes later says so.

**What data.** The model needs dense point clouds in which the stems are
visible: scans from a tripod, a mobile or handheld scanner, or a dense drone.
Sparse airborne data, such as national surveys, is not suitable. The run
measures the typical spacing of the points and warns, in the log and the
message bar, when it is above about 10 cm: the result is written, but wood
and leaf are not reliable on such a point cloud. On leaf-off (winter) scans
the stems and the main branches come out as wood, and the fine branches and
twigs as leaf.

**What it needs**

- The AI environment of the classifiers, with its sparse convolution library
  (spconv), also for the processor. The Setup of the classifiers installs it on
  computers with an NVIDIA GPU; without one, this tool cannot run.
- An NVIDIA GPU is much faster; the processor (CPU) works too. When a part of
  the point cloud does not fit in the GPU memory, it is run in smaller tiles
  and the run says so: classes near the edges of these tiles can differ
  slightly.
- The whole file is read into memory: about 0.5 GB per million points, an
  estimate. The run warns when the computer has less memory free.
- Coordinates in metres, international feet or US survey feet. Geographic
  coordinates (degrees) are refused: reproject the file first.
- The model (32 MB) is downloaded once, at the first run of the tool, from
  the release `v1.5` of the plugin's repository, and its checksum is
  verified.

**Model and credits.** The model of this tool is by Yuanwen Yue, Stefano Puliti, Damien Robert, Atakan Topaloğlu, Binbin Xiang,
Maciej Wielgosz, Jan Dirk Wegner, Rasmus Astrup, Christian Rupprecht and
Konrad Schindler (ETH Zurich, University of Oxford, Norwegian Institute of
Bioeconomy Research NIBIO, University of Zurich), from their paper
"Toward a foundation model for forest point clouds" (ForPT), preprint
arXiv:2609.24787, 2026, https://arxiv.org/abs/2609.24787. Its weights are those its authors published on
https://huggingface.co/prs-eth/ForPT (their ground, wood and leaf model; the
file is named in Credits), converted to a file that holds
tensors only, not retrained. Code: https://github.com/prs-eth/ForPT. For
non-commercial use only; all rights in the model stay with its authors. The
tool's help and its log say the same at every run.

### Profiles and cross-sections

`aeriallidar:profiles`, since 1.6.0. Draws the ground of a classified point cloud along
lines: a long profile along each axis and cross-sections at a regular
interval, or one profile along each line of a layer as it is drawn. It needs
a ground class in the file (the classifiers of the plugin give class 2 to the
ground), runs on the processor, and never modifies the point cloud.

1. Choose the point cloud (and the other tiles of the survey, if any).
2. Choose the line layer, or click **Draw on the map** in the panel and click
   the points of the axis; right-click ends the line. Lines in another CRS
   are reprojected to the point cloud. A line drawn over a point cloud
   without a CRS is used at the coordinates it was drawn at.
3. Set the interval between cross-sections and the widths to the left and to
   the right of the axis, then Run.

**Stations and sides.** Stations are distances along the axis, in plan, from
its first vertex. A cross-section is cut at station 0, at every interval and
at the end of the axis, at a right angle to it (at a corner, to the bisector
of the two directions; curves are followed exactly). Looking towards
increasing stations, the left side has negative offsets and the right side
positive ones, and a cross-section is drawn and listed from left to right.
Reverse the line to swap the sides.

**Distances** (interval, widths, tolerance) are in the units of the point
cloud: metres for a file in metres, feet for a file in feet. Stations are then
written the way of the unit: `1+050` in metres, `10+50` in feet. The unit of a
file without a CRS comes from the CRS you give for it, or from the CRS of its
layer in the project. A point cloud in degrees is refused: reproject it first.

**The terrain line** is the exact cut of the surface made by joining the
ground points into triangles: it follows the measured points and keeps sharp
breaks such as kerbs and ditch edges. Where the ground points are farther
apart than the longest triangle side (2 m unless changed), under a building or
on water, the line stops. A gap is never bridged: it is counted in a warning,
marked in the section lines and drawn in the gaps layer. A triangle also
carries the line only when the circle through its three points has a radius of
at most twice the longest side (4 m unless changed): this leaves out the thin
triangles at the rim of a wide gap, where three ground points lie almost on one
line with nothing measured beside them. Surface software for surveys has a
setting of this kind next to the longest side (a largest angle at the edge of
the surface). With the two limits every line cuts exactly the same surface,
whichever lines are run together and however the survey is cut into tiles. The
delivered line
keeps the fewest points such that it stays within the vertical tolerance
(0.03 by default) of the full line; 0 keeps every point.

**Very dense ground.** With hundreds of ground points per square metre (mobile
mapping, a close drone flight) the line also follows the noise of single
points. *Thin dense ground* (advanced) keeps one ground point per cell of the
size given, the one of median height. The run says when the ground is that
dense.

**Results**, in the output folder (a new run replaces them):

| File | What it holds |
|---|---|
| `profiles.gpkg` | `section_lines`: one line per profile asked for, with its status (complete, partial, empty), the share of its length that has ground, its longest gap and its number of points. `terrain_lines`: the delivered lines in 3D. `gaps`: the stretches without ground, when there are some |
| `profile_points.csv` | The points of the delivered lines: profile, station, distance, offset, X, Y, Z. With a table step: `profile_table.csv`, the height at regular distances, empty where there is no ground |
| `profiles.dxf` | The profiles drawn for CAD, each with its reference level and its heights and offsets or stations. One drawing unit is one unit of the survey along the profile; heights are enlarged by the ratio of the two scales |
| `profiles_3d.dxf` | When ticked: the terrain lines as 3D polylines in the coordinates of the survey |
| `run.json` | Settings, units, counts and the place of every profile in the drawing |

QGIS loads three layers in one group: section lines, terrain lines and, when
there are some, gaps. *Only make the section lines* writes
`profiles_preview.gpkg` alone, in seconds, to check where the sections fall.

**Checking a section.** Open the Elevation Profile of QGIS (View menu) and pick
a section line with *Capture curve from feature*: the points of the cloud
appear behind the terrain line.

**What it does not do.** It does not classify. It draws one height per place,
so not the ground under a bridge deck or an overhang. It computes no volumes,
slopes or design lines, and writes DXF, not DWG.

### Tree segmentation

`aeriallidar:treesegmentation`, since 1.7.0. Separates the individual trees
of a forest point cloud: every point gets the number of its tree, and one of
three classes, with a deep-learning model that reads the positions of the
points only (X, Y, Z).

| Class | Code |
|---|---|
| Ground | 2 |
| Wood (stems and branches) | 67 |
| Leaf (foliage and fine twigs) | 68 |

The codes are those of the Wood and leaf separation tool.

**Parameters**

| Parameter | Meaning |
|---|---|
| Point cloud | A LAS / LAZ file. |
| Output point cloud | The LAS / LAZ file to write. It cannot be the input file. The GeoPackage of the trees, `<output name>_trees.gpkg`, is written next to it; the panel proposes a name for which both files are free. |
| Load the results in QGIS when finished | On by default: the point cloud with one colour per class, the crown outlines and the tree tops, in one layer group. |
| Distance between cylinders (advanced) | The model looks at the plot through overlapping vertical cylinders of 16 m radius. 4 m between them is the setting of the model's benchmark; 6 or 8 m run two to four times fewer cylinders: faster estimates that can change which trees are found and where they end. |
| Device (advanced) | Automatic, NVIDIA GPU or processor. The processor works too, many times slower, and a few points can get another class or tree than on the GPU. |
| Units of the point cloud (advanced) | Read from the CRS by default (metres, international feet, US survey feet). Set them by hand when the file has no CRS. |

**The results**

- A copy of the input with every point, in the same order, and every field.
  The classes are written in the classification field; the number of each
  point's tree in the field `tree_id` (0 for the points of no tree); the
  classification of the input in the field `input_class` (a field of the
  input with one of these names is kept, and the new one gets a suffix,
  `tree_id_1` for example). The model gives some ground points to the trees
  they surround, mostly at the foot of the stems, as in its authors' own
  results: on the 29 benchmark plots 14,011 of 70 million points, on a
  terrestrial plot of 48 million points 5 % of its ground points. The
  plugin keeps the model's result; the classification field tells these
  points apart. An input older than LAS 1.4 is written as LAS 1.4, every
  field kept.
- `<output name>_trees.gpkg`, with two layers: `tree_tops` (a point at the
  highest point of each tree) and `crowns` (the outline of the tree in plan,
  its convex hull). Both carry `tree_id`; `height_m`, the vertical span of
  all the points of the tree, ground points included, in metres also for a
  file in feet; `crown_area_m2` and `crown_diameter_m` (the diameter of the
  circle of that area); `points` and the points of each class,
  `ground_points`, `wood_points`, `leaf_points`; `review`, "mostly ground"
  when the ground points of the tree outnumber its wood and leaf points and
  "no wood" when it has no wood point (look at these trees before using
  their height or crown: the log and the message bar say how many there
  are); `score`, the model's ranking of the tree (higher is surer; it is not
  a probability and can be a little above 1); and `z_top`, the Z of the top
  in the file's units. Without a CRS in the point cloud, the layers have an
  undefined one too.
- Both files are written under temporary names, checked (points counted,
  layers read back), then replace the output files together: a run
  cancelled or failed before that step leaves both existing files as they
  were. An existing GeoPackage of that name keeps its other layers: only
  `tree_tops` and `crowns` are replaced. A file of that name that is not a
  GeoPackage is never replaced. The model is downloaded at the first run
  only once the file and the AI environment have been checked.
- Two runs on the same file can differ slightly, and so can the same plot with
  its coordinates rounded in another way: on a plot of 9.6 million points,
  seven runs gave 85 to 88 trees. A tree can also be left without a number
  (`tree_id` 0) while its wood and leaf classes are right, even a large one,
  when the model once takes it for one tree with its neighbour. Colour the
  point cloud by `tree_id` to see such trees. A run on a cut of the plot with
  other edges looks at them through other cylinders.

**What data.** The model was made for forest plots scanned from the ground or
from low height: terrestrial (tripod), mobile, handheld and drone scanners.
Sparse airborne data, such as national surveys, is not suitable: the run
warns, in the log and the message bar, when the points are more than about
30 cm apart. Plots of up to a few hectares give the most reliable result; on
large areas (more than 5 ha in plan, with the number of cylinders to run) or
steep ones (heights spread over more than 60 m) trees can be missed or
merged, and the run warns. Cut a large survey into plots first. For stem
diameters and stand figures use Forest inventory; for the three classes
alone, Wood and leaf separation.

**How it compares.** The model is the tree instance model of ForPT (see
Credits), the best of the tree models its authors published on their
benchmark (FOR-instanceV2, 29 test plots from six countries and four kinds
of scanner). The plugin runs a port of it; on the same 29 plots it gives:

| | F1 | Precision | Recall | Coverage | mAP50 | mAP | Ground IoU | Wood IoU | Leaf IoU | Time, 29 plots |
|---|---|---|---|---|---|---|---|---|---|---|
| Tree segmentation (the plugin) | 85.2 | 90.7 | 80.3 | 81.8 | 78.5 | 62.0 | 98.4 | 71.9 | 94.6 | 57 min |
| The authors' code, same computer | 85.1 | 90.8 | 80.2 | 81.8 | 78.5 | 62.1 | 98.4 | 71.9 | 94.6 | 52 min |
| Published by the authors | 85.5 | n/a | n/a | 81.6 | 78.4 | 61.3 | 98.4 | 71.9 | 94.6 | n/a |
| Forest inventory, its trees | 82.9 | 90.4 | 76.5 | 79.3 | 73.6 | 55.5 | n/a | n/a | n/a | 1.7 min |
| Wood and leaf separation | n/a | n/a | n/a | n/a | n/a | n/a | 99.1 | 71.3 | 94.7 | 1.9 min |

Scores in percent, measured on an RTX 3090 with the 29 test plots (70 million
points). A tree counts as found when its overlap with a hand-labelled tree
(intersection over union, IoU) is at least one half (F1, precision,
recall); coverage is the mean overlap of each hand-labelled tree with its
best match; mAP averages the precision over overlaps of 0.50 to 0.95
(mAP50: at 0.50). The class scores are the IoU of each class with the
hand-labelled one.

The same plots with the Forest inventory tool's tree segmentation and with
the Wood and leaf separation tool are in the table for comparison. Forest
inventory measures stems and stands from its own segmentation, which it
keeps; Tree segmentation is the tool for the trees themselves and their
classes.

**What it needs**

- The AI environment of the classifiers, with its sparse convolution library
  (spconv), also for the processor. The Setup of the classifiers installs it on
  computers with an NVIDIA GPU; without one, this tool cannot run.
- An NVIDIA GPU is strongly advised (the 29 plots of the benchmark, 70 million points, took 57 minutes on an RTX 3090; a plot of 2 million points, from 30 seconds to 2 minutes). The processor works but is many
  times slower.
- The whole file is read into memory: about 0.5 GB per million points, an
  estimate. The run warns when the computer has less memory free.
- The model (90 MB) is downloaded once, at the first run of the tool, from the
  page of its authors on Hugging Face, and its checksum is verified. The
  plugin does not redistribute it.

**Model and credits.** The model of this tool is by Yuanwen Yue, Stefano Puliti, Damien Robert, Atakan Topaloğlu, Binbin Xiang,
Maciej Wielgosz, Jan Dirk Wegner, Rasmus Astrup, Christian Rupprecht and
Konrad Schindler (ETH Zurich, University of Oxford, Norwegian Institute of
Bioeconomy Research NIBIO, University of Zurich), from their paper
"Toward a foundation model for forest point clouds" (ForPT), preprint
arXiv:2609.24787, 2026, https://arxiv.org/abs/2609.24787. Its weights are those its authors published on
https://huggingface.co/prs-eth/ForPT (their tree instance model; the file
is named in Credits), downloaded unchanged at
the first run. Code: https://github.com/prs-eth/ForPT (the works it builds on
are in Credits). For
non-commercial use only; all rights in the model stay with its authors. The
tool's help and its log say the same at every run.

### Power line clearance

`aeriallidar:powerlineclearance`, since 1.8.0. Turns the wire points of a
classified point cloud into conductors (one 3D line per cable and span), finds
the supports and the spans, and measures how close the vegetation, the
buildings and the ground are to each conductor. It runs on the processor and
never modifies the point cloud.

**Free, without a licence key.** The tool works on a point cloud that any
program has classified, as long as it has a wire class. The free Airborne and
Mobile mapping classifiers of this plugin have one. In our tests on a
distribution line, scanned by drone, the Airborne classifier found 98 % of the
conductor points on an NVIDIA GPU, and 66 % with its standard engine. It was not
made for high lines: there it lost between a quarter and nearly all conductor
points, mostly to the building class, and took lattice towers for vegetation.
The run warns when it sees cables with the building class (see below). Only the
*Power lines classifier*, the model made for line corridors, is a members'
model and needs its licence.

> **What the result means.** Distances are measured to the conductors as they
> hung when the point cloud was recorded. Other temperatures, loads, ice and
> wind are not modelled, and the real distances can be smaller. This is a
> screening result, not evidence that a rule is met.

1. Choose the point cloud, and the other tiles of the survey if there are any:
   tiles are measured as one line, and a tile edge never cuts a span.
2. Set the two distances to those of your operator. They start at 3 m and 5 m,
   which is not a rule of anyone, and the run says so when they are left as
   they are.
3. Run, then open **Check conductors**.

**Classes.** The file needs a wire class (14 unless changed; earth wires are
sometimes in class 13, then write `13, 14`). Pole (15),
vegetation (3, 4, 5), building (6) and ground (2) classes make the result
complete, and more classes can be measured as other objects. A file without
wire points is classified first with the Power lines classifier, when it is
unlocked on the computer; otherwise the run says what to do. After the Mobile
mapping classifier, set *Pole and tower classes* (advanced) to the code of its
pole-like class (64 unless you changed it).

**Parameters**

| Parameter | Meaning |
|---|---|
| Closest distance, Second distance | The two levels of the result. The second one can hold the growth until the next cut |
| Unit | Metres or feet, for the distances typed here and for the tables, whatever the unit of the point cloud |
| Look for treetops that could reach a conductor by falling | Takes every highest point of the vegetation within 3 m, from 3 m of height, as a treetop with its foot on the ground below it, up to 60 m from a line (a broad crown can give several): listed when its height, plus the margin (advanced), is at least the distance from its foot to the conductor. Where no ground was seen within 2 m of the tree, its height is taken from the nearest ground up to 30 m away, and the table says so. When this is switched off, the field `treetops` of the spans is empty |
| Lowest height above ground (advanced) | 0 only reports the height; a value also lists the places where the ground is closer than that to a conductor, in any direction. Ground closer to a conductor than your two distances, such as a rock face beside it, is listed in any case |
| Assumed extra sag, assumed swing (advanced) | Positions of the conductors that you assume. Distances and heights are then the smallest over the surveyed position and all positions up to the assumed ones. The tables, the layers and the report name the assumption. The tool does not compute it: that takes the data of the cable, its load and the weather of the survey |
| Measure objects up to this distance (advanced) | How far the closest vegetation, building and other object of each span are looked for: 10 m unless changed. An empty cell means none within it. Points of a class that is in none of the lists are told up to the second distance only |
| Longest place (advanced) | Divides long places, along the line, into pieces of at most this length |
| Points near the lines, CAD drawing (advanced) | Two more files, see below |

**Conductors.** A conductor is a catenary fitted to its points, in a plane that
may lean with the wind. Nothing has to be drawn first: the cables are traced
from the wire points themselves and cut where they are held. Stacked cables
and the cables of a bundle are separated when the points show a gap between
them. Each conductor carries the scatter of its points in height and
sideways, the share of its length with points, its longest gap, the length
drawn beyond its points and the uncertainty of its height. One that needs a
look has the status *to check*, with the reason.

**Supports** come from the pole class. Where no pole was classified, they are
placed where the conductors change spans side by side. Supports are numbered
along each line, and a span is named by its line and supports, for example
`L1 S3-S4`. `open` stands for an end where no support was found: the line
leaves the point cloud there, or its cables end inside it (then the span is
*partly measured*). A cable that ends at the wall of a building, such as a
service drop, is taken as whole. So is one that ends over a roof, unless its
next pole stands ahead.

**Cables with the building class.** A classifier can take a part of a cable, or
a whole one, for a building. A cable whose points go on in another class beyond
its end is *partly measured*. Building points that hang in the air in a row of
30 m or more, at least 4 m above anything else that was seen there, are named in
the log and in the report, with the place of the longest row, and the spans
beside them are *partly measured*. (A footbridge, a narrow roof or a row of
trees with the building class looks the same. Cables in another class than
building are only seen where they go on from a conductor or come close to
one.) Look at the building class there in a 3D view. To correct
it, draw a polygon around the line, without the houses near it, and run
[Class from polygons](#class-from-polygons) with *Class to give* 14 and
*Classes that may change* 6. Then run this tool on the new file.

**Status of a span**, with the reason in its `note`:

| Status | Meaning |
|---|---|
| Measured | The cables were seen, and so was what lies below and beside them |
| Partly measured | Something is not known: the cables stop inside the point cloud, one is drawn over a part of the span only, no ground (or no point at all) was seen under more than a tenth of the span or 10 m of it, nothing was scanned beside the cables (the edge of the cloud, or a hole in it), wire points that are not on a cable lie close to it (a tree or a roof with the wire class, whose distance was not measured), objects of a class that is in none of the lists, or of the pole class away from the supports, do, or an assumed sag or swing had to be estimated because the support at an open end was not seen, or points of the building class look like cables: they go on where a cable stops, or hang in the air beside the span |
| To check | A conductor needs a look, or one may be missing (the span next to it has more, or wire points along the span are on no conductor). When a line carries fewer cables on three or more of its last spans, the note says so and the span is not *to check* |
| Not assessed | Too little was seen, every conductor was rejected, or no conductor was found between two supports where a line seems to go on. An empty result on such a span says nothing |

Spans without any conductor are found from the poles and the direction of the
line. One can be missed, above all at a corner, and one can be false: a lamp
or another pole behind the end of a line looks the same. Choose such a span in
*Check conductors* and click *Reject* when no line hangs there.


**Check conductors** opens a result span by span, the ones to check first,
with the profile along the span and the cross-section at any place of it. The
points have the colour of their class, heights are elevations, the parts of a
curve without points are dashed, and the shown span and cross-section are
marked on the map. The cross-section looks from the first support of the span
towards the second, with its left and right marked. Thin grey curves are
conductors of other spans. *Open result...* opens the folder of another result.

| Button | What it does |
|---|---|
| Approve | You looked, and accept the fit or the remark: it is not *to check* any more, and the remark stays in the tables and the report. On a span, it answers the question asked about it (a missing cable, wire points left over); another question that comes up later is asked again. A span without any conductor stays *not assessed* |
| Reject | Not a conductor: it stays in the list and is not measured. One that you drew yourself is only taken back: the span asks again when wire points are left over. On a span without any conductor: no line hangs there, and the span goes at the next update |
| Leave points out, Fit on a box | Draw a box in one of the two views; the conductor is fitted again at once |
| Move an attachment | Drag the square at the end of the curve |
| Add conductor | Three clicks on a cable that has no curve; wire points around it are used when there are some, and the panel says when there are none |
| Divide here, Join with... | Cut a conductor at the cross-section, or make one of two parts of a cable, also when a gap in the points put them in two open spans: click the other part, which is drawn beyond the gap, or its row in the list |
| Update distances | Saves, then measures again with these conductors and the distances of the result. When the form of the tool holds others that you typed, it asks which ones to use. The wire and pole classes stay those of the result: others need a new run |

A change can be undone until it is saved. The list *Close places* goes from
place to place, the closest first. While a place is marked there, no button acts
on the conductor behind it: click its curve or its row first. Corrections that were not saved when QGIS
closed are offered at the next opening (when others were waiting already, the
older ones are in a folder `checked_<date>` that the panel names). When the
tool runs again into a folder that holds conductors checked by hand, they are
first copied to a folder `checked_<date>` in it; *Measure again with the
conductors checked in this result folder* (advanced) uses them.

**The results**, in the output folder (a new run replaces them):

| File | What it holds |
|---|---|
| `powerlines.gpkg` | `spans` (status, lowest height above ground, closest vegetation, building and ground, number of places, share seen), `supports`, `conductors` (3D, with the quality of each fit), `close_places` (outlines of what is closer than your distances, with the 3D, horizontal and vertical distance and the position under, beside or above the conductor), `distance_lines` (from the closest point of each place to the conductor) and `treetops` |
| `report.html` | A page to read or print: the settings, the table of the spans with every remark, and the drawn profile of the spans where something is close or that need a look (150 at most, those with the closest places), with all places closer than the closest distance and the closest of the others |
| `spans.csv`, `close_places.csv` | The same tables for a spreadsheet |
| `near_points.laz` | When ticked: the points near the lines, with their distance as a field, in the unit of the tables (the description of the field names it, and says when it is the distance to assumed positions) |
| `powerlines_3d.dxf` | When ticked: conductors, supports and distances in 3D for CAD, heights in the unit of the plan coordinates |
| `classified` | A folder with the classified point cloud, when the tool classified it first |
| `powerline_state.json`, `powerline_points.npz` | What *Check conductors* opens |
| `run.json` | Settings and counts |

In the tables, `status` of a conductor is `fitted` when the tool had no remark
and nobody checked it. `vertical` is how much higher the conductor is than the
object (negative: the object is higher), `station` is counted along the span
from its first support, and `height_uncertainty` is one standard deviation of
the fit. The tool never replaces files in the output folder that it did not
make: it asks for another folder.

Distances are measured from each point to the curve of the conductor, not to
the nearest wire point, so they are right also where the scanner got few
returns from the cable. Points that lie on a cable but have another class are
taken for returns from the cable itself, unless other points of that class
stand around them: they are not counted as objects. The log says how many there
are and, for the vegetation and building classes, on which spans. Each span has
distances of its own, so a tree at a support, or between two lines, is listed
for each span it is close to.

Points close to a conductor whose class is in none of the lists are not
measured, and the run warns with their class numbers and the closest distance.
Where ten or more of them lie in one stretch, away from the supports, the span
is *partly measured* and its note says so, with the place of the closest: a
tree without a class looks like that. What belongs to a support does not count
there: what stands within 5 m of it along the cable, and a longer string of
insulators in line with the cable, up to 2 m behind the first point of the
wire. When such a tree also reaches in there and comes closer, the note gives
that distance as well. Class 16 (the insulators of the standard), the noise
classes 7 and 18 and returns from the cable itself do not count either.

Points of the pole class are told in the same way where they lie close to a
conductor away from its supports: a lamp, another pole, or a tree that was
classified as one. What goes on from a support without a gap, up to about 10 m
from it, is taken for the support, such as a stay or a long arm; the log names
these spans, because the crown of a tree with the pole class looks the same
there. A pole of the line itself can be told as well, where a taut cable passes
it without a bend and it did not become a support of the span: the note gives
its place, and its name when it is a support of another span.

**How well it works.** On 16 synthetic lines with known cables (long and steep
spans, bundles, stacks of cables 28 to 32 cm apart, wind, gaps, sparse and
noisy points, corners, crossings, branches, missing and false poles), every
cable is found as one conductor, with a height error of 1 to 16 mm. On five
real surveys, from a distribution line and a town to transmission lines with
spans of 390 m, between 98 and 99.9 % of the wire points lie on a measured
conductor. Roofs, walls and trees that a classifier labelled as wire are left
out, and the run says how many of the wire points they are.

**What it needs.** Cables that the scanner saw: two points per metre of cable
are enough, and about five where cables hang less than half a metre above each
other (stacks of five cables 30 cm apart often need corrections by hand);
national surveys with one or two points per square metre are usually not.
Cross-arms wider than about 8 m to each side should be in the pole class, and
those of the first and last pole of a line from about 1.5 m on: otherwise these
two spans stay open. Coordinates in metres or feet; a file in degrees must be
reprojected first. A run takes about 1 to 2 minutes for 50 to 100 million
points along a few lines, and longer in a town with hundreds of cables or in
dense vegetation right under them. Only the points near the lines are kept: a
survey of 71 million points needed about 1 GB of memory, and 12 million points
of vegetation within 5 m of a line about 2.5 GB. With an assumed sag or swing a
run takes several times longer: 3 minutes instead of 40 seconds for a line of
13 million points.

**Assumed sag and swing at the edge of the cloud.** Where a span leaves the
point cloud, its last support is not known and is estimated from the curve. The
distances for assumed positions can then be too small or too large, above all
on a slope, and the note of the span says so.

**What it does not do.** It does not predict the sag of a hot, loaded or iced
conductor, does not know the voltage or the type of a line, and does not tell
phases, earth wires and telecom cables apart. It does not measure the distance
between two conductors, of one line or of two lines that cross. A tall tree in
the list is geometry only: it says nothing about its health or lean. Trees that
could fall are looked for in the vegetation classes only.

### The tools' own Python environment

Building footprints, Class from polygons, 3D buildings, Profiles and
cross-sections and Power line clearance run in a small
Python environment of their own, in the plugin's
per-user folder next to the classifiers' one (`~/.qgis_aerial_lidar_classifier`,
folder `tools_py<version>`). It is created by the first run of a tool, with the
installer the classifiers' Setup uses (prebuilt wheels only, QGIS's proxy
settings, no admin rights). *Class from polygons* needs about 100 MB there;
*Building footprints* adds its own packages (about 400 MB more) and *3D
buildings* one small package. The
classifiers' environment is not touched, and nothing of the tools is loaded
into QGIS itself. Forest inventory and Wood and leaf separation run in the AI
environment of the classifiers instead, as a separate process.

---

## Hardware and platform support

| Environment | Status |
|-------------|--------|
| Windows 10, QGIS 3.44.10 LTR (Qt 5.15), Python 3.12, RTX 3090 | Tested for 1.4.0: the four classifiers and all four NVIDIA GPU models on CUDA, the Airborne classifier's standard engine on the CPU, the three tools of that version (3D buildings with roofer's Windows build), dock, Processing, Graphical Modeler, `qgis_process`, data-integrity suite, upgrade from earlier versions |
| Windows 10, QGIS 4.2.2 (Qt 6.11, PyQt 6.11), Python 3.12, RTX 3090 | Tested for 1.4.0: the same as QGIS 3.44 |
| Windows 10, QGIS 4.4.1 (Qt 6.11, PyQt 6.12), Python 3.12, RTX 3090 | Tested for 1.8.0: the panels, the Processing batch, the NVIDIA GPU models and every QGIS check suite |
| Linux x86_64 | Not tested since 1.3.0 (for 1.3.0, the installer and runtime were tested outside the QGIS GUI under WSL, Python 3.10) |
| macOS, Apple Silicon (MPS) | Code path present, not tested; reports welcome |
| macOS, QGIS for Intel Macs | Not tested. The last PyTorch for Intel Macs needs Python 3.12 or older and NumPy 1: in a QGIS with NumPy 2, Setup says so and stops before it downloads anything |
| Python of QGIS | 3.9 to 3.13. With Python 3.14 or newer there is no `spconv` yet: the NVIDIA GPU models and the forest tools are not available, and the Airborne classifier runs its standard engine |
| NumPy of QGIS | 1.21 or newer (Ubuntu 22.04 has 1.21.5, Debian 12 has 1.24.2). Setup chooses the other packages to match it. Older than 1.26: the choice of packages was checked, an installation on those systems was not run |
| GPUs under 8 GB, other GPU generations | Not tested on real hardware; a smaller-crop path and out-of-memory retries exist |

**The NVIDIA GPU models need an NVIDIA GPU and compatible PyTorch and `spconv`
packages.**
The installer selects the `spconv` build matching its `cu118`, `cu121`, `cu124`
and `cu126` setup paths. RTX 50 series GPUs (Blackwell) need the `cu128`
PyTorch, for which `spconv` publishes no build; the installer adds the `cu126`
build there, and the NVIDIA driver compiles its kernels for the GPU the first
time an NVIDIA GPU model runs (10 to 30 s, reported in the log, then cached by the
driver). An environment set up by 1.3.1 or earlier on such a GPU is completed
in place at the next start (nothing is re-downloaded). The dock checks the
installed packages and reports why a selected classifier is unavailable. The
Airborne classifier then runs its standard engine; the Mobile mapping,
Railway and Power lines classifiers have no other engine.

**GPU memory allocator.** For the NVIDIA GPU models the plugin selects PyTorch's
allocator. In the automatic mode (default) it uses the standard allocator on
Windows, where some GPU drivers refuse expandable segments intermittently, and
on drivers without CUDA virtual memory management (shared vGPU profiles such as
an A10-8Q). Elsewhere it uses expandable segments, which keep the reserved
memory close to what is used; if the driver still refuses them during a run,
the run switches to the standard allocator and retries, and later runs on that
GPU start with it. The standard allocator keeps freed memory for reuse and,
on Windows, can let its reservation grow past the card into shared system
memory, which is many times slower. Since 1.4.0 the plugin gives that cached
memory back to the card after a crop whenever the card's free memory (other
programs included) would not hold another crop. Measured on an RTX 3090
(24 GB) with the Airborne model on a crop of 307,087 points: 15 to 17 s
instead of 180 to 770 s, and 15 to 28 s while another program held 6 or
10 GB of the card, also when it took them during the run. Where nothing
spilled, the speed is that of the standard allocator. In these measurements
(60 runs on three files) both allocators and both settings gave identical
labels; the measurements of 1.3.3 found no out-of-memory retry on 6, 8 or
12 GB cards. The run log says which allocator served the run, in a line
starting with `CUDA memory:`. *Advanced parameters > GPU memory allocator*
fixes the choice; scripts and `qgis_process` can set
`AERIAL_LIDAR_CLASSIFIER_CUDA_ALLOCATOR` to `auto`, `expandable` or `standard`.
A `PYTORCH_CUDA_ALLOC_CONF` of your own is respected in automatic mode.

The NVIDIA GPU models work on overlapping crops. On GPUs with little memory
the crops are smaller, with less context: under 8 GB for the Airborne NVIDIA
GPU engine, under 16 GB and again with 8 GB or less for the Mobile mapping
and Railway models, under 12.5 GB and again under 7.5 GB for the Power lines
model. A crop that runs
out of memory is retried with half as many points. Smaller crops give
the model less context and can change a few labels; the log says when a
reduced budget is used. Memory use and processing speed depend on the input
and hardware.

**The standard engine** (the Airborne classifier's second engine) runs on the CPU,
on NVIDIA GPUs and (untested) on Apple MPS. On the CPU it is much slower than
on a GPU but works on any computer.

You never need to install CUDA yourself: the PyTorch wheels carry it.

---

## Classification output

With the default `classification` field, points get the codes below.

**Railway classifier** (editable codes):

| Model class | Name       | Default code | Meaning |
|------------:|------------|-------------:|---------|
| 1           | Ground     | 2            | Ground (terrain, track bed, ballast, sleepers, platforms, roads) |
| 2           | Rail       | 10           | Rail (running rails) |
| 3           | Pole       | 15           | Transmission Tower (catenary masts, portals, cantilevers, utility poles) |
| 4           | Wire       | 14           | Wire, Conductor (contact and messenger wires, droppers, feeders, power and telecom lines) |
| 5           | Vegetation | 5            | High Vegetation (trees, shrubs and low vegetation) |
| 6           | Fence      | 64           | user-defined (fences, noise barriers, guardrails) |
| 7           | Other      | 1            | Unclassified (buildings, signals, signs, cabinets, trains, vehicles, people) |

ASPRS LAS 1.4 has a *Rail* class (10), and masts and poles carry the overhead
conductors as a *Transmission Tower* (15) does, so these codes are used by
default. There is no ASPRS code for fences: they get 64, the first
user-definable code.

**Mobile mapping classifier** (editable codes):

| Model class | Name            | Default code | Meaning                         |
|------------:|-----------------|-------------:|---------------------------------|
| 1           | Ground          | 2            | Ground                          |
| 2           | Low vegetation  | 3            | Low Vegetation                  |
| 3           | High vegetation | 5            | High Vegetation                 |
| 4           | Building        | 6            | Building                        |
| 5           | Pole like       | 64           | user-defined (poles, lamp posts, signs, traffic lights) |
| 6           | Vehicle         | 65           | user-defined (cars, vans, trucks, buses) |
| 7           | Fence barrier   | 66           | user-defined (fences, railings, guardrails, barriers) |
| 8           | Wire            | 14           | Wire, Conductor                 |
| 9           | Unknown         | 1            | Unclassified (street furniture, pedestrians, bicycles...) |

ASPRS LAS 1.4 has no code for poles, vehicles or fences, so they get the
first codes of the user-definable range 64 to 255 by default.

To change any code, choose the Mobile mapping or Railway classifier and click
*Class codes: Edit output codes...*: the table takes values from 0 to 255,
shows the ASPRS meaning of each value, is saved per classifier, and *Reset to
model defaults* restores it. Giving two classes the same code merges them (for
example vehicles and unknown both to 1). In Processing, pass the codes as
`OUTPUT_CODES_JSON` keyed by model class, for example `{"5":70,"6":71,"7":72}`;
omitted classes keep their default, and the dock's saved table is not used.

The mobile mapping, railway and power lines classifiers always write to the
`classification` field. Codes above 31 need LAS 1.4; legacy files are upgraded
automatically (see below).

**Airborne classifier**, NVIDIA GPU engine:

| Model class | Name        | ASPRS code | Meaning              |
|------------:|-------------|-----------:|----------------------|
| 1           | Ground      | 2          | Ground               |
| 2           | Vegetation  | 5          | High Vegetation      |
| 3           | Cars        | 1          | Unclassified \*      |
| 4           | Trucks      | 1          | Unclassified \*      |
| 5           | Power lines | 14         | Wire, Conductor      |
| 6           | Fences      | 1          | Unclassified \*      |
| 7           | Poles       | 15         | Transmission Tower   |
| 8           | Buildings   | 6          | Building             |

**Power lines classifier** (editable codes):

| Model class | Name        | ASPRS code | Meaning              |
|------------:|-------------|-----------:|----------------------|
| 1           | Ground      | 2          | Ground               |
| 2           | Vegetation  | 5          | High Vegetation      |
| 3           | Building    | 6          | Building             |
| 4           | Wire        | 14         | Wire, Conductor      |
| 5           | Pole        | 15         | Transmission Tower   |
| 6           | Other       | 1          | Unclassified \*      |

**Airborne classifier**, standard engine:

| Model class | Name        | ASPRS code | Meaning              |
|------------:|-------------|-----------:|----------------------|
| 1           | Ground      | 2          | Ground               |
| 2           | Vegetation  | 5          | High Vegetation      |
| 3           | Vehicles    | 1          | Unclassified \*      |
| 4           | Wiring      | 14         | Wire, Conductor      |
| 5           | Fence       | 1          | Unclassified \*      |
| 6           | Pole        | 15         | Transmission Tower   |
| 7           | Building    | 6          | Building             |

\* ASPRS LAS 1.4 has no codes for vehicles or fences. To keep them apart with
the Airborne classifier, set the label field to a new name (for example
`ai_label`): the model's own class numbers above are then written to that
extra field, and the input's `classification` is kept unchanged. Standard LAS
dimension names (`X`, `intensity`, `red`...) are refused as label fields.

What the output keeps:

- the same number of points, in the same order, with the same coordinates,
  scales, offsets, CRS, VLRs and EVLRs, and every other attribute byte for
  byte (including scaled 64-bit extra bytes);
- the input's format: LAS in gives LAS out, LAZ or COPC in gives LAZ out (a
  COPC input becomes ordinary LAZ, since its spatial index would no longer
  match);
- the point format, unless a code above 31 needs LAS 1.4 (formats 0/1 become
  6, 2/3 become 7, 4 becomes 9, 5 becomes 10; RGB is kept). The legacy scan
  angle becomes the LAS 1.4 scan angle (rounded to at most 0.003 degrees); the
  mobile mapping and railway classifiers add no extra dimension, the airborne
  classifier also keeps the original value in a `scan_angle_rank` extra field.
  When a legacy file needs LAS 1.4 for class codes above 31, its CRS is
  rewritten from GeoTIFF keys to WKT, as LAS 1.4 requires, and the log says
  so. A CRS that cannot be rewritten stays as the input has it, and a warning
  says that QGIS may open the result without a CRS and how to assign it.

A small VLR (`AerialLiDAR`, record 1) records the model, its weights hash, the
field and the class mapping. Files that carry waveform packets are refused
(their relocation is not supported): export a point-only copy first.
A file that holds fewer points than its header declares (a truncated file) is
refused instead of producing a shorter output.

Some QGIS builds refuse to open valid LAS 1.4 files that carry extra
dimensions (seen with the PDAL reader of QGIS 3.44). When *Load classified
files in QGIS* is ticked and the output keeps extra dimensions from the input,
the plugin also writes a viewing copy, `<output>.<id>.qgis-view.copc.laz`,
with QGIS's own Untwine, checks its point count, bounds and class counts, and
loads that copy instead. The classified LAS/LAZ (and the Processing
`OUTPUT_FILE`) is the result to keep: the viewing copy reorders points for its
spatial index and can be deleted at any time. If Untwine is missing or fails,
the log says why and the classified file is unaffected.

---

## Coordinate units

The models work in **metres**. Most US LiDAR is delivered in US survey feet;
fed to a model unconverted, every distance is 3.28 times too large, buildings
come out as *Wire, Conductor* and *Transmission Tower*, and the run is about 13
times slower.

The plugin reads the linear unit from the file's CRS (the WKT record of LAS 1.4
files, or the GeoTIFF keys of older files, including a vertical CRS code),
converts XY and Z to metres **for the model only**, and logs what it found:

```
tile.las: coordinate units: XY in US survey foot, Z in US survey foot
(WKT CRS: US survey foot horizontal, US survey foot vertical); converting to metres for the model
```

The output keeps the original coordinates, scales and CRS.

- Without a CRS in the header, metres are assumed and the log says so.
- The unit of each axis is read on its own: a CRS with horizontal
  coordinates in feet and heights in metres is converted axis by axis.
- When the CRS has no vertical part, Z is assumed to share the horizontal unit.
- Geographic files (degrees) are refused, even with a units override: reproject
  them first, for example to the local UTM zone.

To force a unit when the header is missing or wrong, use *Advanced parameters >
Input units* in the dock (auto-detect, metres, international feet, US survey
feet) or the `UNITS` parameter in Processing. A forced unit applies to every
file of the run: the dock shows a note next to *Run* while it is set, every file
whose CRS states another unit is reported (log and message after the run; a
warning in Processing), and the choice returns to auto-detect when QGIS starts.

---

## Tiling, streaming and large files

- **Tile large files** splits the file into square tiles with a context
  buffer; only the core of each tile is written. Tile size is automatic (about
  10 M points per tile at the file's average density) or set in metres. The
  file is read into RAM once and the model works on one tile at a time.
- **A run in one piece is the reference; tiles come close to it.** Every
  tile places the model's crops (NVIDIA GPU models) or blocks (Airborne
  standard engine) on the
  same grid as a run of the whole file, and the buffer is, by default, the
  context the model needs: 91.5 m for the Airborne NVIDIA GPU engine, 35 m
  for Mobile
  mapping and Railway, 145 m for Power lines (less on GPUs with less memory,
  where the crops are smaller), 34 m for the Airborne standard engine. For
  the standard engine this
  gives the labels of a run in one piece by construction. For the NVIDIA GPU
  models it
  reduces the differences without removing them: they add "fill" crops
  one after another for the points their regular crops miss, and which points
  are left depends on the tile, so some labels can differ, mostly near tile
  edges. With the default tiles the labels were identical on a street tile,
  a 26 M-point mobile mapping corridor and an airborne tile; on a dense power
  line corridor test file, 0.055 % of the points differed with automatic
  tiles (wires and poles unchanged) and 0.14 % with 100 m tiles. Tile only
  the files that do not fit in memory, and prefer the automatic tile size. A
  buffer set larger is used as given; a smaller one is raised to the
  model's need.
- **Streaming is automatic.** Before each file the plugin reads its header and
  compares the memory an in-memory run needs (the point records, the
  coordinates and one tile) with the memory free at that moment. A file that
  does not fit is streamed from disk: read in chunks, the points of each tile
  kept in temporary files, one tile classified at a time, the output written
  as it goes, about 2 bytes per point in RAM for the whole file. The log says
  when that happens. With tiling unticked, each file is classified in one
  piece; a file too large for the free memory is refused before it is read,
  with the memory it needs and the advice to tick *Tile large files*. The temporary tile
  files take about 32 bytes per point (more with the buffers) in a work folder
  inside the output folder, on the drive you chose for the results, and are
  removed at the end; the run checks the free space of that drive before it
  starts and says how much it needs, for the output file as well. It also
  checks that the header's bounds hold every point (and partitions the file
  again when they do not) and that the input file does not change during the
  run. In Processing, `TILE_STREAMING` forces streaming.
- **Dense tiles are split.** Point density is rarely uniform: along a mobile
  mapping trajectory a tile sized from the average density can hold twenty
  times more points than its neighbours. While reading the file, the plugin
  counts the points on a fine grid, and every tile whose buffered window holds
  more points than half of the free RAM allows is cut in two, recursively,
  across the densest direction, before inference. The log says how many tiles
  were split; a tile the file-wide grid is too coarse for (a very large
  extent, a few stray points far away) is planned again on a fine grid of its
  own points. Splitting stops when the model's context around a piece holds
  most of its points; if such a piece is still over the budget, the log says
  so with the memory it needs, and the run continues.

The predictions take about 2 bytes per point for the whole file. Runs started
in the same QGIS session (the dock, Processing, the Graphical Modeler) go one
at a time: a second run waits for the first and the log says so. Untick *Load
classified files in QGIS* for long batches.

To keep the GPU free for other work, choose the Airborne classifier and untick
*Use GPU*: its standard engine then runs on the CPU. *Clear GPU memory* releases unused cached memory
between runs.

---

## How it works

**Airborne classifier, NVIDIA GPU engine.** Per tile the plugin
keeps one representative per occupied cell of the model's grid (with an exact
map back to every raw point), and covers the representatives with overlapping
crops. The model's class probabilities are averaged over every
visit of a point, and the best class is projected back to the raw points.

**Airborne classifier, standard engine.** The points are placed on a regular
3D grid, the grid is cut into overlapping blocks, the
model labels every occupied cell (7 classes), and each point takes the
label of its cell.

**Mobile mapping and Railway classifiers.** They work on overlapping crops
as well, in one pass, with votes averaged in the same way. They use
geometry only, so intensity, colour and returns are
not needed.

The **Airborne classifier** runs its NVIDIA GPU engine when the computer can
(NVIDIA
CUDA GPU, *Use GPU* ticked, `spconv` loaded) and its standard engine
otherwise. The
VLR of each output records which model wrote it.

All models run inside a QGIS background task, so QGIS stays responsive.

### Railway classifier: scope and limits

This classifier is a members' model, unlocked by a licence key (see *Members'
models*).

- Made for railway corridors scanned by mobile mapping systems (train-mounted
  or similar). Dense helicopter LiDAR and static terrestrial scans of tracks
  and stations gave usable results in visual checks.
- Not tested on sparse airborne LiDAR (below about 50 points/m²) or in tunnels.
- Fences that stand in hedges, and barriers that look like fences, are the
  hardest class: check them where they matter.
- *Other* collects every remaining object (buildings, signals, cabinets,
  trains...), so it is a broad class.
- Very large files: tick *Tile large files*; the buffer is set automatically
  (35 m, the model's context), and files larger than the free RAM are
  streamed from disk.
- The results are provided as is, without warranty (see the licences). Check
  them before using them for asset management, maintenance planning or any
  safety-related work.

---

## Troubleshooting

Every install and detection step is logged in *View > Panels > Log Messages*
under the **LiDAR AI Classifier** tag: start there.

### Repair or reinstall the dependencies

*Plugins > LiDAR AI Classifier > Repair dependencies* opens the Setup panel.
If the classifier was already used in this QGIS session, restart QGIS first
(Windows keeps the loaded libraries locked), then run Repair before opening the
classifier. When everything is installed the panel says so: *Reinstall
Dependencies* then asks first, because it removes the present installation
before it downloads the new one.

### The GPU installation failed

Update the NVIDIA driver from
[nvidia.com](https://www.nvidia.com/Download/index.aspx) (Game Ready or Studio
driver, not a partial driver from Windows Update) and click *Reinstall
Dependencies*, or click *Install the CPU version instead*.

### "Needs an NVIDIA GPU", "GPU use is switched off", "GPU dependencies missing" or "standard engine"

The NVIDIA GPU models run only on NVIDIA GPUs, with the `spconv` library of the
plugin's environment. Where they cannot run, the Mobile mapping
classifier is unavailable and the Airborne classifier uses its standard
engine; the
status tooltip and the log say why.

- *GPU use is switched off*: tick *Use GPU* in *Advanced parameters*.
- *PyTorch is CPU-only*: run *Plugins > LiDAR AI Classifier > Repair
  dependencies*, leave the CPU option unticked, and restart QGIS.
- *GPU dependencies missing*: the status tooltip and the dock log name the
  library that failed to load and the PyTorch/CUDA build in use. Restart QGIS,
  run *Repair dependencies*, restart again. If it persists, open an issue with
  that log text.
- RTX 50 cards (Blackwell): the plugin installs `spconv`'s `cu126` build next
  to the `cu128` PyTorch. If the environment was set up by 1.3.1 or earlier,
  the Setup dock opens with *Add missing packages*: it adds `spconv` to the
  existing environment. The first run of an NVIDIA GPU model then compiles
  the kernels for
  the GPU (10 to 30 s, said in the log). If the model status reports that the
  build could not be installed, run *Repair dependencies* and, if it fails
  again, open an issue with the Setup log.

### "CUDA driver error" at the first GPU allocation

`CUDA driver error: operation not supported` or `CUDA driver error: unknown
error` in `backbone.to(device)`, sometimes followed on the next run by an
`INTERNAL ASSERT FAILED ... CUDACachingAllocator.cpp` message, means that the
GPU driver refuses the virtual memory calls of PyTorch's expandable-segments
allocator (shared vGPU profiles, some Windows drivers). Since 1.3.3 the
automatic mode uses the standard allocator on Windows and on vGPU profiles,
and switches to it by itself if the driver refuses expandable segments during
a run elsewhere; the log line starting with `CUDA memory:` says what was
chosen. These errors can only come back with *Advanced parameters > GPU memory
allocator* set to *Expandable segments*: choose *Automatic* or *Standard
allocator*. Versions before 1.3.2 forced expandable segments on every GPU, and
1.3.2 still chose them on Windows when a small test allocation passed: update
the plugin.

### Install fails with `WinError 4551` / "Application Control policy"

This is Windows Application Control (AppLocker, WDAC or Smart App Control), an
allow-list enforced by IT. It refuses to run any program that is not on the
list, and neither antivirus exclusions nor `AERIAL_LIDAR_CLASSIFIER_CACHE_DIR`
help. Ask IT:

> Please allow execution under `C:\Users\<my-username>\.qgis_aerial_lidar_classifier\`
> for my account, by adding the folder to the AppLocker / WDAC allow list or by
> signing the python-build-standalone binaries used by this QGIS plugin.

### Install fails with "blocked by antivirus / endpoint-security product"

Windows Defender or another antivirus quarantined the freshly downloaded
`python.exe`. With admin rights, from an elevated PowerShell:

```powershell
Add-MpPreference -ExclusionPath "$env:USERPROFILE\.qgis_aerial_lidar_classifier"
```

Then click *Reinstall Dependencies*. Without admin rights, ask IT for that
exclusion, or move the install to a folder your organisation already allows:

```powershell
[Environment]::SetEnvironmentVariable("AERIAL_LIDAR_CLASSIFIER_CACHE_DIR", "$env:USERPROFILE\Dev\aerial_lidar_classifier", "User")
```

and restart QGIS. Take a folder inside your own user folder: the programs in it
run with your rights, and a folder at the top of `C:` can be changed by every
account of the computer.

### Certificate errors behind a corporate proxy

Certificate checks stay on; the installer never downloads packages over an
unverified connection. Install your organisation's root certificate in the
Windows (or system) certificate store, set the proxy in *Settings > Options >
Network*, and retry. SOCKS proxies are not supported by the installer; what is
installed already works with them.

### The weights do not download

They download through the QGIS network stack, which uses the proxy and
certificates set in *Settings > Options > Network*. On a machine without
internet access, download the `.pth` file from [Model weights](#model-weights)
elsewhere, then import it with the folder icon at the top right of the
classifier's panel, beside the name of the classifier; the plugin copies it into
`<QGIS profile>/AerialLidarClassifier/models/<model id>/` and checks its
SHA-256.

### An NVIDIA GPU model says "module 'numpy' has no attribute 'long'"

Your QGIS ships NumPy 1.x, and the plugin's dependencies were installed
before version 1.2.1, with a SciPy that needs NumPy 2. Update the plugin,
restart QGIS, then run *Plugins > LiDAR AI Classifier > Repair
dependencies* before opening the classifier. The repair installs packages
that match the NumPy of your QGIS. The Airborne classifier keeps working
meanwhile with its standard engine.

### Almost everything is classified as wires or towers, or the run is very slow

The file is in feet and its CRS is missing or wrong. Set *Input units* (dock)
or `UNITS` (Processing). See [Coordinate units](#coordinate-units).

### The run uses the CPU although the computer has an NVIDIA GPU

Open *Advanced parameters* and tick *Use GPU*. If the box is greyed out, the
CPU version of PyTorch is installed: run *Repair dependencies* and leave
*Install the CPU version only* unticked.

### `Could not open file as point cloud layer` when loading the result

Your QGIS build lacks the PDAL provider. Open the file with *Layer > Add Layer >
Add Point Cloud Layer*; if that also fails, use a QGIS package that includes
PDAL (the official Windows and macOS installers do).

---

## Model weights

The weights download automatically. The URLs below are for offline machines.

**Railway model**: Railway classifier

| Field         | Value |
|---------------|-------|
| Storage       | float16, run in float32 |
| Size          | ~172 MB |
| SHA-256       | starts with `bd3356898bcf`; the full value is in `core/registry.py` and the plugin checks it automatically |
| URL           | Not public: delivered by the plugin's licence service to the holders of a licence key (see *Members' models*) |
| License       | [Licence of the members' models](MEMBERS_MODELS_LICENCE.md): use through the plugin, for any purpose, commercial work included, on the key's installations for its period; no redistribution. The file once published with plugin 1.3 also stays under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| Copyright     | © 2026 Abderrazzaq Kharroubi |

**Power lines model**: Power lines classifier

| Field         | Value |
|---------------|-------|
| Storage       | float16, run in float32 |
| Size          | ~172 MB |
| SHA-256       | starts with `e63bf9c8af8e`; the full value is in `core/registry.py` and the plugin checks it automatically |
| URL           | Not public: delivered by the plugin's licence service to the holders of a licence key (see *Members' models*) |
| License       | [Licence of the members' models](MEMBERS_MODELS_LICENCE.md): use through the plugin, for any purpose, commercial work included, on the key's installations for its period; no redistribution |
| Copyright     | © 2026 Abderrazzaq Kharroubi |

**Mobile mapping model**: Mobile mapping classifier

| Field         | Value |
|---------------|-------|
| Storage       | float16, run in float32 |
| Size          | ~172 MB |
| SHA-256       | starts with `d2fd555c9147`; the full value is in `core/registry.py` and the plugin checks it automatically |
| URL           | [release v1.2 of this repository](https://github.com/akharroubi/AerialLidarClassifier/releases/tag/v1.2) |
| License       | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| Copyright     | © 2026 Abderrazzaq Kharroubi |

**Airborne (NVIDIA GPU engine)**: Airborne classifier on NVIDIA GPUs

| Field         | Value |
|---------------|-------|
| Storage       | float16, run in float32 |
| Size          | ~172 MB |
| SHA-256       | starts with `849ba5089e62`; the full value is in `core/registry.py` and the plugin checks it automatically |
| URL           | [release v1.1 of this repository](https://github.com/akharroubi/AerialLidarClassifier/releases/tag/v1.1) |
| License       | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| Copyright     | © 2026 Abderrazzaq Kharroubi |

**Airborne (standard engine)**: Airborne classifier elsewhere (third-party
weights, see [Credits](#credits))

| Field         | Value |
|---------------|-------|
| Size          | ~18 MB |
| SHA-256       | starts with `cddb791041d4`; the full value is in `core/registry.py` and the plugin checks it automatically |
| URL           | [release v1.0.0 of this repository](https://github.com/akharroubi/AerialLidarClassifier/releases/tag/v1.0.0), the same file as the release of its authors linked in [Credits](#credits) |
| License       | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |

**The weights of the free classifiers (Airborne with both engines, Mobile
mapping)
are for non-commercial use (CC BY-NC 4.0); commercial use of them requires a
separate licence from the model authors.** The Railway and Power lines weights
come with a licence key that includes commercial use
([licence of the members' models](MEMBERS_MODELS_LICENCE.md)). The plugin
source code is GPL-3.0-or-later.

---

## Citation

If you use this plugin in academic work, please cite the works it builds on:

```bibtex
@inproceedings{yuelitept2026,
    title={{LitePT: Lighter Yet Stronger Point Transformer}},
    author={Yue, Yuanwen and Robert, Damien and Wang, Jianyuan and Hong, Sunghwan and Wegner, Jan Dirk and Rupprecht, Christian and Schindler, Konrad},
    booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year={2026}
}
```

```bibtex
@misc{xi_treeaibox,
  author       = {Xi, Zhouxin},
  title        = {TreeAIBox: deep learning for forestry and urban LiDAR},
  howpublished = {\url{https://github.com/NRCan/TreeAIBox}},
  organization = {Natural Resources Canada},
  note         = {CC BY-NC 4.0}
}
```

For the Forest inventory tool:

```bibtex
@article{ruoppa2026scatrits,
    title   = {{SCATR-ITS: a scalable transformer for large-area individual tree segmentation from LiDAR point clouds}},
    author  = {Ruoppa, Lassi and Sepp{\"a}nen, Verneri and Kukko, Antero and Hyypp{\"a}, Juha},
    journal = {arXiv preprint arXiv:2611.26715},
    year    = {2026},
    doi     = {10.48550/arXiv.2611.26715}
}
```

For the Wood and leaf separation and Tree segmentation tools: ForPT,
Photogrammetry and Remote Sensing Lab, ETH Zurich, preprint arXiv:2609.24787
(2026), and the FOR-instanceV2 data of ForestFormer3D (Xiang et al., ICCV
2025) their models were trained on.

And, optionally, the plugin itself:

```bibtex
@software{kharroubi_aerial_lidar_classifier,
  author       = {Kharroubi, Abderrazzaq},
  title        = {{LiDAR AI Classifier}: a QGIS plugin for deep-learning
                  semantic segmentation of airborne, mobile mapping,
                  railway and power line LiDAR point clouds},
  year         = {2026},
  url          = {https://github.com/akharroubi/AerialLidarClassifier},
  version      = {1.8.1},
  note         = {GPL-3.0-or-later}
}
```

---

## License

- **Plugin source code**: [GPL-3.0-or-later](LICENSE). The vendored LitePT
  model code (`core/litept/`) is MIT, (c) Photogrammetry and Remote Sensing Lab,
  ETH Zurich (see `core/litept/LICENSE.upstream`). `core/segformer3d.py` and
  the voxel pipeline in `core/classifier_core.py` are
  adapted (modified) from the UrbanFiltering code of TreeAIBox (Zhouxin Xi,
  Natural Resources Canada; Crown Copyright, Government of Canada), which its
  repository distributes under CC BY-NC 4.0; the authors permitted its use in
  this plugin (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- **Model weights of the free classifiers** (Airborne, Mobile mapping):
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The
  Airborne (NVIDIA GPU engine), Mobile mapping, Railway and Power lines
  weights are © 2026 Abderrazzaq Kharroubi.
- **Model weights of the members' models** (Railway, Power lines): the
  [licence of the members' models](MEMBERS_MODELS_LICENCE.md), granted with a
  licence key: use through the plugin, for any purpose, commercial work
  included, on the key's installations for its period; no redistribution. The Railway file once published with plugin
  1.3 also stays under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
  for that file.
- **Forest engine** (Forest inventory tool, since 1.5.0): a separate download,
  not part of the plugin and not under the plugin's licence. Its tree
  segmentation program is the SCATR-ITS code (MIT, with parts derived from
  ForestFormer3D under
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)), ported to
  run with PyTorch and spconv alone, and its tree model is the released
  SCATR-ITS weights: **non-commercial use only**. The tool asks you to accept
  these terms before the first download. See
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Wood and leaf model** (Wood and leaf separation tool, since 1.5.0): the
  backbone of the ForPT code (MIT, Photogrammetry and Remote Sensing Lab, ETH
  Zurich), ported to run with PyTorch and spconv alone, and the ground, wood
  and leaf weights its authors published. They publish the weights without a
  licence statement; the plugin does not include them, and all rights in the
  model stay with its authors. See
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Tree model** (Tree segmentation tool, since 1.7.0): the ForPT code (MIT)
  for the backbone and the tree instance head, ported to run with PyTorch and
  spconv alone, and the tree instance weights its authors published, which
  the tool downloads unchanged from their Hugging Face page at the first run.
  They publish the weights without a licence statement, and the instance head
  adapts ForestFormer3D, whose own code is under CC BY-NC 4.0: use the tool
  for **non-commercial purposes only**. The plugin does not include the
  weights, and all rights in the model stay with its authors. See
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- The Airborne standard engine uses the UrbanFiltering weights of TreeAIBox,
  distributed unchanged, whose authors permitted
  their use in this plugin. See
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and scope.

---

## Credits

**LitePT.** *LitePT: Lighter Yet Stronger Point Transformer*, by Yuanwen Yue,
Damien Robert, Jianyuan Wang, Sunghwan Hong, Jan Dirk Wegner, Christian
Rupprecht and Konrad Schindler (CVPR 2026). Architecture and reference
implementation by the Photogrammetry
and Remote Sensing Lab, ETH Zurich, under the MIT licence
([prs-eth/LitePT](https://github.com/prs-eth/LitePT)).

**TreeAIBox, UrbanFiltering 3D SegFormer.** The UrbanFiltering 3D SegFormer
was developed by
**Zhouxin Xi** (tested by **Charumitha Selvaraj**) at the Canadian Forest
Service, Natural Resources Canada, as part of the
[TreeAIBox](https://github.com/NRCan/TreeAIBox) project. Crown Copyright,
Government of Canada, distributed under CC BY-NC 4.0. The plugin contains
code adapted from it and distributes its weights unchanged, as published in
[NRCan/TreeAIBox release v1.0](https://github.com/NRCan/TreeAIBox/releases/tag/v1.0).

**SCATR-ITS.** *SCATR-ITS: a scalable transformer for large-area individual
tree segmentation from LiDAR point clouds*, by Lassi Ruoppa, Verneri
Seppänen, Antero Kukko and Juha Hyyppä, Finnish Geospatial Research Institute
FGI and Aalto University (preprint
[arXiv:2611.26715](https://doi.org/10.48550/arXiv.2611.26715), code and
original weights at [ruoppa/scatr_its](https://github.com/ruoppa/scatr_its)).
The forest engine runs a port of its code. The tree model of the Forest
inventory tool is theirs: the weights they published, converted to files
that hold tensors only (same values, not retrained), hosted with their
credits in the
[v1.5 release](https://github.com/akharroubi/AerialLidarClassifier/releases/tag/v1.5)
of this repository. It builds on
**ForestFormer3D** (Binbin Xiang, Maciej Wielgosz, Stefano Puliti, Kamil Král,
Martin Krůček, Azim Missarov and Rasmus Astrup, ICCV 2025,
[SmartForest-no/ForestFormer3D](https://github.com/SmartForest-no/ForestFormer3D))
and **OneFormer3D** (Maxim Kolodiazhnyi, Anna Vorontsova, Anton Konushin and
Danila Rukhovich, CVPR 2024,
[filaPro/oneformer3d](https://github.com/filaPro/oneformer3d), CC BY-NC 4.0),
and uses graph functions of torch-graph-components (Damien Robert, Louis Geist
and Loic Landrieu).

**ForPT.** *ForPT*, Photogrammetry and Remote Sensing Lab, ETH Zurich
(preprint arXiv:2609.24787, code at
[prs-eth/ForPT](https://github.com/prs-eth/ForPT), MIT licence). The wood and
leaf model of the Wood and leaf separation tool is theirs: the ground, wood
and leaf weights they published on Hugging Face (prs-eth/ForPT), converted to
a file that holds tensors only (not retrained), run on a port of its backbone.
The tree model of the Tree segmentation tool is theirs too: the tree instance
weights they published on Hugging Face, downloaded unchanged from their page at
the first run (the plugin does not redistribute them), run on a port of their
code, whose instance head is their adaptation of ForestFormer3D. Both models
were trained on FOR-instanceV2, the ForestFormer3D data (Xiang et al., ICCV
2025, [zenodo.org/records/16742708](https://zenodo.org/records/16742708)).

**Models.** The Airborne (NVIDIA GPU engine), Mobile mapping, Railway and
Power lines weights are © 2026 Abderrazzaq Kharroubi.

**Tools.** The Building footprints tool relies on
[Shapely](https://shapely.readthedocs.io), [GeoPandas](https://geopandas.org),
[Numba](https://numba.pydata.org), [scikit-image](https://scikit-image.org),
[NetworkX](https://networkx.org), [pyproj](https://pyproj4.github.io/pyproj/)
and [pyogrio](https://pyogrio.readthedocs.io). The Class from polygons tool
uses Shapely (GEOS) for the point-in-polygon tests.

**Dependencies.** [PyTorch](https://pytorch.org), [laspy](https://github.com/laspy/laspy),
[spconv](https://github.com/traveller59/spconv), [uv](https://github.com/astral-sh/uv),
[python-build-standalone](https://github.com/astral-sh/python-build-standalone),
[timm](https://github.com/huggingface/pytorch-image-models), and
[QGIS](https://qgis.org) itself.

**Author.** Abderrazzaq Kharroubi, GeoScITY Lab, University of Liege. Bug
reports and pull requests are welcome on the
[issue tracker](https://github.com/akharroubi/AerialLidarClassifier/issues).

**Cohort.** [LiDAR Point Clouds Processing in QGIS](https://maven.com/geomatics/qgis3d?utm_source=github&utm_medium=readme&utm_campaign=qgis3d),
a live Cohort by the author. The plugin links to it from the dock (the card can
be hidden with its x button until the next plugin version), the About dialog and the plugin menu. The links
carry fixed campaign tags only; the plugin sends no usage data.

---

## Development

- `python build_zip.py` builds `dist/lidar_ai_classifier_v<version>.zip`
  with the `Aerial_LiDAR_Classifier` folder (the published package name), a
  fixed file list and a SHA-256 sidecar. The same source gives the same bytes.
  The build stops if the ZIP would exceed 25 MB, contain weights or binaries,
  or fail Bandit, Flake8's blocking checks or the secrets scan.
- Tests live in `tests/` (not shipped). `python tests/run_release_checks.py`
  runs everything and prints one table: the pytest suite with the plugin's
  Python (`~/.qgis_aerial_lidar_classifier/venv_py3.12`), then each
  `tests/qgis_*.py` script under QGIS 3 and QGIS 4 (`python-qgis-ltr.bat`,
  `python-qgis.bat`; set `ALC_QGIS3_PYTHON` / `ALC_QGIS4_PYTHON` to your
  launchers). `--skip-gpu` leaves out the real CUDA run.
