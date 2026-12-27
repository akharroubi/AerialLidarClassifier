# Changelog

All notable changes to **LiDAR AI Classifier** will be documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project follows [Semantic Versioning](https://semver.org/).

## [1.8.1] - 2026-12-28

A version of corrections, for every part of the plugin. The models and their
results are the same as in 1.8.0, and so are the settings, the licences and
the installation: nothing has to be installed again.

### Fixed: results that were lost or wrong
- **Power line clearance: a warning no longer gets lost when corrections are
  saved.** The tool warns when a classifier took cables for a building, and
  calls the spans concerned partly measured. *Check conductors* left this
  information out of the file it writes, so that *Update distances* could show
  such a span as measured. If a result with this warning was corrected with
  1.8.0, run the tool on the point cloud again.
- **Check conductors: Reject acts on what is marked.** With a row of *Close
  places* marked, *Reject* and its key R rejected the conductor behind the
  place. The buttons and keys that change a conductor now wait until its curve
  or its row is clicked. A key that is held answers once.
- **Tree segmentation** failed at its last step in QGIS 3.34 and 3.36, and
  when the output was on a Windows network drive. Both work now. When the tree
  tops and crowns cannot be written for another reason, the finished point
  cloud is kept, and the message says where.
- **Building footprints on a Windows network drive** reported that no building
  was flagged for review, and did not warn about outlines cut at the borders of
  the tiles.
- **A point cloud without a CRS** is no longer classified in the wrong unit.
  Building footprints asks for the CRS before the classification, which can
  take hours, and classifies in the units of that CRS. Power line clearance
  classifies in the units you set.
- **Profiles and cross-sections** uses the unit of the CRS you give for a file
  without one: a point cloud in feet was cut as if it were in metres. A line
  drawn on the map over a point cloud without a CRS works.
- **An accent in the header of a LAS file** (the name of a program, a company
  or a place) and files of the old version LAS 1.0 stopped the plugin when it
  wrote the result, after the whole run. They are written now, with the texts
  as they were; LAS 1.0 becomes LAS 1.2.
- **A second run into the same folder.** Forest inventory and Profiles no
  longer replace files they did not make. Building footprints keeps a copy of
  a delivery you corrected by hand. A layer that is being edited is not
  replaced, on Linux and macOS too.
- **Results in a shared folder of Windows** can be opened by your colleagues.
  The files of several tools were readable by their author only.

### Fixed: classifiers
- One file that cannot be classified no longer ends the batch: the others go
  on, and a report names the file and the reason. The batch still stops when
  the disk is full or the GPU is gone.
- The output folder is checked before the model runs, not after it.
- The proposed output folder follows the files you choose, and existing results
  are replaced only after a question.
- Closing the panel hides it, and a run goes on.
- Folders are searched for files with capital extensions (`.LAS`) too, and the
  display copies of the plugin are left out.

### Fixed: tools
- Forest inventory, Wood and leaf separation and Tree segmentation say that
  they need a computer with an NVIDIA GPU before the Setup is asked for or
  anything is downloaded. The help said that the processor works too.
- After *Cancel*, the panel says what became of the results.
- After a stop, Building footprints says where the tiles it has classified are,
  to go on without classifying them again.
- The panel no longer proposes an output folder that holds an earlier result.
- Power line clearance says when the poles are in the class of the Mobile
  mapping classifier.
- Tree segmentation names a point that lies far from the plot, at 0, 0 for
  example, instead of filling the memory of the computer.

### Fixed: Setup
- Setup finishes in a QGIS whose own NumPy is older than 1.26, as on Ubuntu
  22.04 and Debian 12.
- The download of PyTorch goes on over a slow line as long as something
  arrives, and packages that arrived are kept for the next try.
- Downloads use the proxy that QGIS uses, with its login.
- *Repair* asks before it removes an installation that works, and a Setup that
  did not finish is called that.
- Python 3.14 and Intel Macs are told what cannot work before anything is
  downloaded. When a policy of the computer blocks programs, Setup gives the
  text to send to the IT department.

### Security
- Nothing that lies in a folder of data is run. The record of an earlier run
  cannot remove a file outside its folder, and a text from a file or a folder
  name is never shown as HTML.
- System programs are started by their complete path.

## [1.8.0] - 2026-12-25

A new tool, Power line clearance.

### Added
- **Power line clearance**, a tool for overhead lines (toolbar button, panel
  and Processing algorithm `aeriallidar:powerlineclearance`). From a
  classified point cloud, one file or the tiles of a survey, it makes one 3D
  line per conductor and span, finds the supports and names the spans, and
  measures the distance from the vegetation, the buildings and the ground to
  the curve of each conductor. It delivers the places closer than two
  distances set by the user, the lowest height above ground of each span and
  the trees that could reach a conductor by falling, as layers, tables, a
  report with the profile of the spans and, on request, a CAD drawing and a
  point cloud with the distances. A file
  without wire points is classified first with the Power lines classifier when
  it is unlocked. The tool is free and works on a point cloud classified by any
  program; only that classifier, a members' model, needs its licence.
- **Check conductors**, a panel that shows each span in profile and in
  cross-section. A conductor is approved, rejected or corrected there: leave
  points out, fit on chosen points, move an attachment, add a conductor with
  three clicks, divide, join, undo. *Update distances* measures again with the
  corrections.
- Every conductor says how good its fit is (scatter, share seen, longest gap,
  uncertainty of its height). Every span has a status: measured, partly
  measured, to check or not assessed. An empty result is only shown as
  measured where cables and ground were seen.
- The tool sees when a classifier took a cable, or a part of it, for a
  building. The log and the report say how many metres and where, and the spans
  concerned are partly measured.

### Fixed
- **A batch of *Classify LiDAR Point Cloud* no longer stops at its second
  file.** On an NVIDIA card, a Processing batch, or a model with this step run
  as a batch, finished its first file and then stopped QGIS for good, without
  a message, when no classifier panel had been opened since QGIS was started.
  Two runs from the Processing toolbox, one right after the other, could do
  the same. The sparse convolution library of the GPU models (spconv) goes
  back to the thread that loaded it first, and QGIS uses that thread again for
  the next file. The library and PyTorch are now loaded in a thread that ends
  with the loading. The labels are the same, point by point. Runs from the
  panels and on the processor were not affected. After updating the plugin,
  restart QGIS if a classification ran on the graphics card in that session.
- **The tool panels load their results in QGIS 4.4.** A run from a tool's panel
  wrote all its files, but none of them came into the project, and the message
  bar said that a layer could not be loaded. QGIS 4.4 moved the function that
  loads results. Runs from the Processing toolbox and the panels of the
  classifiers were not affected.
- **The tools take paths relative to the start folder.** With `qgis_process`
  or in a script, `INPUT=survey.laz` stopped *Class from polygons*, *Building
  footprints*, *3D buildings*, *Forest inventory*, *Wood and leaf separation*,
  *Tree segmentation* and *Profiles and cross-sections*, because their programs
  run in other folders. Only complete paths worked. In a panel, an output such
  as `results/line_5` goes next to the point cloud, and the log names the
  complete path of every output. A file to write that is typed as a folder or
  a drive, such as `results/`, is refused with the reason: some tools named
  the file after that folder.
- **Forest inventory takes COPC files** (`.copc.laz`, which QGIS makes beside
  the LAZ files it shows). It did all its work and then stopped when it wrote
  the result.

## [1.7.0] - 2026-12-22

A new tool, Tree segmentation. It includes every change of 1.6.0, which was
not published on the QGIS plugin repository.

### Added
- **Tree segmentation**, a tool for the individual trees of a forest plot
  (toolbar button, panel and Processing algorithm
  `aeriallidar:treesegmentation`). Every point of a LAS / LAZ file gets the
  number of its tree (field `tree_id`, 0 for the points of no tree) and the
  class ground (2), wood (67) or leaf (68), the codes of the Wood and leaf
  separation tool; the classification of the input is kept in the field
  `input_class`. A GeoPackage `<output name>_trees.gpkg` holds the top of
  every tree and its crown outline in plan, with its height, crown area and
  diameter, its points in all and of each class, a review note for the trees
  that are mostly ground or have no wood, and the model's score. The point
  cloud and the GeoPackage replace existing files together at the end of the
  run; an existing GeoPackage keeps its other layers. The model is the tree instance model
  of ForPT (ETH Zurich, see Credits), the best of its published tree models
  on its benchmark; its weights are downloaded unchanged from the authors'
  page at the first run and verified, never redistributed by the plugin. Its
  inference is ported to run with PyTorch and spconv alone and reproduces the
  authors' scores on their 29 test plots (README, Tree segmentation).
- Advanced parameters: the distance between the cylinders the model looks
  through (4 m, the benchmark setting; 6 or 8 m for faster runs), the device
  and the units of the point cloud. The run warns when the points are too far
  apart for the model, when the area is large or steep, and when trees are
  mostly ground or have no wood.

### Changed
- Wood and leaf separation and Tree segmentation credit the authors of their
  model, their paper and the page where the weights are published, in the
  tool's help, in its log at every run and at the first download.
- The tool panels: when a run ends with several warnings, the message bar
  lists all of them under its "Show more" button, not only the first.

## [1.6.0] - 2026-12-18

A new tool, Profiles and cross-sections. It includes every change of 1.5.2,
which was not published on the QGIS plugin repository.

### Added
- **Profiles and cross-sections**, a tool for the ground along lines (toolbar
  button, panel and Processing algorithm `aeriallidar:profiles`). From a
  classified point cloud (one file or the tiles of a survey) and a line layer,
  it makes a long profile along each axis and cross-sections at a regular
  interval with a width to the left and to the right, or one profile along
  each line as it is drawn. The terrain line is the exact cut of the surface
  of the ground points; where the ground is missing it stops, and the gap is
  counted in a warning, marked in the section lines and drawn in its own
  layer. A triangle carries the line when none of its sides is longer than
  2 m and the circle through its three points has a radius of at most 4 m
  (both can be changed): the second limit leaves out the thin triangles at
  the rim of a wide gap, and with the two every line cuts exactly the same
  surface. The delivered line keeps the fewest points within a vertical
  tolerance (0.03 by default). Results: `profiles.gpkg` (section lines,
  terrain lines in 3D, gaps), `profile_points.csv`, `profiles.dxf` (the
  profiles drawn for CAD with two scales) and, when ticked, `profiles_3d.dxf`
  and a table at a regular step. Distances are in the units of the point
  cloud, feet included; a point cloud in degrees is refused. Runs on the
  processor; the packages it needs are those of the tools environment plus
  SciPy.
- The panel of a tool can offer **Draw on the map** for a line parameter: the
  line is drawn with a few clicks and becomes the value of the parameter. Only
  Profiles and cross-sections uses it; the panels of the other tools are
  unchanged.

## [1.5.2] - 2026-12-17

One fix for the tools on Windows. It includes every change of 1.5.1, which
was not published on the QGIS plugin repository. Nothing to reinstall.

### Fixed
- **Tools on Windows** (Building footprints, Class from polygons,
  3D buildings, Forest inventory, Wood and leaf separation): a tool's
  process is tied to QGIS so that it ends, with every process it started,
  when QGIS closes abruptly. On a busy computer that tie could fail: the run
  went on and said "The tool's process could not be tied to QGIS", and a
  crash of QGIS during that run left the tool running, holding the GPU, the
  memory and its output files. The cause: the python.exe of the plugin's
  Python environment starts the real interpreter as a second process, and
  when it did so before QGIS had tied it, Windows refused the tie. The
  tool's first process is now the environment's base interpreter, which
  QGIS ties before anything else starts. Where that interpreter is not
  found, a process that cannot join gets a tie of its own that also ends
  with QGIS. Seen once or twice in each full test run of 1.5.0 and 1.5.1,
  never since.

## [1.5.1] - 2026-12-16

Fixes for 1.5.0, most of them in the two tools it added. Nothing to
reinstall: the settings, saved class codes, downloaded weights, licence keys
and the accepted licence of the forest engine are kept. At its next run the
Forest inventory tool downloads the forest engine 1.5.1 (283 KB); the tree
model (114 MB) is not downloaded again.

### Changed
- **Forest inventory** runs the **forest engine 1.5.1**. It copies every
  point field of the input byte for byte (64-bit values included) and every
  record of the file, also those stored after the points of a LAS 1.4 file;
  writes a CRS given for a file without one so that QGIS reads it; closes
  every polygon it writes exactly; labels the area of a run with both a
  boundary and an area right; and gives the fit figures of a forked stem
  from the sections that measured it (`CHANGES_1.5.1.md` in the engine).
  The results of ordinary files are unchanged. The warnings about records
  that were not copied and about a CRS record QGIS could not read are gone
  with their cause.
- **Forest inventory**: a computer that has the tree model already is told
  that the engine alone is installed, with its real size, instead of "first
  use".

### Fixed
- **Forest inventory, units**: the units are read from the CRS by the
  plugin's own reader of LAS headers, as for the classifiers. 1.5.0 read
  these cases wrong: heights in another unit than the coordinates, the Esri
  way of writing a vertical CRS, and a projected CRS named by its EPSG code
  alone (some were refused as geographic; QGIS now reads their units). With
  a vertical axis that points down (depth) the trees are measured right, and
  the run warns that the per-point height and the rasters are negative above
  the ground.
- **Forest inventory**: when the last message of a run was lost, or its
  process ended just after the results were in place, the run said that the
  previous results were kept and could leave a mix of old and new files. It
  now says that the new results are there, and puts nothing back.
- **Forest inventory**: a record of a LAS 1.4 file cut after its points is
  named in a warning; every point is read.
- **Forest inventory**: a second run into the same output folder could crash
  QGIS when the point cloud of the previous result was still waiting for
  QGIS to prepare its display, for example behind a large point cloud that
  had just been opened (QGIS 3.44 and 4.2 crash when such a layer is
  deleted). The tool now keeps that layer, out of the project and without a
  hold on its file, until QGIS has finished with it.
- **Wood and leaf separation**: after a stop or an error the message says
  what the output file shows (unchanged, replaced, gone, unreadable), also
  when loading the result failed. On Linux and macOS its worker stops when
  QGIS is gone, as 1.5.0 said it did. The tool needs the library the Setup
  installs on computers with an NVIDIA GPU, also for a run on the CPU:
  without one the refusal now says so, instead of pointing to Repair.
- **Classification panel, Linux** (GitHub issue 12): the buttons under the
  list of input files took the first size of the desktop theme's file icon,
  which can be 128 px or more, and Remove selected and Clear all went behind
  an overflow button. They now take the size QGIS gives the toolbars of its
  own docks, which follows Settings > Options > General > Icon size (16 px at
  QGIS's default). On Windows they were 20 px in QGIS 3 and 24 px in QGIS 4,
  and are 16 px now, as in the Layers and Browser panels. Checked on Windows
  with a style that gives large file icons, as a Linux theme does; not run on
  Linux. The same code was in every earlier version.
- **Point cloud layers**: for a file with two fields that the QGIS converter
  merges into one (for example `hag` and `HeightAboveGround`), 1.5.0 showed a
  viewing copy with one field missing and said that every field was there.
  Such a file is loaded from the primary file again, as in 1.4.2.
- **Class from polygons**: a Cancel or an error at the very end of a run could
  say that no output was written when the complete new file had already
  replaced the previous one. The last report and the last Cancel check now come
  before the replacement, and a stopped run says which file is there.
- **Building footprints**: a layer of the delivery copied as it is kept
  whole numbers above 2^53 only approximately when the column had an empty
  value; they are now copied exactly. No field the tool writes itself reaches
  such values.
- **Tools**: one run at a time writes a result, across QGIS windows, also when
  the output folder is reached through a junction or link, or QGIS was started
  from another folder (3D buildings named its results relative to that folder).
- **Tool panels**: unloading the plugin while a tool panel was open, in the
  same step as a layer change (a script or a plugin reloader does that),
  crashed QGIS. The panels stop following the project when the plugin is
  unloaded.
- README: what the crown volume measures, and how to check it in QGIS, is
  described exactly.

## [1.5.0] - 2026-12-14

### Added
- **Wood and leaf separation**, a fifth tool (toolbar button, panel and
  Processing algorithm `aeriallidar:woodleafseparation`). It gives every point
  of a dense forest point cloud the class ground (2), wood (67) or leaf (68),
  keeps every point and field, and keeps the input's classification in the
  field `input_class`. An input in an older LAS format is written as LAS 1.4,
  which the codes above 31 need. For terrestrial, mobile, handheld or dense
  drone scans where the stems are visible; the run warns, in the log and the
  message bar, when the points are more than about 10 cm apart (sparse
  airborne data). On leaf-off scans the fine branches come out as leaf. GPU
  or CPU. The model (32 MB) is downloaded once, at the first run, from the
  release v1.5 of the repository, with its checksum verified. A file whose
  CRS is an EPSG code alone has its units read by QGIS; the CRS of an older
  file is written as WKT in its LAS 1.4 output. A file cut inside its header
  or the records before its points is refused; a record cut after the points
  is said, and the points are classified. The output replaces an existing file in one
  step, only once its points are counted, and a run that stops says whether
  that step had happened.
- **Forest inventory**, a fourth tool (toolbar button, panel and Processing
  algorithm `aeriallidar:forestinventory`). It finds the individual trees of
  a forest point cloud scanned from a tripod (TLS) or a mobile or handheld
  scanner (MLS), and writes:
  - the point cloud with the number of its tree on every point, a score and
    the height above ground (every input point and field kept);
  - a GeoPackage with the trees (position, diameter at breast height,
    height, crown base, crown area and crown volume, flags to review), their
    crowns and the stem circles
    at breast height (`dbh_status` says whether a diameter is measured,
    extrapolated or predicted), and the same trees as a CSV table;
  - the stand figures (stems per hectare, basal area, mean, Lorey and
    dominant height, diameter and height classes) as a CSV table;
  - terrain, surface and canopy height rasters, a one-page report and a
    record of the run.
- **One tick per result** of the Forest inventory: point cloud with tree
  numbers, trees and stems, crowns, canopy height, terrain and surface, stand
  figures and report. All are ticked except the terrain and surface rasters.
  Only the ticked results are written and loaded, into one layer group named
  after the file; the record of the run is always written, and a run with
  nothing ticked is refused before any work. The CSV tables are no longer
  loaded as layers (the layer of the trees has their columns).
- The platform is a mandatory choice with no default. Drone (ULS) and
  airborne (ALS) point clouds are coming: they are greyed out in the panel,
  and in Processing the tool says so and runs nothing. The help has a table
  of what each platform gives.
- **Process only the points inside the plot boundary** (off by default), for
  files that hold more than the plot, such as buildings around a stand. The
  trees and the stems are looked for among the points inside the boundary
  alone; every point of the file is still written back, those outside with
  the tree number 0.
- The work is done by the **forest engine**, a separate package with its own
  licence (non-commercial use for its tree segmentation program and its tree
  model). It is not part of the plugin: the tool asks to accept its terms,
  then downloads it once (about 114 MB), checks every file against its
  SHA-256, and checks the installed files again before every run.
- The engine runs in a **worker process** of its own, in the AI environment
  of the classifiers: QGIS stays responsive, the progress and the stage are
  shown, and Cancel ends the process. Within a QGIS window one model runs at
  a time: the tool waits for a classification under way, and a classification
  waits for it. One run at a time writes into an output folder, also from two
  QGIS windows: the second waits. Two windows do not install the forest engine
  at the same time either.
- **Cancel puts the folder back.** The results of a run appear together at
  its end, after they were checked. A run cancelled or failed before that
  point puts the output folder back as it was, with the results of a previous
  run. If a previous result cannot be put
  back because a program holds its file, it is kept in a `.previous_` folder
  and the run says so. A Cancel that arrives once the results are complete
  keeps them, and a run that stops after its results were written says that
  the files in the folder are the new ones.
- **Ground**: class 2 of the file when it has at least three such points,
  else the plugin's ground filter, with a warning. **Units**: metres,
  international feet and US survey feet, read from the CRS; the tool
  measures in metres and writes
  coordinates, rasters and point heights in the units of the file, and the
  tables give diameters in cm and inches and heights in metres and feet.
  Geographic coordinates are refused with the way out.
- **Plot area**: an optional boundary polygon or an area in hectares for the
  figures per hectare; without them the area covered by the data is used and
  labelled as an estimate. Holes of the boundary are ignored, with a
  warning; when both are given, the area given is used.
- Warnings where they are seen (panel, message bar, Processing log): ground
  computed by the filter, units converted or set by hand against the CRS, no
  CRS, area estimated, stems scanned too sparsely, estimated memory, GPU
  memory or disk space above what is free (estimates: a run can still stop
  for lack of memory), records of a LAS 1.4 file stored after its points (the
  forest engine does not copy them into the result point cloud; every point
  and every point field is copied), waveform data, a CRS without an EPSG
  code of its own.
- Before a rerun into the same folder, the layers of the previous results
  are taken out of the project so that their files can be replaced; they
  come back with the new results, or as they were (style, name, place in the
  layer list) if the run does not finish. A layer whose style cannot be read
  back returns without it, and the log says so. A result layer that is being
  edited stops the rerun before anything is removed.
- The tree model needs the library the Setup installs on computers with an
  NVIDIA GPU. On a computer without it the tool says so before it reads the
  file.

### Changed
- **Building footprints**: *Also write the wall footprints and roof outlines
  as Shapefiles* moved from the advanced parameters to the main ones (same
  parameter `SHAPEFILES`, same default). New ticks choose the layers loaded:
  wall footprints, roof outlines, review layers (all on, as before) and the
  classified point cloud when the tool classified the file first (off). The
  layers of a run are loaded into one group named after the file. No file,
  Processing id, parameter or output of 1.4.2 changed: scripts, `qgis_process`
  calls and saved models written for 1.4.2 run unchanged.

### Fixed
- **3D buildings**: two runs that delivered the same result into the same
  folder at the same moment could leave the CityJSON of one with the
  GeoPackage and run record of the other. One run at a time now writes a
  result; a second run on the same result is refused before any work.
- **3D buildings**: footprints that hold no roof or ground point (a small
  selection, a courtyard) stopped the preparation with an error; they now get
  an unknown height like any footprint without a roof.
- **Class from polygons**: the cleanup of a cancelled run could remove the
  temporary file of another run writing the same output file. One run at a
  time now writes an output file.
- **Classifiers, streaming**: a failure while the temporary tile folders were
  made left an empty work folder next to the output.
- **Footprint tools run by hand** (not reachable from QGIS): the coverage
  audit refuses an output path that is one of its inputs (it deleted the input
  point cloud), and the validation against reference footprints measures in
  metres when the layers are in feet.
- **Classifiers, units on QGIS before 3.40**: a file whose GeoTIFF keys give
  a CRS in US survey feet by its EPSG code alone was read as international feet
  (about 2 mm per km off), because these QGIS versions report that unit so.
  The unit is now read from the definition of the CRS.
- **Tools**: on Windows the process of a tool, and the processes it started,
  now end when QGIS ends, even after a crash of QGIS. A tool that runs in
  Python starts its work only once its process is tied to QGIS, so nothing it
  starts escapes; where Windows refuses the tie, the run warns. On Linux and
  macOS the Forest inventory and Wood and leaf workers stop when QGIS is gone.
- About window: the licence of the plugin code reads GPL-3.0-or-later, as in
  the metadata and the README.

### Unchanged for existing installations
- The settings of the classifiers and of the three other tools, saved class
  codes, downloaded weights and licence keys. The AI environment is not
  changed: nothing to reinstall. Processing ids and parameters of the
  existing algorithms are the same (Building footprints gains parameters with
  defaults that keep its 1.4.2 behaviour, see Changed). Results change only where a fix above
  says so.

## [1.4.2] - 2026-12-08

### Fixed
- **GeForce GTX 10 series and Quadro P series GPUs** (compute capability
  6.1): the NVIDIA GPU models (Airborne NVIDIA GPU engine, Mobile mapping,
  Railway, Power lines) stopped at the first file with "nvrtc compile failed
  [...] could not open source file tensorview/core/all.h". The sparse
  convolution library (spconv) has kernels compiled for capability 6.0 but
  not for 6.1, and tried to compile them on the computer, which needs the
  NVIDIA CUDA Toolkit. The plugin now gives spconv the kernels of the same
  GPU generation, which these cards run. The log says so ("uses the kernels
  compiled for 6.0"). Checked with this capability pretended on a newer GPU:
  the run fails as reported without the fix, and gives the same labels as a
  normal run for every model with it.
- A GPU older than these (compute capability below 6.0, GeForce GTX 900
  series and earlier) cannot run the NVIDIA GPU models. The message now names
  the GPU, its capability and what the model needs, and for the Airborne
  classifier points to the standard engine, instead of a compiler error.

### Unchanged for existing installations
- Other GPUs: same kernels, same results, same settings. Nothing to
  reinstall.

## [1.4.1] - 2026-12-05

### Changed
- **The models are named by what they classify**: Airborne (NVIDIA GPU
  engine), Airborne (standard engine), Mobile mapping model, Railway model
  and Power lines model. The panel, Setup, the Processing help, the messages
  and the log use these names.
- Processing: the `MODEL` indexes of `aeriallidar:classify_lidar` are
  unchanged (0 to 4); only their labels changed. Saved models and scripts
  keep working.
- Output files: the provenance record (VLR `AerialLiDAR`, record 1) names
  the model by a neutral value (`airborne-gpu`, `airborne-std`,
  `mobile-mapping`, `railway`, `power-lines`) instead of the internal id.
  The weights hash in the same record still identifies the model exactly.
  The description of a custom Extra Bytes field reads "AI classification
  (airborne-gpu)" or "AI classification (airborne-std)"; a field that is
  already in the file keeps the description it has.
- The works the plugin builds on are credited in dedicated places: About,
  the Processing help, the README credits and THIRD_PARTY_NOTICES.md, with a
  paper reference added.
- The log of a download names its source by host and release, without the
  address of the file.
- Errors and log lines name a model by its name also when the system or the
  network quotes a file or an address: a weights file that is missing or
  cannot be opened, a full disk, a failed download, weights kept by an
  earlier version and moved to their folder.
- Setup: the welcome text gives the size of the weights downloaded on this
  computer. The weights of a members' model are downloaded by Setup when a
  licence key unlocks it here.

### Fixed
- Licence: an answer of the licence service that arrives late no longer
  undoes a newer one. A subscription renewed and checked while a model
  download was under way stays active (before, the refusal of the download,
  which answered the key as it was earlier, locked the classifier again).
- Licence: two QGIS windows open on one computer stay in step. A key that
  ends, is added or is removed in one window is followed by the other within
  a few seconds (buttons, panel, licence window), without a request to the
  licence service. Before, the other window kept its display for up to six
  hours; it never ran a classifier whose key had ended.
- Licence: when the service says a key has ended and the licence file of the
  computer cannot be written, the message says so and names the folder to
  check, instead of advice about the network.
- Licence window: "Free the places of my other computers" activates the key
  right after the places are freed. About once in a few hundred times that
  activation was never started by QGIS, and the window kept saying that it
  was asking the licence service until QGIS was restarted (1.4.0, QGIS 3 and
  QGIS 4). A QGIS task started from inside the completion of another task is
  sometimes left unstarted; the window and the background licence tasks of
  the plugin now start what follows from the event loop.
- Weights download: an address that cannot be read (a saved address with a
  typing error) no longer stops the other addresses from being tried.

### Unchanged for existing installations
- Same models, same results, same settings and saved class codes. The
  downloaded weights, the licence keys and the numeric `MODEL` choices of
  Processing stay as they are.
- Updating from 1.4.0: finish or cancel a classification before updating.
  The update stops a run in progress (the files it finished are kept).
- Coming from 1.3.5: Railway and Power lines use a members' licence key since
  1.4.0. The licence already granted for the Railway weights published with
  1.3 stays valid.

## [1.4.0] - 2026-12-02

### Added
- **3D buildings (LoD2)** tool (`aeriallidar:buildings3d`, toolbar button and
  Processing): a 3D model of each building (LoD 1.2, 1.3 or 2.2) from a
  classified airborne point cloud and a layer of building footprints, written
  as CityJSON 2.0 and as a GeoPackage (buildings with heights, roof type,
  volume and a review flag; 3D roof, wall and ground surfaces with slope and
  aspect). The reconstruction is done by roofer 1.1.0-beta.2 of the 3DBAG
  project (3DGI and TU Delft, GNU GPL version 3). roofer is not part of the
  plugin: its official release is downloaded at the first run, its checksum
  verified, and it runs as a separate program. One version is pinned; a newer
  one comes with a new version of the plugin. This beta of roofer 1.1.0 is
  pinned rather than roofer 1.0.0: on about 2,400 test buildings its runs
  gave identical results every time and no solid with geometry errors, where
  1.0.0 changed results between runs (the ground around the buildings was
  sometimes left out) and left about 4 percent of the solids with errors.
  The plane detection values reach roofer through a configuration file, as
  roofer 1.1 expects. A building in which roofer finds no roof plane gets a
  simple block (LoD 1.1, flagged for review) from a roof elevation the tool
  reads from the point cloud, so it is modelled in every run. A building
  that cannot be modelled at all keeps its footprint, without a model, and
  a flag that gives the reason.

- **Building footprints: several tiles in one run.** Add the other tiles of a
  survey (loaded layers or files, new parameter `TILES`) and get one delivery
  for all of them. Each tile is extracted with its neighbours' points, so a
  building on a tile border or in a tile overlap is completed and exported
  once; overlaps are split at their middle. The tiles' results are assembled
  into one delivery, and the audit and the review worklist cover the whole
  set. Tiles in different CRSs, a copy of a tile and irregular overlaps are
  refused with the tiles named. Cancel or an error leaves the previous result
  as it was. A result still loaded in QGIS is detected before the run starts
  (one file or several), with the advice to remove its layers.
- **Licence key for the members' models.** The Railway and Power lines
  classifiers are each unlocked by a licence key (one payment for one year,
  two installations, one installation being one licence folder of the
  plugin: normally one user account on one computer, and a sandboxed QGIS
  such as the Flathub package counts as its own). The lock screen shows two
  steps: "1. Buy a licence" opens the checkout in the browser, "2. Enter your
  key" opens the licence window. Once the model is unlocked, the "Licence key"
  button at the top of its panel opens the same window (also in the plugin
  menu, "Licence of the members' models"). The model then downloads by
  itself at its first run, checksum verified. The weights come with the key
  under the licence of the members' models (MEMBERS_MODELS_LICENCE.md): use
  through the plugin, for any purpose, commercial work included, on the
  key's installations for its period (a year and 14 days of grace); the
  weights file may not be passed on. The key is checked by a licence
  service of the plugin author; the plugin sends it the key (with the proof
  of its activation), a random label for the installation, and the name and
  version of the model to download; when a key is entered, also the other
  keys stored on the computer with the proof and identifier of their
  activation there (16 per request and at most two requests, so up to 32
  keys), so that a key replacing one of them is recognised; with more than
  32 other keys, "Check now" and then entering the new key again settles a
  first refusal. The internet is needed to activate a
  key and for the first run of its model in each QGIS profile; after that
  the licence works without contact until its end date (one year after the
  purchase, not after the activation), and offline a key stays usable
  until that date and 14 days more. A download that stops goes on
  from where it stopped at the next run.
- **The licence window** lists the keys of the computer with what each
  unlocks. Removing a key asks for a confirmation that names it; a key
  removed without internet gives its place back the next time QGIS starts
  with internet, or at once with "Check now". When both places of a key are
  taken by computers that no longer have it, "Free the places of my other
  computers" frees them (twice a year per key; beyond that, the window gives
  the author's address). A full refund, or the withdrawal of the licence by
  the store, ends the key at the plugin's next check, or at once when the
  plugin asks for the model; the classifier then locks again.
- The licence file is kept in the per-user configuration folder
  (`%LOCALAPPDATA%\LiDAR AI Classifier` on Windows,
  `~/Library/Application Support/LiDAR AI Classifier` on macOS,
  `$XDG_CONFIG_HOME/lidar-ai-classifier`, by default
  `~/.config/lidar-ai-classifier`, on Linux), apart from the environment
  folder that can be removed or moved; a file of a development build is
  moved there by itself, also when that move was interrupted. A licence file
  that cannot be read for a moment is never taken as "no licence", and two
  QGIS windows, or QGIS 3 and QGIS 4 running together, do not undo each
  other's licence changes (the file is changed under a lock between
  processes). A damaged licence file is never overwritten: the members'
  classifiers stay locked, QGIS says so at start, and the licence window
  gives the ways to recover, keeping the damaged file.
- The licence service is asked in the background: QGIS stays usable during
  an activation, a removal or a check, and the licence window can be closed
  meanwhile. A removal that cannot be written to the licence file removes
  nothing and says why; "Check now" says when a removed key still holds its
  place. A download of a members' model goes on from where it stopped also
  after QGIS was closed or killed. The About window shows the licence of
  the members' models shipped with the installed version.
- When the background licence check changes the lock of a members'
  classifier, what is on screen follows by itself: the panel, the access
  notice and the Setup panel, with a message that says the classifier was
  unlocked or why its licence is no longer active. A key replaced by a new
  one in the customer page of the store says so, with what to do, and
  leaves the computer when the new key is activated. The days of grace
  follow what the licence service states.
- **Power lines classifier.** Its model now runs in the plugin
  (airborne or drone corridors, six classes, editable output codes,
  NVIDIA CUDA GPU). With "Tile large files" unticked a file is classified in
  one piece, which is the reference result. A tiled or streamed run, for
  files that do not fit in memory, keeps 145 m of context around each tile
  and takes longer. It can give some points another label than a run in one
  piece: on a dense corridor test file, 0.055 % of the points with automatic
  tiles, with wires and poles unchanged. Smaller tiles differ more. The
  ground used for the height above ground is computed once for the whole
  file, in the panel and in Processing; its memory and time are counted
  before the run, a very large one is announced with its figures, one that
  cannot fit is refused, and Cancel works during it.

### Changed
- The Railway model has no public download address any more: it comes
  through the licence service only.
- The Airborne (NVIDIA GPU engine), Mobile mapping, Railway and Power lines
  weights are © 2026 Abderrazzaq Kharroubi, in About, the README, the
  notices, the model cards and the licence of the members' models.
- The NVIDIA GPU models give the same labels in every QGIS session. spconv
  chose the kernel of each convolution by timing the candidates at the first
  run of a session, and two sessions could choose differently: up to 4 labels
  in 80,031 points changed between sessions in tests. It now uses one fixed
  kernel for these convolutions (20 of 20 sessions identical for each model
  tested). A file classified with 1.3.5 can therefore differ from 1.4.0 by
  the same few points. An spconv build without this kernel keeps its own
  choice, and the run log says so.
- A tile whose own area holds no point (only points of its buffer) is no
  longer sent to the model: it labels nothing, so the result is the same
  and the run is shorter on irregular or sparse files.
- The README, the Processing help and the plugin page say that a run in one
  piece is the reference result and that tiles can give a small share of
  the points another label with the NVIDIA GPU models.

### Fixed
- **Heights on a downward vertical axis.** When the vertical CRS of a file
  measures depth (its axis points down, as EPSG:5715 does), Building
  footprints, 3D buildings and the classifiers now read Z as a depth and
  turn it into heights; before, footprints and 3D models were missing for
  such a file. Building footprints gives heights pointing up, 3D buildings
  delivers elevations as depths like the Z of the file, and the classifiers
  leave the Z values of the file unchanged. Tiles with upward and downward
  axes on one vertical datum can be used together. The outputs of 3D
  buildings say whether their Z is a height or a depth: the GeoPackage keeps
  the whole CRS (also when the file names its vertical system by a GeoTIFF
  key alone), and the CityJSON file adds `+verticalReferenceSystem` and
  `+verticalAxis` to its metadata, next to the `referenceSystem` the
  CityJSON 2.0.2 schema accepts.
- 3D buildings: a building delivered as a simple block is labelled LoD 1.1
  in the CityJSON file and in the GeoPackage; the new field `lod_requested`
  keeps the level asked for.
- A file that holds fewer points than its header declares is refused with
  its name and both point counts by every tool and classifier, and nothing
  is written.
- **Faster runs of the NVIDIA GPU models on Windows when the GPU memory runs
  short.** With
  the standard allocator (the automatic choice on Windows since 1.3.3), the
  reservation could grow past the card into shared system memory: 25.8 GB
  reserved for 6.9 GB used on a crop of 307,087 points, 180 to 770 s. The
  cached memory now goes back to the card after a crop whenever the card's
  free memory, other programs included, would not hold another crop: 15 to
  17 s on that crop, 15 to 28 s with 6 or 10 GB held by another program
  (RTX 3090). Labels identical in all 60 measured runs.
- The licence window and the members' classifiers no longer wait while
  another program holds the licence file for a moment: what was last read
  is shown at once and the file is read again in the background. A key
  replaced in the store leaves the computer when the new key is entered,
  whether or not the former one was checked first, and a computer that had
  the former key can enter the new one during the 14 days of grace.
- Setup: the panel scrolls when it is lower than its text, so the whole
  welcome text stays readable after a failed installation. A second QGIS
  that sets up the same environment (QGIS 3 and QGIS 4 on one Python
  version) waits for the first one and never removes the environment that
  one is building; Cancel stops the wait.
- The plugin's GPU memory allocator setting no longer erases the other keys
  of the user's PYTORCH_ALLOC_CONF or PYTORCH_CUDA_ALLOC_CONF (such as
  max_split_size_mb or garbage_collection_threshold): they are applied
  with it. Keys PyTorch refuses are named in the run log.
- **Classified files keep their coordinate reference system in QGIS.** A
  LAS 1.0 to 1.3 file that receives a class code above 31 (the default
  codes 64 to 66 of Mobile mapping and Railway, or an edited code) is
  written as LAS 1.4 with point format 6 to 10. Since 1.2 the output kept
  the GeoTIFF CRS records of the source, which these formats do not allow:
  QGIS and PDAL opened the classified file without a CRS. The CRS is now
  written as WKT with the WKT flag set, vertical CRS and units included,
  and the log says so. When the CRS of a file cannot be converted, the file
  is classified as before, the output keeps the CRS records of the input,
  and a warning says that QGIS may open it without a CRS and how to assign
  it. Files classified with 1.2 to 1.3.5 keep the problem: classify the
  original again, or assign the CRS to the layer in QGIS.
- **A CRS with heights in another unit than the horizontal coordinates** (a
  projected CRS with three axes, for example US survey feet and metres) is
  read axis by axis. 1.3.5 used the horizontal unit for the heights.
  Forcing one input unit on such a file is reported as a conflict.
- A point cloud narrower than 1 m no longer stops Power lines with a NumPy
  gradient error.
- Repair dependencies retries spconv when an earlier setup installed it but
  could not load it (RTX 50 series). Before, Repair offered nothing in that
  case and the NVIDIA GPU models stayed unavailable.
- Linux: when the plugin's own Python cannot be downloaded, a system Python
  is used only if it has the same version (major.minor) as the Python of
  QGIS; otherwise the message gives the versions found and what to install.
- The cleanup at the end of a setup leaves alone the environment that
  another QGIS is building at that moment.
- Setup messages: the missing-interpreter message no longer mentions a
  licence file, and a refused access names folder permissions first, with
  antivirus as another possible cause.
- The GPU memory allocator choice can no longer be changed during a run. A
  run applies the choice made when it was created, in the panel and in
  Processing, so a run that waits for another one or downloads its weights
  first no longer picks up a value changed meanwhile.
- **Building footprints: heights of a file whose vertical CRS is in feet
  were 3.28 times too large** (also in 1.3.5). Z is now converted to metres,
  and the tool accepts files in feet (X and Y, Z, or both): coordinates are
  converted to metres when read, the layers are written in the CRS of the
  file, the attributes are in metres. Tiles of one survey may have their
  heights in different units on one vertical datum; tiles on different
  vertical datums are refused with the tiles named; tiles without a vertical
  CRS next to tiles that have one give a warning naming them.
- Building footprints: a LAS / LAZ file cut short was read without complaint
  (also in 1.3.5); it is refused with the declared and the present number of
  points.
- Building footprints: a run of several tiles into the same folder lost the
  reviewer's status and notes; they are kept, and tasks that no longer exist
  go to `review_queue_closed`. A note is no longer given to another object
  that took the same id after the points changed.
- Building footprints: a second run into an output folder is refused while
  the first is under way; Shapefile copies of an earlier run are removed
  when a later run does not write them; a warning names tiles that leave a
  place without points between them; the check of a large tile set no
  longer grows with the square of the number of tiles (1,024 tiles: 14 s
  before, under a second now).
- **3D buildings: a point cloud with heights in feet gave buildings 3.28
  times too high.** A point cloud in feet (horizontal, vertical or both) is
  now modelled correctly: computed in metres on a private copy, delivered in
  the units and the CRS of the file; the units used are in the log and the
  run record.
- 3D buildings: footprint identifiers such as "block" and "block-0" no
  longer collide with the part names roofer makes; the result is checked
  building by building (CityJSON against GeoPackage) before delivery. A
  model without a roof or wall surface, or a building returned without an
  outline, is delivered with a review flag (`INCOMPLETE_MODEL`,
  `NO_OUTLINE`) and a warning.
- 3D buildings: a cancelled or failed rerun keeps the raw output and the
  result of the earlier run; the delivery is all or nothing, and a file in
  use is named. Cancel stops a setup of roofer that waits for another one,
  before any download.
- The lock screen of the Railway and Power lines classifiers is readable
  under every QGIS UI theme (default, Night Mapping, Blend of Gray) and on
  light and dark systems, also right after a theme change. Status lines,
  warnings and links of the panels keep a readable contrast under the same
  themes.
- Messages of the classification panel wrap: a warning shown in the panel
  (for example when another classifier is opened during a run) is shown in
  full at any panel width, and a status line that names a long file or
  folder breaks the name instead of widening the panel or being cut.
- QGIS closes at once during a request to the licence service: "Yes" to
  cancelling the active tasks stops the request. A stopped request writes
  nothing; an activation the service had already accepted finds the same
  place at the next attempt, and the place of a removed key is freed at the
  next start.
- Building footprints: no "Cannot find layer rejected_groups" line in the
  QGIS log when a result has no rejected group.
- **Processing calls and saved models of versions 1.0.0 to 1.0.2 run again
  on the CPU.** Version 1.0 had one model, today's Airborne standard engine,
  and its algorithm
  `aeriallidar:classify_lidar` had no `MODEL` parameter. Since 1.1 such a
  call asked for the new default, the Airborne NVIDIA GPU engine, and stopped
  on the CPU
  ("NVIDIA CUDA GPU required"). Where that engine cannot run (CPU or
  Apple chosen, no CUDA GPU, or its dependencies missing), `classify_lidar`
  with `MODEL=0` or without `MODEL` now uses the Airborne classifier's other
  engine, the standard engine, as *Classify LiDAR point cloud* does, with
  a warning; the labels are those of 1.0. On a CUDA GPU a call without
  `MODEL` still runs the Airborne NVIDIA GPU engine, with a warning that its
  labels differ
  from 1.0's and how to keep the 1.0 model (`MODEL=1`).
- **Setup panel after an upgrade from 1.0.** When the AI dependencies were
  installed by an older version, or are incomplete, the Setup panel says so
  and offers *Reinstall Dependencies*, the button that the Processing message
  and the log name (it showed the first-installation text with *Install
  Dependencies*). Every message that sends the user to the Setup panel names
  the button shown there.
- Closing or reloading the plugin while a tool reports progress no longer
  raises an error, and a tool whose task could not be started returns to
  its idle state with a message.
- **Class from polygons lost the records stored after the points of a LAS
  1.4 file** (extended records, EVLR). A coordinate reference system stored
  only there was lost with them, so the output had no CRS while the tool
  reported success. They are now written to the output, the COPC index
  records excepted as before, and the finished file is compared with the
  input before it replaces anything: an output missing a record of the
  input is never published. A file cut in its extended records (all points
  present, the end of the file missing) is refused instead of giving an
  output with empty records. A record name of 16 characters, or a name or
  description outside plain ASCII, is written the way the LAS library can
  store it (15 characters, ASCII), with a warning; the content of the record
  is copied unchanged. Present since 1.3.5.
- **Notes that can change a result are shown at the end of a run**, in a
  warning of the QGIS message bar that stays until closed, with a button
  that opens the log: metres assumed for a file without a CRS, and less
  context per crop on a GPU with little memory (or after running out of GPU
  memory). They were written only to the log, which is hidden by default.
  Processing shows metres assumed as a warning too.
- Cancel during the setup of the tools' environment stops the download of
  Python or uv within about a second (it waited for the download to end),
  and a tool waiting for another one to finish that setup stops too.
- A package of the tools' environment removed or damaged after its check is
  found at the next start of a tool and installed again; a damaged Python
  of that environment gets the same repair advice as a damaged package.
- The plugin's icons follow a change of the QGIS theme at once (they kept
  the colours of the old theme until QGIS restarted).
- During a run the settings that define it (GPU, output, field, codes,
  tiling, input units, loading of the result) can no longer be changed, and
  the status line names the engine of the running task.
- A file changed while a run reads it is detected more reliably: besides
  its size and modification time, the check reads small samples of its
  content and the file's change time.
- Classification runs on QGIS builds with Python 3.9 (a type annotation
  stopped every run there).
- 3D buildings works with folders and file names that contain accents or
  Asian characters, with long output folders, and with a Windows account
  whose name has an accent (roofer then runs in a short work folder). A
  Cancel no longer leaves hidden temporary files or a raw folder in the
  output folder. A CRS parameter without an authority code is refused at
  once, with the reason (roofer accepts only codes such as EPSG:2154).
- A licence that ends during a run of its model no longer hides the running
  panel; the panel locks when the run ends. "Show log" on a run's warning
  opens a readable log when a locked classifier is on screen.
- Reloading, updating or turning off the plugin saves the panel settings
  and cancels the running classification, with a warning.
- The Processing help and the output codes parameter name the Power lines
  classifier (model IDs 1 to 6).
- The About window describes the members' models and the licences of all
  weights correctly.

## [1.3.5] - 2026-11-27

### Added
- **One toolbar button per classifier.** Airborne, Mobile mapping, Railway and
  Power lines each have a button (and a menu entry). A click opens the
  classification panel on that classifier; a second click hides it. The
  selector that was at the top of the panel is replaced by the name of the
  classifier. The Railway and Power lines buttons carry a padlock and open the
  lock screen described below. The classifier last used is
  remembered, as before.
- **Building footprints** tool (`aeriallidar:buildingfootprints`, toolbar
  button and Processing): wall footprint, roof outline, rejected groups and an
  ordered review worklist from an airborne LAS / LAZ file classified with the
  ASPRS standard codes. A file without
  classification is classified first with the
  Airborne classifier. The coverage audit and the worklist are run after the
  extraction. The result is a draft for expert review.
- **Class from polygons** tool (`aeriallidar:classfrompolygons`, toolbar
  button and Processing): gives a class to the points inside (or outside) the
  polygons of a vector layer, with a class per polygon from a field, a filter
  on the classes that may change, a buffer, reprojection of the polygons to
  the point cloud, and a report of what changed.
- **Lock screen for the Railway and Power lines classifiers.** Their panel
  no longer lists the controls with an access notice above them: the controls
  are greyed out under a veil, with a padlock, the classifier's name, one line
  and an "Enrol to unlock" button that opens the Cohort page. Processing
  refuses these classifiers with the same text as before.
- The log of the classification panel is hidden until its *Log* button is
  clicked, as in the tool panels. A run that fails opens it.
- In the tool panels the point cloud is chosen in one row: a list of the point
  clouds loaded in the project and of the files browsed for, a browse button,
  and drag and drop of a file.
- New toolbar icons, drawn as one set of thin outlines in one colour. They
  take a light ink on a dark QGIS theme. A locked classifier is dimmed, with
  a small padlock in its corner.
- The tools run in their own small Python environment, created at their first
  run. They need neither PyTorch nor a GPU, and they do not touch the
  classifiers' environment.

### Fixed
- The check that says whether the weights on disk are the released ones
  remembered its answer by size and modification time. A file rewritten with
  the same size within one tick of the clock could therefore still be
  reported as verified (the weights were never loaded in that case: the load
  itself hashes the file every time and refused it). An answer is now
  remembered only for a file that has not been written for a few seconds, a
  file that changes while it is read is not remembered, and a refusal at load
  time makes the next check read the file again. Present since 1.1.

### Unchanged for existing installations
- The classifiers' Python environment is not rebuilt or modified by this
  update: no new download for classification.
- `aeriallidar:classify_point_cloud` and `aeriallidar:classify_lidar`, their
  parameters and their index orders are unchanged; saved models, scripts and
  `qgis_process` calls keep working.
- Saved settings (classifier, output codes, tiling, GPU choices) are read as
  before.

## [1.3.4] - 2026-11-02

### Changed
- **The Railway classifier is reserved for the participants of the author's
  live Cohort** (LiDAR Point Clouds Processing in QGIS). It stays
  in the classifier list; selecting it shows where access is granted, with a
  button to the Cohort page, and Run stays disabled. In Processing, choosing
  it (`CLASSIFIER=2`, or `MODEL=3` in the 1.0 to 1.2 algorithm) stops the
  algorithm with the same message. The model itself is unchanged: its
  weights, published with release v1.3, are neither removed nor replaced,
  saved output codes keep their meaning and the `MODEL` and `CLASSIFIER`
  indexes do not move. Setup no longer downloads the railway weights.
- The Airborne and Mobile mapping classifiers are not affected and stay free.
- In the classifier list (dock and Processing) the two locked entries read
  "Railway classifier (members only)" and "Power lines classifier (members
  only)", so the status is visible before a click.
- The Cohort invitation (dock card, About, the message after a run and the
  plugin menu) now reads "Like the plugin? Help it grow. The live Cohort
  funds the next models and releases." with a softer, minimal card design;
  the access notice of the locked classifiers uses the same design.
- Hiding the invitation with its x now lasts until the next plugin version:
  each release shows the card once more, so new models get announced. The
  card hidden in 1.1 to 1.3.3 comes back with this version.

### Added
- **Power lines classifier** entry (`CLASSIFIER=3`): the power line corridor
  model is not distributed with the plugin; it is available to the Cohort
  participants, and the entry shows where access is granted. The dock's
  Setup, weights import and output-code editor are inactive for it, and
  Processing refuses it with the same message.
- The Cohort page is one constant (`config.COURSE_URL`), used by the Cohort
  invitation, the About dialog and the access notices.

## [1.3.3] - 2026-10-28

### Fixed
- **"CUDA driver error: unknown error" still occurred with the automatic GPU
  memory allocator on Windows** (GitHub issue 8, RTX A6000, driver 596.72):
  1.3.2 kept expandable segments when a 1 MB test allocation succeeded, but on
  this driver the failure appears later and not reproducibly (anywhere from a
  4 MB to a 32 MB allocation, varying between runs). No test allocation can
  detect that reliably, so the automatic mode now uses PyTorch's standard
  allocator on Windows. Measured on the NVIDIA GPU models with emulated 6, 8 and
  12 GB cards: identical labels, no out-of-memory retry, about twice the
  reserved GPU memory. Other platforms keep expandable segments where the
  driver supports them; if the driver refuses them during a run, the run
  switches to the standard allocator and retries the operation, and the GPU
  and driver are remembered so later runs start with the standard allocator.
  *Expandable segments* in Advanced parameters still forces them.
- **The dock's log showed none of the run's own messages on QGIS 4** ("Model:",
  "CUDA memory:", crop size, out-of-memory retries, streaming passes; only the
  start, output and end lines). QGIS 4 no longer emits the three-argument
  `QgsMessageLog.messageReceived` signal the dock listened to (it emits
  `messageReceivedWithFormat`). The dock now follows the right signal on QGIS
  3 and 4, and the classification task also hands its messages to the dock
  directly, each line shown once.
- Every allocator decision writes its "CUDA memory:" line, including the case
  of a PyTorch build without an allocator setting.
- **Large mobile mapping files ran out of RAM in tiled and streaming mode**
  (GitHub issue 10: 717 M points, 4.3 GB LAZ, "Unable to allocate 201 MiB" after
  two hours). Tiles were sized from the file's average density, and along the
  trajectory one 592 m tile held 211 M points; its classification needed more
  than 30 GB. Points are now counted on a fine grid while the file is read
  (streaming: during the partition pass, no extra read), and every tile whose
  buffered window exceeds the RAM budget (half of the free memory) is split,
  recursively and across the densest direction, before inference. The pieces
  partition the tile exactly, so every point is still labelled once.
- **Less memory per point.** Streaming reads a tile straight into its final
  arrays (32 bytes per point instead of about 90), and the grid step of the
  NVIDIA GPU models
  builds its keys chunk by chunk and replaces `np.unique` by a stable sort
  (identical representatives and projection, about half the peak memory on
  tiles of more than 4 M points). Measured on a 17 M-point dense tile: 146 to
  115 bytes per point for the whole tile.
- **Tiles give the labels of an untiled run.** Each tile placed the model's
  crops (NVIDIA GPU models) or blocks (Airborne standard engine) on a grid
  anchored at its own
  corner, so tiled labels differed from an untiled run of the same file (0.35
  to 0.55 % on a street tile cut into 100 m tiles), and splitting a dense tile
  would have changed them again. Every tile now uses the file's origin, and
  the buffer is by default the context the model needs: twice the crop radius
  plus one crop spacing for the NVIDIA GPU models (91.5 m Airborne, 35 m
  Mobile mapping and
  Railway, less on GPUs under 16 GB), one block for the Airborne standard
  engine (33.6 m).
  The standard engine then gives the untiled labels by construction. For the
  NVIDIA GPU models it
  is measured: with the default tiles, identical labels on a street tile, a
  26 M-point mobile mapping corridor and an airborne tile (real model,
  14 M points). The NVIDIA GPU models place their "fill" crops (for the points
  their regular
  crops miss) one after another, so on very dense data cut into many small
  tiles a few labels near tile edges can still differ; untiled results are
  those of the earlier versions. The Buffer setting is now *Automatic* (0) by
  default; a saved 50 m (the old default) becomes automatic, a larger value is
  used as given, a smaller one is raised to the model's need.
- **Tiling and streaming are one option.** The dock keeps *Tile large files*;
  the *Streaming I/O* checkbox is gone. With it ticked, the plugin reads each
  file's header, compares the memory an in-memory run needs with the memory
  free at that moment, and streams the file from disk when it does not fit;
  the log says so. Unticked, each file is classified in one piece, as asked:
  a file too large for the free memory is refused before it is read, with the
  memory it needs and the advice to tick *Tile large files* (until then it
  failed with an out-of-memory error). In Processing, `TILE_STREAMING` keeps
  working and now means "always stream from disk".
- **Faster inference of the NVIDIA GPU models.** The neighbour search that builds each crop is
  bounded by the crop radius: the same points are selected (identical for 600
  crops of real street data), 16 % faster on dense street data, and the search
  is about 10 times faster in sparse areas.
- Streaming writes its temporary tile files in a work folder inside the output
  folder (removed at the end) instead of the system temporary folder, which is
  usually on C: and often the fullest drive. It checks the free space of that
  drive before it starts and refuses with the amount needed when it cannot
  hold the files.

### Also in 1.3.3 (package rebuilt on 2026-10-29 after an independent review)
- **Memory planning per engine.** The block grouping of the Airborne standard
  engine is computed
  per chunk of points (512 to 192 bytes per point, labels unchanged), and the
  plan uses each engine's own figure. It also counts the second copy of the
  point records when the output needs a LAS 1.4 format upgrade or a new
  field, and on Windows the commit limit as well as the free RAM.
- Streaming freed a tile only after the next one had been read and
  classified; each tile is now released first.
- **Dense tiles.** A tile that the file-wide count grid could not split (a very
  large extent, or a few stray points far away) is planned again on a fine
  grid of its own points. A tile that still exceeds the memory budget is
  reported with the memory it needs, also when no other tile was split and in
  the in-memory tiled path.
- **Streaming checks.** Header bounds that do not contain every point no longer
  make the run fail after the inference: the file is partitioned again with
  the true bounds. The free space is checked for the output file too, again
  after dense tiles are split and before the output is written. An input file
  that changed during the run (another program still writing it) is refused
  instead of receiving labels computed for other points.
- A cancelled in-memory run no longer publishes the output it was writing.
- **One classification at a time** per QGIS session: a dock run and a
  Processing run started together now run one after the other (they share
  the GPU memory, its allocator setting and the RAM the plan counts on).
  Closing the dock during a run no longer mixes that run's last messages into
  the next run's log.
- Processing: `TILE_STREAMING` now streams with `TILE_ENABLED` off as well.
- Units: a CRS unit factor of zero, a negative one or one that is not a number
  is ignored (the unit's name or the units override decides), and a kilometre
  unit given without a factor is read as kilometres.
- **Forced input units are no longer remembered and never silent.** A unit
  forced in the dock (Advanced parameters > Input units) applied to every
  later file, also after a restart, so a file in feet could be read as metres
  without notice. The choice now returns to auto-detect when QGIS starts, a
  note next to Run shows while a unit is forced, and every file whose CRS
  states another unit is reported in the log and in a message after the run
  (in Processing, as a warning for that file).
- GPU allocator: PyTorch's own variables (`PYTORCH_ALLOC_CONF`, and the older
  `PYTORCH_CUDA_ALLOC_CONF`) are applied as set, also after a mode forced
  earlier in the same session.
- **Setup.** Blackwell datacenter GPUs (compute capability 10: B200, GB200,
  GB300) get the CUDA 12.8 PyTorch they need. The GPU check after the
  installation says when the installed PyTorch has no code for the GPU
  instead of advising a driver update. The environments of other Python
  versions (a second QGIS install) are kept, each Python version gets its own
  portable Python, and stale environments are removed only after a successful
  installation. The portable Python and uv archives are checked against their
  published SHA-256 before use, a uv that does not run is downloaded again,
  and detecting the GPU or checking the portable Python no longer blocks the
  QGIS window. Repair dependencies retries a failed spconv installation (RTX
  50 series) by adding only spconv. "Permission denied" is no longer reported
  as an antivirus block.

## [1.3.2] - 2026-10-23

### Fixed
- **"CUDA driver error" at the first GPU allocation** (`backbone.to(device)`),
  then `!handles_.at(i) INTERNAL ASSERT FAILED ... CUDACachingAllocator.cpp`
  on the next run (GitHub issue 8: Windows 11, two RTX A6000, driver 596.72),
  and `CUDA driver error: operation not supported` on shared NVIDIA vGPU
  profiles (an A10-8Q on a cloud desktop). Since 1.1.0 the plugin forced
  PyTorch's expandable-segments allocator (`PYTORCH_CUDA_ALLOC_CONF`), which
  maps memory through CUDA's virtual memory management API; fractional vGPU
  profiles do not provide it and some Windows drivers refuse the mapping
  calls. The plugin now asks the driver
  (`CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`), confirms with a
  1 MB probe allocation when an NVIDIA GPU model loads, and keeps PyTorch's
  standard
  allocator where expandable segments cannot work; the log says which
  allocator serves the run. Where they work, nothing changes. A PyTorch build
  without expandable segments on the platform (torch 2.11 on Windows) is
  reported as the standard allocator instead of a mode it silently ignores.
- **Mobile mapping and Railway classifiers on RTX 50 series GPUs** (GitHub
  issue 9: the NVIDIA GPU models could not import spconv, RTX 5060). These
  GPUs need
  the CUDA 12.8 PyTorch, and `spconv` publishes no CUDA 12.8 build, so Setup
  skipped it and the model status wrongly advised Repair dependencies. Setup
  now installs `spconv`'s CUDA 12.6 build next to the CUDA 12.8 PyTorch (it
  links the CUDA 12 runtime PyTorch ships); the NVIDIA driver compiles its
  kernels for the GPU the first time an NVIDIA GPU model runs, which the plugin
  does when the model loads, with a log message (10 to 30 s, cached by the
  driver afterwards). An environment set up by an earlier release on such a
  GPU is completed in place: the Setup dock offers *Add missing packages* and
  keeps PyTorch and the other packages. If that build cannot be installed or
  imported, Setup still completes, the model status says why, and the
  Airborne classifier runs its standard engine.
- The spconv import failure message names the actual cause on RTX 50 series
  instead of a generic Repair advice.

### Added
- **GPU memory allocator** choice in *Advanced parameters*: *Automatic*
  (default: the driver test above), *Expandable segments* or *Standard
  allocator*, for users whose driver passes the probe but fails later.
  Applies to the dock and to Processing; scripts can set
  `AERIAL_LIDAR_CLASSIFIER_CUDA_ALLOCATOR`. A user's own
  `PYTORCH_CUDA_ALLOC_CONF` is respected in automatic mode.

## [1.3.1] - 2026-10-19

### Fixed
- **Setup failed on the Flathub QGIS** (QGIS 4.2 on Python 3.13 with its own
  NumPy 1.26.4) with "Failed to install torchvision: No solution found when
  resolving dependencies". Since 1.2.1 Setup pinned the plugin environment to
  QGIS's NumPy 1.x, and NumPy 1.x has no wheel for Python 3.13. When that
  exact NumPy cannot be installed, Setup now resolves SciPy, laspy, lazrs and
  numpy_indexed against QGIS's NumPy (with a metadata-only stand-in, never
  installed) and pins those versions, for example SciPy 1.17.1 for NumPy
  1.26.4. QGIS keeps importing its own NumPy. Where the exact NumPy has a
  wheel, the 1.2.1 behaviour is unchanged.
- **NVIDIA GPU not detected inside the Flathub QGIS.** The sandbox has the GPU
  and the NVIDIA driver libraries but not the nvidia-smi program. Detection now
  falls back to the driver's NVML library (`libnvidia-ml.so.1`, `nvml.dll`)
  when nvidia-smi is missing, fails or times out. nvidia-smi gets 20 s instead
  of 5 s, enough for a laptop GPU to wake up, and is also looked for in
  `/usr/bin` and `/usr/local/bin` when QGIS's PATH is reduced.
- A failed CUDA test inside a Flatpak explains the Flatpak steps (matching
  NVIDIA Flatpak driver, CUDA device node) instead of "update the driver".

### Changed
- On RTX 50 series GPUs, Setup says that the Airborne classifier runs its
  standard engine on the GPU and that the NVIDIA GPU models (Mobile mapping,
  Railway) need
  spconv, which has no CUDA 12.8 build yet.
- The model status no longer asks for a Repair when the environment's NumPy 2
  was chosen on purpose for QGIS's NumPy 1.x.

## [1.3.0] - 2026-10-12

### Added
- **Railway classifier**, with the **Railway model**, for railway
  corridor point clouds. Seven classes: ground (with track bed, ballast,
  sleepers and platforms), rail, pole (catenary masts, portals and their
  supports, utility poles), wire (contact and messenger wires, droppers,
  feeders, power and telecom lines), vegetation, fence (fences, noise
  barriers, guardrails) and other. Geometry only (XYZ),
  NVIDIA CUDA, the same reduced crop budgets as
  mobile mapping on smaller GPUs. The fp16 weights (172 MB) download
  automatically during Setup or on first use and are SHA-256 verified.
  They are licensed CC BY-NC-SA 4.0 and provided as is.
- Default railway codes follow ASPRS LAS 1.4 where a class exists: ground 2,
  rail 10 (*Rail*), pole 15 (*Transmission Tower*), wire 14 (*Wire,
  Conductor*), vegetation 5, other 1. Fences have no ASPRS code and get 64,
  the first user-definable code. Every code is editable and saved, as for
  mobile mapping; Processing takes `OUTPUT_CODES_JSON` keyed 1 to 7.
- The output-code editor shows the ASPRS meaning of each code as it is
  typed (standard class, reserved, or user-definable).
- Copyright notice for the Airborne (NVIDIA GPU engine), Mobile mapping and
  Railway
  weights (© 2026 Abderrazzaq Kharroubi, GeoScITY Lab, University of Liège) in About, the README, the notices and the model cards.

### Changed
- The dock and Processing offer three **classifiers** instead of models:
  *Airborne*, *Mobile mapping* and *Railway*. The standard engine is no longer
  a separate choice: the Airborne classifier runs its NVIDIA GPU engine where
  it can (NVIDIA CUDA GPU, *Use GPU* ticked, `spconv` loaded) and its standard
  engine otherwise (CPU, Apple Silicon, GPUs without `spconv`). The status line,
  its tooltip and the log say which engine runs and why. Mobile mapping and
  Railway are never replaced by an airborne model.
- Processing: new algorithm *Classify LiDAR point cloud*
  (`aeriallidar:classify_point_cloud`) with a `CLASSIFIER` parameter
  (0 Airborne, 1 Mobile mapping, 2 Railway). The algorithm of 1.0 to 1.2,
  `aeriallidar:classify_lidar`, keeps its `MODEL` parameter and runs exactly
  the model it names (0 Airborne (NVIDIA GPU engine), 1 Airborne (standard
  engine), 2 Mobile mapping model, now 3 Railway model); it is hidden from the Toolbox, and saved
  models, scripts and `qgis_process` calls keep their results, also after a
  model step is edited. Out-of-range values, also computed by expressions,
  stop the run instead of selecting another model.
- Error messages of the NVIDIA GPU models suggest the Airborne standard engine
  only for airborne data.
- The dock's saved choice moves from the model to the classifier; the model
  saved by 1.1 or 1.2 selects its classifier once.
- The one-click "Use <other model>" button is gone: the Airborne classifier
  now switches engine by itself, and the other classifiers keep their
  acquisition type.
- The Setup panel states the real size of the weights download (about
  20 MB, or about 530 MB with an NVIDIA GPU).

## [1.2.1] - 2026-10-10

### Fixed
- QGIS builds that ship NumPy 1.x: the NVIDIA GPU models (airborne and
  mobile mapping) could not load, with a message that scipy.spatial
  cannot be imported ("AttributeError: module 'numpy' has no attribute
  'long'"). The plugin's packages run inside QGIS's Python, where QGIS's
  own NumPy is loaded first, and Setup had installed the newest SciPy,
  which needs NumPy 2. On those builds Setup now pins the plugin
  environment to QGIS's exact NumPy version, so SciPy and the other
  compiled packages are chosen to match it. QGIS builds with NumPy 2
  (QGIS 3.44, QGIS 4) install exactly as before.
- For installs made before this fix on such builds, the model status
  now says so and gives the steps: restart QGIS, then *Plugins > LiDAR AI
  Classifier > Repair dependencies* before opening the classifier.

## [1.2.0] - 2026-10-03

### Added
- **Mobile mapping model**: a separate model for mobile
  mapping point clouds. Nine classes: ground, low
  vegetation, high vegetation, building, pole-like, vehicle,
  fence/barrier, wire, unknown. Geometry only (XYZ),
  NVIDIA CUDA. The fp16 weights (172 MB)
  download automatically on first use or during Setup and are SHA-256
  verified, like those of the Airborne NVIDIA GPU engine.
- Editable output codes for the mobile mapping classes (*MMS classes:
  Edit output codes...*), saved per model, with *Reset to model
  defaults*. Defaults: ground 2, low vegetation 3, high vegetation 5,
  building 6, pole-like 64, vehicle 65, fence/barrier 66, wire 14,
  unknown 1 (64-66 are user-defined LAS codes). Repeated codes merge
  classes. Processing: optional `OUTPUT_CODES_JSON`, e.g.
  `{"5": 20, "6": 21}`; invalid values stop the run before inference.
- Smaller GPUs get a reduced crop budget for the mobile mapping model
  (smaller crops under 16 GB, smaller again with 8 GB or less),
  logged when used.
- Outputs that keep extra attributes of the input get a COPC viewing copy
  (`<name>.<id>.qgis-view.copc.laz`, built with QGIS's Untwine) when
  results are loaded, because some QGIS PDAL builds refuse LAS 1.4 files
  with extra bytes. The classified LAS/LAZ is not modified and remains the
  Processing `OUTPUT_FILE`.

### Changed
- The visible plugin name is now **LiDAR AI Classifier**. The package
  folder (`Aerial_LiDAR_Classifier`), saved settings, model cache and the
  Processing algorithm ID (`aeriallidar:classify_lidar`) are unchanged.
- The existing models are labelled *Airborne*. Processing `MODEL` indexes
  are unchanged: 0 Airborne (NVIDIA GPU engine), 1 Airborne (standard engine),
  2 Mobile mapping model (new).
- Mobile mapping writes only to the standard `classification` field; the
  effective mapping is recorded in the `AerialLiDAR` VLR. Codes above 31
  upgrade legacy point formats to LAS 1.4 without adding an extra
  dimension (the legacy scan angle is converted to the LAS 1.4 angle, at
  most 0.003 degrees of rounding).
- Loaded layers are styled in 2D (mobile mapping) and 3D with the codes
  actually written, including user-defined and merged codes.
- A saved model choice is kept when it cannot run on the computer; the dock
  explains what is missing instead of switching models silently.
- GPU dependency checks are retried after *Repair dependencies*
  instead of being cached for the whole session, and name the package that
  failed to import. A detected GPU with *Use GPU* switched off, and a
  CPU-only PyTorch, now have their own messages.

### Fixed
- QGIS 4: the 3D renderer of loaded layers could not be created (the 3D
  symbol classes cannot be instantiated from Python there); it is now
  derived from the 2D renderer, on QGIS 3 and 4.
- Processing (`qgis_process`) could crash on exit after a first-use model
  download: delayed progress callbacks now stop before the Processing
  feedback is released.
- An RTX 5000 Ada could be taken for an RTX 50 (Blackwell) card when the
  compute capability was unknown, which selected the cu128 index.
- Closing the panel during a run left *Run* disabled until QGIS restarted;
  cancelling after some files were written now says they are kept.
- Model status messages no longer ask to tick a greyed-out *Use GPU* box:
  a CPU-only PyTorch, a GPU PyTorch that sees no GPU, a PyTorch that fails
  to load and macOS each get their own advice.
- Viewing copies of earlier runs are deleted once no layer uses them, and
  folder scans no longer pick them up as inputs. A loaded viewing copy keeps
  the classified file's name in the Layers panel.
- The weights download progress uses the same MB as the model status, and
  the Windows DLL folders are registered (and logged) once per session.

## [1.1.2] - 2026-09-27

### Changed
- Stable release: the plugin is no longer marked experimental.
- The dependency installer starts its helper programs (the portable
  Python, uv and nvidia-smi) through Qt's `QProcess` instead of the
  `subprocess` module. Arguments are passed as a list, as before; no
  shell is involved.
- Errors that are safe to ignore (closing files, disconnecting signals,
  freeing GPU memory) are logged at debug level instead of being
  silently dropped, and internal consistency checks raise explicit
  errors instead of using `assert`.
- The plugins.qgis.org security scan now passes with no configuration
  file: the `.bandit` file is removed, and `build_zip.py` refuses to
  build when Bandit reports any finding.
- Cancel during the dependency setup, and the time limits on helper
  programs, stop the running program at once on Windows.

1.1.1 was uploaded but replaced by 1.1.2 before approval; it waited
10 s before stopping a helper program on Windows.

## [1.1.0] - 2026-09-25

### Added
- **Airborne (NVIDIA GPU engine)**, a second model and the new default on
  NVIDIA GPUs. Eight
  classes: ground, vegetation, cars, trucks, power lines, fences,
  poles, buildings. Weights are downloaded as float16 (172 MB,
  SHA-256 verified) and run in float32.
- Model selector in the dock and a `MODEL` parameter in the Processing
  algorithm. Weights download automatically: Setup fetches the weights
  of every model that can run on the machine, and the first run of a
  model (dock, Processing or `qgis_process`) fetches whatever is still
  missing, with progress and cancel. There is no download step for the
  user; "import a weights file" stays for offline machines. A model
  that cannot run on the current device says why and offers a one-click
  switch to one that can.
- Model registry (`core/registry.py`): weights, hash, configuration,
  class mapping, supported devices and licence of every model in one
  place; backends (`core/backends/`) share one load/predict contract,
  so the network is loaded once per run instead of once per tile.
- Installer: `scipy` always, `spconv-<cuXXX>` on CUDA installs (the
  library the NVIDIA GPU engine needs; the plugin runs that engine with
  CUDA only, and the standard engine stays the model elsewhere).
  Missing required spconv now fails setup. The model panel also checks
  native imports before enabling the NVIDIA GPU engine. cu126 is now preferred
  over cu128
  on non-Blackwell GPUs. The cu128 installer path does not install spconv;
  the availability of the NVIDIA GPU engine is reported by the model panel's
  dependency checks.
- QGIS 4 support (`qgisMaximumVersion=4.99`), tested on QGIS 4.2.2
  (Qt 6.11, PyQt 6.11, Python 3.12) and 3.44.10 LTR (Qt 5.15).
- New icon: a 7 x 7 grid of points coloured by class (brown ground, a
  green tree, a red building) in the plugin's ASPRS colours: a
  classified point cloud, nothing else. It reads as three coloured
  masses at 16 px on light and dark themes and as points from 48 px up.
  SVG master and PNG exports in `assets/`, generated by
  `generate_logo.py` (repository root, outside the plugin).

### Dock and setup
- Model strip on two rows so model names are no longer clipped: the
  model and the import icon, then a coloured status (ready, weights
  download on first run, needs an NVIDIA GPU, GPU dependencies
  missing) with a one-click "Use <other model>" when the selected model
  cannot run. On a GPU without spconv support (RTX 50) the dock opens
  on the standard engine.
- A hint under the progress bar says what is still missing before Run
  (files, output folder, a model that runs here), or what Run will do.
- Run cannot be started twice while a run is in progress.
- A finished run reports its elapsed time; the QGIS message bar offers
  "Open folder" (and the course link unless it was hidden).
- Setup states which models the machine will get, downloads the
  weights, and after a failed GPU installation offers "Install the CPU
  version instead" (never chosen silently). The "torch already loaded"
  guard only blocks when the plugin's own torch is loaded.
- The provenance VLR of a re-classified file replaces the previous one
  of the same field instead of stacking.
- The Processing provider failing to register no longer prevents the
  dock from loading.
- QGIS 4 first-run setup: QGIS 4's launcher sets `PYTHONEXECUTABLE`,
  which leaked into `python -m venv` and uv, so every package landed in
  the portable Python instead of the plugin's environment and QGIS could
  not import them. The installer's subprocesses no longer inherit it, and
  Setup refuses to report "ready" unless the packages are inside the
  environment QGIS loads from.
- The release ZIP keeps the published package folder
  `Aerial_LiDAR_Classifier` (`build_zip.py` at the repository root,
  deterministic, SHA-256 sidecar).

### Release hardening
- Atomic LAS/LAZ publication; reject batch source/output aliases and duplicate outputs.
- Preserve raw scaled extra bytes (including uint64) and EVLRs in streaming and custom-label paths.
- Reject truncated inputs, incomplete predictions and protected/incompatible label fields.
- Custom fields retain raw model IDs; outputs include model provenance.
- Resolve vertical GeoTIFF CRS units and refuse geographic coordinates even with linear overrides.
- Register Processing in headless QGIS; retain RGB/legacy scan angles on required format upgrades.
- Wheel-only dependency installation, permanent TLS verification, explicit CPU mode and no silent CUDA fallback.
- Validate Python runtimes before promotion; safely accept internal archive links on older Python.
- Verify cached, migrated and loaded weights; failed promotions retain previous weights.
- Reach the floor of the out-of-memory crop retry. A zero tile buffer remains zero.
- Cooperatively cancel installers.
- Add Repair dependencies, accurate model dependency gating and reproducible ZIP packaging.
- Document third-party licences and model-weight permissions.
- Add optional Maven cohort invitations in the panel, About and plugin menu, with dismissible panel placement and fixed campaign tags.

### Fixed
- The installer applied the torch version cap number to torchvision as
  well (`torchvision<2.13`, which never binds since torchvision is 0.x),
  so uv took the newest torchvision on the index and, with `--upgrade`,
  replaced torch by the version that torchvision pins. On the cu126
  index this silently gave torch 2.14.0+cu126 instead of the capped
  2.12.x (a working CUDA build, verified with both models); on the
  older indexes the pair stayed correct. torch is now pinned by a
  constraints file the moment it is installed; torchvision resolves under that pin.

### Changed
- Existing environments are rebuilt once on first use (install schema
  4), which also moves them from cu128 to cu126 where relevant.
- The cu126 torch cap is raised to `<2.15` (torch 2.14.0+cu126 verified
  with spconv 2.3.8 and both models).
- Tile size and buffer are in metres in every UI (the plugin converts
  the file's unit, see 1.0.3).
- The `Qgis.MessageLevel` and other QGIS enums are used in their scoped
  form throughout.

### Compatibility
- The peak GPU memory of the Airborne NVIDIA GPU engine is about 4.5 GB with
  the validated
  crops; cards under 8 GB automatically use
  smaller crops, and an out-of-memory crop halves the crop
  size and retries instead of aborting the run.
- Throughput on an RTX 3090: about 60 000 points/s (Airborne NVIDIA GPU
  engine) and 110 000 points/s (Airborne standard engine).

## [1.0.3] - 2026-09-25

### Fixed
- **The plugin could not open on QGIS builds with Python 3.9 to 3.11**
  (Ubuntu 22.04, Debian 12, the official macOS 3.34 package):
  `SyntaxError: unterminated string literal (detected at line 140)` in
  `utils/venv_manager.py` as soon as the toolbar button was clicked.
  Four files used a line break inside the braces of an f-string, which
  only Python 3.12 accepts. Every file now compiles on Python 3.9 and
  later, and `tests/test_syntax_compat.py` guards it. (GitHub #3)
- **Feet were fed to the model as if they were metres.** Most US LiDAR
  is delivered in US survey feet; unconverted, every distance is 3.28x
  too small for the model, buildings come out as Wire-Conductor and
  Transmission Tower, and the run is about 13x slower because the model
  sees 10x more voxel blocks. The plugin now reads the linear unit from
  the LAS CRS (WKT record or GeoTIFF keys), converts XY and Z to metres
  for the model only (the output keeps the original coordinates), logs
  what it found, and offers a manual override: dock `Advanced
  parameters > Input units`, Processing parameter `UNITS`. Geographic
  (degree) inputs are refused with a clear message. Measured on a real
  300 x 300 m subset: 62 % of points agreed with the metric run before,
  99.3 % after. (GitHub #5, #2)
- **Flat tiles were classified almost entirely as Building.** In
  `sliding_blocks_point_indices` the block grid collapsed to zero
  blocks on any axis whose extent was under 10 % of the block size
  (5.12 m for the Z block), so a tile with less than 5.12 m of relief
  (farmland, water, polders, or a single flat tile in tiled or
  streaming mode) ended up in one bogus block and about 99.5 % of its
  points kept the fill value 7 = Building. The grid now always has at
  least one block per axis, and points that never receive a
  prediction are reported as ASPRS 0 with a warning instead of
  silently becoming Building. Regression test:
  `tests/test_block_partition.py`.
- **Fresh installs ended up with a CPU-only torch.** The second install
  phase ran `uv pip install --upgrade` without the CUDA index; `timm`
  depends on torch, so uv replaced the `+cuXXX` wheels with PyPI's
  latest torch (CPU-only on Windows) as soon as PyPI moved past the
  version the CUDA index offered. The phase no longer upgrades and pins
  the torch build installed by the CUDA phase through a constraints
  file.
- **Certificate verification was disabled for the package hosts on
  every install** (`--allow-insecure-host` on the first attempt).
  Verification is now on; only after a TLS failure is the install
  retried once with it off for pypi.org, files.pythonhosted.org and
  download.pytorch.org, with a warning in the log.
- **A failed CUDA cascade could leave the venv without torch** while
  the install marker said "ready". The marker is now written only after
  verification, torch is put back from the preferred index when a
  cascade step fails, and the marker records the installed torch build
  and CUDA index.
- **Apple Silicon:** the dock offered "Use GPU (Apple MPS)" and then
  crashed with `Torch not compiled with CUDA enabled`. The compute
  device (`cuda`, `mps`, `cpu`) is now passed end to end, the
  Processing algorithm gains a "GPU (Apple MPS)" option, and a torch
  build without 3D convolutions on MPS stops with a readable message.
- **Processing algorithm:** the result layer was added to the project
  from the worker thread (a known way to crash QGIS). Processing now
  loads it on completion and the 3D renderer is attached in the main
  thread. The classified file is exposed as the `OUTPUT_FILE` output so
  the Graphical Modeler can chain it.
- The About dialog and the Processing provider reported version 1.0.1
  for the 1.0.2 release; the version is now read from `metadata.txt`.
- Auto tile size: corridor-shaped extents got tiles with up to 2.5x the
  target point count; tiles are now sized from the area. A sliver tile
  at the far edge (a full inference pass for a handful of points) no
  longer occurs.
- A missing or unreadable model configuration skipped the file silently
  and the run reported "Complete"; it now stops with the reason.
- Streaming mode keeps 1 byte per point for the predictions instead of
  4 (a 2 G-point file: 2 GB instead of 8 GB of RAM).
- The tiled merge log said "filled via nearest tile prediction" while
  it wrote 0; it now says what happens and counts the points.

### Changed
- Dock: new **Input units** selector under Advanced parameters
  (auto-detect, metres, international feet, US survey feet).
- Processing: new `UNITS` parameter and `OUTPUT_FILE` output.
- `tests/` (not shipped in the zip): block partition, tile grid, unit
  detection, Python 3.9 syntax compatibility and a model smoke test.

## [1.0.2] - 2026-05-19

### Fixed
- **Linux first-install crashed at the venv pre-flight check** with
  `error while loading shared libraries: libpython3.12.so.1.0:
  cannot open shared object file` on every distro using
  python-build-standalone (i.e. all of them). Reported by
  @giswqs / qiusheng on Manjaro / QGIS 3.42 / RTX 6000 Ada.
  Reproduced cleanly in WSL Ubuntu by re-running the exact install
  steps.
  - **Root cause**: ``python -m venv --copies`` copies the
    python-build-standalone ``python3`` binary into ``venv/bin/`` but
    does NOT copy the ``libpython3.12.so.1.0`` next to it (venv has
    no notion that python-build-standalone ships libpython as a
    separate file rather than a static linker symbol). After the
    copy, the binary's ``RPATH=$ORIGIN/../lib`` resolves to the
    empty ``venv/lib/`` and every invocation dies at load time.
  - **Fix**: ``--copies`` was originally added to dodge Windows AV
    quarantine of the small "redirector launcher" the default
    symlink mode produces. It is now applied **only on Windows**.
    Linux and macOS use the symlink default, which points
    ``venv/bin/python3`` back at the standalone tree so the RPATH
    lookup still finds libpython. End-to-end verified in WSL
    Ubuntu: standalone Python downloads, symlink venv passes
    pre-flight, ``uv pip install numpy`` succeeds inside the venv.

- **"Use GPU" checkbox stayed unchecked across QGIS sessions after a
  fresh install.** The dock's `closeEvent` persisted the checkbox state
  unconditionally, even when `_check_gpu()` had force-disabled and
  force-unchecked the box because the GPU probe failed (torch not yet
  importable on the very first launch, or a transient CUDA wheel /
  driver mismatch during the `cu128 → cu118` cascade). The `False`
  then stuck and left users silently on CPU on every subsequent
  launch, even after the CUDA install eventually succeeded. The
  plugin now only writes the GPU preference back to `QgsSettings`
  when the checkbox is actually enabled (i.e. the user had a real
  choice), and a one-time settings migration resets the stale `False`
  on first launch of >= 1.0.2 so existing v1.0.1 users get GPU
  acceleration back automatically.

- **Streaming I/O no longer silently drops the trailing partial chunk
  on very large LAS files.** v1.0.1 caught the laspy
  `ValueError: buffer size must be a multiple of element size`
  raised at the very last chunk (typical above ~2 GB / point format 6)
  and skipped that chunk to let the pipeline continue. The cost was
  that the streaming output had a few thousand fewer points than the
  input - a silent data loss. The chunk loop now uses
  `LasReader.read_points(n)` directly, so the alignment-mismatch path
  doesn't trigger on well-formed files. If it does trigger (genuine
  laspy edge case), a raw-byte recovery path reads the trailing bytes
  off `point_source.source`, trims to the largest whole-point-record
  slice, and decodes that slice via `PackedPointRecord.from_buffer`.
  The streaming output now has the same point count as the input.

### Changed
- **Trimmed the QGIS Plugin Manager *About* text** down to one short
  paragraph so the rating widget stays visible in the right panel
  without scrolling. Full feature list and installation details
  remain in `README.md` and the project homepage.

## [1.0.1] - 2026-05-15

### Fixed
- **SSL certificate errors when fetching from
  `download.pytorch.org`**. uv was using its bundled webpki roots,
  which do not include CAs that corporate IT installs via Group
  Policy for SSL inspection. The install pipeline now passes
  `--native-tls` so uv uses the OS certificate store (Schannel on
  Windows, Secure Transport on macOS, OpenSSL on Linux). The
  download.pytorch.org host is also added to the
  `--allow-insecure-host` list (uv) and `--trusted-host` list (pip
  fallback path), alongside the existing `pypi.org` and
  `files.pythonhosted.org` entries.
- **Linux first-install failed at `ensurepip`**. python-build-standalone
  Linux tarballs do not ship the bundled pip wheel under
  `Lib/ensurepip/_bundled/`, so the default `python -m venv` call
  exited 127 while bootstrapping pip and the whole install aborted.
  The venv is now created with `--without-pip` since we use `uv` for
  every package install regardless of platform.
- **CUDA wheel selection now cascades** through
  `cu128 → cu126 → cu124 → cu121 → cu118` instead of returning `None`
  the first time a candidate's driver requirement is unmet. NVIDIA
  drivers older than 550 (very common on Ampere-era workstations)
  recover GPU acceleration.
- **Torch version cap per CUDA index**. PyTorch's
  `download.pytorch.org/whl/cuXXX/` indexes also publish `+cpu`
  wheels of newer torch releases as a fallback. With
  `torch>=2.0.0,<3.0.0` and `--index-url cu121`, `uv` was picking the
  latest version (e.g. `torch 2.12.0+cpu`) instead of the latest
  cu121 wheel (e.g. `torch 2.5.1+cu121`). Caps applied: cu118 / cu121
  → `<2.6`, cu124 → `<2.8`.

### Added
- **Install marker** recording the plugin version that built the
  venv. On every dependency check the marker is compared against the
  running plugin version; mismatch (or missing marker) reopens the
  Setup dock with a one-click *Reinstall Dependencies* that wipes the
  stale cache before rebuilding. Users on the broken v1.0.0 venv no
  longer need to manually delete `~/.qgis_aerial_lidar_classifier/`
  when upgrading.
- **Reinstall now wipes first**: the dependency-install worker
  removes the entire cache directory before recreating the venv, so
  the recovery path is deterministic.
- **Auto 3D rendering** on loaded point-cloud layers. The plugin
  attaches a `QgsClassificationPointCloud3DSymbol` to the layer right
  after `addMapLayer`, so opening a 3D Map View renders the points in
  3D coloured by ASPRS class without any manual *Layer Properties*
  setup.

## [1.0.0] - 2026-05-19

### Added
- Initial public release on the QGIS plugin repository.

### Dependency management (rewritten)
- The plugin now installs PyTorch + LiDAR dependencies into an
  **isolated virtual environment** under
  `~/.qgis_aerial_lidar_classifier/venv_pyX.Y/` instead of touching the
  QGIS Python site-packages. This means no conflicts with QGIS itself
  or with other Python-heavy QGIS plugins.
- Setup pipeline: download a portable Python (matching the QGIS minor
  version) from python-build-standalone, download `uv`, create the
  venv, and install the wheels in one go.
- **NVIDIA GPU detection is now compute-capability- and driver-aware**.
  `nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total`
  is parsed and the right CUDA wheel index is picked - including
  `cu128` for Blackwell / RTX 50-series and `cu126` on Windows when
  the driver supports it.
- A minimum-driver table per CUDA toolkit means we now refuse to
  install a wheel the user's driver cannot load, instead of failing
  later at `import torch`.
- Windows DLL search paths are registered automatically on every load.
- macOS Rosetta-on-Apple-Silicon detection warns about emulation.
- Pip / uv errors are pattern-matched (SSL, proxy, network, AV) to
  give the user actionable messages instead of stderr dumps.
- A dependency hash + install-logic version is persisted; bumping
  either forces a clean reinstall on next open. A "Reinstall" button
  in the setup dock lets the user trigger this manually.

### QGIS plugin guidelines compliance
- `metadata.txt` now carries an explicit `license=GPL-3.0-or-later`.
- The model downloader now uses `QgsBlockingNetworkRequest` so the
  user's QGIS proxy + authentication + certificate settings are
  respected (instead of calling `requests` directly).
- The `requests` package was dropped from REQUIRED_PACKAGES.

### Credits
- Semantic segmentation of aerial LiDAR point clouds into 7 ASPRS classes
  using the 3D SegFormer **UrbanFiltering** model from the
  [TreeAIBox](https://github.com/NRCan/TreeAIBox) project
  (Zhouxin Xi, tested by Charumitha Selvaraj, Natural Resources Canada,
  Crown Copyright, distributed under CC BY-NC 4.0).
- Native QGIS-style **dock panel** (right-side, collapsible groups,
  `QgsFileWidget`, `QgsCollapsibleGroupBox`, `QgsMessageBar`) replacing
  the previous floating dialog.
- QGIS **Processing algorithm** + **provider** so the classifier can be
  used from the Processing Toolbox, the Graphical Modeler and the
  `qgis_process` CLI.
- One-click dependency installer for PyTorch (CPU / CUDA 11.8 / CUDA 12.x),
  laspy, lazrs, timm, numpy_indexed and requests.
- Automatic NVIDIA GPU detection (CUDA) with CPU fallback and Apple
  Silicon MPS probing.
- On-demand model download to the QGIS profile cache with atomic file
  writes (no partial files left on disk on failure).
- Translation scaffolding via the standard `i18n/` directory.

### ASPRS compliance
- **Output is now fully ASPRS-compliant by default.** The classification
  is written to the standard LAS `classification` dimension (not an
  extra-byte field).
- The LAS file is automatically promoted to **point record format 6 and
  LAS 1.4** when the assigned ASPRS code exceeds the 5-bit limit of the
  legacy formats (so any code 0-255 can be encoded losslessly).
- A new **"Write to ASPRS-standard 'classification' field (recommended)"**
  toggle in the Output group lets advanced users opt out and write to a
  custom extra-byte field instead.

### Default class mapping
- The classifier always emits the standard ASPRS-1.4 codes:
  Ground (2), Vegetation (5), Building (6), Wires (14), Pole (15).
  Vehicles and Fences are mapped to **ASPRS 1 (Unclassified)** because
  the LAS spec has no dedicated code for them.
- The class mapping is **internal-only**: the dock no longer exposes a
  Class-mapping editor and the matching `class_manager_dialog.py` and
  QgsSettings persistence helpers were removed. The output is always
  ASPRS-compliant by construction, which is the only behaviour anyone
  actually needs in production.

### Output format (simplified)
- No output-format dropdown. The output extension mirrors the input:
  `.las` -> `.las`, anything else (including `.copc.laz`) -> `.laz`.
  COPC inputs are written as plain LAZ (the COPC spatial index is
  not regenerated). The `OUTPUT_FORMAT` parameter and the PDAL
  transcoder were removed.

### Spatial tiling for large files
- New **Performance / Tiling** group in the dock and matching
  `TILE_ENABLED` / `TILE_SIZE_M` / `TILE_BUFFER_M` parameters in the
  Processing algorithm.
- When enabled, the input is split into N x N spatial tiles with a
  configurable buffer halo. Each tile is classified independently,
  predictions for buffer points are discarded, and core predictions
  are merged back. Auto-size targets ~10 M points per tile.

### Preserve existing classes (removed)
- The "Preserve existing classes" workflow has been removed in
  favour of a simpler UX. The output is always overwritten with the
  model's predictions. Users who need partial preservation can run
  the classifier on a custom extra-byte field name and post-merge
  externally.

### Streaming I/O (files larger than RAM)
- New **Streaming I/O** sub-option under tiling (and `TILE_STREAMING`
  parameter in the Processing algorithm). Implements a 4-pass
  algorithm:
    1. Header scan to compute the tile grid.
    2. Stream-read the input via ``laspy.chunk_iterator`` and route
       points into per-tile disk-backed ``.npz`` sidecars.
    3. Per-tile inference loaded from disk; only core (non-buffer)
       predictions are written into a global predictions array
       indexed by the original point order.
    4. Stream-read the input again into a streaming writer that
       constructs each output chunk against the *output* schema,
       copies all common dimensions from the input by name, applies
       preserve-classes overrides, and sets the chosen classification
       field with the predictions slice.
- Memory footprint is roughly *(global predictions = 4 bytes / point) +
  (one tile in RAM) + (one chunk in the writer)*.
- Full feature parity with the in-memory path:
    - Writes to either the standard ASPRS ``classification`` dimension
      **or** a custom extra-byte field (the field is added to the
      output header before writing and populated chunk-by-chunk).
    - Applies the **Preserve existing classes** workflow per chunk
      against any chosen input dimension.
    - **Automatically upgrades the file to LAS 1.4 / point format 6**
      when an assigned ASPRS code exceeds the legacy 5-bit limit, by
      converting the header up-front and re-packing each chunk into
      the new point format on write.

### Fixes
- **COPC writing no longer crashes** with `'list' object has no
  attribute 'write_to'`. The COPC-VLR stripper now mutates the
  existing `laspy.vlrs.vlrlist.VLRList` in place instead of replacing
  it with a plain Python list, preserving the writer's expected API.
- **Auto-load failures are now visible.** When `QgsPointCloudLayer`
  reports an invalid output, the actual PDAL provider error surfaces
  in the panel's message bar (and the log), instead of disappearing
  into a silent warning.

### Result loading
- The **"Load classified files in QGIS after processing"** option in the
  dock now controls a dedicated row in the Output group.
- The same option is exposed as a `LOAD_AS_LAYER` parameter in the
  Processing algorithm so models and the `qgis_process` CLI can opt
  in/out as well.
