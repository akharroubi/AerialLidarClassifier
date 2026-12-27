"""Worker process of the Forest inventory tool.

    python forest_worker.py probe JOB.json
    python forest_worker.py run JOB.json

Runs outside QGIS, in the Python environment of the classifiers (torch,
spconv, numpy, scipy, laspy), started and followed by
processing/forest_algorithm.py. It holds the GPU for the time of one run
and can be ended at any moment: the tree model cannot be stopped from
inside while it computes, a process can.

It does not contain the forest tools: it calls the forest engine installed
by utils/forest_engine.py, as its interface says,

    crs_units.resolve()  ->  forest_tools.run_dense()  ->  forest_tools.write_products()

with the points of the file as they are (never thinned), the ground of the
file (class 2) or, when the file has none, the plugin's own ground filter
(core/ground.py, SMRF).

Everything it says is one JSON object per line on standard output:

    {"progress": 0..1, "stage": text}    {"info": text}    {"warning": text}
    {"phase": "products"}                 from here on the outputs are being written
    {"phase": "written"}                  the outputs are in place; they are being checked
    {"error": text}                       the reason of a failure, for the user
    {"cancelled": true}
    {"result": {...}}                     last line of a successful run or probe

Exit code 0 (done), 1 (error), 2 (cancelled). Cancel: the caller creates
the file named by ``cancel_file``; the engine then stops at its next check
and removes what it had staged. The caller ends the process when that
takes too long (see the algorithm for when that is safe).
"""
import importlib.util
import json
import os
import shutil
import sys
import time
import traceback
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parent
GROUND_WARN_SHARE = 0.01       # the engine's own limit for its ground warning


def emit(**message) -> None:
    sys.stdout.write(json.dumps(message, default=str) + "\n")
    sys.stdout.flush()


def load_module(name: str, path: Path):
    """A module of the plugin loaded from its file, without the plugin's
    package (which needs QGIS)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class WorkerError(Exception):
    """A failure whose message is written for the user."""


class CancelFile:
    """True once the caller has created the cancel file. Looked at each
    time the engine asks (one file check, a few microseconds), so that a
    Cancel is seen at the engine's very next check."""

    def __init__(self, path):
        self.path = str(path or "")
        self.seen = False

    def __call__(self) -> bool:
        if not self.seen and self.path:
            self.seen = os.path.exists(self.path)
        return self.seen


def use_engine(job):
    """Make the installed engine importable; returns (crs_units, forest_tools)."""
    engine = Path(job["engine"])
    os.environ["FOREST_ITS_WEIGHTS"] = str(job["weights"])
    for folder in (engine / "port", engine / "plugin_ready"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    import crs_units
    import forest_tools
    return crs_units, forest_tools


def gpu_state() -> dict:
    """What the environment can run the tree model on."""
    state = {"torch": None, "spconv": importlib.util.find_spec("spconv") is not None,
             "cuda": False, "gpu": "", "gpu_free_gib": None, "gpu_total_gib": None}
    try:
        import torch
    except Exception as exc:
        state["torch_error"] = f"{type(exc).__name__}: {exc}"
        return state
    state["torch"] = str(torch.__version__)
    try:
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            state.update(cuda=True, gpu=str(torch.cuda.get_device_name(0)),
                         gpu_free_gib=round(free / 2 ** 30, 2),
                         gpu_total_gib=round(total / 2 ** 30, 2))
    except Exception as exc:
        state["cuda_error"] = f"{type(exc).__name__}: {exc}"
    return state


def unit_text(crs) -> str:
    name = crs.unit_name or "unit"
    vertical = abs(crs.v_to_m)
    down = ", vertical axis pointing down" if crs.v_to_m < 0 else ""
    if abs(crs.h_to_m - vertical) < 1e-12:
        return f"{name} ({crs.h_to_m:.10g} m{down})"
    return f"{name} (horizontal {crs.h_to_m:.10g} m, vertical {vertical:.10g} m{down})"


class SimpleUnits:
    """Unit name and factors, as unit_text reads them from a CRS."""

    def __init__(self, unit_name, h_to_m, v_to_m):
        self.unit_name, self.h_to_m, self.v_to_m = unit_name, h_to_m, v_to_m


GEOGRAPHIC = (
    "The point cloud is in geographic coordinates (degrees). Stems and heights cannot be "
    "measured in degrees: reproject the file to a projected CRS in metres or feet (Processing "
    "> Point cloud data management > Reproject), then run the tool again.")


def plugin_units(las, wkt, job):
    """The units of the point cloud as the plugin reads them (utils/las_units.py,
    the reader of the classifiers and of the Wood and leaf tool): from the
    header, else from the WKT given for a file without CRS, with the units of
    EPSG codes that QGIS read (job "epsg_units"). It reads what the forest
    engine's own reader misses: a third axis in another unit than XY, the
    Esri spelling of a vertical CRS, a vertical axis pointing down (a negative
    factor), a projected CRS named by its code alone. None when nothing tells
    the units."""
    units_module = load_module("alc_forest_las_units", PLUGIN / "utils" / "las_units.py")
    units_module.use_epsg_units(
        {int(code): tuple(value) for code, value in (job.get("epsg_units") or {}).items()})
    try:
        units = units_module.resolve_units(las.header, None)
    except ValueError:
        units = None
    if (units is None or not units.detected) and wkt:
        units = units_module.units_from_wkt(wkt)
    if units is None or not (units.detected or units.angular):
        return None
    if units.angular:
        raise WorkerError(GEOGRAPHIC)
    return units, units_module.unit_label(units.xy_to_m)


# ---------------------------------------------------------------------------
# probe: the header of the file and the state of the computer, in seconds
# ---------------------------------------------------------------------------
def probe(job) -> dict:
    las_info = load_module("alc_las_info", HERE / "las_info.py")
    memory = load_module("alc_memory", PLUGIN / "core" / "memory.py")
    info = las_info.describe(job["input"])
    crs_units, _tools = use_engine(job)
    import laspy
    result = {"file": info, "crs": None, "crs_error": "", "memory_free_gib": None}
    units_module = load_module("alc_forest_las_units", PLUGIN / "utils" / "las_units.py")
    with laspy.open(str(job["input"])) as reader:
        try:
            crs = crs_units.resolve(reader, None, "", None)
            result["crs"] = dict(crs.record(), wkt=crs.wkt)
        except crs_units.CrsError as exc:
            result["crs_error"] = str(exc)
        # The EPSG codes of a CRS named by GeoTIFF keys (projected and
        # vertical): QGIS reads their units and gives them back in the job.
        keys = units_module._header_geokeys(reader.header)
        result["epsg_codes"] = sorted({int(keys[key]) for key in (3072, 4096)
                                       if keys.get(key) not in (None, 0, 32767)})
    free = memory.available_memory_bytes()
    if free:
        result["memory_free_gib"] = round(free / 2 ** 30, 2)
    result.update(gpu_state())
    return result


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def resolve_crs(crs_units, las, job):
    """The CRS and the factors to metres, with what the user must know."""
    epsg, wkt, units = job.get("epsg"), job.get("wkt") or "", job.get("units")
    # Units set by hand win; otherwise the plugin's reading of the CRS is
    # given to the engine, which then uses the CRS only for its outputs.
    read = None if units else plugin_units(las, wkt, job)
    given = units if units else ((read[0].xy_to_m, read[0].z_to_m) if read else None)
    try:
        crs = crs_units.resolve(las, epsg, wkt, given)
    except crs_units.CrsError as exc:
        text = str(exc)
        if "geographic" in text:
            raise WorkerError(GEOGRAPHIC) from exc
        if "cannot tell the units" in text:
            raise WorkerError(
                "The units of the point cloud's CRS could not be read. Choose the units of "
                "the file in 'Units of the point cloud' (advanced parameters) and run "
                "again.") from exc
        raise WorkerError(f"The CRS of the point cloud cannot be used: {text}") from exc
    if read is not None:
        found, label = read
        crs.unit_name = label
        crs.notes = tuple(note for note in crs.notes if not note.startswith("units given")) + (
            f"units read by the plugin from {found.source}",)
        if found.z_down:
            emit(warning=(
                "The vertical axis of the CRS of the point cloud points down (Z is a depth). "
                "The trees are measured with heights pointing up: the heights and diameters of "
                "the tables, the GeoPackage and the report are positive. The height above "
                "ground stored with each point and the rasters (terrain, surface, canopy "
                "height) follow the axis of the file: above the ground they are negative."))
    if units:
        # Forced units are used as given. Say so when the CRS tells otherwise.
        try:
            told = plugin_units(las, wkt, job)
        except WorkerError:
            told = None
        if told is not None and (abs(told[0].xy_to_m - crs.h_to_m) > 1e-9
                                 or abs(told[0].z_to_m - crs.v_to_m) > 1e-9):
            stated = SimpleUnits(told[1], told[0].xy_to_m, told[0].z_to_m)
            emit(warning=(
                f"The units were set by hand ({job.get('units_label') or units}), but the CRS "
                f"of the point cloud says {unit_text(stated)}. The units set by hand are used: "
                "every diameter, height and area is wrong if they are not the units of the "
                "file. Set 'Units of the point cloud' back to 'From the CRS' unless the CRS "
                "of the file is wrong."))
        else:
            emit(info=f"Units set by hand: {job.get('units_label') or units}.")
    elif crs.source == "none":
        emit(warning=(
            "The point cloud has no coordinate reference system: its coordinates are taken "
            "as metres. If they are in feet, every diameter, height and area is wrong: set "
            "'CRS of the point cloud' or 'Units of the point cloud' (advanced parameters) "
            "and run again."))
    elif not crs.metric:
        emit(warning=(
            f"The point cloud is in {unit_text(crs)}. It is measured in metres and every "
            "result is written back in the units of the file: coordinates, rasters and the "
            "height above ground of the points. The tables give diameters in cm and inches "
            "and heights in m and feet."))
    else:
        emit(info=f"Units of the point cloud: {unit_text(crs)}.")
    for note in crs.notes:
        if note.startswith(("no CRS", "units given")):
            continue
        emit(info=f"CRS: {note}.")
    return crs


def find_ground(xyz, las, cancel):
    """(mask, record, source): class 2 when the file has it, else the
    plugin's ground filter."""
    import numpy as np
    class2 = np.asarray(las.classification) == 2
    count = int(class2.sum())
    if count >= 3:
        mask, source = class2, "class 2 of the file"
        emit(info=f"Ground: class 2 of the file ({count:,} points).")
    else:
        emit(warning=(
            "The point cloud has no ground class (class 2): the ground is computed by the "
            "plugin's ground filter (SMRF). Terrain model, tree heights and breast height "
            "follow from it: check the terrain raster of the result, above all on steep "
            "ground or under dense low vegetation."))
        ground = load_module("alc_ground", PLUGIN / "core" / "ground.py")
        emit(progress=0.06, stage="ground filter")
        with ground.watch(cancel_callback=cancel):
            mask = ground.smrf(xyz)[0]
        source = "SMRF of the plugin (no class 2 in the file)"
    share = float(mask.mean()) if len(mask) else 0.0
    if int(mask.sum()) < 3:
        raise WorkerError(
            "No ground was found in the point cloud, so heights above ground cannot be "
            "computed. Classify the ground first (the classifiers of the plugin write "
            "class 2), then run the tool again.")
    if share < GROUND_WARN_SHARE:
        emit(warning=(
            f"Only {100 * share:.2f} % of the points are ground. Check the ground "
            "classification of the file: heights and breast height depend on it."))
    record = {"source": source, "class2_points": count, "ground_points": int(mask.sum()),
              "ground_share": round(share, 5)}
    return mask, record, source


def points_inside(np, ring, x, y, block: int = 2_000_000):
    """True for the points inside the ring (even-odd rule, the rule the engine
    uses for the trees of a plot, with the same arithmetic so that a point and
    a stem at one place get one answer), computed block by block: the engine's
    own function builds one row per point and per side of the ring at once.
    A point on the boundary itself is inside on the west and south sides of
    a ring and outside on the east and north sides."""
    ring = np.asarray(ring, dtype=np.float64)
    xi, yi = ring[:, 0], ring[:, 1]
    xj, yj = np.roll(xi, 1), np.roll(yi, 1)
    run = xj - xi
    rise = np.where(yj == yi, 1e-300, yj - yi)
    answer = np.zeros(len(x), dtype=bool)
    low_x, high_x, low_y, high_y = xi.min(), xi.max(), yi.min(), yi.max()
    for start in range(0, len(x), block):
        px = np.asarray(x[start:start + block], dtype=np.float64)
        py = np.asarray(y[start:start + block], dtype=np.float64)
        near = np.flatnonzero((px >= low_x) & (px <= high_x) & (py >= low_y) & (py <= high_y))
        if not len(near):
            continue
        qx, qy = px[near], py[near]
        crossings = np.zeros(len(near), dtype=np.int32)
        for k in range(len(xi)):
            crossings += (((yi[k] > qy) != (yj[k] > qy))
                          & (qx < run[k] * (qy - yi[k]) / rise[k] + xi[k]))
        answer[start + near] = crossings % 2 == 1
    return answer


def records_not_copied(las) -> dict:
    """What the forest engine does not carry into the result point cloud,
    said as a warning: the waveform data some point formats refer to. Every
    point, every point field and every record of the file (VLR and EVLR) is
    copied since engine 1.5.1. Returns {"evlrs": count of records after the
    points, "crs": False (no CRS record is lost)}."""
    found = {"evlrs": 0, "crs": False}
    try:
        found["evlrs"] = len(list(getattr(las, "evlrs", None) or []))
    except Exception:
        found["evlrs"] = 0
    try:
        names = set(las.point_format.dimension_names)
        waves = "wavepacket_index" in names and bool((las["wavepacket_index"] != 0).any())
    except Exception:
        waves = False
    if waves:
        emit(warning=(
            "The points of this file refer to waveform data. The result point cloud keeps "
            "these references but holds no waveform data: use the input file for the "
            "waveforms."))
    return found


def choose_device(job, points: int) -> str:
    config = load_module("alc_forest_config", PLUGIN / "core" / "forest_config.py")
    wanted = job.get("device") or "auto"
    state = gpu_state()
    if not state["spconv"]:
        raise WorkerError(
            "The plugin's AI environment has no sparse convolution library (spconv), which "
            "the tree model needs. The Setup of the plugin installs it on computers with an "
            "NVIDIA GPU: open a classifier from the toolbar, run its Setup, then run this "
            "tool again.")
    if wanted == "cuda" and not state["cuda"]:
        raise WorkerError(
            "The NVIDIA GPU was asked for, but the plugin's AI environment cannot use one on "
            "this computer. Choose 'Automatic' or 'Processor (CPU)' as the device.")
    device = "cuda" if (wanted in ("auto", "cuda") and state["cuda"]) else "cpu"
    if device == "cpu":
        emit(warning=(
            "The tree model runs on the processor (CPU): much slower than on an NVIDIA GPU, "
            "and its trees are not identical to those of a GPU run."))
        return device
    try:
        import torch
        core = load_module("alc_spconv_kernels", PLUGIN / "core" / "spconv_kernels.py")
        core.use_compiled_kernels(torch, lambda text: emit(info=str(text)))
    except Exception:
        emit(info="The GPU kernels were left to spconv's own choice.")
    millions = points / 1e6
    if points > config.ENGINE_GRID_POINTS:
        emit(warning=(
            f"The point cloud has {millions:.0f} million points. Above "
            f"{config.ENGINE_GRID_POINTS / 1e6:.0f} million the tree model of the engine "
            "works on its working grid (one point per small cell; every input point takes "
            "the tree of its cell). Trees can differ slightly from a run at full detail."))
    else:
        need = millions * config.GPU_GIB_PER_MILLION_POINTS
        free = state.get("gpu_free_gib")
        if free is not None and need > free:
            emit(warning=(
                f"The tree model needs about {need:.1f} GB of GPU memory for {millions:.0f} "
                f"million points; {state['gpu']} has {free:.1f} GB free. The run may stop "
                "for lack of GPU memory: close other programs that use the GPU, or choose "
                "'Processor (CPU)' as the device."))
    emit(info=f"Device: {state['gpu']} ({state.get('gpu_free_gib')} GB free).")
    return device


def run(job) -> dict:
    started = time.perf_counter()
    cancel = CancelFile(job.get("cancel_file"))
    crs_units, forest_tools = use_engine(job)
    import laspy
    import numpy as np
    from tree_dbh import Settings

    config = load_module("alc_forest_config", PLUGIN / "core" / "forest_config.py")
    products = job.get("products")
    products = list(config.PRODUCT_KEYS) if products is None else [str(key) for key in products]
    unknown = sorted(set(products) - set(config.PRODUCT_KEYS))
    if unknown:
        raise WorkerError(f"Unknown product(s) asked for: {', '.join(unknown)}.")
    if not products:
        raise WorkerError("No product is ticked: there is nothing to write.")
    delivered = config.product_files(products)
    layers = config.product_layers(products)

    platform = str(job["platform"])
    source = Path(job["input"])
    emit(progress=0.0, stage="reading the point cloud")
    emit(info=f"Reading {source.name}...")
    safety = load_module("alc_forest_output_safety", PLUGIN / "utils" / "output_safety.py")
    try:
        # A header or a record before the points that does not fit is
        # refused; a record cut after the points (EVLR) is said by name: the
        # points are complete, and the engine copies the record as it is read.
        cut = safety.validate_metadata_layout(source, after_points="report")
    except safety.TruncatedFileError as exc:
        raise WorkerError(f"{exc} Nothing was written.") from exc
    for reason in cut:
        emit(warning=(
            f"{source.name}: {reason}. The file was cut short after its points (a copy or a "
            "download that did not finish?). Every point is read and processed; the cut "
            "record is copied into the result point cloud as it was read. Get a complete copy "
            "of the file if that record matters."))
    try:
        las = laspy.read(str(source))
    except MemoryError:
        raise
    except Exception as exc:
        # A file cut inside a point record, or whose records do not fit its header.
        raise WorkerError(
            f"{source.name} could not be read to its end ({type(exc).__name__}: {exc}). The "
            "file is probably truncated or damaged (cut during a copy or a download?). Get a "
            "complete copy of the file and run again. Nothing was written.") from exc
    points = int(len(las.points))
    declared = int(las.header.point_count)
    if points != declared:
        raise WorkerError(
            f"The header of {source.name} declares {declared:,} points but {points:,} were "
            "read: the file is truncated or damaged.")
    if points == 0:
        raise WorkerError(f"{source.name} holds no point.")
    if cancel():
        raise InterruptedError()
    crs = resolve_crs(crs_units, las, job)
    # The engine writes the result with the header of the input. The records
    # of a COPC file describe the order of its own points, and the writer
    # refuses a header that has them, after all the work.
    load_module("alc_woodleaf_worker", PLUGIN / "tools" / "woodleaf_worker.py").strip_copc(las.header)
    # Nor does it write LAS 1.0, or a text that is not ASCII.
    for note in safety.make_writable(las.header, records_in_ascii=True, texts_in_ascii=True):
        emit(warning=note)
    lost = records_not_copied(las)
    xyz = np.column_stack([las.x * crs.h_to_m, las.y * crs.h_to_m, las.z * crs.v_to_m])
    boundary = job.get("boundary")
    boundary = np.asarray(boundary, float) if boundary else None
    emit(progress=0.05, stage="ground")
    ground, ground_record, ground_source = find_ground(xyz, las, cancel)
    if cancel():
        raise InterruptedError()
    # Only the points inside the plot boundary, when asked: the trees and the
    # stems are looked for among them alone. The ground above is that of the
    # whole file, and every point is written back.
    plot = None
    if job.get("inside_only"):
        if boundary is None:
            raise WorkerError(
                "Only the points inside the plot boundary were asked for, but no plot "
                "boundary reached the worker.")
        plot = points_inside(np, boundary * crs.h_to_m, xyz[:, 0], xyz[:, 1])
        kept = int(plot.sum())
        if kept == 0:
            raise WorkerError(
                "No point of the file is inside the plot boundary. Check that the boundary "
                "and the point cloud are in the same coordinate system.")
        if int((ground & plot).sum()) < 3:
            raise WorkerError(
                "Fewer than 3 ground points are inside the plot boundary: the trees cannot "
                "be measured without ground. Check the boundary and the ground class of "
                "the file.")
        if kept == points:
            emit(info="Every point of the file is inside the plot boundary.")
            plot = None
        else:
            emit(info=(
                f"Only the points inside the plot boundary are processed: {kept:,} of "
                f"{points:,}. The {points - kept:,} others are written back with the tree "
                "number 0."))
            emit(warning=(
                "Trees are cut at the plot boundary: a crown that reaches over it is "
                "measured on the part inside (crown size, and possibly height). The tree "
                "table does not mark these trees."))
    processed = points if plot is None else int(plot.sum())
    device = choose_device(job, processed)
    settings = Settings(dbh_height=float(job.get("dbh_height") or 1.3))
    record = {"ground": ground_record}

    def model_progress(fraction, stage):
        # The engine ends this part with a stage named "done": the run goes on.
        stage = "" if str(stage) == "done" else str(stage)
        emit(progress=round(0.08 + 0.67 * float(fraction), 4), stage=stage)

    def say(text):
        emit(info=str(text))

    emit(info=f"{processed:,} points. Segmenting the trees, then measuring the stems...")
    if plot is None:
        tree_id, score, rows, ground_model = forest_tools.run_dense(
            xyz, ground, platform, device=device, settings=settings, progress=model_progress,
            cancel=cancel, log=say, record=record)
    else:
        from tree_dbh import ground_from_class
        part_id, part_score, rows, _part_ground = forest_tools.run_dense(
            xyz[plot], ground[plot], platform, device=device, settings=settings,
            progress=model_progress, cancel=cancel, log=say, record=record)
        tree_id = np.zeros(points, dtype=np.asarray(part_id).dtype)
        tree_id[plot] = part_id
        score = np.zeros(points, dtype=np.asarray(part_score).dtype)
        score[plot] = part_score
        del part_id, part_score, _part_ground
        # Heights above ground, terrain and surfaces of the results are those
        # of the whole file: the ground model of the whole file.
        ground_model = ground_from_class(xyz, ground)
        record["inside_boundary_only"] = {"points_processed": processed,
                                          "points_outside": points - processed}
    if cancel():
        raise InterruptedError()

    meta = {
        "input": str(source), "platform": platform,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        "points": points, "ground": ground_source, "dbh_height_m": settings.dbh_height,
        "segmentation": "tree model of the forest engine", "stems": "cloud",
        "software": str(job.get("software") or ""),
    }
    emit(phase="products")

    def products_progress(fraction, stage):
        emit(progress=round(0.75 + 0.24 * float(fraction), 4), stage=str(stage))

    # The engine writes every product, in one call, into a folder of its
    # own next to the results (its name starts with .staging_, the name the
    # algorithm clears after a run it had to end). The ticked products are
    # checked there and only then moved into the output folder together.
    folder = Path(job["output_folder"])
    folder.mkdir(parents=True, exist_ok=True)
    private = folder / f".staging_{job['name']}_{uuid.uuid4().hex[:8]}"
    private.mkdir()
    try:
        result = forest_tools.write_products(
            private, job["name"], las, xyz, tree_id, score, rows, ground_model, meta,
            # The units the run measured in (resolve_crs): the engine reads
            # the CRS again for its outputs and must not read other units.
            epsg=job.get("epsg"), crs_wkt=job.get("wkt") or "",
            units=(crs.h_to_m, crs.v_to_m),
            area_ha=job.get("area_ha"), boundary=boundary, progress=products_progress,
            cancel=cancel, log=say, record=record)
        built = {key: Path(path) for key, path in result["files"].items()}
        if cancel():
            raise InterruptedError()
        if layers:
            # Only the GeoPackage layers and the table carry the crown volume.
            add_crown_volume(np, {key: str(path) for key, path in built.items()},
                             result["rows"], xyz, ground_model.hag(xyz))
        if "gpkg" in delivered:
            keep_layers(built["gpkg"], layers)
        # Checked before anything replaces a previous result.
        with laspy.open(str(built["laz"])) as written:
            written_points = int(written.header.point_count)
        if written_points != points:
            raise WorkerError(
                f"The output point cloud holds {written_points:,} points for {points:,} in the "
                "input. This must never happen: nothing was written into the output folder. "
                "Report it on the issue tracker of the plugin.")
        run_record = {}
        try:
            run_record = json.loads(built["run"].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            run_record = {}
        names = {key: built[key].name for key in sorted(delivered)}
        not_written = sorted(key for key in config.PRODUCT_KEYS if key not in products)
        if isinstance(run_record, dict) and run_record:
            run_record["products"] = list(products)
            run_record["products_not_written"] = not_written
            run_record["files"] = {key: str(folder / name) for key, name in names.items()}
            run_record["files_kept"] = files_kept(folder, built["run"].name, names.values())
            part = built["run"].with_name(built["run"].name + ".part")
            part.write_text(json.dumps(run_record, indent=2, default=str), encoding="utf-8")
            os.replace(part, built["run"])
        if cancel():
            raise InterruptedError()
        publish(private, folder, sorted(names.values()), job.get("published_file"))
    finally:
        shutil.rmtree(private, ignore_errors=True)
    emit(phase="written")
    files = {key: str(folder / name) for key, name in names.items()}
    if run_record.get("warning"):
        emit(warning=str(run_record["warning"]))
    summary = {key: value for key, value in result["summary"].items()
               if not isinstance(value, (list, dict))}
    return {
        "files": files, "products": list(products),
        "summary": summary, "points": points, "points_written": written_points,
        "points_processed": processed, "crs_record_lost": bool(lost.get("crs")),
        "trees": int(len(np.unique(tree_id[tree_id > 0]))), "rows": len(result["rows"]),
        "device": device, "ground": ground_record,
        "crs": dict(crs.record(), wkt=crs.wkt),
        "laz_fields": run_record.get("laz_fields", {}),
        "laz_crs": run_record.get("laz_crs", ""),
        "segmentation": {key: value for key, value in (record.get("segmentation") or {}).items()
                         if isinstance(value, (int, float, str, type(None)))},
        "seconds": round(time.perf_counter() - started, 1),
    }


CROWN_VOLUME_FIELDS = ("crown_volume_m3", "crown_volume_ft3")
_FT3_PER_M3 = 1.0 / 0.3048 ** 3


def crown_volumes(np, rows, xyz, hag, res: float = 0.5) -> dict:
    """tree_id -> crown volume in m³: over the cells of the canopy height
    raster (0.5 m, highest height above ground per cell, the grid the engine
    writes) whose centre is inside the tree's crown polygon, the sum of the
    canopy height above the crown base (0 when the tree has none) times the
    cell area. The same as Zonal statistics on the CHM with the crowns layer
    and the expression of the help, in QGIS. Coordinates in metres."""
    x0 = np.floor(xyz[:, 0].min() / res) * res
    y1 = np.ceil(xyz[:, 1].max() / res) * res
    nx = int(np.ceil((xyz[:, 0].max() - x0) / res)) + 1
    ny = int(np.ceil((y1 - xyz[:, 1].min()) / res)) + 1
    col = np.clip(((xyz[:, 0] - x0) / res).astype(np.int64), 0, nx - 1)
    row = np.clip(((y1 - xyz[:, 1]) / res).astype(np.int64), 0, ny - 1)
    chm = np.full(nx * ny, -np.inf)
    np.maximum.at(chm, row * nx + col, hag)
    chm = np.where(np.isfinite(chm), np.maximum(chm, 0.0), 0.0).reshape(ny, nx)
    volumes = {}
    for tree in rows:
        ring = tree.get("crown")
        tree_id = tree.get("tree_id")
        if ring is None or tree_id is None:
            continue
        ring = np.asarray(ring, float)
        if len(ring) < 3:
            continue
        c0 = max(int(np.floor((ring[:, 0].min() - x0) / res)), 0)
        c1 = min(int(np.ceil((ring[:, 0].max() - x0) / res)), nx - 1)
        r0 = max(int(np.floor((y1 - ring[:, 1].max()) / res)), 0)
        r1 = min(int(np.ceil((y1 - ring[:, 1].min()) / res)), ny - 1)
        if c1 < c0 or r1 < r0:
            volumes[int(tree_id)] = 0.0
            continue
        cols, rows_ = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
        cx = x0 + (cols.ravel() + 0.5) * res
        cy = y1 - (rows_.ravel() + 0.5) * res
        inside = points_inside(np, ring, cx, cy)
        base = tree.get("crown_base_m")
        base = float(base) if base is not None else 0.0
        heights = chm[rows_.ravel()[inside], cols.ravel()[inside]]
        volumes[int(tree_id)] = float(np.maximum(heights - base, 0.0).sum() * res * res)
    return volumes


def add_crown_volume(np, files, rows, xyz, hag) -> None:
    """Add the crown volume (m³ and ft³) to the layers trees and crowns of
    the GeoPackage and to the trees table, after the engine wrote them."""
    import csv
    import sqlite3

    volumes = crown_volumes(np, rows, xyz, hag)
    values = {tree_id: (round(v, 1), round(v * _FT3_PER_M3, 0)) for tree_id, v in volumes.items()}
    # Fixed statements (no names put together at run time).
    statements = {
        "trees": ('ALTER TABLE "trees" ADD COLUMN "crown_volume_m3" REAL',
                  'ALTER TABLE "trees" ADD COLUMN "crown_volume_ft3" REAL',
                  'UPDATE "trees" SET "crown_volume_m3" = ?, "crown_volume_ft3" = ? '
                  'WHERE tree_id = ?'),
        "crowns": ('ALTER TABLE "crowns" ADD COLUMN "crown_volume_m3" REAL',
                   'ALTER TABLE "crowns" ADD COLUMN "crown_volume_ft3" REAL',
                   'UPDATE "crowns" SET "crown_volume_m3" = ?, "crown_volume_ft3" = ? '
                   'WHERE tree_id = ?'),
    }
    connection = sqlite3.connect(files["gpkg"])
    try:
        layers = {name for (name,) in connection.execute(
            "SELECT table_name FROM gpkg_contents")}
        for layer, (add_m3, add_ft3, update) in statements.items():
            if layer not in layers:
                continue
            connection.execute(add_m3)
            connection.execute(add_ft3)
            connection.executemany(
                update, [(m3, ft3, tree_id) for tree_id, (m3, ft3) in values.items()])
        connection.commit()
    finally:
        connection.close()
    path = Path(files["csv"])
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        table = list(reader)
    at = fields.index("crown_diameter_m") + 1 if "crown_diameter_m" in fields else len(fields)
    fields[at:at] = list(CROWN_VOLUME_FIELDS)
    for line in table:
        try:
            m3, ft3 = values.get(int(line.get("tree_id") or 0), ("", ""))
        except ValueError:
            m3, ft3 = "", ""
        line[CROWN_VOLUME_FIELDS[0]], line[CROWN_VOLUME_FIELDS[1]] = m3, ft3
    part = path.with_name(path.name + ".part")
    with open(part, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    os.replace(part, path)


# Fixed statements (no names put together at run time).
_DROP_LAYER = {
    "trees": 'DROP TABLE "trees"',
    "stem_circles": 'DROP TABLE "stem_circles"',
    "crowns": 'DROP TABLE "crowns"',
}


def keep_layers(path, layers) -> None:
    """Remove from the GeoPackage the engine wrote (its own tables only, no
    spatial index or extension) the layers that are not in ``layers``."""
    import sqlite3

    connection = sqlite3.connect(str(path))
    try:
        present = {name for (name,) in connection.execute(
            "SELECT table_name FROM gpkg_contents")}
        gone = [name for name in _DROP_LAYER if name in present and name not in layers]
        if not gone:
            return
        for name in gone:
            connection.execute("DELETE FROM gpkg_geometry_columns WHERE table_name = ?", (name,))
            connection.execute("DELETE FROM gpkg_contents WHERE table_name = ?", (name,))
            connection.execute(_DROP_LAYER[name])
        connection.commit()
        connection.execute("VACUUM")
    finally:
        connection.close()


def files_kept(folder: Path, record_name: str, written) -> list:
    """The files of earlier runs of this tool that stay in ``folder`` next to
    those this run writes: the products that are not ticked this time."""
    try:
        record = json.loads((folder / record_name).read_text(encoding="utf-8"))
        names = [Path(str(path)).name for path in record["files"].values()]
        names += [str(name) for name in record.get("files_kept") or []]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []
    return sorted({name for name in names if name not in set(written) and (folder / name).is_file()})


def publish(stage: Path, folder: Path, names, committed=None) -> None:
    """Move the files ``names`` from ``stage`` into ``folder`` together, as
    the engine does: the previous files of these names are first moved into a
    folder .previous_..., and if one of them cannot be moved (open in QGIS or
    another program) everything is put back and PermissionError is raised.
    Files of the folder with other names are left as they are.

    ``committed`` (a path in the caller's private work folder) is written,
    in one step, once every new file is in place and before the previous
    files are deleted: it is how QGIS knows that the new results are in place
    even when this process can no longer tell it. When it cannot be written
    the previous files are put back, as for a file that cannot be replaced."""
    backup = folder / f".previous_{uuid.uuid4().hex[:8]}"
    backup.mkdir()
    moved, placed = [], []
    try:
        for name in names:
            if (folder / name).exists():
                os.replace(folder / name, backup / name)
                moved.append(name)
        for name in names:
            os.replace(stage / name, folder / name)
            placed.append(name)
        if committed:
            part = Path(str(committed) + ".part")
            part.write_text("published", encoding="utf-8")
            os.replace(part, committed)
    except OSError as exc:
        for name in placed:
            try:
                os.replace(folder / name, stage / name)
            except OSError:
                pass
        for name in moved:
            os.replace(backup / name, folder / name)
        shutil.rmtree(backup, ignore_errors=True)
        raise PermissionError(
            f"cannot replace {getattr(exc, 'filename', '') or exc}: close it in QGIS or other "
            "programs and run again") from exc
    shutil.rmtree(backup, ignore_errors=True)


def out_of_gpu_memory(error) -> bool:
    text = f"{type(error).__name__} {error}".lower()
    return "out of memory" in text or "outofmemory" in text


def end_with_parent(interval: float = 2.0) -> None:
    """Linux and macOS: stop when QGIS is gone (its process is replaced as
    our parent). On Windows QGIS holds a job object that ends this process
    and its children (utils/process_job.py)."""
    if sys.platform == "win32":
        return
    import threading
    import time
    parent = os.getppid()

    def watch():
        while True:
            time.sleep(interval)
            if os.getppid() != parent:
                os._exit(3)

    threading.Thread(target=watch, name="end-with-qgis", daemon=True).start()


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv is None or sys.argv[1:] == argv:
        end_with_parent()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            continue
    if len(argv) != 2 or argv[0] not in ("probe", "run"):
        emit(error="Usage: forest_worker.py probe|run JOB.json")
        return 1
    try:
        job = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        emit(result=probe(job) if argv[0] == "probe" else run(job))
        return 0
    except WorkerError as exc:
        emit(error=str(exc))
        return 1
    except InterruptedError:
        emit(cancelled=True)
        return 2
    except PermissionError as exc:
        emit(error=(f"An output file could not be replaced ({exc}). The previous results "
                    "are unchanged."))
        return 1
    except MemoryError:
        emit(error=("The computer ran out of memory during the run. Close other programs, "
                    "or process a smaller part of the point cloud. No output was written."))
        return 1
    except Exception as exc:
        if type(exc).__name__ == "Cancelled":
            emit(cancelled=True)
            return 2
        sys.stderr.write(traceback.format_exc())
        sys.stderr.flush()
        if out_of_gpu_memory(exc):
            emit(error=("The GPU ran out of memory during the run. Close other programs that "
                        "use the GPU, or choose 'Processor (CPU)' as the device, and run "
                        "again. No output was written."))
        elif type(exc).__name__ in ("WeightsError", "WeightsNotFound"):
            emit(error=("The files of the tree model are not the ones the engine expects "
                        f"({exc}). Run the tool again: it installs them again."))
        else:
            emit(error=f"The forest engine stopped: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
