"""Worker process of the Wood and leaf separation tool.

    python -B woodleaf_worker.py probe JOB.json
    python -B woodleaf_worker.py run JOB.json

Runs outside QGIS, in the Python environment of the classifiers (torch,
spconv, numpy, laspy), started and followed by
processing/woodleaf_algorithm.py. It holds the GPU for the time of one run
and can be ended at any moment: the network cannot be stopped from inside
while it computes, a process can.

The run reads the whole file, gives every point the class ground, wood or
leaf (core/woodleaf.py), and writes a copy of the file with every point and
every field, the classes in the classification field (codes of
core/woodleaf_config.py) and the classification of the input in a field of
its own. The copy is written under a temporary name next to the output and
takes the output's name only once it is complete and holds as many points
as the input.

Everything it says is one JSON object per line on standard output:

    {"progress": 0..1, "stage": text}    {"info": text}    {"warning": text}
    {"coarse": metres}                    the point spacing is too coarse for the model
    {"phase": "writing"}                  from here on the output is being written
    {"error": text}                       the reason of a failure, for the user
    {"cancelled": true}
    {"result": {...}}                     last line of a successful run or probe

Exit code 0 (done), 1 (error), 2 (cancelled). Cancel: the caller creates
the file named by ``cancel_file``; the worker stops at its next check and
removes what it had written. The caller may also end the process: the
output then keeps its previous content, and the temporary file is removed
by the caller.
"""
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parent


def emit(**message) -> None:
    sys.stdout.write(json.dumps(message, default=str) + "\n")
    sys.stdout.flush()


def load_module(name: str, path: Path):
    """A module of the plugin loaded from its file, without the plugin's
    package (which needs QGIS)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_package(name: str, folder: Path):
    """A package of the plugin (its relative imports work) under ``name``."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, str(folder / "__init__.py"), submodule_search_locations=[str(folder)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class WorkerError(Exception):
    """A failure whose message is written for the user."""


class CancelFile:
    """True once the caller has created the cancel file."""

    def __init__(self, path):
        self.path = str(path or "")
        self.seen = False

    def __call__(self) -> bool:
        if not self.seen and self.path:
            self.seen = os.path.exists(self.path)
        return self.seen


def gpu_state() -> dict:
    """What the environment can run the network on."""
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


def probe(job) -> dict:
    las_info = load_module("alc_las_info", HERE / "las_info.py")
    memory = load_module("alc_memory", PLUGIN / "core" / "memory.py")
    safety = load_module("alc_output_safety", PLUGIN / "utils" / "output_safety.py")
    # A header or a record before the points that does not fit: refused now.
    safety.validate_metadata_layout(job["input"], after_points="report")
    result = {"file": las_info.describe(job["input"]), "memory_free_gib": None}
    result.update(crs_records(job["input"], safety))
    free = memory.available_memory_bytes()
    if free:
        result["memory_free_gib"] = round(free / 2 ** 30, 2)
    result.update(gpu_state())
    return result


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def choose_device(job) -> str:
    wanted = job.get("device") or "auto"
    state = gpu_state()
    if not state["spconv"]:
        raise WorkerError(
            "The plugin's AI environment has no sparse convolution library (spconv), which "
            "the wood and leaf model needs, also on the processor. The Setup of the plugin "
            "installs it: open a classifier from the toolbar, run its Setup, then run this "
            "tool again.")
    if wanted == "cuda" and not state["cuda"]:
        raise WorkerError(
            "The NVIDIA GPU was asked for, but the plugin's AI environment cannot use one on "
            "this computer. Choose 'Automatic' or 'Processor (CPU)' as the device.")
    device = "cuda" if (wanted in ("auto", "cuda") and state["cuda"]) else "cpu"
    if device == "cpu":
        emit(warning=(
            "The wood and leaf model runs on the processor (CPU): much slower than on an "
            "NVIDIA GPU, and a few points can get another class than in a GPU run."))
        return device
    import torch
    kernels = load_module("alc_spconv_kernels", PLUGIN / "core" / "spconv_kernels.py")
    try:
        kernels.use_compiled_kernels(torch, lambda text: emit(info=str(text)))
    except Exception:
        emit(info="The GPU kernels were left to spconv's own choice.")
    try:
        kernels.pin_fp32_kernel(lambda text: emit(info=str(text)))
    except Exception:
        emit(info="spconv keeps its own choice of convolution kernels.")
    emit(info=f"Device: {state['gpu']} ({state.get('gpu_free_gib')} GB free).")
    return device


def crs_records(path, safety) -> dict:
    """What of the CRS of the file only QGIS can read (this process has
    neither QGIS nor GDAL), for the caller to read and give back in the job:
    "epsg_codes", the EPSG codes of a CRS named by GeoTIFF keys (projected
    and vertical), whose units the caller reads (see resolve_units), and
    "projection", the CRS records of a file in point formats 0 to 5, which
    the caller writes as the WKT of the LAS 1.4 output (see output_cloud)."""
    import laspy
    units_module = load_module("alc_las_units", PLUGIN / "utils" / "las_units.py")
    with laspy.open(str(path)) as reader:
        header = reader.header
        keys = units_module._header_geokeys(header)
        found = {"epsg_codes": sorted({int(keys[key]) for key in (3072, 4096)
                                       if keys.get(key) not in (None, 0, 32767)})}
        if header.point_format.id < 6:
            found["projection"] = safety.projection_payloads(header)
    return found


def resolve_units(las, job):
    units_module = load_module("alc_las_units", PLUGIN / "utils" / "las_units.py")
    # The units of a CRS named by an EPSG code alone, read inside QGIS.
    units_module.use_epsg_units(
        {int(code): tuple(value) for code, value in (job.get("epsg_units") or {}).items()})
    try:
        units = units_module.resolve_units(las.header, job.get("units") or None)
    except ValueError as exc:
        raise WorkerError(
            f"The units of the point cloud could not be read ({exc}). Choose them in "
            "'Units of the point cloud' (advanced parameters) and run again.") from exc
    if units.angular:
        raise WorkerError(
            "The point cloud is in geographic coordinates (degrees). The model needs "
            "distances: reproject the file to a projected CRS in metres or feet (Processing > "
            "Point cloud data management > Reproject), then run the tool again.")
    if not units.detected:
        las_info = load_module("alc_las_info", HERE / "las_info.py")
        wkt, epsg = las_info.crs_of(las.header)
        if wkt or epsg:
            raise WorkerError(
                "The file declares a CRS, but the units of its coordinates cannot be read "
                "from it. Choose the units of the file in 'Units of the point cloud' (advanced "
                "parameters), or write a complete CRS into the file (Processing > Point cloud "
                "data management > Assign projection), then run again. Nothing was written.")
    if units.conflict:
        emit(warning=f"Units of the point cloud: {units.conflict}")
    if not units.detected:
        emit(warning=(
            f"Units of the point cloud: {units.source}. If the coordinates are in feet, set "
            "'Units of the point cloud' (advanced parameters) and run again: in the wrong "
            "units the model sees trees of the wrong size."))
    else:
        emit(info=f"Units of the point cloud: {units.describe()}.")
    return units


def strip_copc(header) -> None:
    """The COPC records of a COPC input do not describe the copy."""
    for name in ("vlrs", "evlrs"):
        container = getattr(header, name, None)
        if not container:
            continue
        kept = [v for v in container if str(getattr(v, "user_id", "")).lower() != "copc"]
        if len(kept) != len(container):
            container.clear()
            container.extend(kept)


def free_name(names, wanted: str) -> str:
    if wanted not in names:
        return wanted
    number = 1
    while f"{wanted}_{number}" in names:
        number += 1
    return f"{wanted}_{number}"


def output_cloud(las, codes, laspy, safety, config):
    """The output: every point and field of ``las``, the codes in the
    classification field, the input's classification in a field of its
    own. Returns (LasData, name of that field)."""
    import numpy as np

    before = np.asarray(las.classification).astype(np.uint8)
    if las.header.point_format.id < 6:
        # Codes above 31 need LAS 1.4 point formats 6 to 10.
        header = safety.upgrade_header_preserving_fields(las.header, laspy)
        note = safety.promotion_crs_note(las.header, header)
        if note:
            emit(info=note)
        points = safety.convert_points_preserving_fields(
            las.points, header.point_format, header.scales, header.offsets, laspy)
        las = laspy.LasData(header, points)
        emit(info=(f"The output is LAS 1.4 with point format {header.point_format.id}: the "
                   "classes of wood and leaf need it. Every field of the input is kept (the "
                   "scan angle also in its original form, field scan_angle_rank)."))
    strip_copc(las.header)
    names = set(las.point_format.dimension_names)
    field = free_name(names, config.INPUT_CLASS_FIELD)
    safety.add_extra_dim_preserving_raw(las, laspy.ExtraBytesParams(
        name=field, type="uint8", description=safety.extra_dim_description(
            config.INPUT_CLASS_DESCRIPTION)))
    las[field] = before
    las.classification = codes
    return las, field


def run(job) -> dict:
    started = time.perf_counter()
    cancel = CancelFile(job.get("cancel_file"))
    import laspy
    import numpy as np

    config = load_module("alc_woodleaf_config", PLUGIN / "core" / "woodleaf_config.py")
    safety = load_module("alc_output_safety", PLUGIN / "utils" / "output_safety.py")
    load_package("alc_backbone", PLUGIN / "core" / "litept")
    woodleaf = load_module("alc_woodleaf", PLUGIN / "core" / "woodleaf.py")

    source = Path(job["input"])
    output = Path(job["output"])
    emit(progress=0.0, stage="reading the point cloud")
    emit(info=f"Reading {source.name}...")
    try:
        # A record after the points that is cut: the points are complete, the
        # run goes on and says so (the same choice as the Forest inventory).
        cut = safety.validate_metadata_layout(source, after_points="report")
        with laspy.open(str(source)) as reader:
            safety.validate_waveform_storage(reader.header)
            las = safety.read_complete(reader, source.name)
        for reason in cut:
            emit(warning=(
                f"{source.name}: {reason}. The file was cut short after its points (a copy or a "
                "download that did not finish?). Every point is read and classified; the cut "
                "record is copied into the output as it was read. Get a complete copy of the "
                "file if that record matters."))
    except safety.TruncatedFileError as exc:
        raise WorkerError(str(exc)) from exc
    except ValueError as exc:
        raise WorkerError(f"{source.name}: {exc}") from exc
    except MemoryError:
        raise
    except Exception as exc:
        raise WorkerError(
            f"{source.name} could not be read to its end ({type(exc).__name__}: {exc}). The "
            "file is probably truncated or damaged. Nothing was written.") from exc
    points = int(len(las.points))
    if points == 0:
        raise WorkerError(f"{source.name} holds no point. Nothing was written.")
    if cancel():
        raise InterruptedError()
    units = resolve_units(las, job)
    if las.header.point_format.id < 6:
        # The CRS of the LAS 1.4 output as WKT, converted by the caller in QGIS.
        reason = safety.use_promoted_wkt(job.get("promoted_crs"))
        try:
            safety.promoted_crs_wkt(las.header)
        except safety.CrsConversionError as exc:
            emit(warning=safety.crs_not_rewritten_message(source.name, reason or exc))
    xyz = units.apply(np.column_stack([las.x, las.y, las.z]))

    emit(progress=0.04, stage="voxels")
    voxels = woodleaf.voxelize(xyz)
    reps = xyz[voxels.first]
    del xyz
    counts = np.bincount(voxels.inverse, minlength=len(voxels.first))
    spacing = woodleaf.typical_spacing(voxels, counts)
    emit(info=(f"{points:,} points, {len(reps):,} cells of {config.GRID_M * 100:.0f} cm "
               f"occupied; typical point spacing on the scanned surfaces: "
               f"{spacing * 100:.1f} cm."))
    if spacing > config.COARSE_SPACING_M:
        emit(coarse=round(spacing, 4))
        emit(warning=(
            f"The points are too far apart for this tool: about {spacing * 100:.0f} cm between "
            f"neighbouring points, where the model needs about {config.COARSE_SPACING_M * 100:.0f}"
            " cm or less, with the stems drawn by many points (terrestrial, mobile or handheld "
            "scanners, dense drone scans). The result is written, but wood and leaf are not "
            "reliable on this point cloud."))
    if cancel():
        raise InterruptedError()

    device = choose_device(job)
    emit(progress=0.08, stage="loading the model")
    predictor = woodleaf.Predictor(job["weights"], device)
    emit(progress=0.1, stage="wood and leaf")

    def progress(fraction):
        emit(progress=round(0.1 + 0.75 * float(fraction), 4), stage="wood and leaf")

    t_model = time.perf_counter()
    labels, record = woodleaf.run_tiles(predictor, reps, voxels, progress, cancel,
                                        lambda text: emit(info=str(text)))
    model_seconds = time.perf_counter() - t_model
    if record["split_tiles"]:
        emit(warning=(
            f"{record['split_tiles']} part(s) of the point cloud did not fit in the GPU memory "
            f"and were run in smaller tiles (down to {record['smallest_core_m']:g} m instead of "
            f"{config.TILE_CORE_M:g} m). Classes near the edges of these tiles can differ "
            "slightly from a run with the full tiles. Close other programs that use the GPU "
            "for a run with the full tiles."))
    del predictor
    point_labels = labels[voxels.inverse]
    del voxels, reps, labels
    totals = np.bincount(point_labels, minlength=3)
    if cancel():
        raise InterruptedError()

    emit(phase="writing")
    emit(progress=0.86, stage="writing the result")
    codes = woodleaf.codes_of(point_labels)
    del point_labels
    las, field = output_cloud(las, codes, laspy, safety, config)
    del codes
    if field != config.INPUT_CLASS_FIELD:
        emit(warning=(f"The input already has a field named {config.INPUT_CLASS_FIELD}: it is "
                      f"kept, and the classification of the input is written as {field}."))

    def check():
        if cancel():
            raise InterruptedError()
        if result["points_written"] != points:
            raise WorkerError(
                f"The output holds {result['points_written']:,} points for {points:,} in the "
                "input. Nothing was published: report it on the issue tracker of the plugin.")

    for note in safety.make_writable(las.header):
        emit(info=note)
    with safety.atomic_output_path(output, before_publish=check) as temporary:
        safety.write_las(las, temporary, laspy)
        # Inspect the completed temporary file and prepare the response before
        # replacing an existing output. A late process/reporting failure can
        # still occur after replacement; publication is not a parent-acknowledged transaction.
        with laspy.open(str(temporary)) as reader:
            out_points = int(reader.header.point_count)
            version = str(reader.header.version)
            extra = [d.name for d in reader.header.point_format.extra_dimensions]
            point_format = int(reader.header.point_format.id)
        result = {
            "points": points, "points_written": out_points,
            "ground": int(totals[0]), "wood": int(totals[1]), "leaf": int(totals[2]),
            "spacing_m": round(spacing, 4), "coarse": spacing > config.COARSE_SPACING_M,
            "device": device, "tiles": record["tiles"], "split_tiles": record["split_tiles"],
            "input_class_field": field, "version": version, "point_format": point_format,
            "extra_dimensions": extra, "model_seconds": round(model_seconds, 1),
            "seconds": round(time.perf_counter() - started, 1),
        }
    return result


def end_with_parent() -> None:
    """Linux and macOS: stop when QGIS is gone, with the watcher of the
    Forest inventory worker. On Windows QGIS holds a job object that ends
    this process and its children (utils/process_job.py)."""
    if sys.platform == "win32":
        return
    load_module("alc_forest_worker_watch", HERE / "forest_worker.py").end_with_parent()


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if sys.argv[1:] == argv:
        end_with_parent()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            continue
    if len(argv) != 2 or argv[0] not in ("probe", "run"):
        emit(error="Usage: woodleaf_worker.py probe|run JOB.json")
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
        emit(error=(f"The output file could not be written or replaced ({exc}). Close the "
                    "programs that use it (a layer in QGIS?) or choose another output."))
        return 1
    except MemoryError:
        emit(error=("The computer ran out of memory during the run. Close other programs, "
                    "or split the point cloud into smaller files."))
        return 1
    except Exception as exc:
        sys.stderr.write(traceback.format_exc())
        sys.stderr.flush()
        if "out of memory" in f"{type(exc).__name__} {exc}".lower():
            emit(error=("The GPU ran out of memory, even with smaller tiles. Close other "
                        "programs that use the GPU, or choose 'Processor (CPU)' as the "
                        "device, and run again."))
        else:
            emit(error=f"The wood and leaf separation stopped: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
