"""Worker process of the Tree segmentation tool.

    python -B treeseg_worker.py probe JOB.json
    python -B treeseg_worker.py run JOB.json

Runs outside QGIS, in the Python environment of the classifiers (torch,
spconv, numpy, laspy), started and followed by
processing/treeseg_algorithm.py. It holds the GPU for the time of one run
and can be ended at any moment.

The run reads the whole file, separates its trees and gives every point the
class ground, wood or leaf (core/treeseg.py), and writes a copy of the file
with every point and every field: the classes in the classification field
(codes of core/treeseg_config.py), the classification of the input in a
field of its own and the number of each point's tree in another. It also
writes one row per tree (``trees_json`` of the job) for the QGIS side,
which makes the layers of tree tops and crown outlines. The copy is written
under a temporary name next to the output and takes the output's name only
once it is complete and holds as many points as the input.

Messages, exit codes and Cancel as tools/woodleaf_worker.py, whose helpers
(reading, units, CRS records, output safety) it uses:

    {"progress": 0..1, "stage": text}    {"info": text}    {"warning": text}
    {"coarse": metres}                    the point spacing is too coarse
    {"phase": "writing"}                  from here on the output is being written
    {"error": text}    {"cancelled": true}    {"result": {...}}
"""
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parent


def _base():
    """tools/woodleaf_worker.py as a module (its shared helpers)."""
    name = "alc_woodleaf_worker"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(HERE / "woodleaf_worker.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = _base()
emit = base.emit
load_module = base.load_module
load_package = base.load_package
WorkerError = base.WorkerError
CancelFile = base.CancelFile


def choose_device(job) -> str:
    wanted = job.get("device") or "auto"
    state = base.gpu_state()
    if not state["spconv"]:
        raise WorkerError(
            "The plugin's AI environment has no sparse convolution library (spconv), which "
            "the tree model needs, also on the processor. The Setup of the plugin installs "
            "it: open a classifier from the toolbar, run its Setup, then run this tool again.")
    if wanted == "cuda" and not state["cuda"]:
        raise WorkerError(
            "The NVIDIA GPU was asked for, but the plugin's AI environment cannot use one on "
            "this computer. Choose 'Automatic' or 'Processor (CPU)' as the device.")
    device = "cuda" if (wanted in ("auto", "cuda") and state["cuda"]) else "cpu"
    if device == "cpu":
        emit(warning=(
            "The tree model runs on the processor (CPU): many times slower than on an NVIDIA "
            "GPU (count minutes per hectare of dense scan), and a few points can get another "
            "class or tree than in a GPU run."))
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


def far_points(xyz, xyz_file, span) -> str:
    """Why a point cloud over such an extent cannot be run: nearly always a few points far from
    all the others (at 0, 0), and the cylinders over the empty land between them would fill
    the memory of the computer. ``xyz``: in metres; ``xyz_file``: as in the file."""
    import numpy as np
    low, high = np.percentile(xyz[:, :2], (1.0, 99.0), axis=0)
    apart = np.flatnonzero(((xyz[:, :2] < low - 1000.0) | (xyz[:, :2] > high + 1000.0)).any(axis=1))
    which = ""
    if len(apart) and (high - low < np.asarray(span) / 2).any():        # (not a survey that is wide itself)
        x, y = xyz_file[apart[0], :2]
        which = (f" {len(apart):,} point(s) lie more than 1 km from the others, the first one at X {x:.2f}, "
                 f"Y {y:.2f}.")
    return (f"The points lie over {span[0] / 1000:,.0f} km x {span[1] / 1000:,.0f} km, far more than a forest "
            f"plot.{which} Remove the points that lie apart, or clip the point cloud to the plot (Processing > "
            "Point cloud data management > Clip), then run the tool again. Nothing was written.")


def output_cloud(las, codes, tree_id, laspy, safety, config):
    """The output: every point and field of ``las``, the codes in the
    classification field, the input's classification and the tree numbers
    in fields of their own. Returns (LasData, class field, tree field)."""
    import numpy as np

    before = np.asarray(las.classification).astype(np.uint8)
    if las.header.point_format.id < 6:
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
    base.strip_copc(las.header)
    names = set(las.point_format.dimension_names)
    class_field = base.free_name(names, config.INPUT_CLASS_FIELD)
    safety.add_extra_dim_preserving_raw(las, laspy.ExtraBytesParams(
        name=class_field, type="uint8", description=safety.extra_dim_description(
            config.INPUT_CLASS_DESCRIPTION)))
    las[class_field] = before
    names.add(class_field)
    tree_field = base.free_name(names, config.TREE_FIELD)
    safety.add_extra_dim_preserving_raw(las, laspy.ExtraBytesParams(
        name=tree_field, type="uint32", description=safety.extra_dim_description(
            config.TREE_DESCRIPTION)))
    las[tree_field] = tree_id
    las.classification = codes
    return las, class_field, tree_field


def run(job) -> dict:
    started = time.perf_counter()
    cancel = CancelFile(job.get("cancel_file"))
    import laspy
    import numpy as np

    config = load_module("alc_treeseg_config", PLUGIN / "core" / "treeseg_config.py")
    safety = load_module("alc_output_safety", PLUGIN / "utils" / "output_safety.py")
    las_info = load_module("alc_las_info", HERE / "las_info.py")
    load_package("alc_backbone", PLUGIN / "core" / "litept")
    treeseg = load_module("alc_treeseg", PLUGIN / "core" / "treeseg.py")

    source = Path(job["input"])
    output = Path(job["output"])
    step = float(job.get("step") or config.STEP_M)
    emit(progress=0.0, stage="reading the point cloud")
    emit(info=f"Reading {source.name}...")
    try:
        cut = safety.validate_metadata_layout(source, after_points="report")
        with laspy.open(str(source)) as reader:
            safety.validate_waveform_storage(reader.header)
            las = safety.read_complete(reader, source.name)
        for reason in cut:
            emit(warning=(
                f"{source.name}: {reason}. The file was cut short after its points (a copy or a "
                "download that did not finish?). Every point is read and segmented; the cut "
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
    units = base.resolve_units(las, job)
    if las.header.point_format.id < 6:
        reason = safety.use_promoted_wkt(job.get("promoted_crs"))
        try:
            safety.promoted_crs_wkt(las.header)
        except safety.CrsConversionError as exc:
            emit(warning=safety.crs_not_rewritten_message(source.name, reason or exc))
    xyz_file = np.column_stack([las.x, las.y, las.z])
    xyz = units.apply(xyz_file)

    emit(progress=0.03, stage="checking the points")
    spacing = treeseg.typical_spacing(xyz)
    relief = float(xyz[:, 2].max() - xyz[:, 2].min())
    span = xyz[:, :2].max(0) - xyz[:, :2].min(0)
    emit(info=(f"{points:,} points over {span[0]:.0f} m x {span[1]:.0f} m, heights over "
               f"{relief:.0f} m; typical point spacing on the scanned surfaces: "
               f"{spacing * 100:.1f} cm."))
    if spacing > config.COARSE_SPACING_M:
        emit(coarse=round(spacing, 4))
        emit(warning=(
            f"The points are far apart for this tool: about {spacing * 100:.0f} cm between "
            f"neighbouring points, where the model was made for "
            f"{config.COARSE_SPACING_M * 100:.0f} cm or less (terrestrial, mobile, handheld or "
            "drone scans of forest). The result is written, but the trees are not reliable on "
            "this point cloud."))
    area_ha = float(span[0] * span[1]) / 1e4
    cylinders = (int(span[0] // step) + 1) * (int(span[1] // step) + 1)
    if cylinders > config.MAX_CYLINDERS:
        raise WorkerError(far_points(xyz, xyz_file, span))
    if area_ha > config.LARGE_AREA_HA:
        emit(warning=(
            f"The point cloud covers about {area_ha:,.0f} ha ({span[0]:,.0f} m x "
            f"{span[1]:,.0f} m): up to {cylinders:,} cylinders to look at, a long run. The "
            f"model was made for forest plots of a few hectares. Cut the area into plots of "
            "about one hectare for the most reliable result and a shorter run."))
    if relief > config.HIGH_RELIEF_M:
        emit(warning=(
            f"The heights of the point cloud span {relief:.0f} m. The model was made for forest "
            "plots of a few hectares; on steep or large areas trees can be missed or merged. "
            "Cut the area into plots of about one hectare for the most reliable result."))
    if cancel():
        raise InterruptedError()

    coord, _shift = treeseg.normalise(xyz)
    del xyz
    device = choose_device(job)
    emit(progress=0.06, stage="loading the model")
    quiet_torch_notices()
    predictor = treeseg.Predictor(job["weights"], device)
    emit(progress=0.08, stage="trees")

    def progress(fraction):
        emit(progress=round(0.08 + 0.8 * float(fraction), 4), stage="trees")

    t_model = time.perf_counter()
    try:
        result = predictor.inference(coord, step, progress, cancel)
    except Exception as exc:
        if treeseg.out_of_memory(exc):
            raise WorkerError(
                "The GPU ran out of memory. Close other programs that use the GPU, cut the "
                "point cloud into smaller plots, or choose 'Processor (CPU)' as the device, "
                "and run again. Nothing was written.") from exc
        raise
    model_seconds = time.perf_counter() - t_model
    del predictor, coord
    semantic, instance = result["semantic"], result["instance"]
    unseen = int((semantic < 0).sum())
    totals = np.bincount(semantic[semantic >= 0], minlength=3)
    trees = int(len(result["instance_scores"]))
    emit(info=(f"{trees:,} trees found ({result['cylinders']:,} cylinders, model "
               f"{model_seconds:.0f} s)."))
    if unseen:
        emit(warning=f"{unseen:,} points were seen by no cylinder; they keep their input class.")
    if cancel():
        raise InterruptedError()

    emit(progress=0.9, stage="tree table")
    rows = treeseg.tree_table(xyz_file, instance, result["instance_scores"],
                              xy_to_m=float(units.xy_to_m), z_to_m=float(units.z_to_m),
                              semantic=semantic)
    del xyz_file
    review = {note: sum(1 for row in rows if note in row["review"])
              for note in (treeseg.MOSTLY_GROUND, treeseg.NO_WOOD)}
    if any(review.values()):
        parts = []
        if review[treeseg.MOSTLY_GROUND]:
            parts.append(f"{review[treeseg.MOSTLY_GROUND]:,} are mostly ground points")
        if review[treeseg.NO_WOOD]:
            parts.append(f"{review[treeseg.NO_WOOD]:,} have no wood point")
        emit(warning=(
            f"Of the {len(rows):,} trees, " + " and ".join(parts) + ". The model gives these "
            "points to these trees; look at them before using their height or crown (field "
            "'review' of the tree layers, with the points of each class)."))
    Path(job["trees_json"]).write_text(json.dumps(rows), encoding="utf-8")

    emit(phase="writing")
    emit(progress=0.92, stage="writing the result")
    codes = treeseg.codes_of(semantic, las.classification)
    tree_id = np.where(instance >= 0, instance + 1, 0).astype(np.uint32)
    del semantic, instance
    las, class_field, tree_field = output_cloud(las, codes, tree_id, laspy, safety, config)
    del codes, tree_id
    for field, wanted in ((class_field, config.INPUT_CLASS_FIELD),
                          (tree_field, config.TREE_FIELD)):
        if field != wanted:
            emit(warning=(f"The input already has a field named {wanted}: it is kept, and "
                          f"this run writes its field as {field}."))
    wkt, epsg = las_info.crs_of(las.header)

    def check():
        if cancel():
            raise InterruptedError()
        if result_out["points_written"] != points:
            raise WorkerError(
                f"The output holds {result_out['points_written']:,} points for {points:,} in "
                "the input. Nothing was published: report it on the issue tracker of the "
                "plugin.")

    for note in safety.make_writable(las.header):
        emit(info=note)
    with safety.atomic_output_path(output, before_publish=check) as temporary:
        safety.write_las(las, temporary, laspy)
        with laspy.open(str(temporary)) as reader:
            out_points = int(reader.header.point_count)
            version = str(reader.header.version)
            extra = [d.name for d in reader.header.point_format.extra_dimensions]
            point_format = int(reader.header.point_format.id)
        result_out = {
            "points": points, "points_written": out_points, "trees": trees,
            "ground": int(totals[0]), "wood": int(totals[1]), "leaf": int(totals[2]),
            "unseen": unseen, "spacing_m": round(spacing, 4),
            "coarse": spacing > config.COARSE_SPACING_M, "relief_m": round(relief, 1),
            "device": device, "cylinders": int(result["cylinders"]), "step_m": step,
            "input_class_field": class_field, "tree_field": tree_field, "version": version,
            "point_format": point_format, "extra_dimensions": extra, "wkt": wkt, "epsg": epsg,
            "model_seconds": round(model_seconds, 1),
            "seconds": round(time.perf_counter() - started, 1),
        }
    return result_out


def quiet_torch_notices():
    """Two notices torch prints for its own developers (an API in beta, a note
    on is_fx_tracing): they say nothing about the run, so the log of the tool
    does not show them. Warnings about the data or the run are not touched."""
    import logging
    import warnings
    warnings.filterwarnings("ignore", message=r"index_reduce\(\) is in beta")
    logging.getLogger("torch.fx._symbolic_trace").setLevel(logging.ERROR)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if sys.argv[1:] == argv:
        base.end_with_parent()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            continue
    if len(argv) != 2 or argv[0] not in ("probe", "run"):
        emit(error="Usage: treeseg_worker.py probe|run JOB.json")
        return 1
    try:
        job = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        emit(result=base.probe(job) if argv[0] == "probe" else run(job))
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
                    "or cut the point cloud into smaller plots."))
        return 1
    except Exception as exc:
        sys.stderr.write(traceback.format_exc())
        sys.stderr.flush()
        if "out of memory" in f"{type(exc).__name__} {exc}".lower():
            emit(error=("The GPU ran out of memory. Close other programs that use the GPU, cut "
                        "the point cloud into smaller plots, or choose 'Processor (CPU)' as "
                        "the device, and run again."))
        else:
            emit(error=f"The tree segmentation stopped: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
