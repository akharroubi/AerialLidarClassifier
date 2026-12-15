"""Reference chain for the forest tool, version 1.5 (dense route): two functions and a CLI.

    LAS/LAZ (TLS, MLS or ULS; any projected CRS in metres or feet)
      -> ground: class 2 of the file if it has any, else the ground mask the caller computes (the plugin's SMRF)
      -> trees: SCATR-ITS (forest_its, dense weights), labels on every point
      -> stems and DBH: tree_dbh (no wood/leaf), one stem search over the whole cloud, stems linked to the trees
      -> products (forest_products): see PRODUCTS below

Everything is computed in metres. The caller passes metre coordinates (``crs_units.resolve`` gives the factors);
``write_products`` writes every output back in the file's CRS and units, all at once: the outputs of a run appear
together or not at all, and a run that fails or is cancelled leaves the previous outputs as they were.

    python forest_tools.py IN.laz OUT_FOLDER --platform TLS [--device cuda] [--epsg 25833] [--units us-ft] [--fia]

ALS input is refused here: version 1 routes ALS to the CHM tools of the plugin.
"""
from __future__ import annotations

import argparse
import json
import os
import platform as _platform
import shutil
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "port"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import crs_units  # noqa: E402
import forest_products as P  # noqa: E402
import tree_dbh  # noqa: E402
from tree_dbh import Settings, ground_from_class, measure_cloud, measure_trees, measure_unassigned  # noqa: E402

DENSE = ("TLS", "MLS", "ULS")
VERSION = f"forest_tools 1.5.1 (SCATR-ITS dense weights + tree_dbh {tree_dbh.__version__})"
OUT_FIELDS = ("treeID", "tree_score", "hag")
PRODUCTS = {
    "<name>_trees.laz": "every input point and field, plus treeID (0 = no tree), tree_score, hag (height above ground, "
                        "file's vertical unit); a field the input already has is kept and ours gets a suffix (_1, _2)",
    "<name>_trees.gpkg": "layers trees (points at the stem, all attributes), crowns (polygons), stem_circles (DBH circles)",
    "<name>_trees.csv": "the trees layer as a table (x, y in the file's CRS)",
    "<name>_stand.csv": "stand figures (one population: counted stems), DBH and height classes, strata",
    "<name>_dtm.tif / _dsm.tif / _chm.tif": "0.5 m GeoTIFF rasters (float32, nodata -9999), file's units",
    "<name>_report.html": "one-page report: stand table, class histograms, DBH status, strata, flags, method",
    "<name>_run.json": "inputs, CRS and units, settings, model and versions, effective grid, timings, files",
}
SPACING_WARN_CM = 3.0
GROUND_WARN_SHARE = 0.01


def _noop(*a, **k):
    return None


def _check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("cancelled")


def run_dense(xyz: np.ndarray, ground_mask: np.ndarray, platform: str, device: str = "cuda",
              unassigned_stems: bool = True, settings: Optional[Settings] = None,
              progress: Callable[[float, str], None] = _noop,
              cancel: Callable[[], bool] = lambda: False, log: Callable[[str], None] = print,
              tree_id: Optional[np.ndarray] = None, stems: str = "cloud", work_grid="auto",
              record: Optional[Dict] = None):
    """Returns (tree_id per point, score per point, tree rows, ground model). ``xyz``: (n, 3) float64 in metres.
    ``tree_id`` may be given (an existing segmentation): then the model is not run. ``record``, if given, receives
    what the run did: model, effective working grid, device, GPU memory, timings, settings."""
    rec = record if record is not None else {}
    if platform.upper() not in DENSE:
        raise ValueError(f"platform {platform}: version 1 runs the dense route for {', '.join(DENSE)} only; "
                         "ALS goes to the CHM route")
    xyz = np.asarray(xyz, dtype=np.float64)
    ground_mask = np.asarray(ground_mask, dtype=bool)
    if int(ground_mask.sum()) < 3:
        raise ValueError("no ground points: pass class 2 or the plugin's SMRF ground")
    cfg = settings or Settings()
    rec.update(platform=platform.upper(), points=int(len(xyz)), stems_mode=stems, settings=vars(cfg).copy(),
               tree_dbh=tree_dbh.__version__, timings_s={})
    t0 = time.perf_counter()
    if tree_id is None:
        from forest_its import segment_full     # imported late: torch + spconv only needed here
        progress(0.0, "trees")
        seg = segment_full(xyz, weights="dense", device=device, work_grid=work_grid, cancel=cancel,
                           progress=lambda stage, f, msg="": progress(0.6 * f, f"trees: {stage}"))
        tree_id, score = np.asarray(seg["tree_id"]).astype(np.int64), seg["tree_score"]
        rec["segmentation"] = {k: v for k, v in seg.get("info", {}).items() if k != "rng_trace"}
    else:
        tree_id = np.asarray(tree_id).astype(np.int64)
        score = np.zeros(len(tree_id), np.float32)
        rec["segmentation"] = {"given": True}
    rec["timings_s"]["trees"] = round(time.perf_counter() - t0, 1)
    log(f"Trees: {len(np.unique(tree_id[tree_id > 0]))} in {rec['timings_s']['trees']:.0f} s")
    _check(cancel)
    t1 = time.perf_counter()
    progress(0.6, "ground model")
    gm = ground_from_class(xyz, ground_mask)
    progress(0.62, "stems and DBH")
    if stems == "cloud":            # default: one stem search over the whole cloud, stems linked to the trees
        rows = measure_cloud(xyz, tree_id, gm, exclude=ground_mask, settings=cfg,
                             progress=lambda f: progress(0.62 + 0.38 * f, "stems and DBH"), cancel=cancel)
    else:                           # "per_tree": each tree searched on its own (+ stems outside the trees)
        rows = measure_trees(xyz, tree_id, gm, cfg, progress=lambda f: progress(0.62 + 0.3 * f, "stems and DBH"),
                             cancel=cancel, log=log)
        if unassigned_stems:
            progress(0.92, "stems outside the trees")
            rows += measure_unassigned(xyz, tree_id, gm, exclude=ground_mask, known=rows, settings=cfg,
                                       progress=lambda f: progress(0.92 + 0.08 * f, "stems outside the trees"),
                                       cancel=cancel)
    rec["timings_s"]["stems"] = round(time.perf_counter() - t1, 1)
    progress(1.0, "done")
    return tree_id, score, rows, gm


def stem_spacing_cm(xyz: np.ndarray, hag: np.ndarray, tree_id: np.ndarray, sample: int = 200_000) -> Optional[float]:
    """Median distance to the nearest other point among tree points 1.0-1.6 m above ground (cm): the spacing on
    the stems where DBH is measured. Above about 3 cm (for example data voxelised at 10 cm) few circles can be fitted
    and DBH should be reported as unreliable."""
    from scipy.spatial import cKDTree
    sel = np.flatnonzero((tree_id != 0) & (hag > 1.0) & (hag < 1.6))
    if len(sel) < 100:
        return None
    rng = np.random.default_rng(0)
    q = sel if len(sel) <= sample else rng.choice(sel, sample, replace=False)
    d, _ = cKDTree(xyz[sel]).query(xyz[q], k=2)
    return round(float(np.median(d[:, 1])) * 100, 2)


def _free_name(las, name: str) -> str:
    """Our field name, or name_1, name_2 ... when the input already has that field (review finding F5: an existing
    uint8 treeID was overwritten and truncated)."""
    have = set(las.point_format.dimension_names)
    if name not in have:
        return name
    k = 1
    while f"{name}_{k}" in have:
        k += 1
    return f"{name}_{k}"


def _write_laz(path: Path, las, fields, crs, progress, cancel, chunk: int = 5_000_000):
    """Writes the input points with our fields added and, when the file has no CRS but one was given, that CRS
    (review finding F8), in chunks (cancel between chunks); ``las`` is left as it was.

    1.5.1: the output gets a copy of the header and every point record field is copied as stored (raw values),
    chunk by chunk. Adding the fields to ``las`` itself, as 1.5.0 did, made laspy copy the points through their
    scaled values: a scaled 64-bit extra field above 2**53 lost its last digits, in the output and in ``las``.
    The records stored after the points of a LAS 1.4 file (EVLR, which can hold the CRS) are written too."""
    import laspy
    from types import SimpleNamespace
    header = las.header.copy()
    target = SimpleNamespace(header=header, evlrs=header.evlrs, point_format=header.point_format)
    what = crs_units.write_crs(target, crs)
    n = len(las.points)
    names, added = {}, []
    for base, arr, typ in fields:
        values = np.asarray(arr)
        if values.shape != (n,):
            raise ValueError(f"{base}: {values.shape} values for {n} points")
        name = _free_name(target, base)
        header.add_extra_dim(laspy.ExtraBytesParams(name=name, type=typ))
        names[base] = name
        added.append((name, values, typ))
    stored = las.points.array
    with laspy.open(str(path), mode="w", header=header) as w:
        for i in range(0, max(n, 1), chunk):
            _check(cancel)
            stop = min(n, i + chunk)
            if stop > i:
                points = laspy.ScaleAwarePointRecord.zeros(stop - i, header=header)
                for field in stored.dtype.names:
                    points.array[field] = stored[field][i:stop]
                for name, values, typ in added:
                    points.array[name] = values[i:stop].astype(typ)
                w.write_points(points)
            progress(min(1.0, (i + chunk) / max(n, 1)))
        if header.version.minor >= 4 and header.evlrs:
            _check(cancel)
            w.write_evlrs(header.evlrs)
    return names, what


def _publish(stage: Path, folder: Path, names: Sequence[str]) -> None:
    """Moves the staged files into ``folder`` together. The previous files are first moved aside; if any of them
    cannot be moved (open in QGIS or another program), everything is put back and nothing changes."""
    backup = folder / f".previous_{uuid.uuid4().hex[:8]}"
    backup.mkdir()
    moved, placed = [], []
    try:
        for n in names:
            if (folder / n).exists():
                os.replace(folder / n, backup / n)
                moved.append(n)
        for n in names:
            os.replace(stage / n, folder / n)
            placed.append(n)
    except OSError as exc:
        for n in placed:
            try:
                os.replace(folder / n, stage / n)
            except OSError:
                pass
        for n in moved:
            os.replace(backup / n, folder / n)
        shutil.rmtree(backup, ignore_errors=True)
        raise PermissionError(f"cannot replace {getattr(exc, 'filename', '') or exc}: close it in QGIS or other "
                              "programs and run again; the previous results are unchanged") from exc
    shutil.rmtree(backup, ignore_errors=True)


def write_products(folder, name: str, las, xyz, tree_id, score, rows, gm, meta: dict, epsg: Optional[int] = None,
                   crs_wkt: str = "", units=None, area_ha: Optional[float] = None,
                   boundary: Optional[np.ndarray] = None, raster_res: float = 0.5,
                   progress: Callable[[float, str], None] = _noop, cancel: Callable[[], bool] = lambda: False,
                   log: Callable[[str], None] = print, record: Optional[Dict] = None) -> dict:
    """Writes every product of PRODUCTS into ``folder``.

    ``las``: the laspy object of the input (its points and fields are written back unchanged, with our fields
    added; the object itself is left as it was). ``xyz``: the same points in metres (see ``crs_units``).
    ``epsg``/``crs_wkt``: the layer's CRS when the file has none (must agree with the file's when it has one).
    ``units``: "m", "ft", "us-ft" or (horizontal, vertical) metres per unit, when the CRS does not tell.
    ``area_ha`` / ``boundary`` ((n, 2) ring in the file's CRS): the plot area for per-hectare figures; else the
    area covered by the data (an estimate, labelled so). Raises ``InterruptedError`` when cancelled,
    ``crs_units.CrsError`` for an unusable CRS, ``PermissionError`` when an output is locked; in every case the
    previous outputs in ``folder`` stay as they were."""
    t0 = time.perf_counter()
    crs = crs_units.resolve(las, epsg, crs_wkt, units)
    h, v = crs.h_to_m, crs.v_to_m
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stage = folder / f".staging_{name}_{uuid.uuid4().hex[:8]}"
    stage.mkdir()
    files = {k: f"{name}_{k}{ext}" for k, ext in (("trees", ".laz"), ("gpkg", ".gpkg"), ("csv", ".csv"),
                                                  ("stand", ".csv"), ("dtm", ".tif"), ("dsm", ".tif"),
                                                  ("chm", ".tif"), ("report", ".html"), ("run", ".json"))}
    files["gpkg"], files["csv"] = f"{name}_trees.gpkg", f"{name}_trees.csv"
    step = lambda f, s: progress(f, s)  # noqa: E731
    try:
        step(0.0, "tree attributes")
        hag = gm.hag(xyz)
        spacing = stem_spacing_cm(xyz, hag, tree_id)
        meta = dict(meta, stem_point_spacing_cm=spacing, crs=crs.record(), version=VERSION)
        if record:
            meta["run"] = record
        warnings = []
        if spacing is not None and spacing > SPACING_WARN_CM:
            warnings.append(f"Points on the stems are {spacing:g} cm apart (median): too coarse for reliable DBH "
                            f"(needs about {SPACING_WARN_CM:g} cm or less). DBH values and the stand figures built on "
                            "them are indicative only.")
        cov = P.Coverage(xyz)
        rows = P.tree_attributes(xyz, tree_id, hag, [dict(r) for r in rows], coverage=cov)
        _check(cancel)
        stand_rows, area_source = rows, "data coverage (occupied 1 m cells, gaps up to 2 m closed): an estimate"
        if boundary is not None:
            ring = np.asarray(boundary, float) * h
            # 1.5.1: an area given with a boundary is the area of the figures; the boundary still selects the stems.
            area_source = "plot boundary given" if area_ha is None else "area given; plot boundary selects stems"
            area_ha = P.polygon_area_ha(ring) if area_ha is None else area_ha
            keep = P.inside(ring, [r["x"] for r in rows], [r["y"] for r in rows]) if rows else np.zeros(0, bool)
            stand_rows = [r for r, k in zip(rows, keep) if k]
        elif area_ha is not None:
            area_source = "area given"
        else:
            area_ha = cov.area_ha
        summary = P.stand_summary(stand_rows, float(area_ha), area_source=area_source)
        meta["area"] = {"area_ha": round(float(area_ha), 4), "source": area_source,
                        "occupied_cells_ha": round(cov.occupied_cells / 10_000, 4)}
        if warnings:
            meta["warning"] = " ".join(warnings)
            for w in warnings:
                log(w)
        # outputs in the file's units
        out_rows = []
        for r in rows:
            o = dict(r, x=r["x"] / h, y=r["y"] / h)
            if o.get("crown") is not None:
                o["crown"] = np.asarray(o["crown"]) / h
            out_rows.append(o)
        _check(cancel)
        step(0.1, "point cloud")
        names, laz_crs = _write_laz(stage / files["trees"], las,
                                    [("treeID", tree_id, np.int32), ("tree_score", score, np.float32),
                                     ("hag", hag / v, np.float32)], crs,
                                    lambda f: step(0.1 + 0.6 * f, "point cloud"), cancel)
        meta["laz_fields"], meta["laz_crs"] = names, laz_crs
        _check(cancel)
        step(0.7, "GeoPackage and tables")
        P.write_gpkg(stage / files["gpkg"], P.tree_layers(out_rows, VERSION, h_to_m=h), epsg=crs.epsg,
                     srs_wkt=crs.wkt)
        P.write_tree_csv(out_rows, stage / files["csv"])
        P.write_stand_csv(summary, stage / files["stand"])
        _check(cancel)
        step(0.8, "rasters")
        grids, (x0, ytop, res) = P.surfaces(xyz, hag, gm, raster_res)
        for k, arr in grids.items():
            arr = np.where(arr == P.NODATA, P.NODATA, arr / v).astype(np.float32)
            P.write_geotiff(stage / files[k], arr, x0 / h, ytop / h, res / h, crs.epsg)
        _check(cancel)
        step(0.95, "report")
        meta["timings_s"] = dict((record or {}).get("timings_s", {}), products=round(time.perf_counter() - t0, 1))
        P.write_report(stage / files["report"], summary, meta, out_rows)
        (stage / files["run"]).write_text(json.dumps({**meta, "environment": _environment(),
                                                      "stand": {k: v for k, v in summary.items()
                                                                if not isinstance(v, list)},
                                                      "files": {k: str(folder / f) for k, f in files.items()}},
                                                     indent=2, default=str), encoding="utf-8")
        _check(cancel)
        _publish(stage, folder, list(files.values()))
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    step(1.0, "done")
    log(f"Products in {folder}")
    paths = {k: folder / f for k, f in files.items()}
    paths["laz"] = paths["trees"]                      # version 1 key
    return {"summary": summary, "files": paths, "rows": rows}


def _environment() -> Dict:
    env = {"python": sys.version.split()[0], "platform": _platform.platform(), "numpy": np.__version__}
    for mod in ("scipy", "laspy", "torch", "spconv"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            pass
    return env


def main():
    import laspy
    for stream in (sys.stdout, sys.stderr):    # non-ASCII paths on a cp1252 console must not crash the run
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out_folder")
    ap.add_argument("--platform", required=True, choices=["TLS", "MLS", "ULS", "ALS_dense", "ALS_standard"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fia", action="store_true", help="DBH at 4.5 ft (1.3716 m) instead of 1.3 m")
    ap.add_argument("--epsg", type=int, help="CRS of the file when the file does not state it")
    ap.add_argument("--units", choices=["m", "ft", "us-ft"], help="units of the file when its CRS does not tell")
    ap.add_argument("--area-ha", type=float, help="plot area for per-hectare figures (default: data coverage)")
    ap.add_argument("--no-unassigned", action="store_true", help="per_tree mode: skip stems outside the trees")
    ap.add_argument("--stems", choices=["cloud", "per_tree"], default="cloud",
                    help="cloud (default): one stem search over the whole cloud, linked to the trees")
    ap.add_argument("--tree-field", help="use an existing tree-id field instead of running the model (tests)")
    a = ap.parse_args()
    t0 = time.perf_counter()
    las = laspy.read(a.src)
    crs = crs_units.resolve(las, a.epsg, "", a.units)       # refuses degrees and unknown units before any work
    xyz = np.column_stack([las.x * crs.h_to_m, las.y * crs.h_to_m, las.z * crs.v_to_m])
    cls2 = np.asarray(las.classification) == 2
    n2 = int(cls2.sum())
    if n2 >= 3:                       # class 2 whenever the file has it (review finding F14)
        ground, ground_source = cls2, "class 2 of the file"
    else:
        from smrf_ground import smrf  # copy of the plugin engine's SMRF (LitePTL litept_als/ground.py)
        ground, ground_source = smrf(xyz)[0], "SMRF (no class 2 in the file)"
    ground_record = {"source": ground_source, "class2_points": n2, "ground_points": int(ground.sum()),
                     "ground_share": round(float(ground.mean()), 5)}
    if ground.mean() < GROUND_WARN_SHARE:
        print(f"Warning: only {100 * ground.mean():.2f} % of the points are ground: check the ground classification")
    given = np.asarray(las[a.tree_field]).astype(np.int64) if a.tree_field else None
    settings = Settings(dbh_height=1.3716 if a.fia else 1.3)
    record: Dict = {"ground": ground_record}
    tree_id, score, rows, gm = run_dense(xyz, ground, a.platform, a.device, not a.no_unassigned, settings,
                                         tree_id=given, stems=a.stems, record=record)
    meta = {"input": str(Path(a.src).resolve()), "platform": a.platform,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "points": int(len(xyz)), "ground": ground_source, "dbh_height_m": settings.dbh_height,
            "segmentation": f"field {a.tree_field}" if a.tree_field else "SCATR-ITS dense weights",
            "stems": a.stems}
    res = write_products(a.out_folder, Path(a.src).stem, las, xyz, tree_id, score, rows, gm, meta,
                         a.epsg, units=a.units, area_ha=a.area_ha, record=record)
    print(json.dumps({"seconds": round(time.perf_counter() - t0, 1),
                      **{k: v for k, v in res["summary"].items() if not isinstance(v, list)}}))


if __name__ == "__main__":
    main()
