"""Output writers (Stage 9): GeoPackage master + verified Shapefile packages."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import geopandas as gpd
import pandas as pd
import shapely

# attribute -> (shapefile alias <= 10 chars, description)
FIELDS: dict[str, tuple[str, str]] = {
    "bid": ("BID", "Building id: tile + group + child index"),
    "group_id": ("GROUP_ID", "Physical roof group (parent); dissolve children by it to get the envelope"),
    "n_children": ("N_CHILD", "Number of exported objects that come from the same point group"),
    "mode": ("MODE", "blind (point cloud only) or prior (reference-assisted)"),
    "pc_source": ("PC_SOURCE", "Class codes of the point cloud (ASPRS)"),
    "class_scheme": ("CLS_SCHEME", "Class-semantics profile used"),
    "pc_date_min": ("PC_DATE0", "Acquisition date min (GPS time), if available"),
    "pc_date_max": ("PC_DATE1", "Acquisition date max (GPS time), if available"),
    "area_roof": ("AREA_ROOF", "Area of the roof outline [m2]"),
    "area_wall": ("AREA_WALL", "Area of the estimated wall footprint [m2]"),
    "perim_roof": ("PERIM_ROOF", "Perimeter of the roof outline [m]"),
    "n_vertices": ("N_VERT", "Vertex count of the roof outline"),
    "n_holes": ("N_HOLES", "Courtyards kept (with ground evidence)"),
    "compactness": ("COMPACT", "4*pi*A/P^2 of the roof outline"),
    "orientation": ("ORIENT", "Dominant direction modulo 90 [deg, math angle]"),
    "reg_model": ("REG_MODEL", "Shape model: ortho / ortho45 / hybrid / circle / none"),
    "reg_assembly": ("REG_ASSEM", "sequential / graphcut / rectangle / circle / simplified_alpha"),
    "reg_rms": ("REG_RMS", "RMS distance of boundary points to the outline [m]"),
    "reg_max": ("REG_MAX", "Max distance of boundary points to the outline [m]"),
    "reg_status": ("REG_STAT", "0 regularized, 1 fallback"),
    "trace_method": ("TRACE", "alpha / alpha_multi / raster"),
    "edge_bracketed_frac": ("EDGE_BRKT", "Perimeter share placed between roof and exterior returns"),
    "z_datum": ("Z_DATUM", "Vertical datum of all Z_* elevations, as given by the user (else unknown)"),
    "z_ground": ("Z_GROUND", "Ground ELEVATION: P5 of ground points in a 4 m ring [m, Z_DATUM]"),
    "z_ground_src": ("Z_GRND_SRC", "ground_ring / dtm / unsupported (no ground returns)"),
    "z_roof_min": ("Z_ROOF_MIN", "Lowest roof-point ELEVATION [m, Z_DATUM]"),
    "z_roof_50p": ("Z_ROOF_50", "Median roof-point ELEVATION [m, Z_DATUM]"),
    "z_roof_70p": ("Z_ROOF_70", "70th percentile roof-point ELEVATION [m, Z_DATUM]"),
    "z_roof_max": ("Z_ROOF_MAX", "Highest roof-point ELEVATION [m, Z_DATUM]"),
    "z_eave": ("Z_EAVE", "Median eave ELEVATION [m, Z_DATUM]"),
    "z_ridge": ("Z_RIDGE", "ELEVATION of the longest ridge [m, Z_DATUM]"),
    "height_70p": ("HEIGHT_70", "Building HEIGHT above ground: Z_ROOF_70 - Z_GROUND [m]"),
    "height_max": ("HEIGHT_MAX", "Building HEIGHT above ground: Z_ROOF_MAX - Z_GROUND [m]"),
    "height_eave": ("HEIGHT_EAV", "Eave HEIGHT above ground: Z_EAVE - Z_GROUND [m]"),
    "n_planes": ("N_PLANES", "Roof planes detected"),
    "n_ridges": ("N_RIDGES", "Ridges detected"),
    "roof_type": ("ROOF_TYPE", "flat/single/gable/hip/multi-flat/complex/unknown"),
    "slope_mean": ("SLOPE_MEAN", "Area-weighted roof slope [deg]"),
    "azimuth_main": ("AZIM_MAIN", "Compass aspect of the largest sloped plane [deg]"),
    "floors_est": ("FLOORS_EST", "ESTIMATE of floors from HEIGHT_70 / storey height (null if > 5 or no ground)"),
    "overhang_eave_med": ("OVH_EAVE", "Median overhang on eave edges [m]"),
    "overhang_gable_med": ("OVH_GABLE", "Median overhang on gable edges [m]"),
    "overhang_mean": ("OVH_MEAN", "Perimeter-weighted mean overhang [m]"),
    "wall_evidence_frac": ("WALL_EVID", "Perimeter share whose overhang was measured from facade points"),
    "overhang_method": ("OVH_METHOD", "measured / regional / prior (largest share of the perimeter); "
                                      "uniform_mean (per-edge model replaced, WALL_UNIFORM); none (wall = roof)"),
    "pt_density": ("PT_DENS", "Roof point density [pts/m2]"),
    "n_pts_roof": ("N_PTS_ROOF", "Roof points"),
    "n_pts_wall": ("N_PTS_WALL", "Facade inlier points used"),
    "s95": ("S95", "P95 2D nearest-neighbour spacing [m]"),
    "alpha_r": ("ALPHA_R", "Alpha disc radius used [m]"),
    "nodata_frac": ("NODATA_FR", "Share of 0.5 m cells inside the outline without returns"),
    "nodata_radius": ("NODATA_RAD", "Radius of the largest empty disc [m]"),
    "veg_contact_frac": ("VEG_CONT", "Perimeter share touching vegetation"),
    "cand_frac": ("CAND_FR", "Share of points promoted from a candidate class"),
    "split_method": ("SPLIT_MTH", "none / step_edge / prior"),
    "n_split_candidates": ("N_SPLITCND", "Unapplied split candidates"),
    "bnd_support": ("BND_SUPP", "Perimeter share with a roof point within r"),
    "conf_roof": ("CONF_ROOF", "Roof-outline support 0-100 (heuristic, NOT calibrated)"),
    "conf_roof_grade": ("CONF_RGRD", "A >= 80, B 60-80, C < 60"),
    "conf_wall": ("CONF_WALL", "Wall-footprint support: CONF_ROOF capped by measured facade evidence"),
    "conf_wall_grade": ("CONF_WGRD", "A only with >= 50 % measured facade perimeter"),
    "id_status": ("ID_STATUS", "single / multi_unit_suspect (may hold several registry units)"),
    "review": ("REVIEW", "1 = send to a reviewer (reasons in REVIEW_WHY)"),
    "review_why": ("REVIEW_WHY", "Reasons for the review, most serious first (LOW_CONF = grade C only)"),
    "review_prio": ("REV_PRIO", "1 geometry may be incomplete / not the full model, 2 shape or unit, 3 weak evidence, 0 none"),
    "review_hint": ("REV_HINT", "What to check, in words, most serious reason first (all reasons: REVIEW_WHY)"),
    "attr_scope": ("ATTR_SCOPE", "What heights, point counts and support values describe: object; before_cut "
                                 "(the object before an overlap cut); block (the block a registry unit was cut from)"),
    "qa_flags": ("QA_FLAGS", "Semicolon-separated QA flags"),
    "ref_ids": ("REF_IDS", "Matched reference ids (validation / prior mode)"),
    "ref_iou": ("REF_IOU", "IoU with matched reference"),
}
# what each record of the rejected_groups layer means for a reviewer
REJECT_HINTS = {
    "unaccounted_points": "building points here have no polygon and no other record: check for a missed roof",
    "steep_points_only": "building returns on steep surfaces only (free-standing wall, or a facade under a roof "
                         "without returns): check for a missed roof",
    "below_min_height": "building-class returns under the minimum height above ground (slab, deck, platform): "
                        "not drawn; check against your minimum-height specification",
    "seam_roof_not_found": "a roof at a tile seam was not found again when completed: check for a missed roof",
    "error": "processing failed for this group: a building is probably missing",
    "no_outline": "no outline could be traced from these points",
    "too_small": "group smaller than half the minimum area",
    "too_few_points": "outline holds too few points to be kept as a building",
    "regularization_failed": "the outline could not be built for this group: a building may be missing",
    "below_min_area": "outline under the minimum area",
    "part_too_few_points": "detached part of a roof with too few points",
    "contained_in_larger": "removed by the majority-containment rule (more than half inside a larger roof): "
                           "check that nothing real lay outside it (AREA_OUT = removed area outside that roof)",
    "overlap_removed": "object removed: nothing was left after cutting its overlap with a stronger neighbour",
    "overlap_part_below_min_area": "piece under the minimum area left by an overlap cut",
}
NODATA = -9999
# fixed DBF types, independent of which values happen to be missing (review A02)
STRING_FIELDS = {"bid", "group_id", "mode", "pc_source", "class_scheme", "pc_date_min", "pc_date_max",
                 "reg_model", "reg_assembly", "trace_method", "z_datum", "z_ground_src", "roof_type",
                 "overhang_method", "split_method", "conf_roof_grade", "conf_wall_grade", "id_status",
                 "review_why", "review_hint", "attr_scope", "qa_flags", "ref_ids"}


class ExportVerificationError(RuntimeError):
    pass


def to_frames(buildings: list[dict], crs) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    rows = []
    for b in buildings:
        r = {"bid": b["bid"], "group_id": b["group_id"], "n_children": b["n_children"]}
        r.update(b["attrs"])
        r["qa_flags"] = ";".join(sorted(b["flags"]))
        rows.append(r)
    df = pd.DataFrame(rows)
    cols = [c for c in FIELDS if c in df.columns]
    df = df[cols] if len(df) else pd.DataFrame(columns=list(FIELDS))
    roof = gpd.GeoDataFrame(df.copy(), geometry=[b["geom_roof"] for b in buildings], crs=crs)
    wall = gpd.GeoDataFrame(df.copy(), geometry=[b["geom_wall"] for b in buildings], crs=crs)
    return roof, wall


def _shp_frame(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = gdf.copy()
    for c in out.columns:
        if c == "geometry":
            continue
        if c in STRING_FIELDS:
            out[c] = out[c].map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
        else:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(float).fillna(NODATA)
    ren = {c: FIELDS[c][0] for c in out.columns if c in FIELDS}
    return out.rename(columns=ren)


def _sha256(p: Path, chunk: int = 1 << 22) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def write_outputs(roof: gpd.GeoDataFrame, wall: gpd.GeoDataFrame, out_dir: str | Path,
                  name: str = "buildings", formats=("gpkg", "shp"), meta: dict | None = None,
                  split_candidates: gpd.GeoDataFrame | None = None) -> dict:
    """Write one delivery (GeoPackage, Shapefiles, run record) and verify it.

    All or nothing (review R4-02): every file is first written to a new temporary folder inside
    `out_dir` and verified there. Only then are the files moved into place, so a failure while
    writing or verifying leaves a previous delivery of the same name exactly as it was, with
    its own records (an earlier version deleted the old GeoPackage first and could leave a
    partial file beside the old verification that still said ok). While the files are being
    moved, `<name>_verification.json` says ok = false; it is rewritten last, with the SHA-256
    of every delivered file, so an interrupted replacement cannot pass for a verified delivery.
    A failed export leaves `<name>_export_failed.json` with the reason."""
    import os
    import shutil
    import uuid
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    failed = out / f"{name}_export_failed.json"
    vfile = out / f"{name}_verification.json"
    # Not tempfile.mkdtemp: its folder is private, since Python 3.12.4 on Windows as well, and the
    # files moved out of it would stay private in a folder shared with colleagues.
    stage = out / f".footprints_tmp_{uuid.uuid4().hex[:8]}"
    stage.mkdir()
    try:
        try:
            written = _write_staged(roof, wall, stage, name, formats, meta, split_candidates)
            ver = verify_outputs(roof, wall, written)
        except Exception as ex:
            failed.write_text(json.dumps({"ok": False, "stage": "write", "error": f"{type(ex).__name__}: {ex}"[:2000]},
                                         indent=2), encoding="utf-8")
            raise
        files = sorted(p for p in stage.rglob("*") if p.is_file())
        ver["files"] = {p.relative_to(stage).as_posix(): {"sha256": _sha256(p), "bytes": p.stat().st_size}
                        for p in files}
        if not ver["ok"]:
            failed.write_text(json.dumps(dict(ver, stage="verify"), indent=2), encoding="utf-8")
            raise ExportVerificationError(f"export verification failed, see {failed.name}; "
                                          "a previous delivery of this name was left untouched")
        # (Put in its place as a file of its own: never written through a link.)
        marker = stage / "_replacing.json"
        marker.write_text(json.dumps({"ok": False, "state": "replacing: this delivery is incomplete"}), encoding="utf-8")
        os.replace(marker, vfile)
        for p in files:
            dest = out / p.relative_to(stage)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(p, dest)
        tmp = stage / "_verification.json"
        tmp.write_text(json.dumps(ver, indent=2), encoding="utf-8")
        os.replace(tmp, vfile)
        if failed.exists():
            failed.unlink()
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    final = {k: (str(out / Path(v).relative_to(stage)) if k != "parquet_error" else v) for k, v in written.items()}
    final["verification"] = ver
    return final


def rejected_frame(rj: list[dict], crs) -> gpd.GeoDataFrame:
    """The rejected_groups layer: every record with its reason, a hint for the reviewer and its
    own outline (`wkt`: the cells a rejected group occupies, the outline of a removed object or
    of a patch of unexplained returns), or its bounding box when it has none."""
    def num(v):
        return np.nan if v is None else float(v)
    geoms = [shapely.from_wkt(r["wkt"]) if r.get("wkt") else shapely.box(*r["bounds"]) for r in rj]
    return gpd.GeoDataFrame(
        {"id": [r["id"] for r in rj], "reason": [r["reason"] for r in rj],
         "hint": [REJECT_HINTS.get(r["reason"], "") for r in rj],
         "n_pts": [r["n_pts"] for r in rj],
         "area": [num(r.get("area")) for r in rj],
         "area_out": [num(r.get("area_out")) for r in rj]},
        geometry=geoms, crs=crs)


def _write_staged(roof, wall, out: Path, name: str, formats, meta, split_candidates) -> dict:
    written = {}
    if "gpkg" in formats:
        p = out / f"{name}.gpkg"
        roof.to_file(p, layer="roof_outline", driver="GPKG", engine="pyogrio")
        wall.to_file(p, layer="wall_footprint", driver="GPKG", engine="pyogrio")
        if split_candidates is not None and len(split_candidates):
            split_candidates.to_file(p, layer="split_candidates", driver="GPKG", engine="pyogrio")
        rj = (meta or {}).get("rejected_groups") or []
        if rj:
            # every group of building points that gave no building, with its reason: a reviewer
            # can see where something was dropped (review R2-05)
            rejected_frame(rj, roof.crs).to_file(p, layer="rejected_groups", driver="GPKG", engine="pyogrio")
        written["gpkg"] = str(p)
    if "shp" in formats:
        for lay, g in (("roof", roof), ("wall", wall)):
            d = out / f"{name}_{lay}_shp"
            d.mkdir(exist_ok=True)
            p = d / f"{name}_{lay}.shp"
            _shp_frame(g).to_file(p, driver="ESRI Shapefile", engine="pyogrio", encoding="UTF-8")
            (d / f"{name}_{lay}.cpg").write_text("UTF-8", encoding="ascii")
            written[f"shp_{lay}"] = str(p)
        dic = {FIELDS[k][0]: {"attribute": k, "description": FIELDS[k][1]} for k in FIELDS}
        dic["_missing_value"] = NODATA
        (out / "field_dictionary.json").write_text(json.dumps(dic, indent=2), encoding="utf-8")
    if "parquet" in formats:
        try:
            g = roof.copy()
            g["geom_wall_wkb"] = shapely.to_wkb(wall.geometry.values)
            p = out / f"{name}.parquet"
            g.to_parquet(p)
            written["parquet"] = str(p)
        except Exception as e:  # pyarrow missing
            written["parquet_error"] = repr(e)
    if meta is not None:
        (out / f"{name}_run.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return written


def verify_delivery(out_dir: str | Path, name: str) -> dict:
    """Check a delivery on disk against its own verification record: the record says ok, and
    every file it lists exists with the recorded SHA-256. Returns {ok, problems, notes}; a later
    export of the same name that failed is a note: it left this delivery as it was."""
    out = Path(out_dir)
    vfile = out / f"{name}_verification.json"
    problems, notes = [], []
    if not vfile.exists():
        return {"ok": False, "problems": ["no verification record"], "notes": notes}
    ver = json.loads(vfile.read_text(encoding="utf-8"))
    if not ver.get("ok"):
        problems.append(f"verification record says not ok ({ver.get('state', 'failed checks')})")
    for f in (f"{name}_export_failed.json", f"{name}_run_failed.json"):
        if (out / f).exists():
            notes.append(f"a later run of this name failed and left this delivery as it was (see {f})")
    for rel, f in (ver.get("files") or {}).items():
        p = out / rel
        if not p.exists():
            problems.append(f"missing file {rel}")
        elif _sha256(p) != f["sha256"]:
            problems.append(f"file changed since verification: {rel}")
    return {"ok": not problems, "problems": problems, "notes": notes}


def verify_outputs(roof: gpd.GeoDataFrame, wall: gpd.GeoDataFrame, written: dict) -> dict:
    """Reopen every written file and check, feature by feature: count, ids and order, CRS,
    geometry position (Hausdorff), validity, holes, area and every attribute value (review C06)."""
    import pyogrio
    checks = {}
    exp = {"roof": roof, "wall": wall}
    if "gpkg" in written:
        for lay, key in (("roof_outline", "roof"), ("wall_footprint", "wall")):
            g = pyogrio.read_dataframe(written["gpkg"], layer=lay)
            checks[f"gpkg:{lay}"] = _compare(exp[key], g, shp=False)
    for key in ("roof", "wall"):
        if f"shp_{key}" in written:
            g = pyogrio.read_dataframe(written[f"shp_{key}"])
            checks[f"shp:{key}"] = _compare(exp[key], g, shp=True)
    checks["ok"] = all(v.get("ok", False) for v in checks.values() if isinstance(v, dict))
    return checks


def _norm_str(s):
    return s.map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))


def _compare(a: gpd.GeoDataFrame, b: gpd.GeoDataFrame, shp: bool) -> dict:
    n_ok = len(a) == len(b)
    inval = int((~b.geometry.is_valid).sum()) if len(b) else 0
    ha = int(sum(len(p.interiors) for g in a.geometry for p in getattr(g, "geoms", [g])))
    hb = int(sum(len(p.interiors) for g in b.geometry for p in getattr(g, "geoms", [g])))
    da = float(np.abs(a.geometry.area.values - b.geometry.area.values).max()) if n_ok and len(a) else 0.0
    crs_ok = (a.crs is None and b.crs is None) or (a.crs is not None and b.crs is not None and a.crs.equals(b.crs))
    hd = float(np.max(shapely.hausdorff_distance(a.geometry.values, b.geometry.values))) if n_ok and len(a) else 0.0
    id_col = "BID" if shp else "bid"
    ids_ok = n_ok and ("bid" not in a.columns or
                       list(b[id_col].astype(str)) == list(a["bid"].astype(str)))
    bad_attr = []
    if n_ok and len(a):
        ref = _shp_frame(a) if shp else a
        for c in ref.columns:
            if c == "geometry":
                continue
            if c not in b.columns:
                bad_attr.append(f"{c}:missing")
                continue
            x, y = ref[c], b[c]
            if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                xv, yv = x.astype(float).to_numpy(), y.astype(float).to_numpy()
                same = np.isclose(xv, yv, rtol=1e-6, atol=1e-6) | (np.isnan(xv) & np.isnan(yv))
            else:
                same = _norm_str(x).to_numpy() == _norm_str(y).to_numpy()
            if not np.all(same):
                bad_attr.append(c)
    ok = bool(n_ok and inval == 0 and ha == hb and da < 1e-3 and hd < 1e-3 and crs_ok and ids_ok and not bad_attr)
    return dict(ok=ok, n_expected=len(a), n_read=len(b), invalid=inval, holes_expected=ha, holes_read=hb,
                max_area_diff=da, max_hausdorff=hd, crs_ok=bool(crs_ok), ids_ok=bool(ids_ok),
                attributes_differing=bad_attr)
