"""The two steps of the 3D buildings tool that run in the tools environment.

    python buildings3d.py footprints JOB.json     before roofer
    python buildings3d.py finish JOB.json         after roofer

``footprints`` writes the outlines roofer will read: one GeoPackage with a
single layer of plain polygons and one text field, ``bid``, the identifier
of each building. The QGIS side sends the polygons already in the
coordinates of the point cloud. A multi-part outline becomes one building
per part; an outline that cannot be repaired, or that lies outside the
point cloud, is left out and counted. Its job file: ``items`` (list of
{"wkb": hex, "id": text}), ``bounds`` of the point cloud (min x, min y,
max x, max y), ``crs_wkt`` / ``epsg``, ``out`` (the GeoPackage to write).
It ends with a line ``RESULT {"written": n, "outside": n, "invalid": n,
"split": n}``.

``finish``: roofer writes one CityJSON feature per building, as lines of
text (CityJSONSeq). This step makes of them:

  <name>_buildings.city.json   one CityJSON 2.0 file with every building;
  <name>_buildings.gpkg        layer ``buildings``: the 2D outline roofer used
                               for each building, with its heights, roof
                               type, volume, fit to the points and a review
                               flag; layer ``surfaces_3d``: one 3D polygon
                               per roof, wall and ground surface, with the
                               slope and aspect of the roof planes;
  <name>_buildings_run.json    what was run and what came out.

Each file is written under a temporary name and takes its final name only
when complete, so a failure never leaves a half-written file that looks
like a result. ``out_dir`` is a staging folder of the QGIS side, never the
user's output folder: a Cancel ends this program at once (its cleanup does
not run), and the QGIS side then removes the staging folder with whatever
it holds. The QGIS side moves the finished files into the output folder.

The job file (JSON):
    inputs     roofer's *.city.jsonl files of this run (only these are read;
               when absent, every *.city.jsonl under ``raw``)
    raw        folder holding roofer's *.city.jsonl files
    out_dir    folder the files are written to (the staging folder)
    files      the paths to write, by kind ("cityjson", "geopackage",
               "record"): short names in the staging folder (default: the
               final names in out_dir)
    final_dir  folder they will be moved to, for the paths reported in the
               result and the run record (out_dir when absent)
    final_names  their names there, by kind (default: from ``name``)
    name       base name of the outputs
    id_field   attribute of the footprints used as building identifier
    crs_wkt    CRS of the point cloud (WKT), or null
    epsg       its EPSG code, or null
    source     name of the point cloud (for the metadata)
    lods       level(s) of detail asked from roofer, as text
    roofer     version line of the program that ran
    seconds    time roofer took

Progress goes to standard output as plain lines; the last line is
    RESULT {json}
Exit code 0, or 1 with the reason on the last line.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

RMSE_REVIEW_M = 1.0        # a model further than this from its points is flagged
NODATA_REVIEW = 0.5        # so is a building half of whose outline has no points

REASONS = {
    "NOT_MODELLED": "No 3D model was built: see roof_type for the reason.",
    "SIMPLE_EXTRUSION": "The detailed model was replaced by a simple block (LoD 1.1).",
    "HIGH_RMSE": f"The model is more than {RMSE_REVIEW_M:g} m (RMSE) from the roof points.",
    "FEW_POINTS": "More than half of the outline has no points: the roof is partly guessed.",
    "INVALID_SOLID": "The solid has geometry errors (val3dity codes in the CityJSON).",
    "GLASS_ROOF": "A glass roof was detected: laser returns on glass are unreliable.",
}


def say(text):
    print(text, flush=True)


def _shift(indices, offset):
    """Add ``offset`` to every vertex index of a nested boundary list."""
    if isinstance(indices, list):
        return [_shift(value, offset) for value in indices]
    return indices + offset if indices is not None else None


def merge_cityjsonseq(files):
    """One CityJSON object from roofer's CityJSONSeq files.

    Every feature has its own vertex list (integers, to read with the
    ``transform`` of the first line of its file). They are appended to one
    list and the indices of the geometries shifted accordingly; a file with
    another transform is brought into the first one."""
    city = None
    vertices = []
    for path in files:
        with open(path, encoding="utf-8") as stream:
            header = None
            other = None                 # this file's transform when it differs
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if item.get("type") == "CityJSON":
                    header = item
                    if city is None:
                        city = {"type": "CityJSON", "version": item.get("version", "2.0"),
                                "transform": item["transform"],
                                "metadata": dict(item.get("metadata") or {}),
                                "CityObjects": {}, "vertices": []}
                        for key in ("extensions", "appearance", "geometry-templates"):
                            if key in item:
                                city[key] = item[key]
                        other = None
                    else:
                        other = item["transform"] if item["transform"] != city["transform"] else None
                    continue
                if item.get("type") != "CityJSONFeature" or city is None or header is None:
                    continue
                offset = len(vertices)
                local = item.get("vertices") or []
                if other is not None and local:
                    s0, t0 = np.asarray(other["scale"]), np.asarray(other["translate"])
                    s1 = np.asarray(city["transform"]["scale"])
                    t1 = np.asarray(city["transform"]["translate"])
                    real = np.asarray(local, dtype=np.float64).reshape(-1, 3) * s0 + t0
                    local = np.rint((real - t1) / s1).astype(np.int64).tolist()
                vertices.extend(local)
                for identifier, city_object in item.get("CityObjects", {}).items():
                    for geometry in city_object.get("geometry") or []:
                        if "boundaries" in geometry:
                            geometry["boundaries"] = _shift(geometry["boundaries"], offset)
                    extent = city_object.get("geographicalExtent")
                    if extent is not None and not any(extent):
                        del city_object["geographicalExtent"]     # zeros of a building without model
                    city["CityObjects"][identifier] = city_object
    if city is None:
        raise RuntimeError("roofer wrote no CityJSON feature.")
    city["vertices"] = vertices
    if vertices:
        table = np.asarray(vertices, dtype=np.float64)
        scale = np.asarray(city["transform"]["scale"], dtype=np.float64)
        translate = np.asarray(city["transform"]["translate"], dtype=np.float64)
        low = table.min(axis=0) * scale + translate
        high = table.max(axis=0) * scale + translate
        city["metadata"]["geographicalExtent"] = [round(float(v), 3) for v in (*low, *high)]
    else:
        city["metadata"].pop("geographicalExtent", None)
    return city


def newell_normal(ring):
    """Normal of a 3D polygon (Newell); its length is twice the area."""
    following = np.roll(ring, -1, axis=0)
    return np.array([
        np.sum((ring[:, 1] - following[:, 1]) * (ring[:, 2] + following[:, 2])),
        np.sum((ring[:, 2] - following[:, 2]) * (ring[:, 0] + following[:, 0])),
        np.sum((ring[:, 0] - following[:, 0]) * (ring[:, 1] + following[:, 1])),
    ])


def slope_aspect(normal):
    """Slope (0 = flat) and aspect (downhill direction, 0 = north, 90 = east)
    of a roof plane, in degrees. A plane flatter than 1 degree has no aspect."""
    length = float(np.linalg.norm(normal))
    if length <= 0:
        return None, None
    unit = normal / length
    if unit[2] < 0:
        unit = -unit
    slope = math.degrees(math.acos(min(1.0, float(unit[2]))))
    if slope < 1.0:
        return slope, None
    return slope, math.degrees(math.atan2(float(unit[0]), float(unit[1]))) % 360.0


def area_2d(ring):
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _surfaces(geometry):
    """(index into semantics.surfaces, rings) of a MultiSurface or a Solid."""
    semantics = geometry.get("semantics") or {}
    values = semantics.get("values")
    if geometry["type"] in ("MultiSurface", "CompositeSurface"):
        for position, surface in enumerate(geometry["boundaries"]):
            yield (values[position] if values else None), surface
    elif geometry["type"] == "Solid":
        for shell_position, shell in enumerate(geometry["boundaries"]):
            shell_values = values[shell_position] if values else None
            for position, surface in enumerate(shell):
                yield (shell_values[position] if shell_values else None), surface


def _lod_rank(geometry):
    try:
        return float(geometry.get("lod", 0))
    except (TypeError, ValueError):
        return 0.0


def review_of(modelled, mode, rmse, nodata, attributes):
    """(1 or 0, reason codes, what to check) for one building."""
    codes = []
    if not modelled:
        codes.append("NOT_MODELLED")
    elif mode == "lod11_fallback":
        codes.append("SIMPLE_EXTRUSION")
    if modelled and rmse is not None and rmse > RMSE_REVIEW_M:
        codes.append("HIGH_RMSE")
    if modelled and nodata is not None and nodata > NODATA_REVIEW:
        codes.append("FEW_POINTS")
    invalid = attributes.get("rf_val3dity_lod22") or attributes.get("rf_val3dity_lod13") \
        or attributes.get("rf_val3dity_lod12")
    if modelled and invalid not in (None, "", "[]", []):
        codes.append("INVALID_SOLID")
    if modelled and attributes.get("rf_is_glass_roof") is True:
        codes.append("GLASS_ROOF")
    return (1 if codes else 0), ";".join(codes), " ".join(REASONS[code] for code in codes)


def extract_layers(city, id_field):
    """Rows of the two GeoPackage layers and the counts of the run."""
    scale = np.asarray(city["transform"]["scale"], dtype=np.float64)
    translate = np.asarray(city["transform"]["translate"], dtype=np.float64)
    points = np.asarray(city["vertices"], dtype=np.float64).reshape(-1, 3) * scale + translate
    objects = city["CityObjects"]
    buildings, surfaces = [], []
    stats = {"buildings": 0, "modelled": 0, "review": 0, "reasons": {}, "roof_types": {},
             "heights": [], "volume": 0.0, "roof_area": 0.0, "roof_surfaces": 0,
             "wall_surfaces": 0}
    for identifier, city_object in objects.items():
        if city_object.get("type") != "Building":
            continue
        stats["buildings"] += 1
        attributes = city_object.get("attributes") or {}
        lod_used, parts = None, 0
        for part_id in city_object.get("children") or []:
            part = objects.get(part_id)
            if not part:
                continue
            solids = [g for g in (part.get("geometry") or [])
                      if g.get("type") in ("Solid", "MultiSurface", "CompositeSurface")]
            if not solids:
                continue
            geometry = max(solids, key=_lod_rank)
            parts += 1
            lod_used = str(geometry.get("lod"))
            kinds = (geometry.get("semantics") or {}).get("surfaces") or []
            for index, surface in _surfaces(geometry):
                semantic = kinds[index] if index is not None and index < len(kinds) else {}
                kind = semantic.get("type", "")
                rings = [points[np.asarray(ring, dtype=np.int64)] for ring in surface if len(ring) >= 3]
                if not rings:
                    continue
                normal = newell_normal(rings[0])
                area = 0.5 * float(np.linalg.norm(normal))
                for hole in rings[1:]:
                    area -= 0.5 * float(np.linalg.norm(newell_normal(hole)))
                area = max(area, 0.0)
                slope = aspect = None
                if kind == "RoofSurface":
                    slope, aspect = slope_aspect(normal)
                    stats["roof_surfaces"] += 1
                    stats["roof_area"] += area
                elif kind == "WallSurface":
                    stats["wall_surfaces"] += 1
                z = np.concatenate([ring[:, 2] for ring in rings])
                outer = semantic.get("on_footprint_edge")
                surfaces.append({
                    "rings": rings, "building": identifier, "part": part_id, "type": kind,
                    "lod": lod_used,
                    "slope": None if slope is None else round(slope, 2),
                    "aspect": None if aspect is None else round(aspect, 1),
                    "area": round(area, 2), "z_min": round(float(z.min()), 3),
                    "z_max": round(float(z.max()), 3),
                    "outer_wall": None if outer is None else int(bool(outer))})
        modelled = parts > 0
        mode = attributes.get("rf_extrusion_mode")
        roof_type = attributes.get("rf_roof_type")
        if not modelled and attributes.get("rf_success") is False:
            roof_type = "reconstruction error"
        elif not modelled and roof_type in (None, "unknown") and attributes.get("rf_pointcloud_unusable"):
            roof_type = "too few points"
        ground = number(attributes.get("rf_h_ground"))
        h70 = number(attributes.get("rf_h_roof_70p")) if modelled else None
        h_max = number(attributes.get("rf_h_roof_max")) if modelled else None
        volume = next((v for v in (number(attributes.get(f"rf_volume_lod{n}"))
                                   for n in ("22", "13", "12")) if v is not None), None)
        rmse = next((v for v in (number(attributes.get(f"rf_rmse_lod{n}"))
                                 for n in ("22", "13", "12")) if v is not None), None)
        nodata = number(attributes.get("rf_nodata_frac"))
        height = None if h70 is None or ground is None else h70 - ground
        flag, why, hint = review_of(modelled, mode, rmse, nodata, attributes)
        if modelled:
            stats["modelled"] += 1
            if height is not None:
                stats["heights"].append(height)
            if volume is not None:
                stats["volume"] += volume
        stats["roof_types"][str(roof_type)] = stats["roof_types"].get(str(roof_type), 0) + 1
        if flag:
            stats["review"] += 1
            for code in why.split(";"):
                stats["reasons"][code] = stats["reasons"].get(code, 0) + 1
        outline = next((g for g in (city_object.get("geometry") or [])
                        if str(g.get("lod")).startswith("0")), None)
        if outline is None:
            continue
        planes = attributes.get("rf_roof_planes", attributes.get("rf_roof_n_planes"))
        for surface in outline["boundaries"]:
            rings = [points[np.asarray(ring, dtype=np.int64)][:, :2] for ring in surface if len(ring) >= 3]
            if not rings:
                continue
            area = area_2d(rings[0]) - sum(area_2d(hole) for hole in rings[1:])
            buildings.append({
                "rings": rings, "id": identifier, "modelled": int(modelled),
                "review": flag, "review_why": why, "review_hint": hint,
                "mode": mode, "roof_type": roof_type, "lod": lod_used, "parts": parts,
                "h_ground": ground,
                "h_roof_min": number(attributes.get("rf_h_roof_min")) if modelled else None,
                "h_roof_50p": number(attributes.get("rf_h_roof_50p")) if modelled else None,
                "h_roof_70p": h70, "h_roof_max": h_max,
                "h_ridge": number(attributes.get("rf_h_roof_ridge")) if modelled else None,
                "height": None if height is None else round(height, 2),
                "height_max": None if h_max is None or ground is None else round(h_max - ground, 2),
                "volume": None if volume is None else round(volume, 1),
                "area": round(area, 1),
                "roof_planes": planes if isinstance(planes, int) and not isinstance(planes, bool) else None,
                "pt_density": number(attributes.get("rf_pt_density")),
                "nodata_frac": nodata, "rmse": rmse})
    return buildings, surfaces, stats


BUILDING_FIELDS = [
    ("id", "str"), ("modelled", "int"), ("review", "int"), ("review_why", "str"),
    ("review_hint", "str"), ("mode", "str"), ("roof_type", "str"), ("lod", "str"),
    ("parts", "int"), ("h_ground", "float"), ("h_roof_min", "float"), ("h_roof_50p", "float"),
    ("h_roof_70p", "float"), ("h_roof_max", "float"), ("h_ridge", "float"), ("height", "float"),
    ("height_max", "float"), ("volume", "float"), ("area", "float"), ("roof_planes", "int"),
    ("pt_density", "float"), ("nodata_frac", "float"), ("rmse", "float")]
SURFACE_FIELDS = [
    ("building", "str"), ("part", "str"), ("type", "str"), ("lod", "str"), ("slope", "float"),
    ("aspect", "float"), ("area", "float"), ("z_min", "float"), ("z_max", "float"),
    ("outer_wall", "int")]


def _columns(rows, fields):
    """Arrays and null masks of ``fields`` for pyogrio."""
    data, masks = [], []
    for name, kind in fields:
        values = [row.get(name) for row in rows]
        mask = np.array([value is None for value in values], dtype=bool)
        if kind == "str":
            column = np.array(["" if value is None else str(value) for value in values], dtype=object)
        elif kind == "int":
            column = np.array([0 if value is None else int(value) for value in values], dtype=np.int64)
        else:
            column = np.array([np.nan if value is None else float(value) for value in values],
                              dtype=np.float64)
        data.append(column)
        masks.append(mask)
    return data, masks


def write_geopackage(path, buildings, surfaces, crs):
    """Both layers into ``path`` (a new file)."""
    import shapely
    from pyogrio.raw import write

    def polygons(rows, dimension):
        made = []
        for row in rows:
            rings = [np.asarray(ring, dtype=np.float64) for ring in row["rings"]]
            made.append(shapely.Polygon(rings[0], rings[1:]))
        return shapely.to_wkb(np.array(made, dtype=object), output_dimension=dimension)

    for layer, rows, fields, kind, dimension in (
            ("buildings", buildings, BUILDING_FIELDS, "Polygon", 2),
            ("surfaces_3d", surfaces, SURFACE_FIELDS, "Polygon Z", 3)):
        data, masks = _columns(rows, fields)
        write(str(path), polygons(rows, dimension), data, [name for name, _kind in fields],
              field_mask=masks, layer=layer, driver="GPKG", geometry_type=kind, crs=crs,
              promote_to_multi=False)


def prepare_footprints(job):
    """Write the footprint layer roofer reads; returns the counts."""
    import shapely
    from pyogrio.raw import write

    x0, y0, x1, y1 = (float(value) for value in job["bounds"])
    extent = shapely.box(x0, y0, x1, y1)
    polygons, identifiers, used = [], [], set()
    outside = invalid = split = 0
    for item in job["items"]:
        try:
            geometry = shapely.from_wkb(bytes.fromhex(item["wkb"]))
        except Exception:
            invalid += 1
            continue
        geometry = shapely.force_2d(geometry)
        if not shapely.is_valid(geometry):
            geometry = shapely.make_valid(geometry)
        parts = [part for part in shapely.get_parts(geometry)
                 if part.geom_type == "Polygon" and not part.is_empty and part.area > 0]
        if not parts:
            invalid += 1
            continue
        if len(parts) > 1:
            split += 1
        base = str(item.get("id") or "").strip() or f"b{len(identifiers) + 1}"
        for position, part in enumerate(sorted(parts, key=lambda g: -g.area)):
            if not part.intersects(extent):
                outside += 1
                continue
            identifier = base if position == 0 else f"{base}_{position + 1}"
            while identifier in used:
                identifier += "_"
            used.add(identifier)
            polygons.append(part)
            identifiers.append(identifier)
    if not polygons:
        raise RuntimeError(
            "No footprint lies on the point cloud. Check that the footprint layer covers "
            "the area of the file and that its coordinate reference system is right.")
    target = Path(job["out"])
    crs = job.get("crs_wkt") or (f"EPSG:{int(job['epsg'])}" if job.get("epsg") else None)
    write(str(target), shapely.to_wkb(np.array(polygons, dtype=object), output_dimension=2),
          [np.array(identifiers, dtype=object)], ["bid"], layer="footprints", driver="GPKG",
          geometry_type="Polygon", crs=crs, promote_to_multi=False)
    return {"written": len(polygons), "outside": outside, "invalid": invalid, "split": split}


def _part(path):
    """The name ``path`` has while it is written: c.json -> c.part.json."""
    return path.with_name(f"{path.stem}.part{path.suffix}")


def run(job):
    started = time.time()
    raw = Path(job["raw"])
    out_dir = Path(job["out_dir"])
    final_dir = Path(job.get("final_dir") or out_dir)
    name = job["name"]
    if job.get("inputs") is not None:
        # The QGIS side names the files roofer wrote for this run: nothing
        # else in the folder is read.
        files = [str(path) for path in job["inputs"]]
    else:
        files = sorted(str(path) for path in raw.rglob("*.city.jsonl"))
    if not files:
        raise RuntimeError(f"roofer wrote no building model (no *.city.jsonl in {raw}).")
    say(f"Merging {len(files)} CityJSONSeq file(s) of roofer...")
    city = merge_cityjsonseq(files)
    if not city["metadata"].get("referenceSystem") and job.get("epsg"):
        city["metadata"]["referenceSystem"] = (
            f"https://www.opengis.net/def/crs/EPSG/0/{int(job['epsg'])}")
    city["metadata"]["title"] = f"Buildings reconstructed from {job.get('source') or name}"

    # The files are written under the names the job gives (short names in a
    # staging folder: QGIS on Windows cannot open paths past 259 characters)
    # and reported under their final names in final_dir.
    final_names = {"cityjson": f"{name}_buildings.city.json",
                   "geopackage": f"{name}_buildings.gpkg",
                   "record": f"{name}_buildings_run.json"}
    final_names.update(job.get("final_names") or {})
    targets = {key: out_dir / value for key, value in final_names.items()}
    targets.update({key: Path(value) for key, value in (job.get("files") or {}).items()})
    city_final = targets["cityjson"]
    gpkg_final = targets["geopackage"]
    record_final = targets["record"]
    city_tmp = _part(city_final)
    gpkg_tmp = _part(gpkg_final)
    try:
        with open(city_tmp, "w", encoding="utf-8") as stream:
            json.dump(city, stream, separators=(",", ":"), ensure_ascii=False)
        say(f"CityJSON: {len(city['CityObjects'])} objects, {len(city['vertices'])} vertices.")
        buildings, surfaces, stats = extract_layers(city, job.get("id_field") or "")
        if not buildings:
            raise RuntimeError("roofer returned no building outline; nothing was written.")
        crs = job.get("crs_wkt") or (f"EPSG:{int(job['epsg'])}" if job.get("epsg") else None)
        write_geopackage(gpkg_tmp, buildings, surfaces, crs)
        heights = np.asarray(stats.pop("heights"), dtype=np.float64)
        result = {
            "buildings": stats["buildings"], "modelled": stats["modelled"],
            "not_modelled": stats["buildings"] - stats["modelled"], "review": stats["review"],
            "reasons": stats["reasons"], "roof_types": stats["roof_types"],
            "roof_surfaces": stats["roof_surfaces"], "wall_surfaces": stats["wall_surfaces"],
            "roof_area_m2": round(stats["roof_area"], 1), "volume_m3": round(stats["volume"], 1),
            "height_median_m": round(float(np.median(heights)), 2) if len(heights) else None,
            "height_max_m": round(float(heights.max()), 2) if len(heights) else None,
            "cityjson": str(final_dir / final_names["cityjson"]),
            "geopackage": str(final_dir / final_names["geopackage"]),
        }
        record = dict(result, tool="3D buildings", roofer=job.get("roofer"),
                      lods=job.get("lods"), source=job.get("source"),
                      roofer_seconds=job.get("seconds"),
                      finish_seconds=round(time.time() - started, 1),
                      parameters=job.get("parameters") or {})
        # Both files change together or not at all: a file of an earlier run
        # that is open elsewhere (Windows) stops the replacement before it starts.
        for existing in (city_final, gpkg_final):
            if existing.exists():
                try:
                    os.rename(existing, existing)
                except OSError as exc:
                    raise RuntimeError(
                        f"{existing.name} is in use by another program (its layers may be "
                        "loaded in QGIS) and cannot be replaced. Remove those layers or "
                        "choose another output folder; nothing was changed.") from exc
        os.replace(city_tmp, city_final)
        os.replace(gpkg_tmp, gpkg_final)
        record_tmp = _part(record_final)
        record_tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
        os.replace(record_tmp, record_final)
    finally:
        for leftover in (city_tmp, gpkg_tmp, _part(record_final),
                         Path(str(gpkg_tmp) + "-journal"),
                         Path(str(gpkg_tmp) + "-wal"), Path(str(gpkg_tmp) + "-shm")):
            try:
                leftover.unlink()
            except OSError:
                continue
    return result


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2 or argv[0] not in ("footprints", "finish"):
        print("Usage: buildings3d.py footprints|finish JOB.json")
        return 1
    try:
        with open(argv[1], encoding="utf-8") as stream:
            job = json.load(stream)
        result = prepare_footprints(job) if argv[0] == "footprints" else run(job)
    except Exception as exc:        # the caller shows this line to the user
        print(f"ERROR {type(exc).__name__}: {exc}", flush=True)
        return 1
    print("RESULT " + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
