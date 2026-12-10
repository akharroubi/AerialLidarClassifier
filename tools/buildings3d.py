"""The two steps of the 3D buildings tool that run in the tools environment.

    python buildings3d.py footprints JOB.json     before roofer
    python buildings3d.py finish JOB.json         after roofer

``footprints`` writes the outlines roofer will read: one GeoPackage with a
single layer of plain polygons and two text fields. ``bid`` is the
identifier roofer works with: a number of this tool (f0000001, f0000002...),
never the user's text. roofer names the parts of a building after it
(f0000001-0), and a user's identifier such as "block-0" would otherwise be
taken for the part of the building "block". ``footprint_id`` is the
identifier of the user (or the one made from the feature number); the
``finish`` step puts it back on every object it delivers. The QGIS side
sends the polygons already in the coordinates of the point cloud. A
multi-part outline becomes one building per part; an outline that cannot be
repaired, or that lies outside the point cloud, is left out and counted. Its
job file: ``items`` (list of {"wkb": hex, "id": text}), ``bounds`` of the
point cloud (min x, min y, max x, max y), ``crs_wkt`` / ``epsg``,
``xy_factor`` (the length in metres of the horizontal unit of the point
cloud, 1 when absent: the outlines are written multiplied by it, for the
metric twin of a point cloud that is not in metres, and then without CRS),
``out`` (the GeoPackage to write), and optionally ``cloud`` (the point cloud
roofer reads, in metres) with ``building_class`` and ``ground_class``: each
outline then gets the roof elevation of a LoD 1.1 block in a third field
(see ROOF_FALLBACK_FIELD). It ends with a line ``RESULT {"written": n,
"outside": n, "invalid": n, "split": n}``, with ``"fallback_heights": n``
(outlines that got a roof elevation) when ``cloud`` is given.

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

Before anything takes its final name the result is checked. What proves a
fault of the programs stops the step with the reason, and nothing is
delivered: an identifier written twice by roofer, a building whose part is
not a part of its own, a GeoPackage that does not hold, building by
building, what the CityJSON file holds, counts that differ. What is only an
odd building never does: a model without a roof surface or without a wall
surface is delivered as roofer made it with the flag INCOMPLETE_MODEL, and
a building roofer returned without an outline stays in the layer
``buildings`` with the footprint it was given and the flag NO_OUTLINE. Both
are counted in the result and in the run record.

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
    footprints the GeoPackage the ``footprints`` step wrote: its two fields
               give back to every building the identifier of the user
               (when absent, the identifiers of roofer are delivered as
               they are)
    units      the units of the point cloud: ``fx`` and ``fz``, the lengths
               in metres of its horizontal unit and of the unit of its
               heights, with their names. roofer worked in metres (on a
               metric twin when they are not 1); the result is brought back
               to the units of the file: see ``to_file_units``
    reference_system  the CityJSON reference system of the point cloud, set
               when roofer wrote none (it ran on a twin without CRS)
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
import warnings
from pathlib import Path

import numpy as np

ID_FIELD = "bid"                    # the identifier roofer works with: one of this tool
USER_ID_FIELD = "footprint_id"      # the identifier of the user, put back on the result
ROOF_FALLBACK_FIELD = "fallback_h_roof"     # roof elevation of a LoD 1.1 block (see below)
# roofer gives a building no model when it finds no roof plane in its points
# (since roofer 1.1 always; roofer 1.0.0 built a LoD 1.1 block instead when
# its time limit stopped the plane detection, which made the result depend on
# the load of the computer). It builds a LoD 1.1 block for such a building
# only from a roof elevation read in the footprints (--h-roof-attribute). The
# footprints step computes it the way roofer computes h_roof_70p: the 70th
# percentile of the highest point of each 0.5 m cell of the outline (building
# and ground points). An outline with fewer building points than roofer's
# minimum density gets none: roofer leaves it without model.
FALLBACK_CELL_M = 0.5
FALLBACK_PERCENTILE = 0.7
FALLBACK_MIN_DENSITY = 1.0          # building points per square metre
RMSE_REVIEW_M = 1.0        # a model further than this from its points is flagged
NODATA_REVIEW = 0.5        # so is a building half of whose outline has no points

REASONS = {
    "NOT_MODELLED": "No 3D model was built: see roof_type for the reason.",
    "SIMPLE_EXTRUSION": "The detailed model was replaced by a simple block (LoD 1.1).",
    "HIGH_RMSE": f"The model is more than {RMSE_REVIEW_M:g} m (RMSE) from the roof points.",
    "FEW_POINTS": "More than half of the outline has no points: the roof is partly guessed.",
    "INVALID_SOLID": "The solid has geometry errors (val3dity codes in the CityJSON).",
    "GLASS_ROOF": "A glass roof was detected: laser returns on glass are unreliable.",
    "INCOMPLETE_MODEL": "The 3D model has no roof surface or no wall surface: it is "
                        "delivered as roofer made it.",
    "NO_OUTLINE": "roofer returned no outline for this building: the footprint it was "
                  "given is shown instead.",
}
LISTED_IDENTIFIERS = 20     # identifiers of odd buildings named in the result


def say(text):
    print(text, flush=True)


def _shift(indices, offset):
    """Add ``offset`` to every vertex index of a nested boundary list."""
    if isinstance(indices, list):
        return [_shift(value, offset) for value in indices]
    return indices + offset if indices is not None else None


def internal_identifier(position):
    """The identifier roofer is given for the footprint number ``position``
    (from 1): letters and digits only, so that the names roofer makes from
    it for the parts (f0000001-0) can never be another footprint's."""
    return f"f{int(position):07d}"


def footprint_names(path):
    """{identifier given to roofer: identifier of the user}, read from the
    GeoPackage of the ``footprints`` step; None when the file does not
    carry both (it was not written by that step)."""
    from pyogrio.raw import read

    meta, _fids, _geometry, columns = read(
        str(path), layer="footprints", columns=[ID_FIELD, USER_ID_FIELD], read_geometry=False)
    fields = [str(name) for name in meta["fields"]]
    if ID_FIELD not in fields or USER_ID_FIELD not in fields:
        return None
    internal = columns[fields.index(ID_FIELD)]
    users = columns[fields.index(USER_ID_FIELD)]
    names = {str(key): str(value) for key, value in zip(internal, users)}
    if len(names) != len(internal) or len(set(names.values())) != len(names):
        raise RuntimeError(
            "The footprints prepared for roofer carry the same identifier twice; nothing was "
            "delivered. Run the tool again.")
    return names


def footprint_outlines(path):
    """{identifier of the user: polygon (shapely)} of the footprints roofer
    was given, in the coordinates it was given them (metric): for a
    building roofer returned without an outline."""
    import shapely
    from pyogrio.raw import read

    meta, _fids, geometry, columns = read(str(path), layer="footprints",
                                          columns=[USER_ID_FIELD])
    fields = [str(name) for name in meta["fields"]]
    users = columns[fields.index(USER_ID_FIELD)]
    return {str(user): polygon
            for user, polygon in zip(users, shapely.from_wkb(geometry))
            if polygon is not None and polygon.geom_type == "Polygon" and not polygon.is_empty}


def _repeated(identifier, first, second, names):
    """The refusal of an identifier roofer wrote for two objects."""
    text = (f"roofer wrote the identifier '{identifier}' for two objects (a {first} and a "
            f"{second}). One would replace the other in the result, so nothing was delivered. ")
    if names is None:
        return text + (
            "roofer names the parts of a building after its identifier (name-0, name-1...): "
            "give every footprint an identifier of its own that is not the identifier of "
            "another footprint followed by such a number, then run the tool again.")
    return text + (
        "The identifiers of your footprints are not the cause: roofer is given numbers of "
        "this tool. Run the tool again; if the message repeats, report it with the version "
        "of roofer shown in the log.")


def _delivered_identifiers(objects, names, reserved, taken):
    """{identifier of roofer: identifier delivered} for the objects of one
    feature. A building takes back the identifier of the user; its parts
    are named after it as roofer does (name-0, name-1...). A part whose
    name is already the identifier of a building (the user's "block-0" next
    to the part 0 of "block") gets the ending _part."""
    renamed = {}
    for identifier, city_object in objects.items():
        if city_object.get("type") == "Building" and identifier in names:
            renamed[identifier] = names[identifier]
    for identifier, city_object in objects.items():
        if identifier in renamed:
            continue
        wanted = identifier
        for parent in city_object.get("parents") or []:
            if parent in names and identifier.startswith(parent):
                wanted = names[parent] + identifier[len(parent):]
                break
        if wanted != identifier and (wanted in reserved or wanted in taken):
            wanted += "_part"
            while wanted in reserved or wanted in taken:
                wanted += "_"
        renamed[identifier] = wanted
        taken.add(wanted)
    return renamed


def merge_cityjsonseq(files, names=None):
    """One CityJSON object from roofer's CityJSONSeq files.

    Every feature has its own vertex list (integers, to read with the
    ``transform`` of the first line of its file). They are appended to one
    list and the indices of the geometries shifted accordingly; a file with
    another transform is brought into the first one.

    ``names`` ({identifier given to roofer: identifier of the user}, see
    footprint_names) gives every building back the identifier of the user,
    in its key, in its ``bid`` attribute and in the references between a
    building and its parts. An identifier roofer wrote twice is refused:
    the second object would silently replace the first."""
    city = None
    vertices = []
    names = names if names else None
    reserved = set(names.values()) if names else set()
    taken, kinds, delivered_names = set(), {}, {}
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
                objects = item.get("CityObjects", {})
                for identifier, city_object in objects.items():
                    if identifier in kinds:
                        raise RuntimeError(_repeated(
                            identifier, kinds[identifier], city_object.get("type"), names))
                    kinds[identifier] = city_object.get("type")
                renamed = {}
                if names:
                    renamed = _delivered_identifiers(objects, names, reserved, taken)
                    delivered_names.update(renamed)
                for identifier, city_object in objects.items():
                    for geometry in city_object.get("geometry") or []:
                        if "boundaries" in geometry:
                            geometry["boundaries"] = _shift(geometry["boundaries"], offset)
                    extent = city_object.get("geographicalExtent")
                    if extent is not None and not any(extent):
                        del city_object["geographicalExtent"]     # zeros of a building without model
                    delivered = renamed.get(identifier, identifier)
                    attributes = city_object.get("attributes")
                    if isinstance(attributes, dict):
                        # roofer copies the fields of the footprints: the roof
                        # elevation of the footprints step is not delivered.
                        attributes.pop(ROOF_FALLBACK_FIELD, None)
                    if names:
                        if isinstance(attributes, dict) and identifier in names:
                            attributes.pop(USER_ID_FIELD, None)
                            if ID_FIELD in attributes:
                                attributes[ID_FIELD] = delivered
                    if delivered in city["CityObjects"]:
                        raise RuntimeError(_repeated(
                            delivered, city["CityObjects"][delivered].get("type"),
                            city_object.get("type"), names))
                    city["CityObjects"][delivered] = city_object
    if city is None:
        raise RuntimeError("roofer wrote no CityJSON feature.")
    # The references between buildings and parts, once every name is known
    # (a building may name an object that another feature holds).
    for city_object in city["CityObjects"].values() if delivered_names else ():
        for key in ("children", "parents"):
            if city_object.get(key):
                city_object[key] = [delivered_names.get(name, name)
                                    for name in city_object[key]]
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


def _listed(problems, limit=3):
    """The first problems of a list as one sentence part."""
    text = "; ".join(problems[:limit])
    if len(problems) > limit:
        text += f"; and {len(problems) - limit} more"
    return text


def check_structure(city):
    """Refuse a CityJSON object in which a building and its parts do not
    name each other: every child of a building must be a BuildingPart
    whose only parent is that building, and every part must have one."""
    objects = city["CityObjects"]
    problems = []
    for identifier, city_object in objects.items():
        kind = city_object.get("type")
        if kind == "Building":
            children = city_object.get("children") or []
            if len(set(children)) != len(children):
                problems.append(f"building '{identifier}' names the same part twice")
            for child in children:
                part = objects.get(child)
                if part is None:
                    problems.append(f"building '{identifier}' names the part '{child}', which "
                                    "roofer did not write")
                elif part.get("type") != "BuildingPart":
                    problems.append(f"building '{identifier}' names '{child}' as its part, and "
                                    f"that object is a {part.get('type')}")
                elif (part.get("parents") or []) != [identifier]:
                    problems.append(f"the part '{child}' named by building '{identifier}' "
                                    "belongs to another building")
        elif kind == "BuildingPart":
            parents = city_object.get("parents") or []
            parent = objects.get(parents[0]) if len(parents) == 1 else None
            if (parent is None or parent.get("type") != "Building"
                    or identifier not in (parent.get("children") or [])):
                problems.append(f"the part '{identifier}' has no building of its own")
    if problems:
        raise RuntimeError(
            f"The output of roofer is not consistent: {_listed(problems)}. Nothing was "
            "delivered. Run the tool again; if the message repeats, report it with the "
            "version of roofer shown in the log.")


def _counted(geometry):
    """Number of surfaces of each semantic type in one geometry (the
    surfaces that have at least one ring of three vertices)."""
    counts = {}
    kinds = (geometry.get("semantics") or {}).get("surfaces") or []
    for index, surface in _surfaces(geometry):
        if not any(len(ring) >= 3 for ring in surface):
            continue
        semantic = kinds[index] if index is not None and index < len(kinds) else {}
        kind = semantic.get("type", "")
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def has_outline(city_object):
    """True when the building has a 2D outline (a geometry of level of
    detail 0 with at least one ring of three vertices)."""
    outline = next((g for g in (city_object.get("geometry") or [])
                    if str(g.get("lod")).startswith("0")), None)
    if outline is None:
        return False
    return any(len(ring) >= 3 for surface in outline.get("boundaries") or []
               for ring in surface)


def is_incomplete(parts, counts):
    """True for a 3D model without a roof surface or without a wall surface."""
    return bool(parts) and not (counts.get("RoofSurface") and counts.get("WallSurface"))


def city_counts(city):
    """{building: (parts with a model, {surface type: number})}, counted
    from the CityJSON object alone (its highest level of detail)."""
    objects = city["CityObjects"]
    found = {}
    for identifier, city_object in objects.items():
        if city_object.get("type") != "Building":
            continue
        parts, counts = 0, {}
        for child in city_object.get("children") or []:
            part = objects.get(child) or {}
            if part.get("type") != "BuildingPart":
                continue
            solids = [g for g in (part.get("geometry") or [])
                      if g.get("type") in ("Solid", "MultiSurface", "CompositeSurface")]
            if not solids:
                continue
            parts += 1
            for kind, number in _counted(max(solids, key=_lod_rank)).items():
                counts[kind] = counts.get(kind, 0) + number
        found[identifier] = (parts, counts)
    return found


def geopackage_counts(path):
    """What the GeoPackage at ``path`` holds, read back from the file:
    {building: (modelled, parts, review codes)} of the layer ``buildings``,
    and {building: {surface type: number}} and {part: building} of
    ``surfaces_3d``."""
    from pyogrio.raw import read

    def columns(layer, wanted):
        meta, _fids, _geometry, data = read(str(path), layer=layer, columns=wanted,
                                            read_geometry=False)
        fields = [str(name) for name in meta["fields"]]
        return [data[fields.index(name)] for name in wanted]

    buildings = {}
    for identifier, modelled, parts, why in zip(
            *columns("buildings", ["id", "modelled", "parts", "review_why"])):
        entry = (int(modelled), int(parts),
                 tuple(code for code in str(why or "").split(";") if code))
        if buildings.setdefault(str(identifier), entry) != entry:
            raise RuntimeError(
                f"The GeoPackage holds building '{identifier}' twice with different values; "
                "nothing was delivered. Run the tool again.")
    surfaces, owners = {}, {}
    for building, part, kind in zip(*columns("surfaces_3d", ["building", "part", "type"])):
        counts = surfaces.setdefault(str(building), {})
        counts[str(kind)] = counts.get(str(kind), 0) + 1
        if owners.setdefault(str(part), str(building)) != str(building):
            raise RuntimeError(
                f"The GeoPackage gives the part '{part}' to two buildings; nothing was "
                "delivered. Run the tool again.")
    return buildings, surfaces, owners


def check_delivery(city, geopackage, result):
    """Refuse a result whose files contradict each other: the GeoPackage,
    read back from the file, must hold for every building what the CityJSON
    object holds (its parts, its surfaces by type, the flag of a model
    without roof or wall and of a missing outline), and the counts of the
    run must be those of the files. A contradiction is a fault of this
    program or of roofer's output, never of the user's data: an odd building
    alone (an incomplete model, no outline) is delivered with its flag."""
    expected = city_counts(city)
    buildings, surfaces, owners = geopackage_counts(geopackage)
    objects = city["CityObjects"]
    problems = []
    for identifier in expected:
        if identifier not in buildings:
            problems.append(f"building '{identifier}' is not in the layer 'buildings'")
    for identifier in buildings:
        if identifier not in expected:
            problems.append(f"the layer 'buildings' holds '{identifier}', which is not a "
                            "building of the CityJSON file")
    incomplete = without_outline = 0
    for identifier, (parts, counts) in expected.items():
        odd_model = is_incomplete(parts, counts)
        no_outline = not has_outline(objects[identifier])
        incomplete += odd_model
        without_outline += no_outline
        if identifier not in buildings:
            continue
        modelled, written_parts, codes = buildings[identifier]
        if modelled != int(parts > 0) or written_parts != parts:
            problems.append(f"building '{identifier}' has {parts} part(s) with a model in the "
                            f"CityJSON file and {written_parts} in the GeoPackage")
        if surfaces.get(identifier, {}) != counts:
            problems.append(
                f"building '{identifier}' has {sum(counts.values())} surface(s) in the "
                f"CityJSON file and {sum(surfaces.get(identifier, {}).values())} in the "
                "GeoPackage")
        if ("INCOMPLETE_MODEL" in codes) != odd_model or ("NO_OUTLINE" in codes) != no_outline:
            problems.append(f"building '{identifier}' does not carry in the GeoPackage the "
                            "flags its model has in the CityJSON file")
    for identifier in surfaces:
        if identifier not in expected:
            problems.append(f"the layer 'surfaces_3d' holds surfaces of '{identifier}', which "
                            "is not a building of the CityJSON file")
    for part, building in owners.items():
        if part not in (objects.get(building, {}).get("children") or []):
            problems.append(f"the layer 'surfaces_3d' gives the part '{part}' to building "
                            f"'{building}', which does not have it")
    modelled = sum(1 for parts, _counts in expected.values() if parts)
    totals = {kind: sum(counts.get(kind, 0) for _parts, counts in expected.values())
              for kind in ("RoofSurface", "WallSurface")}
    if (result["buildings"] != len(expected) or result["modelled"] != modelled
            or result["roof_surfaces"] != totals["RoofSurface"]
            or result["wall_surfaces"] != totals["WallSurface"]
            or result["incomplete_models"] != incomplete
            or result["without_outline"] != without_outline):
        problems.append(
            f"the counts of the run ({result['buildings']} buildings, {result['modelled']} "
            f"with a model, {result['incomplete_models']} incomplete, "
            f"{result['without_outline']} without outline) are not those of the CityJSON "
            f"file ({len(expected)}, {modelled}, {incomplete}, {without_outline})")
    if problems:
        raise RuntimeError(
            f"The CityJSON file and the GeoPackage do not agree: {_listed(problems)}. Nothing "
            "was delivered. Run the tool again; if the message repeats, report it with the "
            "version of roofer shown in the log.")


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


def review_of(modelled, mode, rmse, nodata, attributes, incomplete=False, no_outline=False):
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
    if incomplete:
        codes.append("INCOMPLETE_MODEL")
    if no_outline:
        codes.append("NO_OUTLINE")
    return (1 if codes else 0), ";".join(codes), " ".join(REASONS[code] for code in codes)


FALLBACK_MODE = "lod11_fallback"    # rf_extrusion_mode of a building delivered as a block
FALLBACK_LOD = "1.1"                # its level of detail, whatever level was asked for


def label_effective_lod(city):
    """Give the model of every building that roofer delivered as a simple
    block (rf_extrusion_mode lod11_fallback, flagged SIMPLE_EXTRUSION) the
    level of detail it has, LoD 1.1, in place: roofer labels that block with
    the level asked for (2.2...), so a user who selects the LoD 2.2 models
    would take simple blocks for detailed roofs. Every geometry of the parts
    of such a building is labelled 1.1; when several levels were asked for,
    roofer writes the same block for each, and one copy is kept. The level
    asked for stays in the field ``lod_requested`` of the GeoPackage.
    Returns the identifiers of the buildings relabelled."""
    objects = city["CityObjects"]
    changed = []
    for identifier, city_object in objects.items():
        if city_object.get("type") != "Building":
            continue
        if (city_object.get("attributes") or {}).get("rf_extrusion_mode") != FALLBACK_MODE:
            continue
        touched = False
        for part_id in city_object.get("children") or []:
            part = objects.get(part_id)
            if not part or part.get("type") != "BuildingPart":
                continue
            kept, seen = [], set()
            for geometry in part.get("geometry") or []:
                if geometry.get("type") in ("Solid", "MultiSurface", "CompositeSurface"):
                    if geometry.get("lod") != FALLBACK_LOD:
                        geometry = dict(geometry, lod=FALLBACK_LOD)
                        touched = True
                    key = json.dumps(geometry, sort_keys=True)
                    if key in seen:
                        continue
                    seen.add(key)
                kept.append(geometry)
            part["geometry"] = kept
        if touched:
            changed.append(identifier)
    return changed


def unit_lengths(units):
    """(fx, fx, sz): the factors that turn x, y and z of the point cloud
    into metres (heights pointing up): the lengths of their units, the one
    of z negative when the vertical axis of the point cloud points down
    (``units["down"]``: a depth, whose heights are -Z)."""
    units = units or {}
    fx, fz = float(units.get("fx") or 1.0), float(units.get("fz") or 1.0)
    return np.array([fx, fx, -fz if units.get("down") else fz], dtype=np.float64)


def file_transform(transform, units):
    """(scale, translate) of the CityJSON transform that gives the vertices
    in the units of the point cloud, from the metric one roofer wrote: both
    divided by the length of the unit of each axis. The integer vertices are
    the same, so nothing is rounded. For a vertical axis pointing down the z
    scale is negative here; to_file_units writes it positive with the
    integer z of every vertex negated, which gives the same values."""
    lengths = unit_lengths(units)
    return (np.asarray(transform["scale"], dtype=np.float64) / lengths,
            np.asarray(transform["translate"], dtype=np.float64) / lengths)


def _elevation(value, fz):
    """A metric elevation in the unit (and the vertical direction) of the
    heights of the point cloud."""
    return None if value is None else value / fz


SURFACE_GEOMETRIES = ("MultiSurface", "CompositeSurface", "Solid", "MultiSolid", "CompositeSolid")


def reversed_ring(ring):
    """The ring ``ring`` (a sequence of vertices or vertex indices, not
    closed) walked the other way from the same first vertex: [a, b, c, d]
    gives [a, d, c, b]. Negating z mirrors a surface; walking its rings the
    other way keeps its normal, computed in the coordinates of the file,
    pointing out of the solid."""
    return ring[:1] + ring[:0:-1] if isinstance(ring, list) else \
        np.concatenate([ring[:1], ring[:0:-1]])


def _reverse_rings(boundaries):
    """Every ring under ``boundaries`` (nested lists, a ring being a list of
    vertex indices) walked the other way, as a new nested list."""
    if boundaries and all(isinstance(value, (int, np.integer)) for value in boundaries):
        return reversed_ring(list(boundaries))
    return [_reverse_rings(item) if isinstance(item, list) else item for item in boundaries]


def to_file_units(city, units):
    """Bring the CityJSON object of roofer (metric) to the units of the
    point cloud, in place. Positions and elevations change: the transform
    (see file_transform), the extent of the file and of every object, and
    the elevation attributes of roofer (every ``rf_h_...`` of a building and
    of a roof surface: floor, roof percentiles, ridge). Measures stay as
    roofer wrote them: volumes in cubic metres, RMSE and nodata radius in
    metres, point density per square metre, slope and azimuth in degrees.

    A point cloud whose vertical axis points down (``units["down"]``) gets
    its z back as depths, like its own Z: the integer z of every vertex is
    negated and the z scale stays positive, so the values are exactly those
    of the transform of file_transform; the lowest and highest z of each
    extent change places. Negating z mirrors every surface: every ring of
    every surface geometry (exterior and interior rings, every level of
    detail, the outlines and the LoD 1.1 blocks too) is then walked the
    other way (reversed_ring), so that a solid keeps the normals of its
    faces pointing outwards, and a positive signed volume, in the
    coordinates of the file."""
    lengths = unit_lengths(units)
    if np.all(lengths == 1.0):
        return
    scale, translate = file_transform(city["transform"], units)
    flip = lengths[2] < 0
    if flip:
        scale[2] = -scale[2]
        city["vertices"] = [[x, y, -z] for x, y, z in city["vertices"]]
    city["transform"] = {"scale": scale.tolist(), "translate": translate.tolist()}
    extent = city["metadata"].get("geographicalExtent")
    if extent and city["vertices"]:
        table = np.asarray(city["vertices"], dtype=np.float64)
        low = table.min(axis=0) * scale + translate
        high = table.max(axis=0) * scale + translate
        city["metadata"]["geographicalExtent"] = [round(float(v), 3) for v in (*low, *high)]
    fz = float(lengths[2])

    def elevations(attributes):
        for key, value in attributes.items():
            if key.startswith("rf_h_") and number(value) is not None:
                attributes[key] = value / fz

    for city_object in city["CityObjects"].values():
        extent = city_object.get("geographicalExtent")
        if extent and len(extent) == 6:
            converted = [float(value) / float(lengths[position % 3])
                         for position, value in enumerate(extent)]
            if flip:
                converted[2], converted[5] = converted[5], converted[2]
            city_object["geographicalExtent"] = converted
        if isinstance(city_object.get("attributes"), dict):
            elevations(city_object["attributes"])
        for geometry in city_object.get("geometry") or []:
            if flip and geometry.get("type") in SURFACE_GEOMETRIES and geometry.get("boundaries"):
                geometry["boundaries"] = _reverse_rings(geometry["boundaries"])
            for surface in (geometry.get("semantics") or {}).get("surfaces") or []:
                if isinstance(surface, dict):
                    elevations(surface)


def extract_layers(city, id_field, units=None, footprints=None, requested=None):
    """Rows of the two GeoPackage layers and the counts of the run, from the
    metric CityJSON object of roofer (before to_file_units). The geometries
    and the elevations (h_ground, h_roof_*, h_ridge, z_min, z_max) are given
    in the units of the point cloud (``units``); the measures are computed
    in metres whatever these units: height, height_max and rmse in metres,
    area in square metres, volume in cubic metres, slope and aspect in
    degrees of the true (metric) shape.

    Every building has its row in ``buildings``. One that roofer returned
    without an outline takes the footprint it was given (``footprints``: a
    function returning {identifier: polygon}, called only then; without it
    the row has no geometry) and the flag NO_OUTLINE. A model without a roof
    surface or without a wall surface counts as a model (its surfaces are
    delivered) and takes the flag INCOMPLETE_MODEL.

    ``lod`` is the level of detail of the model delivered (see
    label_effective_lod: 1.1 for a simple block), ``lod_requested`` the
    level(s) asked from roofer (``requested``, as text)."""
    scale = np.asarray(city["transform"]["scale"], dtype=np.float64)
    translate = np.asarray(city["transform"]["translate"], dtype=np.float64)
    table = np.asarray(city["vertices"], dtype=np.float64).reshape(-1, 3)
    points = table * scale + translate
    lengths = unit_lengths(units)
    fz = float(lengths[2])
    flip = fz < 0                   # z negated: a vertical axis pointing down
    given = None                    # the footprints, read when one is needed
    if np.all(lengths == 1.0):
        placed = points
    else:
        file_scale, file_translate = file_transform(city["transform"], units)
        placed = table * file_scale + file_translate
    objects = city["CityObjects"]
    buildings, surfaces = [], []
    stats = {"buildings": 0, "modelled": 0, "review": 0, "reasons": {}, "roof_types": {},
             "heights": [], "volume": 0.0, "roof_area": 0.0, "roof_surfaces": 0,
             "wall_surfaces": 0, "incomplete": [], "no_outline": []}
    for identifier, city_object in objects.items():
        if city_object.get("type") != "Building":
            continue
        stats["buildings"] += 1
        attributes = city_object.get("attributes") or {}
        lod_used, parts = None, 0
        roofs = walls = 0
        for part_id in city_object.get("children") or []:
            part = objects.get(part_id)
            if not part or part.get("type") != "BuildingPart":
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
                kept = [np.asarray(ring, dtype=np.int64) for ring in surface if len(ring) >= 3]
                if not kept:
                    continue
                rings = [points[ring] for ring in kept]         # metric: the measures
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
                    roofs += 1
                elif kind == "WallSurface":
                    stats["wall_surfaces"] += 1
                    walls += 1
                # as delivered: for a vertical axis pointing down (z negated),
                # every ring walked the other way, as in the CityJSON file
                # (to_file_units); slope, aspect and area above are those of
                # the metric shape, so they are the physical ones
                rings = [placed[reversed_ring(ring) if flip else ring] for ring in kept]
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
        # Without a model: roofer failed, or it went through the detailed
        # reconstruction (mode "standard", roof planes found) and returned
        # no solid: both are a reconstruction error. Otherwise it skipped the
        # building: its own reason ("no points", "no planes"), or too few
        # points when it gives none.
        if not modelled and (attributes.get("rf_success") is False or mode == "standard"):
            roof_type = "reconstruction error"
        elif not modelled and roof_type in (None, "unknown") and attributes.get("rf_pointcloud_unusable"):
            roof_type = "too few points"
        ground = number(attributes.get("rf_h_ground"))
        h70 = number(attributes.get("rf_h_roof_70p")) if modelled else None
        h_max = number(attributes.get("rf_h_roof_max")) if modelled else None
        # roofer writes a volume of 0 (and an RMSE) for some buildings it
        # returns without a model: only a model has them.
        volume = next((v for v in (number(attributes.get(f"rf_volume_lod{n}"))
                                   for n in ("22", "13", "12")) if v is not None),
                      None) if modelled else None
        rmse = next((v for v in (number(attributes.get(f"rf_rmse_lod{n}"))
                                 for n in ("22", "13", "12")) if v is not None),
                    None) if modelled else None
        nodata = number(attributes.get("rf_nodata_frac"))
        height = None if h70 is None or ground is None else h70 - ground
        # The outline: the one roofer returned (level of detail 0), else the
        # footprint roofer was given for this building.
        outline = next((g for g in (city_object.get("geometry") or [])
                        if str(g.get("lod")).startswith("0")), None)
        outlines = []               # (area in square metres or None, rings as delivered)
        for surface in (outline or {}).get("boundaries") or []:
            kept = [np.asarray(ring, dtype=np.int64) for ring in surface if len(ring) >= 3]
            if not kept:
                continue
            rings = [points[ring][:, :2] for ring in kept]      # metric: the area
            area = area_2d(rings[0]) - sum(area_2d(hole) for hole in rings[1:])
            outlines.append((area, [placed[ring][:, :2] for ring in kept]))
        no_outline = not outlines
        if no_outline:
            if given is None:
                given = footprints() if footprints is not None else {}
            polygon = given.get(identifier)
            if polygon is None:
                outlines.append((None, []))
            else:
                rings = [np.asarray(ring.coords, dtype=np.float64)[:, :2]
                         for ring in (polygon.exterior, *polygon.interiors)]
                outlines.append((float(polygon.area), [ring / lengths[:2] for ring in rings]))
            stats["no_outline"].append(identifier)
        incomplete = modelled and not (roofs and walls)
        if incomplete:
            stats["incomplete"].append(identifier)
        flag, why, hint = review_of(modelled, mode, rmse, nodata, attributes, incomplete,
                                    no_outline)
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
        planes = attributes.get("rf_roof_planes", attributes.get("rf_roof_n_planes"))
        for area, rings in outlines:
            buildings.append({
                "rings": rings, "id": identifier, "modelled": int(modelled),
                "review": flag, "review_why": why, "review_hint": hint,
                "mode": mode, "roof_type": roof_type, "lod": lod_used,
                "lod_requested": requested, "parts": parts,
                "h_ground": _elevation(ground, fz),
                "h_roof_min": _elevation(
                    number(attributes.get("rf_h_roof_min")) if modelled else None, fz),
                "h_roof_50p": _elevation(
                    number(attributes.get("rf_h_roof_50p")) if modelled else None, fz),
                "h_roof_70p": _elevation(h70, fz), "h_roof_max": _elevation(h_max, fz),
                "h_ridge": _elevation(
                    number(attributes.get("rf_h_roof_ridge")) if modelled else None, fz),
                "height": None if height is None else round(height, 2),
                "height_max": None if h_max is None or ground is None else round(h_max - ground, 2),
                "volume": None if volume is None else round(volume, 1),
                "area": None if area is None else round(area, 1),
                "roof_planes": planes if isinstance(planes, int) and not isinstance(planes, bool) else None,
                "pt_density": number(attributes.get("rf_pt_density")),
                "nodata_frac": nodata, "rmse": rmse})
    return buildings, surfaces, stats


BUILDING_FIELDS = [
    ("id", "str"), ("modelled", "int"), ("review", "int"), ("review_why", "str"),
    ("review_hint", "str"), ("mode", "str"), ("roof_type", "str"), ("lod", "str"),
    ("lod_requested", "str"), ("parts", "int"), ("h_ground", "float"), ("h_roof_min", "float"), ("h_roof_50p", "float"),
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
            # No ring: a building without outline whose footprint is not known.
            made.append(shapely.Polygon(rings[0], rings[1:]) if rings else None)
        return shapely.to_wkb(np.array(made, dtype=object), output_dimension=dimension)

    for layer, rows, fields, kind, dimension in (
            ("buildings", buildings, BUILDING_FIELDS, "Polygon", 2),
            ("surfaces_3d", surfaces, SURFACE_FIELDS, "Polygon Z", 3)):
        data, masks = _columns(rows, fields)
        write(str(path), polygons(rows, dimension), data, [name for name, _kind in fields],
              field_mask=masks, layer=layer, driver="GPKG", geometry_type=kind, crs=crs,
              promote_to_multi=False)


def roof_fallback_heights(cloud, outlines, building_class, ground_class,
                          cell=FALLBACK_CELL_M, chunk=5_000_000):
    """For each outline (shapely polygons in the coordinates of the point
    cloud ``cloud``, in metres): the roof elevation of the LoD 1.1 block
    roofer builds when it finds no roof plane (see ROOF_FALLBACK_FIELD), or
    None when the outline holds fewer than FALLBACK_MIN_DENSITY building
    points per square metre. Only the building and ground points inside the
    extent of the outlines are kept, as one highest elevation per cell."""
    import laspy
    import shapely

    outlines = np.asarray(outlines, dtype=object)
    heights = [None] * len(outlines)
    if not len(outlines):
        return heights
    x0, y0, x1, y1 = (float(value) for value in shapely.total_bounds(outlines))
    columns = int(math.floor((x1 - x0) / cell)) + 1
    keys, tops, counts = [], [], []

    def reduce(key, top, count):
        order = np.argsort(key, kind="stable")
        key, top, count = key[order], top[order], count[order]
        first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        return key[first], np.maximum.reduceat(top, first), np.add.reduceat(count, first)

    with laspy.open(str(cloud)) as reader:
        for points in reader.chunk_iterator(chunk):
            kind = np.asarray(points.classification)
            building = kind == int(building_class)
            wanted = building | (kind == int(ground_class))
            if not wanted.any():
                continue
            x = np.asarray(points.x)[wanted]
            y = np.asarray(points.y)[wanted]
            inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
            if not inside.any():
                continue
            column = np.floor((x[inside] - x0) / cell).astype(np.int64)
            row = np.floor((y[inside] - y0) / cell).astype(np.int64)
            key, top, count = reduce(row * columns + column,
                                     np.asarray(points.z)[wanted][inside].astype(np.float64),
                                     building[wanted][inside].astype(np.int64))
            keys.append(key)
            tops.append(top)
            counts.append(count)
    if not keys:
        return heights
    key, top, count = reduce(np.concatenate(keys), np.concatenate(tops),
                             np.concatenate(counts))
    centres = shapely.points(x0 + (key % columns + 0.5) * cell,
                             y0 + (key // columns + 0.5) * cell)
    cell_index, outline_index = shapely.STRtree(outlines).query(centres, predicate="within")
    if not len(cell_index):
        return heights
    order = np.argsort(outline_index, kind="stable")
    cell_index, outline_index = cell_index[order], outline_index[order]
    starts = np.flatnonzero(np.r_[True, outline_index[1:] != outline_index[:-1]])
    for start, end in zip(starts, np.r_[starts[1:], len(outline_index)]):
        position = int(outline_index[start])
        cells = cell_index[start:end]
        area = float(shapely.area(outlines[position]))
        if area <= 0 or count[cells].sum() < FALLBACK_MIN_DENSITY * area:
            continue
        values = np.sort(top[cells])
        heights[position] = float(values[int(len(values) * FALLBACK_PERCENTILE)])
    return heights


def prepare_footprints(job):
    """Write the footprint layer roofer reads; returns the counts."""
    import shapely
    from pyogrio.raw import write

    x0, y0, x1, y1 = (float(value) for value in job["bounds"])
    extent = shapely.box(x0, y0, x1, y1)
    polygons, identifiers, internal, used = [], [], [], set()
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
            internal.append(internal_identifier(len(polygons)))
    if not polygons:
        raise RuntimeError(
            "No footprint lies on the point cloud. Check that the footprint layer covers "
            "the area of the file and that its coordinate reference system is right.")
    target = Path(job["out"])
    crs = job.get("crs_wkt") or (f"EPSG:{int(job['epsg'])}" if job.get("epsg") else None)
    outlines = np.array(polygons, dtype=object)
    factor = float(job.get("xy_factor") or 1.0)
    if factor != 1.0:
        # For the metric twin of a point cloud that is not in metres.
        outlines = shapely.transform(outlines, lambda coordinates: coordinates * factor)
    names = [ID_FIELD, USER_ID_FIELD]
    values = [np.array(internal, dtype=object), np.array(identifiers, dtype=object)]
    masks = [np.zeros(len(internal), dtype=bool), np.zeros(len(internal), dtype=bool)]
    fallback = None
    if job.get("cloud"):
        say("Reading the roof elevation of each footprint from the point cloud...")
        heights = roof_fallback_heights(job["cloud"], outlines, job["building_class"],
                                        job["ground_class"])
        fallback = sum(value is not None for value in heights)
        names.append(ROOF_FALLBACK_FIELD)
        values.append(np.array([np.nan if value is None else value for value in heights],
                               dtype=np.float64))
        masks.append(np.array([value is None for value in heights], dtype=bool))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # a layer without CRS is meant (metric twin)
        write(str(target), shapely.to_wkb(outlines, output_dimension=2), values, names,
              field_mask=masks, layer="footprints", driver="GPKG", geometry_type="Polygon",
              crs=crs, promote_to_multi=False)
    result = {"written": len(polygons), "outside": outside, "invalid": invalid, "split": split}
    if fallback is not None:
        result["fallback_heights"] = fallback
    return result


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
    names = footprint_names(job["footprints"]) if job.get("footprints") else None
    city = merge_cityjsonseq(files, names)
    check_structure(city)
    if not city["metadata"].get("referenceSystem") and job.get("epsg"):
        city["metadata"]["referenceSystem"] = (
            f"https://www.opengis.net/def/crs/EPSG/0/{int(job['epsg'])}")
    if not city["metadata"].get("referenceSystem") and job.get("reference_system"):
        city["metadata"]["referenceSystem"] = str(job["reference_system"])
    # The CRS of the point cloud as CityJSON 2.0.2 can say it: one address in
    # referenceSystem, and the vertical system with the direction of its axis
    # in two added members ("+": properties CityJSON lets a file add).
    reference = job.get("reference") or {}
    if not city["metadata"].get("referenceSystem") and reference.get("referenceSystem"):
        city["metadata"]["referenceSystem"] = str(reference["referenceSystem"])
    for key in ("+verticalReferenceSystem", "+verticalAxis"):
        if reference.get(key):
            city["metadata"][key] = str(reference[key])
    units = job.get("units") or {}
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
        # A building delivered as a simple block carries the level of detail
        # it has (1.1) in both files, not the level asked for.
        blocks = label_effective_lod(city)
        if blocks:
            say(f"{len(blocks)} building(s) delivered as a simple block are labelled LoD "
                f"{FALLBACK_LOD} (asked: {job.get('lods') or 'unknown'}).")
        # The layers are read from the metric object of roofer (their measures
        # are metric); the object is then brought to the units of the file.
        buildings, surfaces, stats = extract_layers(
            city, job.get("id_field") or "", units,
            (lambda: footprint_outlines(job["footprints"])) if names else None,
            requested=job.get("lods"))
        to_file_units(city, units)
        with open(city_tmp, "w", encoding="utf-8") as stream:
            json.dump(city, stream, separators=(",", ":"), ensure_ascii=False)
        say(f"CityJSON: {len(city['CityObjects'])} objects, {len(city['vertices'])} vertices.")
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
            # Odd buildings, delivered with their flag: a model without a roof
            # or a wall surface (counted in "modelled"), and a building roofer
            # returned without an outline (shown with its footprint).
            "incomplete_models": len(stats["incomplete"]),
            "incomplete_identifiers": stats["incomplete"][:LISTED_IDENTIFIERS],
            "without_outline": len(stats["no_outline"]),
            "without_outline_identifiers": stats["no_outline"][:LISTED_IDENTIFIERS],
            # buildings delivered as a simple block, labelled LoD 1.1 in both files
            "simple_blocks": len(blocks),
            "cityjson": str(final_dir / final_names["cityjson"]),
            "geopackage": str(final_dir / final_names["geopackage"]),
        }
        check_delivery(city, gpkg_tmp, result)
        record = dict(result, tool="3D buildings", roofer=job.get("roofer"),
                      lods=job.get("lods"), source=job.get("source"),
                      roofer_seconds=job.get("seconds"),
                      finish_seconds=round(time.time() - started, 1),
                      parameters=job.get("parameters") or {})
        if units:
            metric = (float(units.get("fx") or 1.0) == 1.0 and float(units.get("fz") or 1.0) == 1.0
                      and not units.get("down"))
            record["units"] = {
                "horizontal": {"name": units.get("horizontal"),
                               "metres": float(units.get("fx") or 1.0)},
                "vertical": {"name": units.get("vertical"),
                             "metres": float(units.get("fz") or 1.0),
                             "declared": bool(units.get("vertical_declared")),
                             "source": units.get("vertical_from")},
                "computed_in": "metres" if metric else
                               "metres, on a metric copy of the point cloud and the footprints"
                               + (" whose heights point up (-Z)" if units.get("down") else ""),
                "vertical_axis": (
                    "down: Z of the point cloud is a depth; the positions and elevations "
                    "delivered are depths too, the measures are positive" if units.get("down")
                    else "up"),
                "positions_and_elevations": (
                    "in the units of the point cloud: geometry of both files; h_ground, "
                    "h_roof_min, h_roof_50p, h_roof_70p, h_roof_max, h_ridge, z_min, z_max "
                    "(GeoPackage); geographicalExtent and every rf_h_ attribute (CityJSON)"),
                "measures": (
                    "metric whatever the units of the point cloud: height, height_max, rmse, "
                    "rf_rmse_, rf_nodata_r in metres; area in square metres; volume and "
                    "rf_volume_ in cubic metres; pt_density in points per square metre; "
                    "slope, aspect, rf_slope, rf_azimuth in degrees"),
            }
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
