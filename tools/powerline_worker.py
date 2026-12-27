"""The engine of the "Power line clearance" tool.

It runs in the plugin's tools environment (numpy, laspy, scipy, shapely) as
a separate process, started by processing/powerline_algorithm.py:

    python powerline_worker.py probe JOB.json
    python powerline_worker.py run JOB.json

"probe" reads the headers of the files. "run" finds the conductors, their
supports and spans, or takes them from a reviewed result, measures the
distances around them and writes the results into the work folder of the
job. The job file is JSON; lengths are metres, whatever the units of the
files:

    inputs        LAS / LAZ files of one survey (never modified)
    work          folder for the results (it exists and is empty)
    classes       {"wire": [14], "pole": [15], "ground": [2],
                   "vegetation": [3, 4, 5], "building": [6], "other": []}
    near, far     the two distances of the user: closer than ``near`` and
                  closer than ``far`` (far >= near > 0)
    ground_limit  lowest height above ground asked for (0: only reported;
                  ground closer than ``far`` is listed in any case)
    search        distances are kept and drawn up to here (>= far)
    trees         look for trees that could reach a conductor by falling
    tree_margin   added to the height of these trees
    extra_sag, swing   assumed positions of the conductors besides the
                  surveyed one (metres at mid-span, degrees); 0: none
    place_length  longest place, along the line
    near_points   write near_points.laz
    review        folder with the powerline_state.json and
                  powerline_points.npz of an earlier run, as corrected in
                  the review panel (null: find the conductors)
    units         null (read from the files), "metre", "foot", "us_foot"
    epsg_units    as for profile_sections.py
    crs_units     [plan, height] in metres of the CRS given by the user, for
                  files that do not say theirs (null: none)
    table_unit    "m" or "ft": the unit of the distances in near_points.laz

Results, in the work folder:

    powerline_state.json   supports, spans, conductors, places, trees
    powerline_points.npz   the points the review panel draws
    near_points.laz        points near the lines with their distance

Messages go to standard output as for profile_sections.py. Exit code 0:
results written; 2: refused; 1: failure.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parent
CHUNK_POINTS = 2_000_000
STATE = "powerline_state.json"
POINTS = "powerline_points.npz"
NEAR_POINTS = "near_points.laz"
STATE_VERSION = 1

KINDS = ("vegetation", "building", "ground", "other")
UNLISTED = len(KINDS)           # points of a class that is in none of the lists
POLE = UNLISTED + 256           # the pole class, among the points on a cable
MOBILE_POLES = 64               # poles of the Mobile mapping classifier (core/registry.py); a fence of the Railway one
TREE_REACH = 60.0               # farthest foot of a tree that is looked at
# The ground counts as seen below a conductor within this distance in plan,
# and the foot of a tree or the ground under a branch within the other.
BELOW, FOOT = 2.0, 6.0
# Where the cloud is looked for beyond the end of a cable (metres), and how
# close to a building a cable ends that is fixed to it.
AHEAD, FARTHER = (4.0, 7.0, 10.0), (15.0, 20.0, 27.0, 35.0)
# A wall reaches this close to the height of a cable that ends at it, and is this close to its continuation.
AT_WALL, WALL_ASIDE = 0.3, 0.6
HELD = 1.5
# The way of a cable beyond its end, a place per metre. Points of another class
# on it (within ON_WAY), with something seen well below, are the cable itself
# where they make a thin row: a classifier can take a part of it for a building.
# A roof or its edge fills the strips beside the way, and beside the ridge of a
# steep one the roof is seen not so far below. So many places tell it.
ONWARD, ON_WAY, WELL_BELOW, UNDER_WAY, ONWARD_LEAST = np.arange(1.5, 9.0), 0.5, 2.5, 1.0, 3
STRIP, STRIPS, FILLED, THIN = 0.25, 12, 0.42, 0.27
OF_CABLE = 0.3                  # and points this close to its way are the cable, not a wall, nor anything beside another one
LEVEL = 0.25                    # unless a flat roof lies there: points this close to the height of the ends, on both sides
NOISE_CLASSES = (7, 18)
ON_CABLE = 1.0                  # a cell of building points this close to a conductor holds returns of the cable itself
INSULATORS = 16                 # "wire-structure connector" of the standard: part of the line, no object beside it
HELD_ALONG = 5.0                # so far along a cable from its support, insulators and arms stand around it
GOES_ON = 5.0                   # what goes on from there without a gap for no more than this is the support's too
STRING_LEAST = 8.0              # a cable that ends closer than this to its support hangs from a string there
AFTER_STRING, ON_STRING = 2.0, 0.5      # its yoke ends no farther behind the first point of the wire, and as close to the curve


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


# The reader of headers and units, and the corridor test, are those of the
# profile tool.
sections = load_module("alc_profile_sections", HERE / "profile_sections.py")
Refused = sections.Refused
probe = sections.probe


def rules():
    return load_module("alc_powerline_rules", PLUGIN / "core" / "powerline_rules.py")


def modules():
    conductor = load_module("alc_conductor", PLUGIN / "core" / "conductor.py")
    trace = load_module("alc_powerline_trace", HERE / "powerline_trace.py")
    trace.Piece.fit = staticmethod(conductor.fit_conductor)
    network = load_module("alc_powerline_network", HERE / "powerline_network.py")
    clearance = load_module("alc_powerline_clearance", HERE / "powerline_clearance.py")
    return conductor, trace, network, clearance


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

class Survey:
    """The files of the job, and their coordinates in metres."""

    def __init__(self, job, origin=None):
        import laspy
        self.laspy = laspy
        self.units_module = load_module("alc_las_units", PLUGIN / "utils" / "las_units.py")
        self.files, self.empty = [], []
        for name in job.get("inputs") or []:
            path = Path(name)
            if not path.is_file():
                raise Refused(f"The point cloud {path} does not exist.")
            with laspy.open(str(path)) as reader:
                header = reader.header
                if int(header.point_count) == 0:
                    self.empty.append(path.name)
                    continue
                units = sections._units_of(header, job, self.units_module)
                if not units.detected and job.get("crs_units"):
                    units = self.units_module.LinearUnits(*map(float, job["crs_units"]), "the CRS that was given")
                self.files.append({
                    "path": path, "points": int(header.point_count),
                    "format": int(header.point_format.id),
                    "mins": np.array(header.mins, float), "maxs": np.array(header.maxs, float),
                    # The extents of a header are only trusted once the points were read.
                    "known": False, "units": units})
        if not self.files:
            raise Refused("No point cloud is given." if not self.empty else
                          f"The point cloud holds no points ({', '.join(self.empty)}). Nothing was written.")
        self.units = self.files[0]["units"]
        for entry in self.files:
            units = entry["units"]
            if units.angular:
                raise Refused(
                    f"{entry['path'].name} is in geographic coordinates (degrees), where a "
                    "distance has no meaning. Reproject the point cloud to a projected CRS in "
                    "metres or feet (Processing > Point cloud data management > Reproject), "
                    "then run the tool again. Nothing was written.")
            if (abs(units.xy_to_m - self.units.xy_to_m) > 1e-9
                    or abs(units.z_to_m - self.units.z_to_m) > 1e-9):
                raise Refused(
                    f"{entry['path'].name} and {self.files[0]['path'].name} are not in the same "
                    f"units ({units.describe()}; {self.units.describe()}). Give tiles of one "
                    "survey, in one CRS. Nothing was written.")
        self.xy_m, self.z_m = float(self.units.xy_to_m), float(self.units.z_to_m)
        if origin is not None:
            self.origin = np.array(origin, dtype=float)
        else:
            # A place among the points, whatever the headers say (a stray
            # point at 0, 0 as well): the coordinates kept for the review
            # have seven digits.
            with laspy.open(str(self.files[0]["path"])) as reader:
                first = next(reader.chunk_iterator(100_000))
            self.origin = np.floor([float(np.median(np.asarray(v))) for v in (first.x, first.y, first.z)])

    def same_as(self, state):
        """Refuse files or units other than those of the reviewed result."""
        if (abs(self.xy_m - float(state["xy_to_m"])) > 1e-9 or abs(self.z_m - float(state["z_to_m"])) > 1e-9):
            raise Refused(
                f"The reviewed result was measured with other units than now ({self.units.describe()}). Choose "
                "the 'Units of the point cloud' (advanced parameters) of the first run. Nothing was written.")
        # Two tiles can have one name and as many points, in two folders.
        paths = list(state.get("inputs") or [])
        left = [dict(f, path=paths[i] if i < len(paths) else "") for i, f in enumerate(state.get("files") or [])]
        some = bool(left)
        alike = Counter((f["name"], int(f["points"])) for f in left)
        for entry in self.files:
            same = [f for f in left if (f["name"], int(f["points"])) == (entry["path"].name, entry["points"])]
            exact = next((f for f in same if Path(f["path"]) == entry["path"]), None)
            found = exact or (same[0] if same else None)
            if found is None:
                if some:
                    break
                continue
            left.remove(found)
            if exact is None and alike[(entry["path"].name, entry["points"])] > 1:
                # The survey was moved, and nothing says which of the two this
                # is: it is read whole.
                continue
            entry["mins"], entry["maxs"] = np.array(found["mins"], float), np.array(found["maxs"], float)
            entry["known"] = True
        else:
            found = True
        if some and (found is None or left):
            raise Refused(
                "The reviewed result was made from other point clouds than the ones given now. "
                "Give the files of the first run. Nothing was written.")

    def metres(self, x, y, z):
        return np.column_stack([(x - self.origin[0]) * self.xy_m, (y - self.origin[1]) * self.xy_m,
                                (z - self.origin[2]) * self.z_m])

    def back(self, xyz):
        """Metres to the coordinates of the files."""
        xyz = np.asarray(xyz, dtype=np.float64)
        out = np.empty_like(xyz)
        out[..., 0] = xyz[..., 0] / self.xy_m + self.origin[0]
        out[..., 1] = xyz[..., 1] / self.xy_m + self.origin[1]
        out[..., 2] = xyz[..., 2] / self.z_m + self.origin[2]
        return out

    def blocks(self, files, progress, cancelled):
        """(file, points) blocks; checks that every file is complete."""
        total = sum(entry["points"] for entry in files) or 1
        done = 0
        for entry in files:
            read = 0
            with self.laspy.open(str(entry["path"])) as reader:
                for points in reader.chunk_iterator(CHUNK_POINTS):
                    if cancelled():
                        raise RuntimeError("Cancelled")
                    read += len(points)
                    done += len(points)
                    if len(points):
                        yield entry, points
                    progress(done / total)
            if read != entry["points"]:
                raise Refused(
                    f"{entry['path'].name}: its header declares {entry['points']:,} points but "
                    f"{read:,} were read: the file is truncated or damaged. Nothing was "
                    "written; repair or export the file again.")


def usable(points):
    """Points that are not marked as withheld."""
    try:
        return ~np.asarray(points.withheld, dtype=bool)
    except Exception:
        return np.ones(len(points), dtype=bool)


def read_lines(survey, classes, progress, cancelled, air=None):
    """The wire and the pole points of every file, and the points per class.
    ``air``: gets the points of buildings and what tells the height below."""
    layer = np.ones(256, dtype=np.int64)
    layer[classes["building"]] = 0
    layer[classes["wire"] + classes["pole"] + list(NOISE_CLASSES)] = -1
    wire = np.isin(np.arange(256), classes["wire"])
    pole = np.isin(np.arange(256), classes["pole"])
    counts = np.zeros(256, np.int64)
    kept = {"wire": [], "pole": []}
    extents = {}
    for entry, points in survey.blocks(survey.files, progress, cancelled):
        low = np.array([float(np.min(points.x)), float(np.min(points.y)), float(np.min(points.z))])
        high = np.array([float(np.max(points.x)), float(np.max(points.y)), float(np.max(points.z))])
        if entry["path"] in extents:
            low, high = np.minimum(low, extents[entry["path"]][0]), np.maximum(high, extents[entry["path"]][1])
        extents[entry["path"]] = (low, high)
        codes = np.asarray(points.classification, dtype=np.uint8)
        counts += np.bincount(codes, minlength=256)
        if air is not None and classes["building"]:
            air.add(survey.metres(np.asarray(points.x), np.asarray(points.y), np.asarray(points.z)),
                    np.where(usable(points), layer[codes], -1))
        for name, table in (("wire", wire), ("pole", pole)):
            mask = table[codes]
            if mask.any():
                mask &= usable(points)
                index = np.flatnonzero(mask)
                kept[name].append(survey.metres(np.asarray(points.x)[index], np.asarray(points.y)[index],
                                                np.asarray(points.z)[index]))
    for entry in survey.files:
        if entry["path"] in extents:
            entry["mins"], entry["maxs"] = extents[entry["path"]]
            entry["known"] = True
    return (*(np.vstack(kept[n]) if kept[n] else np.empty((0, 3)) for n in ("wire", "pole")), counts)


# ---------------------------------------------------------------------------
# Conductors
# ---------------------------------------------------------------------------

def new_network(wire, pole, report, cancelled):
    """Conductors, supports and spans from the points, as plain records, and
    which wire points lie on surfaces."""
    conductor, trace, network, _ = modules()
    facts = {}
    pieces, _left = trace.trace(wire, lambda share: report("progress", 20 + 25 * share), cancelled, facts)
    if facts["surface"]:
        report("info", f"{facts['surface']:,} wire points lie on surfaces or in trees, not on cables, and were left out.")
    if facts["surface"] > max(0.05 * len(wire), 200):
        report("warning",
               f"{100.0 * facts['surface'] / len(wire):.0f} % of the wire points lie on surfaces such as roofs and "
               "walls, not on cables: the classification took other objects for wire. They were left out. Look at "
               "the wire class in a 3D view: real cables may be missing from it as well.")
    pieces, supports, ends, spans, loose = network.build(pieces, pole)
    network.name_lines(spans, supports, pieces)
    drawn = network.reach_supports(spans, pieces, supports)
    order = sorted(range(len(spans)), key=lambda i: (spans[i].line, natural(spans[i].name)))
    used = sorted({s for span in spans for s in span.supports if s >= 0},
                  key=lambda s: natural(supports[s].name))
    place = {s: i for i, s in enumerate(used)}
    state = {"supports": [], "spans": [], "conductors": []}
    for s in used:
        q = supports[s]
        state["supports"].append({"name": q.name, "x": q.x, "y": q.y, "top": q.top,
                                  "base": None if math.isnan(q.base) else q.base,
                                  "source": q.source, "points": q.points})
    for i in order:
        span = spans[i]
        a, b = span.supports
        state["spans"].append({"name": span.name, "line": f"L{span.line + 1}",
                               "supports": [place.get(a, -1), place.get(b, -1)]})
        members = sorted(span.members, key=lambda k: _position(pieces[k], span, supports))
        for n, k in enumerate(members, 1):
            low, high = drawn[k]
            state["conductors"].append({
                "name": f"{span.name} / {n}", "span": len(state["spans"]) - 1, "kind": "conductor",
                "drawn": [low, high], "fit": "automatic", "status": "",
                "curve": pieces[k].line.record()})
    for n, (k, why) in enumerate(sorted(loose.items()), 1):
        curve = pieces[k].curve
        state["conductors"].append({
            "name": f"loose {n}", "span": -1, "kind": why, "drawn": [curve.start, curve.end],
            "fit": "automatic", "status": "", "curve": pieces[k].line.record()})
    return state, facts["on_surface"]


def natural(name):
    out, digits = [], ""
    for char in name + " ":
        if char.isdigit():
            digits += char
            continue
        if digits:
            out.append((1, int(digits), ""))
            digits = ""
        out.append((0, 0, char))
    return out


def _position(piece, span, supports):
    """Conductors of a span from left to right, then from top to bottom,
    looking along the span from its first support."""
    curve = piece.curve
    middle = piece.line.world(np.array([0.5 * (curve.start + curve.end)]))[0]
    a, b = span.supports
    if a >= 0 and b >= 0:
        first = np.array([supports[a].x, supports[a].y])
        d = np.array([supports[b].x, supports[b].y]) - first
    elif max(a, b) >= 0:
        first = np.array([supports[max(a, b)].x, supports[max(a, b)].y])
        d = middle[:2] - first
    else:
        first, d = piece.ends()[0][:2], piece.axis
    d = d / max(np.linalg.norm(d), 1e-9)
    aside = float((middle[1] - first[1]) * d[0] - (middle[0] - first[0]) * d[1])
    return (-round(aside / 0.6), -float(middle[2]))


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def _numbers(job):
    def number(name, default, least=0.0):
        value = float(job.get(name) if job.get(name) is not None else default)
        if not math.isfinite(value) or value < least:
            raise Refused(f"{name} must be a number of at least {least:g}.")
        return value

    out = {"near": number("near", 3.0), "far": number("far", 5.0), "ground_limit": number("ground_limit", 0.0),
           "search": number("search", 10.0), "tree_margin": number("tree_margin", 0.0),
           "extra_sag": number("extra_sag", 0.0), "swing": number("swing", 0.0),
           "place_length": number("place_length", 20.0)}
    if out["near"] <= 0:
        raise Refused("The first distance must be more than 0.")
    out["far"] = max(out["far"], out["near"])
    out["search"] = max(out["search"], out["far"], out["ground_limit"])
    return out


def run(job, report=None, cancelled=None):
    report = report or (lambda kind, value: None)
    cancelled = cancelled or (lambda: False)
    started = time.monotonic()
    work = Path(job["work"])
    if not work.is_dir():
        raise Refused(f"The work folder {work} does not exist.")
    conductor, trace, _network, clearance = modules()
    values = _numbers(job)
    classes = {name: sorted({int(c) for c in (job.get("classes") or {}).get(name) or []})
               for name in ("wire", "pole") + KINDS}
    if not classes["wire"]:
        raise Refused("No wire class is given.")

    # 1. The conductors.
    review = job.get("review")
    stored_near = None
    if review:
        try:
            state = json.loads((Path(review) / STATE).read_text(encoding="utf-8"))
            if int(state["version"]) > STATE_VERSION:
                raise Refused("The checked result was made by a newer version of the plugin than this one. Update the "
                              "plugin, or run the tool on the point cloud again. Nothing was written.")
            with np.load(Path(review) / POINTS, allow_pickle=False) as stored:
                wire = stored["wire"].astype(np.float64)
                pole_points = stored["pole"]
                stored_near = (stored["near"], stored["near_code"])
                on_surface = (stored["wire_surface"] if "wire_surface" in stored.files
                              else np.zeros(len(wire), dtype=bool))
                in_air = stored["air"].astype(np.float64) if "air" in stored.files else np.empty((0, 3))
        except Refused:
            raise
        except Exception as exc:
            raise Refused(f"The checked result in {review} could not be read: its files are damaged "
                          f"({type(exc).__name__}: {exc}). Nothing was written.") from exc
        survey = Survey(job, state["origin"])
        survey.same_as(state)
        counts = None
        report("progress", 45.0)
        _forget_spans(state)
        report("info", f"Conductors taken from the review: {len(state['conductors'])}.")
    else:
        survey, air = Survey(job), clearance.InTheAir()
        wire, pole, counts = read_lines(survey, classes, lambda s: report("progress", 18.0 * s), cancelled, air)
        in_air = air.cells(lambda s: report("progress", 18.0 + 2.0 * s), cancelled)
        present = {int(c): int(n) for c, n in enumerate(counts) if n}
        if len(wire) < 30:
            wanted = ", ".join(map(str, classes["wire"]))
            hanging = float(air.rows(in_air)[2].sum())
            raise Refused(f"NO_WIRE The point cloud has {len(wire)} points of the wire class ({wanted}). "
                          f"Classes found: {', '.join(f'{c} ({n:,})' for c, n in present.items())}."
                          + (f" Points of the building class hang in the air in long rows, {hanging:.0f} m in all: "
                             "conductors that a classifier took for a building look like that." if hanging else ""))
        report("info", f"{len(wire):,} wire points and {len(pole):,} pole points read.")
        state, on_surface = new_network(wire, pole, report, cancelled)
        if not any(c["kind"] == "conductor" for c in state["conductors"]):
            raise Refused(
                f"No conductor could be made from the {len(wire):,} wire points: they do not lie "
                "along lines. Check the wire class, and look at these points in a 3D view: "
                "another object may have been classified as wire. Nothing was written.")
        pole_points = trace.thin(pole, 0.25)[0].astype(np.float32) if len(pole) else np.empty((0, 3), np.float32)
        if not len(pole):
            named = {code for name in classes for code in classes[name]}
            elsewhere = present.get(MOBILE_POLES, 0) if MOBILE_POLES not in named else 0
            report("warning", "The point cloud has no point of the pole class: the supports are "
                              "placed where conductors change spans, and the first and last spans "
                              "of a line stay open."
                              + (f" Class {MOBILE_POLES} has {elsewhere:,} points: the Mobile mapping classifier of this "
                                 "plugin writes poles there. If this point cloud comes from it, set 'Pole and tower "
                                 f"classes' (advanced parameters) to {MOBILE_POLES} and run again." if elsewhere else ""))
    if survey.empty:
        report("info", f"Files without points were left out: {', '.join(survey.empty)}.")
    lines = [conductor.Conductor.from_record(c["curve"]) for c in state["conductors"]]
    report("progress", 50.0)

    state["settings"] = dict(values, classes=classes, trees=bool(job.get("trees")))
    state["table_unit"] = "ft" if job.get("table_unit") == "ft" else "m"

    # 2. The quality of each conductor, on all its points.
    pieces = [rules().is_piece(c) for c in state["conductors"]]
    kept = [k for k, c in enumerate(state["conductors"]) if c["status"] != "rejected" and not pieces[k]]
    drawn = [c["drawn"] for c in state["conductors"]]
    distance, owner = rules().nearest_curve(wire, [lines[k] for k in kept], [drawn[k] for k in kept]) if kept else (
        np.full(len(wire), np.inf), np.zeros(len(wire), np.int64))
    owner = np.array(kept + [len(lines)], dtype=np.int64)[np.where(np.isfinite(distance), owner, len(kept))]
    reach = np.array([rules().reach_of(line) for line in lines] + [0.0])
    owner = np.where(distance < reach[owner], owner, len(lines))
    # The points of a rejected conductor stay its own, where no other has
    # them; and those of a short piece that nobody decided about.
    gone = [k for k, c in enumerate(state["conductors"])
            if pieces[k] or (c["status"] == "rejected" and rules().keeps_points(c))]
    if gone:
        far, which = rules().nearest_curve(wire, [lines[k] for k in gone], [drawn[k] for k in gone])
        which = np.array(gone, dtype=np.int64)[np.where(np.isfinite(far), which, 0)]
        free = (owner == len(lines)) & (far < reach[which])
        owner[free] = which[free]
    owner = np.where(owner < len(lines), owner, -1).astype(np.int32)
    # A short piece whose points a cable has now is none any more.
    has = np.bincount(owner[owner >= 0], minlength=len(lines))
    stays = np.array([not piece or n >= rules().PIECE_LEAST for piece, n in zip(pieces, has)], dtype=bool)
    if not stays.all():
        owner = np.append(np.where(stays, np.cumsum(stays) - 1, -1), -1)[owner].astype(np.int32)
        state["conductors"], lines, pieces = ([value for value, stay in zip(values, stays) if stay]
                                              for values in (state["conductors"], lines, pieces))
    measured = [k for k, c in enumerate(state["conductors"])
                if c["status"] != "rejected" and (c["kind"] == "conductor" or c["status"] == "approved")]
    is_measured = set(measured)
    # Wire points along a span that belong to none of its conductors.
    span_number = np.array([c["span"] for c in state["conductors"]] + [-1])
    on_span = span_number[owner[owner >= 0]]
    on_span = np.bincount(on_span[on_span >= 0], minlength=len(state["spans"]))
    on_piece = np.array(pieces + [False])[owner]
    free = (owner < 0) | on_piece
    left, apart = rules().left_over(state, lines.__getitem__, wire[free], on_surface[free], on_span,
                                    piece=np.where(on_piece, owner, -1)[free])
    used, in_order = {c["span"] for c in state["conductors"] if c["status"] != "rejected"}, None
    for i, (span, found) in enumerate(zip(state["spans"], left)):
        span.update(zip(rules().WIRE_COUNTS, rules().counts_of(found, on_span[i])))
        if i not in used:
            in_order = wire[np.argsort(wire[:, 0])] if in_order is None else in_order
            span["wire_there"] = rules().wire_between(span, state["supports"], in_order)
    order = np.argsort(owner, kind="stable")
    cuts = np.searchsorted(owner[order], np.arange(len(lines) + 1))
    own_u = []                                 # where along itself each conductor has points
    for k, (line, record) in enumerate(zip(lines, state["conductors"])):
        low, high = record["drawn"]
        u = np.sort(line.local(wire[order[cuts[k]:cuts[k + 1]]])[0])
        own_u.append(u)
        seen, gap, beyond = rules().coverage_of(u, low, high)
        reasons, unsure = rules().quality_of(line.curve, low, high, seen, gap, beyond)
        if record["kind"] != "conductor":
            reasons = [{"jumper": "both ends at one support (a jumper?)",
                        "short": "short piece of wire away from any line"}.get(record["kind"], record["kind"])]
        path = line.world(np.linspace(low, high, max(int((high - low) / 0.5), 1) + 1))
        record.update({
            "points": int(cuts[k + 1] - cuts[k]), "seen": seen, "gap": gap, "beyond": beyond,
            "unsure": unsure, "reasons": reasons, "length": float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
            "plan_length": high - low, "sag": line.sag(low, high), "constant": line.curve.constant,
            "swing": line.curve.swing, "scatter_z": line.curve.scatter_z, "scatter_v": line.curve.scatter_v,
            "measured": k in is_measured})

    # 3. What is around the conductors. Building points in the air, but not on a conductor that is measured.
    if len(in_air) and measured:
        away = rules().nearest_curve(in_air, [lines[k] for k in measured],
                                     [state["conductors"][k]["drawn"] for k in measured])[0]
        air = clearance.InTheAir.rows(in_air[~(away < ON_CABLE)])
    else:
        air = clearance.InTheAir.rows(in_air)
    result = _surroundings(job, survey, state, lines, measured, own_u, classes, values, clearance, work,
                           stored_near, pole_points, air[0], clearance.InTheAir.rows(in_air)[0], report, cancelled)
    state["origin"] = [float(v) for v in survey.origin]
    state["xy_to_m"], state["z_to_m"] = survey.xy_m, survey.z_m
    state["version"] = STATE_VERSION
    state.pop("review_pending", None)
    state["inputs"] = [str(entry["path"]) for entry in survey.files]
    state["files"] = [{"name": entry["path"].name, "points": entry["points"],
                       "mins": [float(v) for v in entry["mins"]], "maxs": [float(v) for v in entry["maxs"]]}
                      for entry in survey.files]
    (work / STATE).write_text(json.dumps(_clean(state), allow_nan=False), encoding="utf-8")
    np.savez(work / POINTS, wire=wire.astype(np.float32), wire_owner=owner, wire_surface=on_surface,
             pole=np.asarray(pole_points, np.float32), near=result.pop("sample_xyz"),
             near_code=result.pop("sample_code"), air=in_air.astype(np.float32))
    report("progress", 100.0)
    units = survey.units
    result.update({
        "conductors": len(measured), "loose": sum(
            c["kind"] != "conductor" and not c["measured"] and c["status"] != "rejected" for c in state["conductors"]),
        "supports": len(state["supports"]), "spans": len(state["spans"]),
        "length": float(sum(state["conductors"][k]["length"] for k in measured)),
        "to_check": sum(state["conductors"][k]["status"] == "to check" for k in measured),
        "wire_points": int(len(wire)), "wire_used": int(np.isin(owner, measured).sum()),
        "wire_apart": apart, "air": _in_the_air(survey, *air),
        # (Class 13 is the shield wire of the standard; None: a review does not read the classes.)
        "class_13": int(counts[13]) if counts is not None and not any(13 in codes for codes in classes.values()) else 0,
        "class_counts": None if counts is None else {str(c): int(n) for c, n in enumerate(counts) if n},
        "units": {"xy": self_unit(units, "xy"), "z": self_unit(units, "z"), "detected": bool(units.detected),
                  "xy_to_m": survey.xy_m, "z_to_m": survey.z_m, "text": units.describe(),
                  "conflict": getattr(units, "conflict", "") or ""},
        "seconds": round(time.monotonic() - started, 1)})
    return result


def _forget_spans(state) -> None:
    """In a review: a span goes when nothing is left of it, because its
    cables were joined with those of another one, or because the reviewer
    said that there is no line. Its rejected conductors stay in the list, in
    no span."""
    for record in state["conductors"]:
        record.pop("corrected", None)
    named = {c["span"] for c in state["conductors"]}
    kept = {c["span"] for c in state["conductors"] if c["status"] != "rejected"}
    gone = {i for i, span in enumerate(state["spans"]) if i not in kept and (
        rules().no_line(span) or (min(span["supports"]) < 0 and i not in named))}
    if not gone:
        return
    number = {i: n for n, i in enumerate(i for i in range(len(state["spans"])) if i not in gone)}
    state["spans"] = [span for i, span in enumerate(state["spans"]) if i in number]
    for record in state["conductors"]:
        record["span"] = number.get(record["span"], -1)


def self_unit(units, which):
    factor = abs(units.xy_to_m if which == "xy" else units.z_to_m)
    return "metres" if abs(factor - 1) < 1e-9 else "feet" if abs(factor - 0.3048) < 1e-3 else f"{factor:g} m"


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _clean(value):
    """Plain JSON values; a number that is not finite becomes null."""
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, (np.generic, np.ndarray)):
        return _clean(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _finite(value, digits=3):
    return round(float(value), digits) if value is not None and math.isfinite(value) else None


def _format_for(formats) -> int:
    """The point format that holds the fields of all these."""
    colour, near_infrared = bool(formats & {2, 3, 5, 7, 8, 10}), bool(formats & {8, 10})
    if max(formats) >= 6:
        return 8 if near_infrared else 7 if colour else 6
    time_given = bool(formats & {1, 3, 4, 5})
    return (3 if time_given else 2) if colour else (1 if time_given else 0)


def _header_with(laspy, header, point_format):
    """A header like this one with another point format."""
    out = laspy.LasHeader(point_format=point_format, version="1.4" if point_format >= 6 else str(header.version))
    out.scales, out.offsets = header.scales, header.offsets
    out.vlrs.extend(v for v in header.vlrs if v.user_id not in ("copc", "laszip encoded") and v.record_id != 4)
    if getattr(header, "evlrs", None):
        out.vlrs.extend(v for v in header.evlrs if v.user_id == "LASF_Projection")
    out.global_encoding.wkt = header.global_encoding.wkt or point_format >= 6 and any(
        v.record_id == 2112 for v in out.vlrs)
    out.creation_date = header.creation_date
    return out


class NearWriter:
    """near_points.laz: the points near the conductors with their distances."""

    FIELDS = (("conductor_distance", "distance to the conductor"),
              ("horizontal_distance", "its horizontal part"),
              ("vertical_distance", "its vertical part"))

    def __init__(self, survey, path, unit="m", assumed=False):
        self.factor = 1.0 / 0.3048 if unit == "ft" else 1.0
        laspy = survey.laspy
        self.laspy = laspy
        formats = {entry["format"] for entry in survey.files}
        richest = max(survey.files, key=lambda entry: (entry["format"] >= 6, entry["format"]))
        with laspy.open(str(richest["path"])) as reader:
            header = copy.deepcopy(reader.header)
        if len(formats) > 1:
            # Tiles of several point formats: one that holds the fields of all.
            wanted = _format_for(formats)
            if wanted != richest["format"]:
                extra = [laspy.ExtraBytesParams(name=d.name, type=d.dtype, description=d.description, offsets=d.offsets,
                                                scales=d.scales) for d in header.point_format.extra_dimensions]
                header = _header_with(laspy, header, wanted)
                header.add_extra_dims(extra)
        header.vlrs = type(header.vlrs)([v for v in header.vlrs if v.user_id != "copc"])
        if getattr(header, "evlrs", None):
            # Records of the whole file, not of these points; a CRS kept there stays.
            header.vlrs.extend(v for v in header.evlrs if v.user_id == "LASF_Projection")
            header.evlrs = None
        have = {d.name for d in header.point_format.extra_dimensions}
        self.names = []
        for name, _text in self.FIELDS:
            number = 2
            while name in have:
                name, number = f"{name.rstrip('0123456789').rstrip('_')}_{number}", number + 1
            self.names.append(name)
        # (32 characters at most.)
        header.add_extra_dims([laspy.ExtraBytesParams(
            name=name, type=np.float32,
            description=f"to assumed positions ({unit})" if assumed else f"{text} ({unit})")
            for name, (_, text) in zip(self.names, self.FIELDS)])
        self.header = header
        safety = load_module("alc_output_safety", PLUGIN / "utils" / "output_safety.py")
        safety.make_writable(header)
        self.writer = safety.open_writer(path, header, laspy)
        self.count = 0

    def add(self, points, index, distance, horizontal, vertical):
        if len(index) == 0:
            return
        record = self.laspy.ScaleAwarePointRecord.zeros(len(index), header=self.header)
        mine, theirs = set(record.point_format.dimension_names), set(points.point_format.dimension_names)
        for name in mine & theirs - {"X", "Y", "Z"}:
            record[name] = np.asarray(points[name])[index]
        if "scan_angle" in mine and "scan_angle_rank" in theirs:
            # Whole degrees in the older formats, steps of 0.006 in the newer ones.
            record["scan_angle"] = np.round(np.asarray(points["scan_angle_rank"], float)[index] / 0.006).astype(np.int16)
        record.x = np.asarray(points.x)[index]
        record.y = np.asarray(points.y)[index]
        record.z = np.asarray(points.z)[index]
        for name, value in zip(self.names, (distance, horizontal, vertical)):
            record[name] = (value * self.factor).astype(np.float32)
        self.writer.write_points(record)
        self.count += len(index)

    def close(self):
        self.writer.close()


class Group:
    """The conductors of one span: every span has distances of its own, so
    that a tree at a support, or between two lines, counts for both."""

    def __init__(self, clearance, members, lines, drawn, values, limits, hung):
        self.members = np.array(members, dtype=np.int64)      # places in the list of measured conductors
        self.curves = clearance.curves_of([lines[n] for n in members], [drawn[n] for n in members],
                                          values["extra_sag"], values["swing"], [hung[n] for n in members])
        self.shortcut = clearance.Shortcut(self.curves, values["search"])
        low, high = self.curves.box()
        self.low, self.high = low - values["search"] - 0.1, high + values["search"] + 0.1
        self.limits = limits
        self.best = {}
        self.axis = lines[members[0]]

    def metre(self, xyz):
        """Where points lie along the span, on one axis for all its cables."""
        return self.axis.local(xyz)[0]

    def beside(self, cells, drawn, reach, step=2.0):
        """Along how many metres of the span ``cells`` lie beside a cable (not on it, nor beyond its ends)."""
        cells = cells[((cells >= self.low) & (cells <= self.high)).all(axis=1)]
        if len(cells) == 0:
            return 0.0
        distance, owner, u, _place = self.curves.nearest(cells, reach)
        there = np.flatnonzero(np.isfinite(distance) & (distance > ON_CABLE))
        low, high = np.array([drawn[n] for n in self.members], dtype=np.float64)[owner[there]].T
        there = there[(u[there] > low + 0.5) & (u[there] < high - 0.5)]
        return float(step * len(np.unique(np.floor(self.metre(cells[there]) / step))))

    def around(self, tiles):
        """Numbers of the points in the box around the span."""
        return tiles.inside(self.low, self.high)


def _surroundings(job, survey, state, lines, measured, own_u, classes, values, clearance, work, stored_near,
                  pole_points, air, rows, report, cancelled):
    """Distances, places and trees; fills the spans of ``state``. ``rows``:
    the building points that hang in the air in long rows, ``air`` those of
    them without a conductor."""
    records = state["conductors"]
    here = [lines[k] for k in measured]
    drawn = [records[k]["drawn"] for k in measured]
    trees = bool(job.get("trees"))
    state["places"], state["trees"] = [], []
    empty = {"own_returns": 0, "near_points": 0, "unlisted": {}, "kinds": {name: 0 for name in KINDS},
             "no_ground": True, "ground_places": 0, "trees_lost": 0, "trees_guessed": 0,
             "own_returns_spans": []}
    for span in state["spans"]:
        span.update({"unlisted": 0, "unlisted_at": None, "unlisted_places": 0, "unlisted_where": None,
                     "unlisted_classes": [], "unlisted_held": None,
                     "posts": 0, "posts_at": None, "posts_places": 0, "posts_where": None, "posts_own": 0,
                     "air": 0.0})
    if not measured:
        # Every conductor was rejected: nothing is measured, and it is said.
        for record in records:
            record["goes_on"] = record["at_building"] = record["taken"] = False
            if record["status"] not in ("approved", "rejected"):
                record["status"] = "to check" if record["reasons"] else "ok"
        _spans(state, lines, measured, {}, {}, {}, values)
        xyz, code = stored_near if stored_near is not None else (np.empty((0, 3), np.float32), np.empty(0, np.uint8))
        if job.get("near_points"):
            NearWriter(survey, work / NEAR_POINTS, job.get("table_unit") or "m",
                       bool(values["extra_sag"] or values["swing"])).close()
        report("warning", "No conductor is left to measure: every one was rejected. No span is assessed.")
        return dict(empty, sample_xyz=xyz, sample_code=code, **_counts(state))
    # A conductor's place along its span, from the first support.
    ways = []
    for k in measured:
        span = state["spans"][records[k]["span"]] if records[k]["span"] >= 0 else None
        ways.append(_way(lines[k], span, state["supports"], records[k]["drawn"]))
    reach = max(values["search"], TREE_REACH if trees else 0.0)
    # Straight pieces, and the stretch ahead of the ends (does the cloud go on there?).
    parts = []
    for line, (low, high) in zip(here, drawn):
        u = np.linspace(low - FARTHER[-1], high + FARTHER[-1], max(int((high - low) / 20), 1) + 5)
        parts.append(line.world(u, v=line.curve.v(np.clip(u, low, high)))[:, :2])
    segments = np.vstack([np.hstack([p[:-1], p[1:]]) for p in parts])
    # An assumed swing carries the cables aside: the strip is as much wider.
    hung = _hung(state, measured, lines, clearance)
    aside = max(clearance.widest(line, low, high, values["extra_sag"], values["swing"], h)
                for line, (low, high), h in zip(here, drawn, hung))
    mask = sections.CorridorMask(segments, reach + 2.0 + aside)
    tight = sections.CorridorMask(segments, values["search"] + 1.0 + aside)
    beside = sections.CorridorMask(segments, clearance.AROUND_CABLE + 1.0)
    files = []
    for entry in survey.files:
        low = (entry["mins"][:2] - survey.origin[:2]) * survey.xy_m
        high = (entry["maxs"][:2] - survey.origin[:2]) * survey.xy_m
        if not entry["known"] or mask.touches(low, high):
            files.append(entry)
    # Kinds of objects, then the classes that are in none of the lists.
    kind_of = np.full(256, UNLISTED, dtype=np.int64)
    kind_of[classes["wire"] + classes["pole"]] = -1
    for number, name in enumerate(KINDS):
        kind_of[classes[name]] = number
    limits = np.full(len(KINDS) + 1, values["far"])
    limits[KINDS.index("ground")] = max(values["ground_limit"], values["far"])
    by_span = {}
    for n, k in enumerate(measured):
        span = records[k]["span"]
        by_span.setdefault(span if span >= 0 else f"loose {k}", []).append(n)
    groups = [Group(clearance, members, here, drawn, values, limits, hung) for members in by_span.values()]
    surveyed = clearance.Lines(here, drawn)
    ends = rules().open_ends(state, measured, lines.__getitem__)
    ends_around, walls_near = cKDTree(np.array([end[:2] for _k, _side, end in ends])) if ends else None, []
    other_ends = [lines[k].world(np.array([records[k]["drawn"][1 - side]]))[0] for k, side, _end in ends]
    onward = Onward([lines[k].world(records[k]["drawn"][side] + (-ONWARD if side == 0 else ONWARD),
                                    v=np.full(len(ONWARD), float(lines[k].curve.v(records[k]["drawn"][side]))))
                     for k, side, _end in ends], kind_of, classes, sections)
    ground, tops = clearance.Ground(), clearance.Highest()
    present, below = clearance.Presence(2.0), clearance.Presence(2.0)
    sample = clearance.Sample()
    # The points that count are kept as cells; those on a cable one by one,
    # until it is known whether they are returns from it.
    close, cable = clearance.Close(values["place_length"]), clearance.Beside()
    along = np.array([[way(0.0), way(1.0) - way(0.0)] for way in ways])          # station = a + b u
    names = ("group", "xyz", "distance", "owner", "u", "place", "kind", "code", "number")
    unsure = {name: [] for name in names}
    waiting = []                               # the same for points of the pole class: span, distance, metre, place, number
    # What is close and gets no distance: points of a class in none of the
    # lists, and those of the pole class away from the supports of the span.
    unlisted, nameless, posts = Unlisted(), OfSpans(), OfSpans()
    held_at, strings_at, ends_at = _held_at(state, measured, lines, ways, own_u)
    is_pole, is_noise, is_object = np.zeros(256, dtype=bool), np.zeros(256, dtype=bool), np.ones(256, dtype=bool)
    is_pole[classes["pole"]] = True
    is_noise[[code for code in NOISE_CLASSES if kind_of[code] == UNLISTED]] = True
    is_object[[*NOISE_CLASSES, INSULATORS]] = False

    def within(stretches, owner, u):
        """Which places along the measured conductors lie in the stretches of theirs."""
        return ((u[:, None] >= stretches[owner, :, 0]) & (u[:, None] <= stretches[owner, :, 1])).any(axis=1)

    def of_support(owner, u, distance):
        """Which points without a listed class belong to what holds the cable."""
        return within(held_at, owner, u) | (within(strings_at, owner, u) & (distance < ON_STRING))
    assumes = bool(values["extra_sag"] or values["swing"])
    writer = NearWriter(survey, work / NEAR_POINTS, job.get("table_unit") or "m", assumes) if job.get("near_points") else None
    kinds_seen = np.zeros(len(KINDS) + 1, np.int64)
    codes_seen = np.ones(256, dtype=bool)            # what tells that the scanner saw below a cable
    codes_seen[classes["wire"] + classes["pole"] + list(NOISE_CLASSES)] = False
    passed = 0
    try:
        for _entry, points in survey.blocks(files, lambda s: report("progress", 50 + 35 * s), cancelled):
            x = (np.asarray(points.x, dtype=np.float64) - survey.origin[0]) * survey.xy_m
            y = (np.asarray(points.y, dtype=np.float64) - survey.origin[1]) * survey.xy_m
            first_number, passed = passed, passed + len(x)
            index = np.flatnonzero(mask.near(x, y))
            if len(index) == 0:
                continue
            index = index[usable(points)[index]]
            codes = np.asarray(points.classification, dtype=np.uint8)[index]
            z = (np.asarray(points.z, dtype=np.float64)[index] - survey.origin[2]) * survey.z_m
            xyz = np.column_stack([x[index], y[index], z])
            kind = kind_of[codes]
            kinds_seen += np.bincount(kind[kind >= 0], minlength=len(KINDS) + 1)
            ground.add(xyz[kind == KINDS.index("ground")])
            present.add(xyz)
            below.add(xyz[codes_seen[codes]])
            onward.add(xyz, codes)
            if ends_around is not None:
                # The ends of cables that are fixed to a building.
                walls = xyz[kind == KINDS.index("building")]
                walls_near.append(Onward.few(walls[np.isfinite(
                    ends_around.query(walls[:, :2], distance_upper_bound=HELD)[0])]))
            # Points on a cable that have another class: whether they are
            # returns from it is decided when all points around are known.
            on_cable = np.zeros(len(xyz), dtype=bool)
            # (Noise says nothing about it, and points of two unlisted classes nothing about each other.)
            near = np.flatnonzero((((kind >= 0) & ~is_noise[codes]) | is_pole[codes]) & beside.near(xyz[:, 0], xyz[:, 1]))
            if len(near):
                away = surveyed.nearest(xyz[near], clearance.AROUND_CABLE)[0]
                near, away = near[np.isfinite(away)], away[np.isfinite(away)]
                on_cable[near[away < clearance.OWN_RETURN]] = True
                which = np.where(is_pole[codes[near]], POLE,
                                 kind[near] + np.where(kind[near] == UNLISTED, codes[near].astype(np.int64), 0))
                cable.add(xyz[near], away, which, first_number + index[near])
            if trees:
                tops.add(xyz[(kind == KINDS.index("vegetation")) & ~on_cable])
            inner = tight.near(xyz[:, 0], xyz[:, 1])
            if not inner.any():
                continue
            index, codes, xyz, kind, on_cable = (value[inner] for value in (index, codes, xyz, kind, on_cable))
            sample.add(xyz, codes)
            nearest = np.full(len(xyz), np.inf) if writer is not None else None
            nearest_place = np.full((len(xyz), 3), np.nan) if writer is not None else None
            tiles = clearance.Tiles(xyz)
            strange = np.full(len(xyz), np.inf)                    # distance of the points of no listed class
            fixed = np.zeros(len(xyz), dtype=bool)                 # those at a support of the closest conductor
            for number, group in enumerate(groups):
                own = group.around(tiles)
                if len(own) == 0:
                    continue
                mast = own[is_pole[codes[own]]]
                if len(mast):
                    distance, owner, u, _place = group.curves.nearest(xyz[mast], values["far"])
                    near = np.isfinite(distance)
                    mast, distance, owner, u = mast[near], distance[near], group.members[owner[near]], u[near]
                    its, metre = within(held_at, owner, u) | within(ends_at, owner, u), group.metre(xyz[mast])
                    wait = on_cable[mast] & ~its
                    posts.add(number, its[~wait], distance[~wait], metre[~wait], xyz[mast[~wait]])
                    if wait.any():
                        waiting.append((np.full(np.count_nonzero(wait), number), distance[wait], metre[wait],
                                        xyz[mast[wait]], first_number + index[mast[wait]]))
                if writer is None:
                    own = own[kind[own] >= 0]
                    if len(own):
                        own = own[group.shortcut.needed(xyz[own], kind[own], group.limits, group.best)]
                    if len(own) == 0:
                        continue
                distance, owner, u, place = group.curves.nearest(xyz[own], values["search"])
                if writer is not None:
                    closer = distance < nearest[own]
                    nearest[own[closer]] = distance[closer]
                    nearest_place[own[closer]] = place[closer]
                hit = np.isfinite(distance) & (kind[own] >= 0)
                if not hit.any():
                    continue
                own, distance, owner, u, place = own[hit], distance[hit], owner[hit], u[hit], place[hit]
                its, sure = kind[own], ~on_cable[own]
                clearance.keep_closest(group.best, owner[sure], its[sure], distance[sure], 0.0)
                under = distance < group.limits[its]
                owner = group.members[owner]
                listed = under & sure & (its != UNLISTED)
                close.add(number, its[listed], xyz[own[listed]], distance[listed], owner[listed], u[listed], place[listed],
                          along[owner[listed], 0] + along[owner[listed], 1] * u[listed])
                other = np.flatnonzero(under & sure & (its == UNLISTED))
                if len(other):
                    there = of_support(owner[other], u[other], distance[other])
                    closer = distance[other] < strange[own[other]]
                    strange[own[other[closer]]], fixed[own[other[closer]]] = distance[other[closer]], there[closer]
                    listed = is_object[codes[own[other]]]
                    nameless.beside_support(number, codes[own[other]][there & listed], distance[other][there & listed])
                    other = other[~there & listed]
                    nameless.add(number, codes[own[other]], distance[other], group.metre(xyz[own[other]]), xyz[own[other]])
                wait = under & ~sure
                if wait.any():
                    for name, value in (("group", np.full(len(own), number)), ("xyz", xyz[own]), ("distance", distance),
                                        ("owner", owner), ("u", u), ("place", place), ("kind", its), ("code", codes[own]),
                                        ("number", first_number + index[own])):
                        unsure[name].append(value[wait])
            unlisted.add(codes, strange, fixed)
            if writer is not None:
                hit = np.isfinite(nearest)
                if hit.any():
                    horizontal, vertical, _ = clearance.split_distance(xyz[hit], nearest_place[hit])
                    writer.add(points, index[hit], nearest[hit], horizontal, vertical)
    finally:
        if writer is not None:
            writer.close()
    ground.finish()
    report("progress", 86.0)

    # What lies on a cable: returns from it, or an object that touches it.
    on_xyz, on_distance, on_kind, on_number = cable.finish()
    returns = clearance.returns_of_the_cable(on_xyz, on_distance, on_kind, alone=(POLE,))
    touching = (on_distance < clearance.OWN_RETURN) & ~returns & (on_kind == KINDS.index("vegetation"))
    if trees and touching.any():
        tops.add(on_xyz[touching])
    if waiting:
        number, distance, metre, place, point = (np.concatenate(values_of) for values_of in zip(*waiting))
        of_cable = _among(point.astype(np.int64), np.sort(on_number[returns & (on_kind == POLE)].astype(np.int64)))
        waiting = np.unique(point[of_cable])
        for one in np.unique(number[~of_cable]):
            mine = (number == one) & ~of_cable
            posts.add(int(one), np.zeros(np.count_nonzero(mine), dtype=bool), distance[mine], metre[mine], place[mine])
    returns &= on_kind != POLE
    returned = np.sort(on_number[returns].astype(np.int64))
    unsure = {name: (np.concatenate(value) if value else np.empty((0, 3) if name in ("xyz", "place") else 0))
              for name, value in unsure.items()}
    objects = ~_among(unsure["number"].astype(np.int64), returned)
    unsure = {name: value[objects] for name, value in unsure.items()}
    for number in np.unique(unsure["group"]).astype(np.int64):
        mine = (unsure["group"] == number) & (unsure["kind"] != UNLISTED)
        owner = unsure["owner"][mine].astype(np.int64)
        close.add(int(number), unsure["kind"][mine].astype(np.int64), unsure["xyz"][mine], unsure["distance"][mine], owner,
                  unsure["u"][mine], unsure["place"][mine], along[owner, 0] + along[owner, 1] * unsure["u"][mine])
    strange = unsure["kind"] == UNLISTED
    if strange.any():
        owner, u, code, distance, number, place = (unsure[name][strange] for name in (
            "owner", "u", "code", "distance", "group", "xyz"))
        owner = owner.astype(np.int64)
        there = of_support(owner, u, distance)
        order = np.argsort(distance, kind="stable")                   # each point once, with its closest conductor
        first = order[np.unique(unsure["number"][strange][order], return_index=True)[1]]
        unlisted.add(code[first], distance[first], there[first])
        for one in np.unique(number).astype(np.int64):
            mine = (number == one) & is_object[code.astype(np.int64)]
            nameless.beside_support(int(one), code[mine & there], distance[mine & there])
            mine &= ~there
            nameless.add(int(one), code[mine], distance[mine], groups[int(one)].metre(place[mine]), place[mine])
    for number, span in enumerate(by_span):
        if not isinstance(span, str):
            first, step = along[groups[number].members[0]]
            for found in (nameless.unlisted, posts.posts):
                state["spans"][span].update(found(number, lambda metre, a=first, b=step: float(a + b * metre),
                                                  state["supports"]))
            state["spans"][span]["air"] = groups[number].beside(air, drawn, values["search"])

    # Lowest height above ground over every position of the conductor, and
    # what was seen right below the surveyed one.
    present.finish()
    below.finish()
    height, seen = {}, {}
    for n, (line, (low, high)) in enumerate(zip(here, drawn)):
        if cancelled():
            raise RuntimeError("Cancelled")
        paths = clearance.positions(line, low, high, values["extra_sag"], values["swing"], 1.0, hung[n])
        path = np.vstack(paths)
        over = path[:, 2] - ground.at(path[:, 0], path[:, 1], BELOW, careful=1)
        height[n] = float(np.nanmin(over)) if np.isfinite(over).any() else None
        step = (high - low) / max(len(paths[0]) - 1, 1)
        unseen = ~below.near(paths[0], 0.5)
        # Beside the cable, as far as objects are listed: a line may run along the edge of the cloud.
        # In a sparse cloud the ground points themselves are metres apart.
        dense = float(below.has(paths[0]).mean())
        aside = np.append(np.array(line.normal) * values["far"], 0.0)
        sides = [~(below.has(place) if dense > 0.97 else below.near(place, 0.5 if dense > 0.85 else 1.6)) & ~unseen
                 for place in (paths[0] - aside, paths[0] + aside)]
        for name, missing in (("ground", ~np.isfinite(over[:len(paths[0])])), ("cloud", unseen),
                              ("side", max(sides, key=np.count_nonzero))):
            seen[(n, name)] = (1.0 - float(missing.mean()), rules().longest_run(missing, step))
        report("progress", 86.0 + 6.0 * (n + 1) / len(here))

    # Cables that stop while the cloud goes on. A long row in the air is no wall, nor what lies on the way of a cable.
    walls = np.vstack(walls_near) if walls_near else np.empty((0, 3))
    if len(walls) and len(rows):
        walls = walls[~np.isfinite(cKDTree(rows).query(walls, distance_upper_bound=ON_CABLE)[0])]
    if len(walls):
        walls = walls[onward.are_walls(walls)]
    held = walled = np.zeros(len(ends), dtype=bool)
    if len(walls):
        walls_at = cKDTree(walls[:, :2]).query_ball_point(ends_around.data, HELD)
        held, walled = (np.array([bool(some) and test(walls[some], end, other)
                                  for some, (_k, _side, end), other in zip(walls_at, ends, other_ends)])
                        for test in (_off_the_way, _wall_ahead))
    hangs = {}                                    # support -> the directions of the cables that hang there
    for k in measured:
        records[k]["goes_on"] = records[k]["at_building"] = records[k]["taken"] = False
        for s in state["spans"][records[k]["span"]]["supports"] if records[k]["span"] >= 0 else ():
            if s >= 0:
                hangs.setdefault(s, []).append(lines[k].axis[:2])
    for n, ((k, side, end), fixed, wall) in enumerate(zip(ends, held, walled)):
        line, u = lines[k], records[k]["drawn"][side]
        out = -1.0 if side == 0 else 1.0
        near, far = (present.has(line.world(np.array([u + out * d for d in some]),
                                            v=np.full(len(some), float(line.curve.v(u))))) for some in (AHEAD, FARTHER))
        # A cable held by a wall ends there; one that ends over a roof does not, when a pole stands ahead, and none
        # whose own points go on in another class.
        mates_ends = np.array([place for m, _side, place in ends if records[m]["span"] == records[k]["span"]])
        taken = onward.goes_on(n)
        records[k]["taken"] = records[k]["taken"] or taken
        fixed = fixed and not taken and (
            wall or not _pole_ahead(pole_points, end, other_ends[n], state["supports"], hangs, mates_ends))
        records[k]["at_building"] = records[k]["at_building"] or bool(fixed)
        # (A shadow right behind the end does not hide that the cloud goes on.)
        if taken or not fixed and (np.count_nonzero(near) >= 2 or np.count_nonzero(far) >= 3):
            records[k]["goes_on"] = True
    mates, known = {}, {}
    for k in measured:
        mates.setdefault(records[k]["span"], []).append(k)
    for k in measured:
        mine = mates[records[k]["span"]]
        records[k]["reasons"] += (rules().short_of(k, state, lines.__getitem__, mine, known)
                                  + rules().among_others(k, state, lines.__getitem__, mine))
    for record in records:
        if record["status"] not in ("approved", "rejected"):
            record["status"] = "to check" if record["reasons"] else "ok"

    joined = close.finish()
    best = {}
    for group in groups:
        for (owner, kind), value in group.best.items():
            best[(int(group.members[owner]), kind)] = value
    clearance.keep_closest(best, joined["owner"], joined["kind"], joined["distance"], 0.0)
    span_of = np.array([records[k]["span"] for k in measured], dtype=np.int64)
    state["places"] = _places(joined, values, clearance, state, lines, measured, own_u, span_of, ways, ground, cancelled)
    report("progress", 94.0)
    lost = 0
    if trees:
        standing = clearance.Treetops(tops.finish(), ground)
        found, unknown = [], []
        for group in groups:
            unknown.append(standing.lost(group.curves, TREE_REACH))
            for item in standing.reaching(group.curves, TREE_REACH, values["tree_margin"]):
                found.append(dict(item, conductor=int(group.members[item["conductor"]])))
        lost = len(clearance._apart(standing.unknown[np.unique(np.concatenate(unknown))], 3.0))
        for item in sorted(found, key=lambda t: -t["over"]):
            k = measured[item["conductor"]]
            state["trees"].append({
                "x": item["xyz"][0], "y": item["xyz"][1], "z": item["xyz"][2], "height": item["height"],
                "foot": item["foot"], "over": item["over"], "conductor": k, "span": records[k]["span"],
                "station": ways[item["conductor"]](item["u"]), "ground_seen": not item["guessed"]})
    _spans(state, lines, measured, best, height, seen, values)
    xyz, code = sample.finish()
    return dict({"sample_xyz": xyz, "sample_code": code, "own_returns": int(len(returned) + len(waiting)),
                 "own_returns_spans": _spans_of_returns(state, lines, measured, on_xyz[returns], on_kind[returns]),
                 "unlisted": unlisted.found, "near_points": writer.count if writer else 0,
                 "kinds": {name: int(kinds_seen[i]) for i, name in enumerate(KINDS)},
                 "trees_lost": lost,
                 "no_ground": not bool(kinds_seen[KINDS.index("ground")])}, **_counts(state))


class Onward:
    """Whether a cable goes on beyond its end as points of another class: a
    classifier can take a part of it for a building, and that is no wall it is
    fixed to. ``places``: per end, the places of ONWARD on its way."""

    def __init__(self, places, kind_of, classes, sections):
        self.places = np.vstack(places) if places else np.empty((0, 3))
        self.on = np.zeros(len(self.places), dtype=bool)
        self.strips = np.zeros((len(self.places), STRIPS), dtype=bool)
        self.lowest = np.full(len(self.places), np.inf)
        self.sums = np.zeros((len(places), 6))         # n, s, a, ss, sa, aa: along and across the way
        # Not of vegetation, which grows around a cable, and not of the poles.
        self.seen, self.strayed = np.ones(256, dtype=bool), kind_of != KINDS.index("vegetation")
        self.seen[list(NOISE_CLASSES)] = False
        self.strayed[classes["wire"] + classes["pole"] + list(NOISE_CLASSES)] = False
        if places:
            ways = np.array([np.append(way[0, :2], way[-1, :2]) for way in places])
            self.around = sections.CorridorMask(ways, 0.5 * STRIP * STRIPS + 0.5)
            self.tree, self.flat = cKDTree(self.places), cKDTree(self.places[:, :2])
            way = ways[:, 2:] - ways[:, :2]
            self.way = way / np.linalg.norm(way, axis=1)[:, None]
            self.rise = np.concatenate([np.gradient(way[:, 2], ONWARD) for way in places])
            # The ways from the ends on, in small steps.
            back = np.arange(0.0, ONWARD[0], 0.2)[:, None]
            steps = np.arange(ONWARD[0], ONWARD[-1] + 0.3, 0.2)
            fine = [np.vstack([way[0] + (back - ONWARD[0]) * (way[1] - way[0]) / (ONWARD[1] - ONWARD[0]),
                               np.column_stack([np.interp(steps, ONWARD, way[:, i]) for i in range(3)])]) for way in places]
            self.ways, self.of = cKDTree(np.vstack(fine)), np.repeat(np.arange(len(places)), len(fine[0]))
            self.ends = np.array([way[0] for way in fine])

    def on_way_of(self, xyz):
        """On the way beyond which end each point lies; -1: of none."""
        if len(self.places) == 0 or len(xyz) == 0:
            return np.full(len(xyz), -1, dtype=np.int64)
        distance, index = self.ways.query(xyz, distance_upper_bound=OF_CABLE)
        return np.where(np.isfinite(distance), self.of[np.minimum(index, len(self.of) - 1)], -1)

    def are_walls(self, xyz):
        """Which building points can be a wall: those on no way, and all of a
        flat roof at the height of the ends, which has points at that height
        on both sides of all the cables that end there."""
        of = self.on_way_of(xyz)
        walls, free = of < 0, xyz[of < 0]
        if walls.all() or not len(free):
            return walls
        pairs = cKDTree(self.ends).query_pairs(HELD, output_type="ndarray")
        pairs = pairs[(self.way[pairs[:, 0]] * self.way[pairs[:, 1]]).sum(axis=1) > 0.7]
        group = np.arange(len(self.ends))
        while True:                                            # (the ends of the cables that stop side by side)
            lowest = group.copy()
            np.minimum.at(lowest, pairs[:, 0], group[pairs[:, 1]])
            np.minimum.at(lowest, pairs[:, 1], group[pairs[:, 0]])
            if (lowest == group).all():
                break
            group = lowest
        near = cKDTree(free[:, :2])
        for one in np.unique(group[of[~walls]]):
            mine = np.flatnonzero(group == one)
            roof = free[sorted(set().union(*near.query_ball_point(self.ends[mine, :2], HELD)))]
            roof = roof[np.abs(roof[:, 2] - self.ends[mine, 2].mean()) < LEVEL]
            side = np.array([-self.way[one][1], self.way[one][0]])
            own, across = (self.ends[mine, :2] - self.ends[one, :2]) @ side, (roof[:, :2] - self.ends[one, :2]) @ side
            if (across < own.min()).any() and (across > own.max()).any():
                walls |= np.isin(of, mine)
        return walls

    def add(self, xyz, codes):
        if len(self.places) == 0 or len(xyz) == 0:
            return
        index = np.flatnonzero(self.around.near(xyz[:, 0], xyz[:, 1]) & self.seen[codes])
        if len(index) == 0:
            return
        some = self.few(xyz[index])
        which, place = self._pairs(self.flat, some[:, :2], UNDER_WAY)
        np.minimum.at(self.lowest, place, some[which, 2])
        some = self.few(xyz[index[self.strayed[codes[index]]]])
        wide = 0.5 * STRIP * STRIPS
        which, place = self._pairs(self.tree, some, float(np.sqrt(wide ** 2 + 0.25 + ON_WAY ** 2)))
        end = place // len(ONWARD)
        # The cables beside this one are no roof.
        other = self.on_way_of(some)[which]
        mine = (other < 0) | (other == end) | ((self.way[other] * self.way[end]).sum(axis=1) < 0.7)
        which, place, end = which[mine], place[mine], end[mine]
        off, way = some[which] - self.places[place], self.way[end]
        s, a = off[:, 0] * way[:, 0] + off[:, 1] * way[:, 1], off[:, 1] * way[:, 0] - off[:, 0] * way[:, 1]
        near = (np.abs(s) <= 0.5) & (np.abs(a) < wide) & (np.abs(off[:, 2] - s * self.rise[place]) <= ON_WAY)
        self.strips[place[near], np.floor((a[near] + wide) / STRIP).astype(np.int64)] = True
        near &= np.abs(a) <= ON_WAY
        place, end, s, a = place[near], end[near], s[near], a[near]
        self.on[place] = True
        s = s + ONWARD[place % len(ONWARD)]
        for i, value in enumerate((np.ones(len(s)), s, a, s * s, s * a, a * a)):
            self.sums[:, i] += np.bincount(end, weights=value, minlength=len(self.sums))

    @staticmethod
    def few(xyz, cube=0.1):
        """One point per small cube: enough to see what is thin and what is wide."""
        key = np.floor(xyz / cube).astype(np.int64) & 0x1FFFFF
        return xyz[np.unique((key[:, 0] << 42) | (key[:, 1] << 21) | key[:, 2], return_index=True)[1]]

    @staticmethod
    def _pairs(tree, points, reach):
        """(number of the point, number of the place) of all that are this close."""
        found = tree.query_ball_point(points, reach) if len(points) else []
        count = np.fromiter((len(f) for f in found), np.int64, len(found))
        if not count.any():
            return np.empty(0, np.int64), np.empty(0, np.int64)
        return np.repeat(np.arange(len(found)), count), np.concatenate([f for f in found if f]).astype(np.int64)

    def goes_on(self, n) -> bool:
        mine = slice(n * len(ONWARD), (n + 1) * len(ONWARD))
        on = self.on[mine]
        if np.count_nonzero(on & (self.lowest[mine] < self.places[mine, 2] - WELL_BELOW)) < ONWARD_LEAST:
            return False
        _count, s, a, ss, sa, aa = self.sums[n] / self.sums[n, 0]
        spread = aa - a * a - (sa - s * a) ** 2 / max(ss - s * s, 1e-9)
        return bool(spread < THIN ** 2 and self.strips[mine][on].mean() <= FILLED)


def _off_the_way(walls, end, inner) -> bool:
    """Whether points of a building hold the ``end`` of a cable whose other
    end is ``inner``: closer than HELD, and not all of them on its own way."""
    walls = walls[np.linalg.norm(walls - end, axis=1) <= HELD]
    length = float(np.hypot(*(end - inner)[:2]))
    if length < 1.0:
        return len(walls) > 0
    way = (end - inner)[:2] / length
    off = walls[:, :2] - end[:2]
    aside = np.abs(off[:, 1] * way[0] - off[:, 0] * way[1])
    return bool((aside > ON_WAY).any() or (np.abs(walls[:, 2] - end[2]) > ON_WAY + 0.35 * np.abs(off @ way)).any())


def _wall_ahead(walls, end, inner) -> bool:
    """Whether a wall or a gable stands at the ``end`` of a cable whose other
    end is ``inner``: points of a building across its way, up to its height.
    A roof that it passes lies below, a facade or eaves on one side of it."""
    way = (end - inner)[:2]
    length = float(np.hypot(*way))
    walls = walls[walls[:, 2] > end[2] - AT_WALL]
    if length > 1.0:
        d = (walls[:, :2] - end[:2]) / length
        aside = (d @ np.array([-way[1], way[0]]))[d @ way > -0.3]
        aside = aside[np.abs(aside) < WALL_ASIDE]
        return bool(len(aside)) and aside.min() < 0.2 and aside.max() > -0.2
    return len(walls) > 0


def _pole_ahead(poles, end, inner, supports, hangs, beside) -> bool:
    """Whether a pole stands where the next support would be, beyond the
    ``end`` of a cable whose other end is ``inner``. A pole whose known cables
    (``hangs``) all run across is one of another street, unless it stands
    right in line with this cable, or with those that end ``beside`` it."""
    way = (end - inner)[:2]
    length = float(np.hypot(*way))
    if length < 1.0 or not len(poles):
        return False
    way, side = way / length, np.array([-way[1], way[0]]) / length
    d = poles[:, :2] - end[:2]
    ahead, aside = d @ way, d @ side
    there = (ahead > 5.0) & (ahead < max(60.0, 1.5 * length)) & (poles[:, 2] > end[2] - 5.0)
    across = [(supports[s]["x"], supports[s]["y"]) for s, axes in hangs.items()
              if max(abs(float(np.dot(axis, way))) for axis in axes) < 0.7]
    others = (np.isfinite(cKDTree(np.array(across)).query(poles[:, :2], distance_upper_bound=4.0)[0]) if across
              else np.zeros(len(poles), dtype=bool))
    places = (beside[:, :2] - end[:2]) @ side
    places = places[(np.abs((beside[:, :2] - end[:2]) @ way) < 0.5 * length) & (np.abs(places) < 8.0)]
    middle, spread = 0.5 * (places.min() + places.max()), 0.5 * np.ptp(places)
    in_line = np.abs(aside - middle) < 0.5 + spread + 0.02 * ahead
    there &= np.where(others, in_line, np.abs(aside) < 1.5 + 0.12 * ahead)
    return int(np.count_nonzero(there)) >= 5


def _among(values, ordered):
    """Which values are in a sorted array."""
    if len(ordered) == 0 or len(values) == 0:
        return np.zeros(len(values), dtype=bool)
    at = np.minimum(np.searchsorted(ordered, values), len(ordered) - 1)
    return ordered[at] == values


def _hung(state, measured, lines, clearance) -> list:
    """Per measured conductor, where its cable hangs from (clearance.Hung),
    along its own axis: the supports of its span, also for a part of a
    divided cable. At an open end the support is estimated, from the longest
    cable of the span."""
    members, out = {}, []
    for k in measured:
        members.setdefault(state["conductors"][k]["span"], []).append(k)
    for k in measured:
        record, line = state["conductors"][k], lines[k]
        low, high = map(float, record["drawn"])
        if record["span"] < 0:
            out.append(clearance.hung(low, high))
            continue
        for m in members[record["span"]]:
            at = line.local(lines[m].world(np.array(state["conductors"][m]["drawn"], dtype=float)))[0]
            low, high = min(low, float(at.min())), max(high, float(at.max()))
        held = [False, False]
        for s in state["spans"][record["span"]]["supports"]:
            if s >= 0:
                q = state["supports"][s]
                at = float(line.local(np.array([q["x"], q["y"], 0.0]))[0])
                side = 0 if abs(at - low) < abs(at - high) else 1
                held[side] = True
                low, high = (at, high) if side == 0 else (low, at)
        ends = clearance.attachments(line, low, high, tuple(held))
        # A cable on a wide arm can be drawn beyond its support.
        out.append(clearance.Hung(min(ends[0], float(record["drawn"][0])), max(ends[1], float(record["drawn"][1])),
                                  low, high, not all(held)))
    return out


def _counts(state):
    """What the summary says about places and spans."""
    levels = [p["level"] for p in state["places"]]
    spans = state["spans"]
    named = {c["span"] for c in state["conductors"]}
    # A tree at a support, or between two lines, is listed for each span it could reach.
    standing = {(t["x"], t["y"], t["z"]): t["ground_seen"] for t in state["trees"]}

    def status(name):
        return sum(s["status"] == name for s in spans)

    return {"places": sum(level < 3 for level in levels), "nearer": levels.count(1),
            "ground_places": sum(p["low"] for p in state["places"]), "trees": len(standing),
            "trees_guessed": sum(not seen for seen in standing.values()),
            "spans_missing": sum(any(q["kind"] != "empty" for q in s["open"]) for s in spans),
            "rejected": sum(c["status"] == "rejected" for c in state["conductors"]),
            "spans_empty": sum(s["conductors"] == 0 and i not in named for i, s in enumerate(spans)),
            "spans_rejected": sum(s["conductors"] == 0 and i in named for i, s in enumerate(spans)),
            "spans_part_cables": sum(s["status"] == "partly measured" and "cables" in s["part"] for s in spans),
            "spans_part_below": sum(s["status"] == "partly measured" and "below" in s["part"] for s in spans),
            "spans_side": sum("beside" in s["part"] for s in spans),
            "spans_air": [s["name"] for s in spans if "air" in s["part"]],
            "spans_objects": [s["name"] for s in spans if "objects" in s["part"]],
            "wire_objects": sum(s["wire_objects"] for s in spans if "objects" in s["part"]),
            "spans_unlisted": [s["name"] for s in spans if "unlisted" in s["part"]],
            "spans_posts": [s["name"] for s in spans if "posts" in s["part"]],
            "spans_goes_on": [s["name"] for s in spans if s.get("posts_own")],
            "spans_assumed": sum("assumed" in s["part"] for s in spans),
            "spans_checked": status("measured"), "spans_part": status("partly measured"),
            "spans_to_check": status("to check"), "spans_not": status("not assessed")}


def _in_the_air(survey, cells, row, length) -> dict:
    """What the summary says about rows of building points in the air: metres, and where the longest one is."""
    if len(length) == 0:
        return {"rows": 0, "length": 0.0, "longest": 0.0, "x": None, "y": None}
    longest = int(np.argmax(length))
    mine = cells[np.asarray(row) == longest]
    middle = mine[np.argmin(np.linalg.norm(mine[:, :2] - mine[:, :2].mean(axis=0), axis=1))]
    x, y, _z = survey.back(middle)
    return {"rows": len(length), "length": float(np.sum(length)), "longest": float(length[longest]),
            "x": float(x), "y": float(y)}


def _held_at(state, measured, lines, ways, own_u) -> tuple:
    """Per measured conductor the stretches (from, to) along it, NaN for none:
    where the two supports of its span hold it; where the strings of the two
    end, as told by the first points of the wire; and around both ends of its
    cable, which can hang from a tower that was not found. Counted along the
    cable, not from the middle of a tower, whose arms can be long."""
    (held, strings, ends), cables = np.full((3, len(measured), 2, 2), np.nan), {}
    for n, k in enumerate(measured):
        record, line = state["conductors"][k], lines[k]
        low, high = map(float, record["drawn"])
        if record["span"] < 0:
            continue
        cables.setdefault(record["span"], {})[k] = n
        own = [state["supports"][s] for s in state["spans"][record["span"]]["supports"] if s >= 0]
        for i, at in enumerate(float(line.local(np.array([q["x"], q["y"], 0.0]))[0]) for q in own):
            end = min(low, high, key=lambda place: abs(place - at))
            if abs(end - at) > STRING_LEAST:          # the end of a part of a divided cable
                end = at
            held[n, i] = min(at, end) - HELD_ALONG, max(at, end) + HELD_ALONG
            if len(own_u[k]):
                first = abs(at - low) <= abs(at - high)
                wire = float(own_u[k][0 if first else -1])
                if abs(wire - end) <= STRING_LEAST:
                    strings[n, i] = (min(at, end), wire + AFTER_STRING) if first else (wire - AFTER_STRING, max(at, end))
    for own in cables.values():
        for cable in rules().joined_ends(list(own), state, lines.__getitem__):
            # Where a cable was divided, its parts have no end.
            places = [(ways[own[k]](u), own[k], i, float(u)) for k in cable
                      for i, u in enumerate(state["conductors"][k]["drawn"])]
            for _station, n, i, u in (min(places), max(places)):
                ends[n, i] = u - HELD_ALONG, u + HELD_ALONG
    return held, strings, ends


class Unlisted:
    """Points close to a conductor whose class is in none of the lists:
    {class: {"points", "closest", "at_support", "held"}}. Those where a
    support holds the conductor are counted apart, with the closest of them
    ("held"): its insulators and arms often have no class of their own."""

    def __init__(self):
        self.found = {}

    def add(self, code, distance, held):
        near = np.isfinite(distance)
        code, distance, held = np.asarray(code)[near].astype(np.int64), distance[near], held[near]
        for c in np.unique(code):
            entry = self.found.setdefault(str(int(c)), {"points": 0, "at_support": 0, "closest": None, "held": None})
            for many, name, some in (("points", "closest", distance[(code == c) & ~held]),
                                     ("at_support", "held", distance[(code == c) & held])):
                if len(some):
                    entry[many] += int(len(some))
                    entry[name] = min(float(some.min()), entry[name] if entry[name] is not None else math.inf)


def _not_of_the_supports(cell, own) -> np.ndarray:
    """Which cells (metres along a span, in order) are not the supports': all
    but their ``own`` and those that go on from these without a gap and end
    soon, such as a long string or a stay."""
    keep = ~own
    zone = cell[own]
    if len(zone) == 0:
        return keep
    part = np.cumsum(np.r_[0, np.diff(cell) > 2.0])
    side = np.searchsorted(zone, cell)                     # between which of its own cells one lies
    for one in np.unique(part[own]):
        for i in np.unique(side[keep & (part == one)]):
            run = np.flatnonzero(keep & (part == one) & (side == i))
            away = np.abs(cell[run][:, None] - zone[[max(i - 1, 0), min(i, len(zone) - 1)]]).min(axis=1)
            if away.max() <= GOES_ON:
                keep[run] = False
    return keep


class OfSpans:
    """Points close to the conductors of each span that get no distance, by
    the metre along the span."""

    def __init__(self):
        self.cells = {}                 # span: rows of class, metre, points, closest and where that one is
        self.held = {}                  # (span, class): the closest of those beside a support

    def add(self, number, code, distance, station, xyz):
        if len(code) == 0:
            return
        code, cell = np.asarray(code).astype(np.int64), np.floor(station).astype(np.int64)
        order = np.lexsort((distance, cell, code))
        code, cell, distance, xyz = code[order], cell[order], distance[order], xyz[order]
        first = np.flatnonzero(np.r_[True, (np.diff(code) != 0) | (np.diff(cell) != 0)])
        self.cells.setdefault(number, []).append(np.column_stack([
            code[first], cell[first], np.diff(np.r_[first, len(code)]), distance[first], xyz[first, :2]]))

    def beside_support(self, number, code, distance):
        code = np.asarray(code).astype(np.int64)
        for c in np.unique(code):
            name = (number, int(c))
            self.held[name] = min(self.held.get(name, math.inf), float(distance[code == c].min()))

    def _rows(self, number):
        rows = np.vstack(self.cells[number]) if number in self.cells else np.empty((0, 6))
        return rows[np.argsort(rows[:, 1], kind="stable")]

    @staticmethod
    def _objects(rows) -> list:
        """The stretches with enough points for an object, as for wire points
        that are on no cable: the rows of each."""
        cuts = np.flatnonzero(np.diff(rows[:, 1]) > 2.0) + 1
        return [some for some in np.split(rows, cuts) if some[:, 2].sum() >= rules().OBJECT_LEAST]

    @staticmethod
    def _found(objects, prefix, station, supports) -> dict:
        """What a span says of ``objects``: how many points, how close, in how
        many places, and where the closest is: metres along the span, and the
        support of the result that stands there."""
        if not objects:
            return {}
        rows = np.vstack(objects)
        closest = rows[np.argmin(rows[:, 3])]
        there = [q["name"] for q in supports if math.hypot(q["x"] - closest[4], q["y"] - closest[5]) < 1.0]
        return {prefix: int(rows[:, 2].sum()), f"{prefix}_at": float(closest[3]), f"{prefix}_places": len(objects),
                f"{prefix}_where": [station(closest[1] + 0.5), there[0] if there else None]}

    def unlisted(self, number, station, supports) -> dict:
        """What a span says of points whose class is in none of the lists."""
        objects = self._objects(self._rows(number))
        if not objects:
            return {}
        code, _cell, points = np.vstack(objects)[:, :3].T
        names, which = np.unique(code, return_inverse=True)
        many = np.bincount(which, weights=points)
        codes = [int(names[i]) for i in np.argsort(-many, kind="stable")]          # the most frequent first
        held = min(self.held.get((number, c), math.inf) for c in codes)
        return dict(self._found(objects, "unlisted", station, supports), unlisted_classes=codes,
                    unlisted_held=held if math.isfinite(held) else None)

    def posts(self, number, station, supports) -> dict:
        """What a span says of the pole class (its "class" here: 1 where a
        support of the span holds the cable): objects away from its supports,
        and the points that go on from a support and were taken for it."""
        rows = self._rows(number)
        own = rows[:, 0] == 1
        keep = _not_of_the_supports(rows[:, 1], own)
        return dict(self._found(self._objects(rows[keep]), "posts", station, supports),
                    posts_own=int(sum(some[:, 2].sum() for some in self._objects(rows[~own & ~keep]))))


def _spans_of_returns(state, lines, measured, xyz, kind) -> list:
    """Names of the spans where points of vegetation or buildings were taken
    for returns from the cable."""
    use = (kind == KINDS.index("vegetation")) | (kind == KINDS.index("building"))
    xyz, names = xyz[use], set()
    if len(xyz) == 0:
        return []
    for k in measured:
        record = state["conductors"][k]
        u, off = lines[k].aside(xyz)
        if record["span"] >= 0 and bool(((off < 0.5) & (u >= record["drawn"][0] - 1) & (u <= record["drawn"][1] + 1)).any()):
            names.add(state["spans"][record["span"]]["name"])
    return sorted(names, key=natural)


def _way(line, span, supports, drawn):
    """Turns a place along a conductor into metres from the first support."""
    low, high = drawn
    if span is not None and span["supports"][0] >= 0:
        s = supports[span["supports"][0]]
        at = float(line.local(np.array([s["x"], s["y"], 0.0]))[0])
        if abs(at - high) < abs(at - low):
            return lambda u: float(high - u) + max(at - high, 0.0)
        return lambda u: float(u - low) + max(low - at, 0.0)
    return lambda u: float(u - low)


def points_there(own_u, u, within=2.5):
    """Whether a conductor has points of its own near a place along it."""
    if len(own_u) == 0:
        return False
    i = int(np.searchsorted(own_u, u))
    return min(abs(own_u[j] - u) for j in (max(i - 1, 0), min(i, len(own_u) - 1))) <= within


def _places(close, values, clearance, state, lines, measured, own_u, span_of, ways, ground, cancelled):
    """The places closer than the distances of the user. ``close``: see
    clearance.Close."""
    if len(close["distance"]) == 0:
        return []
    owner = close["owner"]
    station = np.array([ways[n](u) for n, u in zip(owner, close["u"])])
    above = close["top"][:, 2] - ground.at(close["top"][:, 0], close["top"][:, 1], FOOT)
    groups = clearance.places(close["xyz"], close["distance"], close["group"], station, close["kind"],
                              longest=values["place_length"])
    out = []
    for group in groups:
        if cancelled():
            raise RuntimeError("Cancelled")
        i = group[np.argmin(close["distance"][group])]
        k = measured[owner[i]]
        record, line = state["conductors"][k], lines[k]
        horizontal, vertical, where = clearance.split_distance(close["xyz"][i:i + 1], close["place"][i:i + 1])
        kind = int(close["kind"][i])
        xyz, height = close["xyz"][group], above[group]
        u = float(close["u"][i])
        shape = clearance.outline(xyz[:, :2])
        distance = float(close["distance"][i])
        out.append({
            # 3: the ground, farther than both distances but closer than the
            # lowest height asked for.
            "level": 1 if distance < values["near"] else 2 if distance < values["far"] else 3, "kind": KINDS[kind],
            "low": KINDS[kind] == "ground" and distance < values["ground_limit"],
            "distance": distance, "horizontal": float(horizontal[0]),
            "vertical": float(vertical[0]), "where": clearance.WHERE[int(where[0])],
            "points": int(close["count"][group].sum()), "area": float(shape.area),
            "height": _finite(np.nanmax(height)) if np.isfinite(height).any() else None,
            "conductor": k, "span": record["span"], "station": float(station[i]),
            "station_from": float(close["first"][group].min()), "station_to": float(close["last"][group].max()),
            "seen": points_there(own_u[k], u),
            "unsure": _finite(float(line.curve.sigma_z(np.array([u]))[0])),
            "point": [float(v) for v in close["xyz"][i]], "place": [float(v) for v in close["place"][i]],
            "outline": [[[list(map(float, p)) for p in ring.coords] for ring in (poly.exterior, *poly.interiors)]
                        for poly in shape.geoms]})
    for n, place in enumerate(out, 1):
        place["id"] = n
    return out


def _spans(state, lines, measured, best, height, seen, values):
    """One summary per span, and whether it could be assessed."""
    by_span = {}
    for n, k in enumerate(measured):
        by_span.setdefault(state["conductors"][k]["span"], []).append(n)
    count = {}
    for place in state["places"]:
        count.setdefault(place["span"], []).append(place)
    trees = {}
    for tree in state["trees"]:
        trees[tree["span"]] = trees.get(tree["span"], 0) + 1
    for i, span in enumerate(state["spans"]):
        members = by_span.get(i, [])
        records = [state["conductors"][measured[n]] for n in members]
        span["conductors"] = len(members)
        a, b = span["supports"]
        if a >= 0 and b >= 0:
            p, q = state["supports"][a], state["supports"][b]
            span["length"] = math.hypot(p["x"] - q["x"], p["y"] - q["y"])
        else:
            span["length"] = max((r["plan_length"] for r in records), default=0.0)
        low = [height[n] for n in members if height[n] is not None]
        span["lowest"] = _finite(min(low)) if low else None
        for number, kind in enumerate(KINDS):
            found = [best[(n, number)] for n in members if (n, number) in best]
            span["closest_" + kind] = _finite(min(found)) if found else None
        mine = count.get(i, [])
        span["places"] = sum(p["level"] < 3 for p in mine)
        span["nearer"] = sum(p["level"] == 1 for p in mine)
        span["ground_places"] = sum(p["low"] for p in mine)
        span["trees"] = trees.get(i, 0)
        place = {measured[n]: n for n in members}
        cables = rules().joined_ends(list(place), state, lines.__getitem__)
        for name in ("ground", "cloud", "side"):
            # (Of each whole cable, divided or not. None: nothing was looked at.)
            for k, n in place.items():
                state["conductors"][k]["_" + name] = seen[(n, name)][0]
            span[name + "_seen"] = _finite(min((rules().share_of(cable, state["conductors"], "_" + name) for cable in cables),
                                               default=None))
            for k in place:
                del state["conductors"][k]["_" + name]
            span[name + "_gap"] = _finite(max((seen[(n, name)][1] for n in members), default=None))
    state["assumes"] = bool(values["extra_sag"] or values["swing"])
    judged = rules().judge(state, lambda k: lines[k], measured,
                           lambda i: rules().wire_of(state["spans"][i]))
    for span, found in zip(state["spans"], judged):
        span.update({name: found[name] for name in ("status", "reasons", "questions", "open", "cables", "bare", "part")})


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)

    def emit(kind, value):
        sys.stdout.write(json.dumps({kind: value}, default=_plain) + "\n")
        sys.stdout.flush()

    if len(argv) != 2 or argv[0] not in ("probe", "run"):
        emit("error", "Usage: powerline_worker.py probe|run JOB.json")
        return 2
    try:
        job = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        emit("error", f"The job file could not be read: {exc}")
        return 2
    try:
        result = probe(job) if argv[0] == "probe" else run(job, emit)
    except Refused as exc:
        emit("error", str(exc))
        return 2
    except MemoryError:
        emit("error", "The computer ran out of memory. Run fewer tiles at a time, or close other "
                      "programs. Nothing was written.")
        return 1
    except Exception as exc:
        import traceback
        sys.stderr.write(traceback.format_exc())
        emit("error", f"{type(exc).__name__}: {exc}")
        return 1
    emit("result", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
