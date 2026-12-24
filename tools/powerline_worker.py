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
    ground_limit  lowest height above ground asked for (0: only reported)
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
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parent
CHUNK_POINTS = 2_000_000
STATE = "powerline_state.json"
POINTS = "powerline_points.npz"
NEAR_POINTS = "near_points.laz"
STATE_VERSION = 1

KINDS = ("vegetation", "building", "ground", "other")
# What makes a conductor worth a look (see quality_of).
SCATTER_LIMIT = 0.15            # metres, in height
SEEN_LIMIT = 0.5                # share of its length with points
GAP_LIMIT = 40.0                # metres
UNSURE_LIMIT = 0.30             # metres, standard deviation of the height
FEW_POINTS = 20
SWING_LIMIT = 10.0              # degrees
TREE_REACH = 45.0               # farthest foot of a tree that is looked at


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

    def __init__(self, job):
        import laspy
        self.laspy = laspy
        self.units_module = load_module("alc_las_units", PLUGIN / "utils" / "las_units.py")
        self.files = []
        for name in job.get("inputs") or []:
            path = Path(name)
            if not path.is_file():
                raise Refused(f"The point cloud {path} does not exist.")
            with laspy.open(str(path)) as reader:
                header = reader.header
                units = sections._units_of(header, job, self.units_module)
                self.files.append({
                    "path": path, "points": int(header.point_count),
                    "format": int(header.point_format.id),
                    "mins": np.array(header.mins, float), "maxs": np.array(header.maxs, float),
                    "units": units})
        if not self.files:
            raise Refused("No point cloud is given.")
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
        self.origin = np.floor(np.min([f["mins"] for f in self.files], axis=0))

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


def read_lines(survey, classes, progress, cancelled):
    """The wire and the pole points of every file, and the points per class."""
    wire = np.isin(np.arange(256), classes["wire"])
    pole = np.isin(np.arange(256), classes["pole"])
    counts = np.zeros(256, np.int64)
    kept = {"wire": [], "pole": []}
    for _entry, points in survey.blocks(survey.files, progress, cancelled):
        codes = np.asarray(points.classification, dtype=np.uint8)
        counts += np.bincount(codes, minlength=256)
        for name, table in (("wire", wire), ("pole", pole)):
            mask = table[codes]
            if mask.any():
                mask &= usable(points)
                index = np.flatnonzero(mask)
                kept[name].append(survey.metres(np.asarray(points.x)[index], np.asarray(points.y)[index],
                                                np.asarray(points.z)[index]))
    return (*(np.vstack(kept[n]) if kept[n] else np.empty((0, 3)) for n in ("wire", "pole")), counts)


# ---------------------------------------------------------------------------
# Conductors
# ---------------------------------------------------------------------------

def coverage_of(line, u, low, high):
    """(share of the drawn length with points, longest gap, length without
    any point beyond the seen part)."""
    length = max(high - low, 1e-6)
    inside = np.sort(u[(u >= low) & (u <= high)])
    if len(inside) == 0:
        return 0.0, length, length
    count = max(int(math.ceil(length)), 1)
    seen = len(np.unique(np.minimum(((inside - low) / length * count).astype(np.int64), count - 1)))
    places = np.concatenate([[low], inside, [high]])
    return seen / count, float(np.max(np.diff(places))), float((inside[0] - low) + (high - inside[-1]))


def quality_of(line, low, high, seen, gap, beyond, closed):
    """The reasons to look at a conductor, in plain words."""
    curve = line.curve
    reasons = []
    if curve.scatter_z > SCATTER_LIMIT:
        reasons.append(f"points scattered in height ({curve.scatter_z:.2f} m)")
    if curve.points < FEW_POINTS:
        reasons.append(f"few points ({curve.points})")
    if seen < SEEN_LIMIT:
        reasons.append(f"points on {100 * seen:.0f} % of its length only")
    if gap > GAP_LIMIT and gap > 0.15 * (high - low):
        reasons.append(f"{gap:.0f} m without points")
    if beyond > 10.0:
        reasons.append(f"drawn {beyond:.0f} m beyond its points")
    unsure = float(np.nanmax(line.curve.sigma_z(np.linspace(low, high, 41)))) if curve.cov is not None else 0.0
    if unsure > UNSURE_LIMIT:
        reasons.append(f"height uncertain by {unsure:.1f} m")
    if abs(curve.swing) > SWING_LIMIT:
        reasons.append(f"plane leaning by {abs(curve.swing):.0f} degrees")
    if closed is False:
        reasons.append("does not reach a support")
    return reasons, unsure


def new_network(wire, pole, report, cancelled):
    """Conductors, supports and spans from the points, as plain records."""
    conductor, trace, network, _ = modules()
    facts = {}
    pieces, _left = trace.trace(wire, lambda share: report("progress", 20 + 25 * share), cancelled, facts)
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
    return state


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
    survey = Survey(job)

    # 1. The conductors.
    review = job.get("review")
    if review:
        state = json.loads((Path(review) / STATE).read_text(encoding="utf-8"))
        with np.load(Path(review) / POINTS, allow_pickle=False) as stored:
            wire = stored["wire"].astype(np.float64)
            pole_points = stored["pole"]
        shift = (np.array(state["origin"]) - survey.origin) * [survey.xy_m, survey.xy_m, survey.z_m]
        if np.abs(shift).max() > 1e-6:
            raise Refused(
                "The reviewed result was made from other point clouds than the ones given now. "
                "Give the files of the first run. Nothing was written.")
        counts = None
        report("progress", 45.0)
        report("info", f"Conductors taken from the review: {len(state['conductors'])}.")
    else:
        wire, pole, counts = read_lines(survey, classes, lambda s: report("progress", 20.0 * s), cancelled)
        present = {int(c): int(n) for c, n in enumerate(counts) if n}
        if len(wire) < 30:
            wanted = ", ".join(map(str, classes["wire"]))
            raise Refused(f"NO_WIRE The point cloud has {len(wire)} points of the wire class ({wanted}). "
                          f"Classes found: {', '.join(f'{c} ({n:,})' for c, n in present.items())}.")
        report("info", f"{len(wire):,} wire points and {len(pole):,} pole points read.")
        state = new_network(wire, pole, report, cancelled)
        if not any(c["kind"] == "conductor" for c in state["conductors"]):
            raise Refused(
                f"No conductor could be made from the {len(wire):,} wire points: they do not lie "
                "along lines. Check the wire class, and look at these points in a 3D view: "
                "another object may have been classified as wire. Nothing was written.")
        pole_points = trace.thin(pole, 0.25)[0].astype(np.float32) if len(pole) else np.empty((0, 3), np.float32)
        if not len(pole):
            report("warning", "The point cloud has no point of the pole class: the supports are "
                              "placed where conductors change spans, and the first and last spans "
                              "of a line stay open.")
    lines = [conductor.Conductor.from_record(c["curve"]) for c in state["conductors"]]
    report("progress", 50.0)

    # 2. The quality of each conductor, on all its points.
    measured = [k for k, c in enumerate(state["conductors"])
                if c["status"] != "rejected" and (c["kind"] == "conductor" or c["status"] == "approved")]
    distance, owner = trace.nearest(wire, lines, beyond=1.0)
    scatter = np.array([max(line.curve.scatter, 0.02) if math.isfinite(line.curve.scatter) else 0.1
                        for line in lines] + [0.0])
    near_wire = distance < np.maximum(4.0 * scatter[owner], 0.15)
    # Wire points beside the conductors of a span that belong to none of them.
    span_number = np.array([c["span"] for c in state["conductors"]] + [-1])
    beside = span_number[owner[(~near_wire) & (distance < 1.5)]]
    on_span = span_number[owner[near_wire]]
    for i, span in enumerate(state["spans"]):
        span["wire_left"] = int(np.count_nonzero(beside == i))
        span["wire_on"] = int(np.count_nonzero(on_span == i))
    owner = np.where(near_wire, owner, -1).astype(np.int32)
    order = np.argsort(owner, kind="stable")
    cuts = np.searchsorted(owner[order], np.arange(len(lines) + 1))
    for k, (line, record) in enumerate(zip(lines, state["conductors"])):
        low, high = record["drawn"]
        u = line.local(wire[order[cuts[k]:cuts[k + 1]]])[0]
        seen, gap, beyond = coverage_of(line, u, low, high)
        reasons, unsure = quality_of(line, low, high, seen, gap, beyond, None)
        if record["kind"] != "conductor":
            reasons = [{"jumper": "both ends at one support (a jumper?)",
                        "short": "short piece of wire away from any line"}.get(record["kind"], record["kind"])]
        path = line.world(np.linspace(low, high, max(int((high - low) / 0.5), 1) + 1))
        record.update({
            "points": int(cuts[k + 1] - cuts[k]), "seen": seen, "gap": gap, "beyond": beyond,
            "unsure": unsure, "reasons": reasons, "length": float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
            "plan_length": high - low, "sag": line.sag(low, high), "constant": line.curve.constant,
            "swing": line.curve.swing, "scatter_z": line.curve.scatter_z, "scatter_v": line.curve.scatter_v,
            "measured": k in set(measured)})
        if record["status"] not in ("approved", "rejected"):
            record["status"] = "to check" if reasons else "ok"

    # 3. What is around the conductors.
    result = _surroundings(job, survey, state, lines, measured, classes, values, clearance, work,
                           report, cancelled)
    state["origin"] = [float(v) for v in survey.origin]
    state["xy_to_m"], state["z_to_m"] = survey.xy_m, survey.z_m
    state["version"] = STATE_VERSION
    state.pop("review_pending", None)
    state["settings"] = dict(values, classes=classes, trees=bool(job.get("trees")))
    state["inputs"] = [str(entry["path"]) for entry in survey.files]
    (work / STATE).write_text(json.dumps(_clean(state), allow_nan=False), encoding="utf-8")
    np.savez(work / POINTS, wire=wire.astype(np.float32), wire_owner=owner,
                        pole=np.asarray(pole_points, np.float32), near=result.pop("sample_xyz"),
                        near_code=result.pop("sample_code"))
    report("progress", 100.0)
    units = survey.units
    result.update({
        "conductors": len(measured), "loose": sum(c["kind"] != "conductor" for c in state["conductors"]),
        "supports": len(state["supports"]), "spans": len(state["spans"]),
        "length": float(sum(state["conductors"][k]["length"] for k in measured)),
        "to_check": sum(state["conductors"][k]["status"] == "to check" for k in measured),
        "wire_points": int(len(wire)), "wire_used": int(np.count_nonzero(owner >= 0)),
        "class_counts": None if counts is None else {str(c): int(n) for c, n in enumerate(counts) if n},
        "units": {"xy": self_unit(units, "xy"), "z": self_unit(units, "z"), "detected": bool(units.detected),
                  "xy_to_m": survey.xy_m, "z_to_m": survey.z_m, "text": units.describe(),
                  "conflict": getattr(units, "conflict", "") or ""},
        "seconds": round(time.monotonic() - started, 1)})
    return result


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


class NearWriter:
    """near_points.laz: the points near the conductors with their distances."""

    FIELDS = (("conductor_distance", "distance to the conductor"),
              ("horizontal_distance", "its horizontal part"),
              ("vertical_distance", "its vertical part"))

    def __init__(self, survey, path):
        laspy = survey.laspy
        self.laspy = laspy
        with laspy.open(str(survey.files[0]["path"])) as reader:
            header = copy.deepcopy(reader.header)
        header.vlrs = type(header.vlrs)([v for v in header.vlrs if v.user_id != "copc"])
        if getattr(header, "evlrs", None):
            # Records of the whole file, not of these points; a CRS kept there stays.
            header.vlrs.extend(v for v in header.evlrs if v.user_id == "LASF_Projection")
            header.evlrs = None
        have = {d.name for d in header.point_format.extra_dimensions}
        self.names = [(name if name not in have else name + "_m") for name, _ in self.FIELDS]
        header.add_extra_dims([laspy.ExtraBytesParams(name=name, type=np.float32, description=text[:31])
                               for name, (_, text) in zip(self.names, self.FIELDS)])
        self.header = header
        self.writer = laspy.open(str(path), mode="w", header=header)
        self.count = 0

    def add(self, points, index, distance, horizontal, vertical):
        if len(index) == 0:
            return
        record = self.laspy.ScaleAwarePointRecord.zeros(len(index), header=self.header)
        mine, theirs = set(record.point_format.dimension_names), set(points.point_format.dimension_names)
        for name in mine & theirs - {"X", "Y", "Z"}:
            record[name] = np.asarray(points[name])[index]
        record.x = np.asarray(points.x)[index]
        record.y = np.asarray(points.y)[index]
        record.z = np.asarray(points.z)[index]
        for name, value in zip(self.names, (distance, horizontal, vertical)):
            record[name] = value.astype(np.float32)
        self.writer.write_points(record)
        self.count += len(index)

    def close(self):
        self.writer.close()


def _surroundings(job, survey, state, lines, measured, classes, values, clearance, work, report, cancelled):
    """Distances, places and trees; fills the spans of ``state``."""
    here = [lines[k] for k in measured]
    drawn = [state["conductors"][k]["drawn"] for k in measured]
    curves = clearance.Lines(here, drawn, values["extra_sag"], values["swing"])
    surveyed = (curves if len(curves.positions) == 1 else clearance.Lines(here, drawn))
    span_of = np.array([state["conductors"][k]["span"] for k in measured] or [0], dtype=np.int64)
    # A conductor's place along its span, from the first support.
    ways = []
    for k in measured:
        span = state["spans"][state["conductors"][k]["span"]] if state["conductors"][k]["span"] >= 0 else None
        ways.append(_way(lines[k], span, state["supports"], state["conductors"][k]["drawn"]))
    trees = bool(job.get("trees"))
    reach = max(values["search"], TREE_REACH if trees else 0.0)
    parts = [line.world(np.linspace(low, high, max(int((high - low) / 20), 1) + 1))[:, :2]
             for line, (low, high) in zip(here, drawn)]
    segments = np.vstack([np.hstack([p[:-1], p[1:]]) for p in parts])
    mask = sections.CorridorMask(segments, reach + 2.0)
    tight = sections.CorridorMask(segments, values["search"] + 1.0)
    files = []
    for entry in survey.files:
        low = (entry["mins"][:2] - survey.origin[:2]) * survey.xy_m
        high = (entry["maxs"][:2] - survey.origin[:2]) * survey.xy_m
        if mask.touches(low, high):
            files.append(entry)
    kind_of = np.full(256, -1, dtype=np.int8)
    for number, name in enumerate(KINDS):
        kind_of[classes[name]] = number
    limits = np.array([values["ground_limit"] if name == "ground" else values["far"] for name in KINDS])
    shortcut = clearance.Shortcut(curves, values["search"])
    ground, tops = clearance.Ground(), clearance.Highest()
    sample = clearance.Sample()
    close = {name: [] for name in ("xyz", "distance", "owner", "u", "place", "kind")}
    best = {}                              # (conductor, kind) -> (distance, xyz, place)
    writer = NearWriter(survey, work / NEAR_POINTS) if job.get("near_points") else None
    kinds_seen = np.zeros(len(KINDS), np.int64)
    try:
        for _entry, points in survey.blocks(files, lambda s: report("progress", 50 + 35 * s), cancelled):
            x = (np.asarray(points.x, dtype=np.float64) - survey.origin[0]) * survey.xy_m
            y = (np.asarray(points.y, dtype=np.float64) - survey.origin[1]) * survey.xy_m
            index = np.flatnonzero(mask.near(x, y))
            if len(index) == 0:
                continue
            index = index[usable(points)[index]]
            codes = np.asarray(points.classification, dtype=np.uint8)[index]
            z = (np.asarray(points.z, dtype=np.float64)[index] - survey.origin[2]) * survey.z_m
            xyz = np.column_stack([x[index], y[index], z])
            kind = kind_of[codes]
            kinds_seen += np.bincount(kind[kind >= 0], minlength=len(KINDS))
            ground.add(xyz[kind == 2])
            if trees:
                tops.add(xyz[kind == 0])
            inner = tight.near(xyz[:, 0], xyz[:, 1])
            if not inner.any():
                continue
            index, codes, xyz, kind = index[inner], codes[inner], xyz[inner], kind[inner]
            sample.add(xyz, codes)
            if writer is None:
                need = shortcut.needed(xyz, kind, limits, best)
                xyz, kind, index = xyz[need], kind[need], index[need]
                if len(xyz) == 0:
                    continue
            distance, owner, u, place = curves.nearest(xyz, values["search"])
            hit = np.isfinite(distance)
            if writer is not None and hit.any():
                horizontal, vertical, _ = clearance.split_distance(xyz[hit], place[hit])
                writer.add(points, index[hit], distance[hit], horizontal, vertical)
            hit &= kind >= 0
            if not hit.any():
                continue
            xyz, distance, owner, u, place, kind = (a[hit] for a in (xyz, distance, owner, u, place, kind))
            clearance.keep_closest(best, owner, kind, distance, clearance.OWN_RETURN)
            under = distance < limits[kind]
            for name, value in (("xyz", xyz), ("distance", distance), ("owner", owner), ("u", u),
                                ("place", place), ("kind", kind)):
                close[name].append(value[under])
    finally:
        if writer is not None:
            writer.close()
    ground.finish()
    report("progress", 86.0)

    # Heights above ground, and the parts of a span with nothing below it.
    height = {}
    for n, (line, (low, high)) in enumerate(zip(here, drawn)):
        u = np.linspace(low, high, max(int(high - low), 1) + 1)
        path = line.world(u)
        over = path[:, 2] - ground.at(path[:, 0], path[:, 1])
        if np.isfinite(over).any():
            i = int(np.nanargmin(over))
            height[n] = (float(over[i]), float(u[i]), path[i], float(np.mean(np.isfinite(over))))
        else:
            height[n] = (None, None, None, 0.0)

    joined = {name: (np.concatenate(value) if value else np.empty((0, 3) if name in ("xyz", "place") else 0))
              for name, value in close.items()}
    own = clearance.returns_of_the_cable(joined["xyz"], joined["distance"], joined["kind"])
    joined = {name: value[~own] for name, value in joined.items()}
    clearance.keep_closest(best, joined["owner"].astype(np.int64), joined["kind"].astype(np.int64),
                           joined["distance"], 0.0)
    state["places"] = _places(joined, values, clearance, surveyed, state, lines, measured, span_of, ways,
                              ground, cancelled)
    report("progress", 94.0)
    state["trees"] = []
    if trees:
        found = clearance.tree_tops(tops.finish(), ground, curves, TREE_REACH, values["tree_margin"])
        for item in sorted(found, key=lambda t: -t["over"]):
            k = measured[item["conductor"]]
            record = state["conductors"][k]
            state["trees"].append({
                "x": item["xyz"][0], "y": item["xyz"][1], "z": item["xyz"][2], "height": item["height"],
                "foot": item["foot"], "over": item["over"], "conductor": k, "span": record["span"],
                "station": ways[item["conductor"]](item["u"])})
    _spans(state, measured, best, height, values, classes, kinds_seen)
    xyz, code = sample.finish()
    levels = [p["level"] for p in state["places"]]
    return {"sample_xyz": xyz, "sample_code": code, "places": len(levels), "nearer": levels.count(1),
            "trees": len(state["trees"]), "own_returns": int(np.count_nonzero(own)),
            "near_points": writer.count if writer else 0,
            "kinds": {name: int(kinds_seen[i]) for i, name in enumerate(KINDS)},
            "no_ground": not bool(kinds_seen[2]),
            "spans_missing": sum(any("may be missing" in r for r in s["reasons"]) for s in state["spans"]),
            "spans_checked": sum(s["status"] == "measured" for s in state["spans"]),
            "spans_to_check": sum(s["status"] == "to check" for s in state["spans"]),
            "spans_not": sum(s["status"] == "not assessed" for s in state["spans"])}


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


def _places(close, values, clearance, surveyed, state, lines, measured, span_of, ways, ground, cancelled):
    """The places closer than the distances of the user."""
    if len(close["distance"]) == 0:
        return []
    owner = close["owner"].astype(np.int64)
    station = np.empty(len(owner))
    for n in np.unique(owner):
        own = owner == n
        a, b = ways[n](0.0), ways[n](1.0)              # a straight relation
        station[own] = a + (b - a) * close["u"][own]
    groups = clearance.places(close["xyz"], close["distance"], span_of[owner], station,
                              close["kind"].astype(np.int64), longest=values["place_length"])
    out = []
    for group in groups:
        if cancelled():
            raise RuntimeError("Cancelled")
        i = group[np.argmin(close["distance"][group])]
        k = measured[owner[i]]
        record, line = state["conductors"][k], lines[k]
        horizontal, vertical, where = clearance.split_distance(close["xyz"][i:i + 1], close["place"][i:i + 1])
        kind = int(close["kind"][i])
        xyz = close["xyz"][group]
        foot = ground.at(xyz[:, 0], xyz[:, 1])
        height = xyz[:, 2] - foot
        curve = line.curve
        u = float(close["u"][i])
        shape = clearance.outline(xyz[:, :2])
        first = values["near"] if kind != 2 else values["ground_limit"]
        out.append({
            "level": 1 if close["distance"][i] < first else 2, "kind": KINDS[kind],
            "distance": float(close["distance"][i]), "horizontal": float(horizontal[0]),
            "vertical": float(vertical[0]), "where": clearance.WHERE[int(where[0])],
            "points": int(len(group)), "area": float(shape.area),
            "height": _finite(np.nanmax(height)) if np.isfinite(height).any() else None,
            "conductor": k, "span": record["span"], "station": float(station[i]),
            "station_from": float(station[group].min()), "station_to": float(station[group].max()),
            "seen": bool(curve.start - 1.0 <= u <= curve.end + 1.0),
            "unsure": _finite(float(curve.sigma_z(np.array([u]))[0])),
            "point": [float(v) for v in close["xyz"][i]], "place": [float(v) for v in close["place"][i]],
            "outline": [[[list(map(float, p)) for p in ring.coords] for ring in (poly.exterior, *poly.interiors)]
                        for poly in shape.geoms]})
    for n, place in enumerate(out, 1):
        place["id"] = n
    return out


def missing_conductors(state, count):
    """Spans with fewer conductors than the spans on both sides of them,
    which agree: {span: (its number, their number)}. ``count``: conductors
    that are not rejected, per span."""
    at = {}
    for i, span in enumerate(state["spans"]):
        if min(span["supports"]) >= 0:
            for s in span["supports"]:
                at.setdefault((span["line"], s), []).append(i)
    found = {}
    for i, span in enumerate(state["spans"]):
        if min(span["supports"]) < 0:
            continue
        beside = []
        for s in span["supports"]:
            beside += [count.get(j, 0) for j in at[(span["line"], s)] if j != i][:1]
        if len(beside) == 2 and beside[0] == beside[1] > count.get(i, 0):
            found[i] = (count.get(i, 0), beside[0])
    return found


def _spans(state, measured, best, height, values, classes, kinds_seen):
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
    fewer = missing_conductors(state, {i: len(members) for i, members in by_span.items()})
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
        low = [height[n] for n in members if height[n][0] is not None]
        span["lowest"] = _finite(min(low, key=lambda h: h[0])[0]) if low else None
        for number, kind in enumerate(KINDS):
            found = [best[(n, number)] for n in members if (n, number) in best]
            span["closest_" + kind] = _finite(min(found)) if found else None
        mine = count.get(i, [])
        span["places"] = len(mine)
        span["nearer"] = sum(p["level"] == 1 for p in mine)
        span["trees"] = trees.get(i, 0)
        over_ground = min((height[n][3] for n in members), default=0.0)
        span["ground_seen"] = _finite(over_ground)
        reasons = []
        if not members:
            reasons.append("no conductor is measured")
        elif min(r["seen"] for r in records) < 0.25:
            reasons.append("a conductor is mostly without points")
        if members and over_ground < 0.5:
            reasons.append("the ground is missing under most of the span")
        if reasons:
            span["status"] = "not assessed"
        else:
            check = [r for r in records if r["status"] == "to check"]
            if check:
                reasons.append(f"{len(check)} conductor(s) to check")
            if i in fewer and not span.get("approved"):
                reasons.append(f"{fewer[i][0]} conductor(s), but {fewer[i][1]} in the spans on both sides: one may "
                               "be missing")
            left, on = span.get("wire_left", 0), span.get("wire_on", 0)
            if left > max(20, 0.05 * on) and not span.get("approved"):
                reasons.append(f"{100.0 * left / max(left + on, 1):.0f} % of its wire points are on no conductor: one "
                               "may be missing")
            if over_ground < 0.9:
                reasons.append(f"no ground under {100 * (1 - over_ground):.0f} % of the span")
            if values["ground_limit"] and span["lowest"] is not None and span["lowest"] < values["ground_limit"]:
                span["nearer"] = max(span["nearer"], 1)
            span["status"] = "to check" if reasons else "measured"
        span["reasons"] = reasons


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
