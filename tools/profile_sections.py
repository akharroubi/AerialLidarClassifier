"""Terrain lines along profiles and cross-sections of LAS / LAZ point clouds.

The engine of the "Profiles and cross-sections" tool. It runs in the
plugin's tools environment (numpy, laspy, scipy) as a separate process,
started by processing/profiles_algorithm.py:

    python profile_sections.py probe JOB.json
    python profile_sections.py run JOB.json

"probe" reads the headers of the files of the job and prints what the
caller needs before it plans the sections (extent, CRS, EPSG codes whose
units only QGIS can read).

"run" computes, for every profile of the job, the line where its vertical
plane cuts the terrain surface, and writes the results into the work
folder of the job. The job file is JSON:

    inputs          LAS / LAZ files (never modified)
    work            folder for the results (it exists and is empty)
    ground_classes  classes of the points that make the terrain surface
    profiles        [{"id", "kind" ("cross", "long" or "line"), "axis",
                      "station" (of a cross-section, else null), "label",
                      "path" [[x, y], ...] in the coordinates of the files,
                      "origin" (distance along the path where the offset
                      is 0), "base" (station at the start of the path, for
                      a long profile, else null),
                      "marks" [[distance, role], ...] (places that stay
                      vertices: the axis of a cross-section, the stations
                      of a long profile)}, ...]
    max_edge        longest side of a triangle that carries the line, in
                    the units of the files; null: 2 m
    max_circle      largest radius of the circle through the three corners
                    of a triangle that carries the line, in the units of
                    the files; null: twice max_edge
    tolerance       vertical tolerance of the delivered line, in the units
                    of the heights; 0 keeps every vertex
    max_points      most vertices a cross-section or a line should have
                    (0: no limit); one that needs more keeps them and is
                    marked. Long profiles have no limit
    table_step      spacing of the regular table (0: none)
    ground_spacing  0 or null: every ground point makes the surface. More
                    than 0: one ground point per square cell of that size,
                    the one of median height (for very dense ground, whose
                    single points carry more noise than the terrain has
                    detail at that scale)
    write_csv       write profile_points.csv (and profile_table.csv)
    units           null (read from the files), "metre", "foot", "us_foot"
    epsg_units      {EPSG code: [metres per unit, axis points down]} of the
                    codes "probe" listed, read inside QGIS
    crs_units       [plan, height] in metres of the CRS given by the user, for
                    files that do not state their units (null: none)

How a line is made. The terrain surface is the Delaunay triangulation, in
plan, of the points of the ground classes; a triangle carries the line
only when none of its sides is longer than max_edge and the circle through
its three corners has a radius of at most max_circle. The line is the exact
section of that surface: one vertex where the path crosses a side of a
triangle, straight in between. Where no such triangle lies under the path
the line stops: a gap, never bridged.

Why two rules. The sides keep the line off ground that was not measured.
The circle keeps it off the thin triangles at the rim of a wide gap (three
points almost on one line, with nothing measured beside them): surface
software for surveys has a second setting for these next to the longest
side (a maximum angle at the edge of the surface, or a fixed removal of
slivers). The circle is the form of that rule that can be decided from the
points near a triangle alone, wherever the triangle lies.

It is also what makes the result exact. The triangulation is made from the
points near each piece of a path only, and a triangle of it is a triangle
of the whole survey when its circle lies inside the area whose points were
loaded (an empty circle there is empty everywhere). A triangle that
crosses the path and has a circle of radius max_circle at most lies, with
its circle, within twice max_circle of the path: the area is widened to
that distance while a triangle is not proven, so every triangle that
carries the line is proven. Two lines through one place, a run on tiles
and a run on one file all cut the same surface. The sides and the radius
of a triangle are computed from the coordinates of its corners in a fixed
order, never in the frame of a piece, so that a triangle at the limit is
judged the same way by every line that meets it.

The delivered line keeps the fewest vertices of the full line such that no
dropped vertex lies more than the tolerance above or below it (exact, by
shortest path over the feasible chords), in runs of 2,000 vertices. The
ends of every supported part and the marks of the job are always kept.

Results, in the work folder:
    sections.jsonl      one JSON object per profile, in the order of the job
    profile_points.csv  the vertices of the delivered lines
    profile_table.csv   heights at a regular spacing (table_step > 0)

Messages go to standard output, one JSON object per line: {"progress": p},
{"info": text}, {"warning": text}, {"error": text} and, last, {"result":
{...}}. Exit code 0: results written; 2: job refused, nothing useful
written; 1: failure.
"""
import csv
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parent

DEFAULT_MAX_EDGE_M = 2.0
# Largest circle through the corners of a triangle that carries the line, in
# max_edge, when the job gives none. A triangle with its longest side at
# max_edge then has no angle over 165.5 degrees.
DEFAULT_CIRCLE_EDGES = 2.0
# The loaded area is a hair wider than twice max_circle: a triangle exactly
# at the limit is still proven whatever the rounding of the last digit.
REACH_MARGIN = 1.0 + 1e-9
# Longest piece of a path triangulated at once, in max_edge.
PIECE_EDGES = 25.0
# The exact simplification looks at every later vertex of a run.
SIMPLIFY_RUN = 2000
CHUNK_POINTS = 2_000_000
# Two distances along a path closer than this are one place (a nanometre
# in metres; far below the resolution of any LAS file).
EPS = 1e-9
_SLOPE_EPS = 1e-12
KINDS = ("cross", "long", "line")


class Refused(Exception):
    """The job cannot run as asked (exit code 2). The message says why."""


def load_module(name, path):
    """A module of the plugin loaded by its path (this script runs outside
    the plugin package). Registered under ``name``: a module that defines
    data classes must be found by its name while it is loaded."""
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


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def clean_path(vertices):
    """The path as an (n, 2) array without repeated consecutive vertices.
    Raises Refused when fewer than two different vertices are left."""
    try:
        path = np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
    except (TypeError, ValueError):
        raise Refused("A profile has a path that is not a list of [x, y] vertices.")
    if not np.all(np.isfinite(path)):
        raise Refused("A profile has a vertex that is not a number.")
    if len(path) > 1:
        keep = np.concatenate(([True], np.any(np.diff(path, axis=0) != 0.0, axis=1)))
        path = path[keep]
    if len(path) < 2:
        raise Refused("A profile has a path of zero length.")
    return path


def path_distances(path):
    """Distance from the start of ``path`` to each of its vertices, in plan."""
    steps = np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))
    return np.concatenate(([0.0], np.cumsum(steps)))


def points_on_path(path, cum, distances):
    """(x, y) of the places at ``distances`` along the path."""
    distances = np.asarray(distances, dtype=np.float64)
    return np.interp(distances, cum, path[:, 0]), np.interp(distances, cum, path[:, 1])


def path_pieces(path, cum, longest):
    """The straight pieces a path is cut into: [(a, b, d0, d1)], the two
    ends of each and their distances along the path. No piece spans a
    vertex of the path, and none is longer than ``longest``."""
    pieces = []
    for k in range(len(path) - 1):
        length = float(cum[k + 1] - cum[k])
        count = max(1, int(math.ceil(length / longest)))
        for i in range(count):
            d0 = float(cum[k] + length * i / count)
            d1 = float(cum[k + 1]) if i == count - 1 else float(cum[k] + length * (i + 1) / count)
            step = path[k + 1] - path[k]
            a = path[k] + step * (i / count)
            b = path[k + 1] if i == count - 1 else path[k] + step * ((i + 1) / count)
            pieces.append((a, b, d0, d1))
    return pieces


# ---------------------------------------------------------------------------
# Ground points near the paths
# ---------------------------------------------------------------------------

class CorridorMask:
    """Cells of a grid that lie within ``reach`` of a path: a quick test of
    whether a point can matter, before it is kept in memory."""

    MAX_CELLS = 16_000_000

    def __init__(self, segments, reach):
        segments = np.asarray(segments, dtype=np.float64).reshape(-1, 4)
        self.x0 = float(min(segments[:, 0].min(), segments[:, 2].min()) - reach)
        self.y0 = float(min(segments[:, 1].min(), segments[:, 3].min()) - reach)
        x1 = float(max(segments[:, 0].max(), segments[:, 2].max()) + reach)
        y1 = float(max(segments[:, 1].max(), segments[:, 3].max()) + reach)
        self.bounds = (self.x0, self.y0, x1, y1)
        width, height = x1 - self.x0, y1 - self.y0
        cell = max(reach, math.sqrt(width * height / self.MAX_CELLS))
        self.cell = cell
        self.nx = int(math.floor(width / cell)) + 1
        self.ny = int(math.floor(height / cell)) + 1
        mask = np.zeros((self.ny, self.nx), dtype=bool)
        # Every cell within one cell of a place taken every half cell along
        # a segment, grown by the cells the reach spans: all the cells that
        # hold a point within the reach of the segment, and some more.
        lengths = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
        counts = np.maximum(1, np.ceil(lengths / (cell * 0.5)).astype(np.int64)) + 1
        which = np.repeat(np.arange(len(segments)), counts)
        first = np.concatenate(([0], np.cumsum(counts)[:-1]))
        step = np.arange(int(counts.sum())) - np.repeat(first, counts)
        t = step / np.repeat(np.maximum(counts - 1, 1), counts)
        x = segments[which, 0] + t * (segments[which, 2] - segments[which, 0])
        y = segments[which, 1] + t * (segments[which, 3] - segments[which, 1])
        ix = np.clip(((x - self.x0) / cell).astype(np.int64), 0, self.nx - 1)
        iy = np.clip(((y - self.y0) / cell).astype(np.int64), 0, self.ny - 1)
        mask[iy, ix] = True
        grow = int(math.ceil(reach / cell)) + 1
        for _ in range(grow):
            wider = mask.copy()
            wider[1:, :] |= mask[:-1, :]
            wider[:-1, :] |= mask[1:, :]
            mask = wider.copy()
            mask[:, 1:] |= wider[:, :-1]
            mask[:, :-1] |= wider[:, 1:]
        self.mask = mask

    def touches(self, mins, maxs) -> bool:
        """Whether a file with these bounds can hold a point of the corridor."""
        return not (maxs[0] < self.bounds[0] or mins[0] > self.bounds[2]
                    or maxs[1] < self.bounds[1] or mins[1] > self.bounds[3])

    def near(self, x, y):
        """Boolean array: the points that may lie within the reach."""
        fx = (x - self.x0) / self.cell
        fy = (y - self.y0) / self.cell
        inside = (fx >= 0) & (fx < self.nx) & (fy >= 0) & (fy < self.ny)
        found = np.zeros(x.shape, dtype=bool)
        index = np.flatnonzero(inside)
        found[index] = self.mask[fy[index].astype(np.int64), fx[index].astype(np.int64)]
        return found


class GroundStore:
    """The ground points near the paths, sorted by grid cell so that the
    points around a piece of a path are found without a look at the others."""

    def __init__(self, x, y, z, cell):
        self.count = int(x.size)
        self.cell = float(cell)
        if self.count == 0:
            self.x = self.y = self.z = np.empty(0)
            return
        self.x0 = float(x.min())
        self.y0 = float(y.min())
        self.nx = int((float(x.max()) - self.x0) / cell) + 1
        self.ny = int((float(y.max()) - self.y0) / cell) + 1
        ix = np.minimum(((x - self.x0) / cell).astype(np.int64), self.nx - 1)
        iy = np.minimum(((y - self.y0) / cell).astype(np.int64), self.ny - 1)
        cells = iy * self.nx + ix
        order = np.argsort(cells, kind="stable")
        self.cells = cells[order]
        self.x, self.y, self.z = x[order], y[order], z[order]

    def near_segment(self, a, b, reach):
        """(x, y, z) of the points within ``reach`` of the segment a-b, in
        an order that depends on their coordinates only."""
        empty = np.empty(0)
        if self.count == 0:
            return empty, empty, empty
        min_x, max_x = min(a[0], b[0]) - reach, max(a[0], b[0]) + reach
        min_y, max_y = min(a[1], b[1]) - reach, max(a[1], b[1]) + reach
        ix0 = int(math.floor((min_x - self.x0) / self.cell))
        ix1 = int(math.floor((max_x - self.x0) / self.cell))
        iy0 = int(math.floor((min_y - self.y0) / self.cell))
        iy1 = int(math.floor((max_y - self.y0) / self.cell))
        if ix1 < 0 or iy1 < 0 or ix0 >= self.nx or iy0 >= self.ny:
            return empty, empty, empty
        ix0, ix1 = max(ix0, 0), min(ix1, self.nx - 1)
        iy0, iy1 = max(iy0, 0), min(iy1, self.ny - 1)
        rows = np.arange(iy0, iy1 + 1, dtype=np.int64) * self.nx
        low = np.searchsorted(self.cells, rows + ix0, side="left")
        high = np.searchsorted(self.cells, rows + ix1, side="right")
        counts = high - low
        total = int(counts.sum())
        if total == 0:
            return empty, empty, empty
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        found = np.repeat(low - starts, counts) + np.arange(total, dtype=np.int64)
        x, y, z = self.x[found], self.y[found], self.z[found]
        ux, uy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(ux, uy)
        ux, uy = ux / length, uy / length
        along = (x - a[0]) * ux + (y - a[1]) * uy
        across = (y - a[1]) * ux - (x - a[0]) * uy
        beyond = np.maximum(np.maximum(-along, along - length), 0.0)
        keep = np.hypot(beyond, across) <= reach
        x, y, z = x[keep], y[keep], z[keep]
        # One height per place: two points at the same X and Y (the overlap
        # of two tiles, a point given twice) count once, the lowest.
        order = np.lexsort((z, y, x))
        x, y, z = x[order], y[order], z[order]
        if x.size > 1:
            first = np.concatenate(([True], (np.diff(x) != 0.0) | (np.diff(y) != 0.0)))
            x, y, z = x[first], y[first], z[first]
        return x, y, z


def thin_ground(x, y, z, cell):
    """One point per square cell of side ``cell``: the point of median
    height of the cell (the upper of the two middle ones of an even
    number). The cells are counted from the origin of the coordinates, so
    the choice does not depend on the files the points came from or on
    their order. Returns (x, y, z) of the points kept."""
    if not (cell > 0) or x.size == 0:
        return x, y, z
    ix = np.floor(x / cell).astype(np.int64)
    iy = np.floor(y / cell).astype(np.int64)
    ix -= ix.min()
    iy -= iy.min()
    key = iy * (int(ix.max()) + 1) + ix
    # By cell, then height, then place: the same order whatever the input order.
    order = np.lexsort((y, x, z, key))
    key = key[order]
    start = np.flatnonzero(np.concatenate(([True], np.diff(key) != 0)))
    count = np.diff(np.concatenate((start, [key.size])))
    pick = order[start + count // 2]
    pick.sort()
    return x[pick], y[pick], z[pick]


def ground_density(x, y, unit_m):
    """Ground points per square metre, over the square metres that hold one."""
    if x.size == 0:
        return 0.0
    ix = np.floor(x * unit_m).astype(np.int64)
    iy = np.floor(y * unit_m).astype(np.int64)
    ix -= ix.min()
    iy -= iy.min()
    cells = np.unique(iy * (int(ix.max()) + 1) + ix).size
    return float(x.size) / cells


# ---------------------------------------------------------------------------
# Section of the triangulation along one straight piece
# ---------------------------------------------------------------------------

def _triangles(along, across):
    """Delaunay triangles (corner indices, sorted in each triangle) of the
    points, or none when they cannot be triangulated (fewer than three,
    or all on one line)."""
    if along.size < 3:
        return np.empty((0, 3), dtype=np.int64)
    from scipy.spatial import Delaunay
    try:
        from scipy.spatial import QhullError
    except ImportError:                                  # SciPy before 1.8
        from scipy.spatial.qhull import QhullError
    try:
        simplices = Delaunay(np.column_stack((along, across))).simplices
    except (QhullError, ValueError):
        return np.empty((0, 3), dtype=np.int64)
    return np.sort(simplices.astype(np.int64), axis=1)


def triangle_sizes(x, y, tri):
    """(longest side, radius of the circle through the corners, centre of
    that circle as dx, dy from the first corner) of the triangles ``tri``
    (corner indices, sorted in each triangle) of the points x, y, which are
    sorted by x then y.

    Computed from the coordinates of the files, the corners always in the
    same order and as differences from the first one: the same three points
    give the same numbers to the last digit, whatever piece of whatever
    path meets them, and a small thin triangle keeps all its digits. Three
    points on one line have no circle: their radius is infinite."""
    ax, ay = x[tri[:, 0]], y[tri[:, 0]]
    bx, by = x[tri[:, 1]] - ax, y[tri[:, 1]] - ay
    cx, cy = x[tri[:, 2]] - ax, y[tri[:, 2]] - ay
    sides = np.maximum.reduce([np.hypot(bx, by), np.hypot(cx, cy), np.hypot(cx - bx, cy - by)])
    with np.errstate(divide="ignore", invalid="ignore"):
        twice = 2.0 * (bx * cy - by * cx)
        sb, sc = bx * bx + by * by, cx * cx + cy * cy
        centre_x, centre_y = (cy * sb - by * sc) / twice, (bx * sc - cx * sb) / twice
        radius = np.hypot(centre_x, centre_y)
    radius[~np.isfinite(radius)] = np.inf
    return sides, radius, centre_x, centre_y


def piece_segments(x, y, along, across, z, direction, length, max_edge, max_circle, reach):
    """Where the piece (the line across = 0, from along = 0 to ``length``)
    crosses the triangles that carry the line: no side over ``max_edge``,
    circle through the corners of radius ``max_circle`` at most.

    ``x``, ``y`` are the coordinates of the points in the files (sorted by
    x then y), ``along`` and ``across`` the same points in the frame of the
    piece, ``direction`` the unit vector of the piece in the coordinates of
    the files. Returns (lo, z_lo, hi, z_hi, proven): one row per crossed
    triangle, the distances where the piece enters and leaves it with the
    heights there, and whether the triangle is proven to be a triangle of
    the whole survey (its circle lies within ``reach`` of the piece, where
    every point was loaded)."""
    empty = (np.empty(0),) * 4 + (np.empty(0, dtype=bool),)
    tri = _triangles(along, across)
    if not len(tri):
        return empty
    o, d, h = along[tri], across[tri], z[tri]
    crossed = ((d.min(axis=1) <= 0.0) & (d.max(axis=1) >= 0.0)
               & (o.max(axis=1) >= 0.0) & (o.min(axis=1) <= length))
    if crossed.any():
        sides, radius, centre_x, centre_y = triangle_sizes(x, y, tri[crossed])
        carries = (sides <= max_edge) & (radius <= max_circle)
        radius, centre_x, centre_y = radius[carries], centre_x[carries], centre_y[carries]
        crossed[crossed] = carries
    if not crossed.any():
        return empty
    o, d, h = o[crossed], d[crossed], h[crossed]
    count = len(o)
    # Up to six places where the line meets a triangle: its corners on the
    # line, and the crossings of its sides. A side is always taken from its
    # lower corner index to the higher one, so that the two triangles that
    # share it compute the same crossing, bit for bit.
    place = np.full((count, 6), np.nan)
    height = np.full((count, 6), np.nan)
    for k in range(3):
        on_line = d[:, k] == 0.0
        place[on_line, k] = o[on_line, k]
        height[on_line, k] = h[on_line, k]
    for column, (a, b) in enumerate(((0, 1), (0, 2), (1, 2)), start=3):
        da, db = d[:, a], d[:, b]
        crossing = da * db < 0.0
        t = da[crossing] / (da[crossing] - db[crossing])
        place[crossing, column] = o[crossing, a] + t * (o[crossing, b] - o[crossing, a])
        height[crossing, column] = h[crossing, a] + t * (h[crossing, b] - h[crossing, a])
    rows = np.arange(count)
    first = np.argmin(np.where(np.isnan(place), np.inf, place), axis=1)
    last = np.argmax(np.where(np.isnan(place), -np.inf, place), axis=1)
    lo, z_lo = place[rows, first], height[rows, first]
    hi, z_hi = place[rows, last], height[rows, last]
    keep = np.isfinite(lo) & np.isfinite(hi) & (hi > lo)
    # The centre of the circle of each triangle in the frame of the piece:
    # its first corner there, plus the way from that corner to the centre
    # turned into the frame.
    ux = o[:, 0] + centre_x * direction[0] + centre_y * direction[1]
    uy = d[:, 0] + centre_y * direction[0] - centre_x * direction[1]
    beyond = np.maximum(np.maximum(-ux, ux - length), 0.0)
    proven = np.hypot(beyond, uy) + radius <= reach
    # Only the part of each crossing that lies on the piece.
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (z_hi - z_lo) / (hi - lo)
    cut_lo = np.maximum(lo, 0.0)
    cut_hi = np.minimum(hi, length)
    z_lo = np.where(cut_lo > lo, z_lo + slope * (cut_lo - lo), z_lo)
    z_hi = np.where(cut_hi < hi, z_hi + slope * (cut_hi - hi), z_hi)
    keep &= cut_hi > cut_lo
    return cut_lo[keep], z_lo[keep], cut_hi[keep], z_hi[keep], proven[keep]


def merge_segments(lo, z_lo, hi, z_hi, proven):
    """The crossings of one piece as continuous parts.

    Returns ([(distances, heights)], length of line on unproven triangles).
    Crossings that touch end to end make one part, with one vertex where
    they meet."""
    if not len(lo):
        return [], 0.0
    order = np.lexsort((hi, lo))
    lo, z_lo, hi, z_hi, proven = lo[order], z_lo[order], hi[order], z_hi[order], proven[order]
    reached = np.concatenate(([-np.inf], np.maximum.accumulate(hi)[:-1]))
    starts = lo > reached + EPS
    adds = hi > reached + EPS
    unproven = float(np.sum((hi - np.maximum(lo, reached))[adds & ~proven]))
    emitted = starts.astype(np.int64) + adds.astype(np.int64)
    end = np.cumsum(emitted)
    total = int(end[-1]) if len(end) else 0
    distances = np.empty(total)
    heights = np.empty(total)
    part = np.empty(total, dtype=np.int64)
    number = np.cumsum(starts) - 1
    at_hi = end[adds] - 1
    distances[at_hi], heights[at_hi], part[at_hi] = hi[adds], z_hi[adds], number[adds]
    at_lo = end[starts] - 1 - adds[starts].astype(np.int64)
    distances[at_lo], heights[at_lo], part[at_lo] = lo[starts], z_lo[starts], number[starts]
    parts = []
    if total:
        cuts = np.flatnonzero(np.diff(part)) + 1
        for chunk_d, chunk_z in zip(np.split(distances, cuts), np.split(heights, cuts)):
            if len(chunk_d) >= 2:
                parts.append((chunk_d, chunk_z))
    return parts, unproven


def full_reach(max_edge, max_circle):
    """How far from a path points are loaded at most: every triangle that
    carries the line lies, with its circle, within this distance."""
    return 2.0 * max_circle * REACH_MARGIN


def reaches(max_edge, max_circle):
    """The areas loaded around a piece, one after the other: first the
    distance within which every corner of a triangle that carries the line
    must lie, then twice as wide while a triangle is not proven, last the
    full reach, where every one is."""
    last = full_reach(max_edge, max_circle)
    found = []
    reach = float(max_edge)
    while reach < last:
        found.append(reach)
        reach *= 2.0
    return found + [last]


def section_of_piece(store, a, b, max_edge, max_circle):
    """([(distances from a, heights)], points used) of the piece a-b: the
    section of the triangulation of the ground points around it, the
    loaded area widened until every triangle that carries the line is
    proven to be a triangle of the whole survey."""
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    for reach in reaches(max_edge, max_circle):
        x, y, z = store.near_segment(a, b, reach)
        along = (x - a[0]) * ux + (y - a[1]) * uy
        across = (y - a[1]) * ux - (x - a[0]) * uy
        segments = piece_segments(x, y, along, across, z, (ux, uy), length, max_edge,
                                  max_circle, reach)
        parts, unproven = merge_segments(*segments)
        if unproven <= 0.0:
            return parts, int(x.size)
    # Cannot happen: at the full reach the circle of every triangle that
    # carries the line lies inside the loaded area. A line that is not
    # proven is not delivered.
    raise RuntimeError(
        f"Internal check failed: {unproven:g} of line near ({a[0]:.3f}, {a[1]:.3f}) lie on "
        "triangles that could not be confirmed against the points around them. Nothing "
        "was written. Please report this with the point cloud and the lines.")


def section_of_path(store, path, cum, max_edge, max_circle):
    """The full terrain line along a path: ([(distances, heights)] of its
    supported parts, largest number of points triangulated at once)."""
    parts = []
    most = 0
    for a, b, d0, d1 in path_pieces(path, cum, PIECE_EDGES * max_edge):
        found, used = section_of_piece(store, a, b, max_edge, max_circle)
        most = max(most, used)
        for index, (distances, heights) in enumerate(found):
            distances = distances + d0
            # The two ends of a piece are exact places of the path.
            if distances[0] - d0 <= EPS:
                distances[0] = d0
            if d1 - distances[-1] <= EPS:
                distances[-1] = d1
            if index == 0 and parts and abs(parts[-1][0][-1] - distances[0]) <= EPS:
                parts[-1] = _joined(parts[-1], (distances, heights))
            else:
                parts.append((distances, heights))
    return parts, most


def _joined(before, after):
    """Two parts that meet at the end of a piece, as one. The meeting
    place stays a vertex unless the line runs straight through it (it
    was then only the limit of a piece, inside one triangle)."""
    d0, z0 = before
    d1, z1 = after
    meet = 0.5 * (z0[-1] + z1[0])
    if len(d0) >= 2 and len(d1) >= 2:
        left = (meet - z0[-2]) / (d0[-1] - d0[-2])
        right = (z1[1] - meet) / (d1[1] - d1[0])
        if abs(left - right) <= 1e-9 * max(1.0, abs(left), abs(right)):
            return np.concatenate((d0[:-1], d1[1:])), np.concatenate((z0[:-1], z1[1:]))
    return (np.concatenate((d0, d1[1:])),
            np.concatenate((z0[:-1], [meet], z1[1:])))


# ---------------------------------------------------------------------------
# The delivered line: fewest vertices within a vertical tolerance
# ---------------------------------------------------------------------------

def fewest_vertices(distances, heights, tolerance):
    """Indices of the vertices to keep so that the line through them stays
    within ``tolerance`` (vertically) of every vertex dropped, with as few
    vertices as possible; the first and the last are always kept.

    A chord from vertex i to a later vertex j is allowed when every vertex
    between them lies within the tolerance of it. The fewest vertices are
    the shortest way from the first vertex to the last over the allowed
    chords. From i, the slopes that keep the vertices passed so far within
    the tolerance form a range that can only narrow: once it is empty no
    later vertex can be reached, and the search from i stops."""
    count = len(distances)
    if count <= 2 or tolerance <= 0:
        return np.arange(count)
    steps = np.full(count, count + 1, dtype=np.int64)
    steps[0] = 0
    back = np.full(count, -1, dtype=np.int64)
    block = 256
    for i in range(count - 1):
        low, high = -np.inf, np.inf
        start = i + 1
        while start < count:
            stop = min(count, start + block)
            run = distances[start:stop] - distances[i]
            rise = heights[start:stop] - heights[i]
            slope = rise / run
            lows = np.maximum.accumulate(np.concatenate(([low], (rise - tolerance) / run)))
            highs = np.minimum.accumulate(np.concatenate(([high], (rise + tolerance) / run)))
            allowed = (slope >= lows[:-1] - _SLOPE_EPS) & (slope <= highs[:-1] + _SLOPE_EPS)
            reach = start + np.flatnonzero(allowed)
            better = reach[steps[reach] > steps[i] + 1]
            steps[better] = steps[i] + 1
            back[better] = i
            low, high = lows[-1], highs[-1]
            if low > high + _SLOPE_EPS:
                break
            start = stop
    kept = [count - 1]
    while kept[-1] > 0:
        kept.append(int(back[kept[-1]]))
    return np.asarray(kept[::-1], dtype=np.int64)


def simplify_part(distances, heights, tolerance, fixed):
    """Indices kept of one supported part. ``fixed``: boolean array of the
    vertices that are kept whatever the tolerance (the marks). The part is
    simplified between them, in runs of at most SIMPLIFY_RUN vertices."""
    count = len(distances)
    if count <= 2 or tolerance <= 0:
        return np.arange(count)
    stops = set(np.flatnonzero(fixed).tolist()) | {0, count - 1}
    stops |= set(range(SIMPLIFY_RUN, count - 1, SIMPLIFY_RUN))
    stops = sorted(stops)
    kept = [np.array([0], dtype=np.int64)]
    for first, last in zip(stops[:-1], stops[1:]):
        inside = fewest_vertices(distances[first:last + 1], heights[first:last + 1], tolerance)
        kept.append(first + inside[1:])
    return np.concatenate(kept)


def largest_deviation(distances, heights, kept):
    """Largest vertical distance between the full line and the kept one."""
    if len(kept) == len(distances):
        return 0.0
    on_kept = np.interp(distances, distances[kept], heights[kept])
    return float(np.max(np.abs(on_kept - heights)))


def insert_marks(distances, heights, marks):
    """The part with a vertex at every mark that falls inside it.
    Returns (distances, heights, roles): role "" for an ordinary vertex."""
    roles = [""] * len(distances)
    for place, role in sorted(marks):
        if place < distances[0] - EPS or place > distances[-1] + EPS:
            continue
        index = int(np.searchsorted(distances, place))
        if index < len(distances) and abs(distances[index] - place) <= EPS:
            roles[index] = roles[index] or role
        elif index > 0 and abs(distances[index - 1] - place) <= EPS:
            roles[index - 1] = roles[index - 1] or role
        else:
            height = float(np.interp(place, distances, heights))
            distances = np.insert(distances, index, place)
            heights = np.insert(heights, index, height)
            roles.insert(index, role)
    return distances, heights, roles


# ---------------------------------------------------------------------------
# One profile
# ---------------------------------------------------------------------------

def _decimals(scale):
    """Decimals that show a coordinate stored with ``scale`` in full."""
    if not scale or scale <= 0 or not math.isfinite(scale):
        return 3
    return int(min(6, max(2, math.ceil(-math.log10(scale) - 1e-9))))


def profile_result(profile, store, max_edge, max_circle, tolerance, max_points):
    """What the engine delivers for one profile (see the module text)."""
    path = profile["_path"]
    cum = profile["_cum"]
    length = float(cum[-1])
    full, most = section_of_path(store, path, cum, max_edge, max_circle)
    marks = [(float(place), str(role)) for place, role in profile.get("marks") or []]
    origin = float(profile.get("origin") or 0.0)
    kind = profile["kind"]
    parts, lines, covered = [], [], 0.0
    vertices = source_vertices = 0
    deviation = 0.0
    for number, (distances, heights) in enumerate(full, start=1):
        covered += float(distances[-1] - distances[0])
        distances, heights, roles = insert_marks(distances, heights, marks)
        source_vertices += len(distances)
        fixed = np.array([bool(role) for role in roles])
        kept = simplify_part(distances, heights, tolerance, fixed)
        deviation = max(deviation, largest_deviation(distances, heights, kept))
        kept_d, kept_z = distances[kept], heights[kept]
        kept_roles = [roles[index] for index in kept]
        at_start = kept_d[0] <= EPS
        at_end = kept_d[-1] >= length - EPS
        if not kept_roles[0]:
            kept_roles[0] = (("left_end" if kind == "cross" else "start") if at_start
                             else "gap_edge")
        if not kept_roles[-1]:
            kept_roles[-1] = (("right_end" if kind == "cross" else "end") if at_end
                              else "gap_edge")
        kept_roles = [role or "break" for role in kept_roles]
        x, y = points_on_path(path, cum, kept_d)
        vertices += len(kept_d)
        parts.append({"part": number, "d": kept_d.tolist(), "z": kept_z.tolist(),
                      "x": x.tolist(), "y": y.tolist(), "role": kept_roles})
        # The line in space follows the path: its bends are added to it.
        inside = cum[(cum > kept_d[0] + EPS) & (cum < kept_d[-1] - EPS)]
        line_d = np.union1d(kept_d, inside) if len(inside) else kept_d
        line_z = np.interp(line_d, kept_d, kept_z)
        line_x, line_y = points_on_path(path, cum, line_d)
        lines.append(np.column_stack((line_x, line_y, line_z)).tolist())
    gaps = []
    reached = 0.0
    for distances, _heights in full:
        if distances[0] - reached > EPS:
            gaps.append([reached, float(distances[0])])
        reached = float(distances[-1])
    if length - reached > EPS:
        gaps.append([reached, length])
    longest = max((end - start for start, end in gaps), default=0.0)
    status = "empty" if not full else ("partial" if gaps else "complete")
    return {
        "id": profile["id"], "kind": kind, "axis": profile.get("axis"),
        "station": profile.get("station"), "label": profile.get("label"),
        "base": profile.get("base"), "origin": origin, "length": length,
        "status": status, "coverage": covered / length if length > 0 else 0.0,
        "longest_gap": longest, "gaps": gaps,
        "vertices": vertices, "source_vertices": source_vertices,
        "over_limit": bool(max_points and kind != "long" and vertices > max_points),
        "deviation": deviation, "points_at_once": most,
        "parts": parts, "lines": lines,
    }, full


def _offset(profile, distance):
    """Signed offset from the axis (cross-sections), else None."""
    return distance - float(profile.get("origin") or 0.0) if profile["kind"] == "cross" else None


def _station(profile, distance):
    """Station of a vertex: that of the cross-section, or along a long profile."""
    if profile["kind"] == "cross":
        return profile.get("station")
    if profile["kind"] == "long" and profile.get("base") is not None:
        return float(profile["base"]) + distance
    return None


def table_places(profile, length, step):
    """Distances along the path of the regular table: every ``step`` from
    the axis of a cross-section (or from the start of another profile),
    with both ends."""
    origin = float(profile.get("origin") or 0.0) if profile["kind"] == "cross" else 0.0
    first = -math.floor((origin + EPS) / step)
    last = math.floor((length - origin + EPS) / step)
    places = origin + step * np.arange(first, last + 1)
    places = np.clip(places, 0.0, length)
    places = np.concatenate(([0.0], places, [length]))
    places.sort()
    return places[np.concatenate(([True], np.diff(places) > EPS))]


# ---------------------------------------------------------------------------
# Reading the files
# ---------------------------------------------------------------------------

def _units_of(header, job, units_module):
    units_module.use_epsg_units(
        {int(code): tuple(value) for code, value in (job.get("epsg_units") or {}).items()})
    try:
        units = units_module.resolve_units(header, job.get("units") or None)
        if not units.detected and job.get("crs_units"):
            units = units_module.LinearUnits(*map(float, job["crs_units"]),
                                             "the CRS that was given")
        return units
    except ValueError as exc:
        raise Refused(
            f"The units of the point cloud could not be read ({exc}). Choose them in "
            "'Units of the point cloud' (advanced parameters) and run again.") from exc


def _reader_options(laspy, point_format):
    """Decompress only what is read (point formats 6 and later store each
    field in its own layer of a LAZ chunk)."""
    selection = getattr(laspy, "DecompressionSelection", None)
    if selection is None or point_format < 6:
        return {}
    try:
        wanted = selection.base() | selection.Z | selection.CLASSIFICATION | selection.FLAGS
    except AttributeError:
        return {}
    return {"decompression_selection": wanted}


def probe(job):
    """Header facts of every input, and the EPSG codes of their GeoTIFF keys."""
    import laspy
    las_info = load_module("alc_las_info", HERE / "las_info.py")
    units_module = load_module("alc_las_units", PLUGIN / "utils" / "las_units.py")
    files = []
    for name in job.get("inputs") or []:
        path = Path(name)
        if not path.is_file():
            raise Refused(f"The point cloud {path} does not exist.")
        info = las_info.describe(path)
        with laspy.open(str(path)) as reader:
            keys = units_module._header_geokeys(reader.header)
        info["epsg_codes"] = sorted({int(keys[key]) for key in (3072, 4096)
                                     if keys.get(key) not in (None, 0, 32767)})
        info["geokeys"] = {str(key): int(value) for key, value in keys.items()}
        info["path"] = str(path)
        files.append(info)
    return {"files": files}


def read_ground(job, mask, report, cancelled):
    """The ground points of the corridor from every input, the facts of the
    files, and how many points of each class lie in the corridor."""
    import laspy
    units_module = load_module("alc_las_units", PLUGIN / "utils" / "las_units.py")
    classes = sorted({int(value) for value in job.get("ground_classes") or []})
    if not classes:
        raise Refused("No ground class is given.")
    is_ground = np.zeros(256, dtype=bool)
    is_ground[classes] = True
    inputs = [Path(name) for name in job.get("inputs") or []]
    if not inputs:
        raise Refused("No point cloud is given.")
    headers = []
    for path in inputs:
        if not path.is_file():
            raise Refused(f"The point cloud {path} does not exist.")
        with laspy.open(str(path)) as reader:
            header = reader.header
            headers.append({
                "path": path, "points": int(header.point_count),
                "format": int(header.point_format.id),
                "mins": [float(v) for v in header.mins], "maxs": [float(v) for v in header.maxs],
                "scales": [float(v) for v in header.scales],
                "units": _units_of(header, job, units_module)})
    first = headers[0]["units"]
    for entry in headers:
        units = entry["units"]
        if units.angular:
            raise Refused(
                f"{entry['path'].name} is in geographic coordinates (degrees). An interval or "
                "a width in degrees has no length: reproject the point cloud to a projected "
                "CRS in metres or feet (Processing > Point cloud data management > "
                "Reproject), then run the tool again. Nothing was written.")
        if (abs(units.xy_to_m - first.xy_to_m) > 1e-9
                or abs(units.z_to_m - first.z_to_m) > 1e-9):
            raise Refused(
                f"{entry['path'].name} and {headers[0]['path'].name} are not in the same "
                f"units ({units.describe()}; {first.describe()}). Give tiles of one survey, "
                "in one CRS. Nothing was written.")
    touched = [entry for entry in headers if mask.touches(entry["mins"], entry["maxs"])]
    total = sum(entry["points"] for entry in touched) or 1
    done = 0
    kept_x, kept_y, kept_z = [], [], []
    in_corridor = np.zeros(256, dtype=np.int64)
    withheld_total = 0
    for entry in touched:
        path = entry["path"]
        read = 0
        with laspy.open(str(path), **_reader_options(laspy, entry["format"])) as reader:
            for points in reader.chunk_iterator(CHUNK_POINTS):
                if cancelled():
                    raise RuntimeError("Cancelled")
                count = len(points)
                read += count
                done += count
                if count == 0:
                    continue
                x = np.asarray(points.x, dtype=np.float64)
                y = np.asarray(points.y, dtype=np.float64)
                near = mask.near(x, y)
                if near.any():
                    codes = np.asarray(points.classification, dtype=np.uint8)[near]
                    in_corridor += np.bincount(codes, minlength=256)
                    use = is_ground[codes]
                    try:
                        withheld = np.asarray(points.withheld, dtype=bool)[near]
                    except Exception:
                        withheld = None
                    if withheld is not None and withheld.any():
                        withheld_total += int(np.count_nonzero(use & withheld))
                        use &= ~withheld
                    if use.any():
                        index = np.flatnonzero(near)[use]
                        kept_x.append(x[index])
                        kept_y.append(y[index])
                        kept_z.append(np.asarray(points.z, dtype=np.float64)[index])
                report("progress", 60.0 * done / total)
        if read != entry["points"]:
            raise Refused(
                f"{path.name}: its header declares {entry['points']:,} points but {read:,} "
                "were read: the file is truncated or damaged. Nothing was written; repair "
                "or export the file again.")
    if kept_x:
        x, y, z = np.concatenate(kept_x), np.concatenate(kept_y), np.concatenate(kept_z)
    else:
        x = y = z = np.empty(0)
    return {
        "x": x, "y": y, "z": z, "headers": headers, "units": first,
        "files_read": [entry["path"].name for entry in touched],
        "files_skipped": [entry["path"].name for entry in headers if entry not in touched],
        "points_read": done, "withheld": withheld_total,
        "corridor_classes": {str(code): int(number)
                             for code, number in enumerate(in_corridor) if number},
        "ground_classes": classes,
    }


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def _profiles_of(job):
    profiles = []
    seen = set()
    for position, item in enumerate(job.get("profiles") or [], start=1):
        profile = dict(item)
        identifier = str(profile.get("id") or "").strip()
        if not identifier:
            raise Refused(f"Profile {position} has no identifier.")
        if identifier in seen:
            raise Refused(f"Two profiles have the identifier '{identifier}'. Every profile "
                          "needs its own.")
        seen.add(identifier)
        if profile.get("kind") not in KINDS:
            raise Refused(f"Profile '{identifier}': unknown kind '{profile.get('kind')}'.")
        profile["id"] = identifier
        profile["_path"] = clean_path(profile.get("path"))
        profile["_cum"] = path_distances(profile["_path"])
        profiles.append(profile)
    if not profiles:
        raise Refused("The job holds no profile.")
    return profiles


def _number(value, decimals):
    return "" if value is None else f"{float(value):.{decimals}f}"


POINT_COLUMNS = ("profile", "type", "station", "distance", "offset", "x", "y", "z",
                 "part", "point", "role")
TABLE_COLUMNS = ("profile", "type", "station", "distance", "offset", "x", "y", "z")


def run(job, report=None, cancelled=None):
    """Run ``job`` (see the module text) and return the summary.

    ``report(kind, value)`` receives "progress" (0 to 100), "info" and
    "warning"; ``cancelled()`` returning True stops the run. Raises
    ``Refused`` for a job that cannot run as asked."""
    report = report or (lambda kind, value: None)
    cancelled = cancelled or (lambda: False)
    started = time.monotonic()
    work = Path(job["work"])
    if not work.is_dir():
        raise Refused(f"The work folder {work} does not exist.")
    profiles = _profiles_of(job)
    tolerance = float(job.get("tolerance") or 0.0)
    if tolerance < 0 or not math.isfinite(tolerance):
        raise Refused("The vertical tolerance must be zero or more.")
    max_points = int(job.get("max_points") or 0)
    table_step = float(job.get("table_step") or 0.0)
    if table_step < 0 or not math.isfinite(table_step):
        raise Refused("The table step must be zero or more.")

    # The units come first: the automatic triangle limit is 2 m in the units
    # of the files, and that limit sets how far around the paths points are
    # read. The headers are read for it, then the points.
    import laspy
    units_module = load_module("alc_las_units", PLUGIN / "utils" / "las_units.py")
    inputs = [Path(name) for name in job.get("inputs") or []]
    if not inputs:
        raise Refused("No point cloud is given.")
    if not inputs[0].is_file():
        raise Refused(f"The point cloud {inputs[0]} does not exist.")
    with laspy.open(str(inputs[0])) as reader:
        units = _units_of(reader.header, job, units_module)
    if units.angular:
        raise Refused(
            f"{inputs[0].name} is in geographic coordinates (degrees). An interval or a "
            "width in degrees has no length: reproject the point cloud to a projected CRS "
            "in metres or feet (Processing > Point cloud data management > Reproject), "
            "then run the tool again. Nothing was written.")
    max_edge = job.get("max_edge")
    if max_edge in (None, 0, 0.0):
        max_edge = DEFAULT_MAX_EDGE_M / units.xy_to_m
    max_edge = float(max_edge)
    if not (max_edge > 0 and math.isfinite(max_edge)):
        raise Refused("The longest triangle side must be more than zero.")

    spacing = float(job.get("ground_spacing") or 0.0)
    if spacing < 0 or not math.isfinite(spacing):
        raise Refused("The spacing of the ground points must be zero or more.")
    if spacing >= max_edge:
        raise Refused(
            f"The spacing of the ground points ({spacing:g}) must be smaller than the longest "
            f"triangle side ({max_edge:g}): the points kept would be too far apart to carry a "
            "line.")

    max_circle = job.get("max_circle")
    if max_circle in (None, 0, 0.0):
        max_circle = DEFAULT_CIRCLE_EDGES * max_edge
    max_circle = float(max_circle)
    if not (max_circle > 0 and math.isfinite(max_circle)):
        raise Refused("The largest circle of a triangle must be more than zero.")
    if max_circle * math.sqrt(3.0) < max_edge:
        # A triangle with three equal sides s has a circle of radius s / 1.732.
        report("warning",
               f"The largest circle of a triangle ({max_circle:g}) is small for the longest "
               f"triangle side ({max_edge:g}): a triangle with three equal sides longer than "
               f"{max_circle * math.sqrt(3.0):.3g} no longer carries the line, so the lines "
               "have more gaps than the longest side alone would leave. Raise the circle, "
               "or set it to 0 for twice the longest side.")

    reach = full_reach(max_edge, max_circle)
    segments = np.concatenate([
        np.column_stack((profile["_path"][:-1], profile["_path"][1:])) for profile in profiles])
    mask = CorridorMask(segments, reach)
    ground = read_ground(job, mask, report, cancelled)
    loaded = int(ground["x"].size)
    density = ground_density(ground["x"], ground["y"], units.xy_to_m)
    if spacing > 0:
        ground["x"], ground["y"], ground["z"] = thin_ground(
            ground["x"], ground["y"], ground["z"], spacing)
    store = GroundStore(ground["x"], ground["y"], ground["z"], max_edge)
    report("info", f"{ground['points_read']:,} points read from {len(ground['files_read'])} "
                   f"file(s); {loaded:,} ground points near the profiles"
                   + (f", {store.count:,} kept (one per cell of {spacing:g})"
                      if spacing > 0 else "") + ".")
    scales = np.min([entry["scales"] for entry in ground["headers"]], axis=0)
    xy_decimals = _decimals(min(scales[0], scales[1]))
    z_decimals = _decimals(scales[2])

    counts = {"complete": 0, "partial": 0, "empty": 0}
    totals = {"vertices": 0, "source_vertices": 0, "over_limit": 0,
              "deviation": 0.0, "gap_length": 0.0, "length": 0.0, "points_at_once": 0}
    write_csv = bool(job.get("write_csv"))
    points_file = table_file = None
    points_csv = table_csv = None
    sections = open(work / "sections.jsonl", "w", encoding="utf-8", newline="\n")
    try:
        if write_csv:
            points_file = open(work / "profile_points.csv", "w", encoding="utf-8", newline="")
            points_csv = csv.writer(points_file)
            points_csv.writerow(POINT_COLUMNS)
            if table_step > 0:
                table_file = open(work / "profile_table.csv", "w", encoding="utf-8", newline="")
                table_csv = csv.writer(table_file)
                table_csv.writerow(TABLE_COLUMNS)
        for position, profile in enumerate(profiles, start=1):
            if cancelled():
                raise RuntimeError("Cancelled")
            result, full = profile_result(profile, store, max_edge, max_circle, tolerance,
                                          max_points)
            sections.write(json.dumps(result) + "\n")
            counts[result["status"]] += 1
            totals["vertices"] += result["vertices"]
            totals["source_vertices"] += result["source_vertices"]
            totals["over_limit"] += int(result["over_limit"])
            totals["deviation"] = max(totals["deviation"], result["deviation"])
            totals["gap_length"] += sum(end - start for start, end in result["gaps"])
            totals["length"] += result["length"]
            totals["points_at_once"] = max(totals["points_at_once"], result["points_at_once"])
            if points_csv is not None:
                for part in result["parts"]:
                    for number, (d, z, x, y, role) in enumerate(
                            zip(part["d"], part["z"], part["x"], part["y"], part["role"]), start=1):
                        points_csv.writerow((
                            profile["id"], profile["kind"],
                            _number(_station(profile, d), xy_decimals), _number(d, xy_decimals),
                            _number(_offset(profile, d), xy_decimals), _number(x, xy_decimals),
                            _number(y, xy_decimals), _number(z, z_decimals),
                            part["part"], number, role))
            if table_csv is not None:
                places = table_places(profile, result["length"], table_step)
                heights = np.full(len(places), np.nan)
                for distances, values in full:
                    inside = (places >= distances[0] - EPS) & (places <= distances[-1] + EPS)
                    heights[inside] = np.interp(places[inside], distances, values)
                xs, ys = points_on_path(profile["_path"], profile["_cum"], places)
                for d, z, x, y in zip(places.tolist(), heights.tolist(), xs.tolist(), ys.tolist()):
                    table_csv.writerow((
                        profile["id"], profile["kind"],
                        _number(_station(profile, d), xy_decimals), _number(d, xy_decimals),
                        _number(_offset(profile, d), xy_decimals), _number(x, xy_decimals),
                        _number(y, xy_decimals),
                        "" if math.isnan(z) else _number(z, z_decimals)))
            report("progress", 60.0 + 39.0 * position / len(profiles))
    finally:
        for handle in (sections, points_file, table_file):
            if handle is not None:
                handle.close()

    report("progress", 100.0)
    return {
        "profiles": len(profiles), "complete": counts["complete"],
        "partial": counts["partial"], "empty": counts["empty"],
        "vertices": totals["vertices"], "source_vertices": totals["source_vertices"],
        "over_limit": totals["over_limit"], "largest_deviation": totals["deviation"],
        "gap_length": totals["gap_length"],
        "profile_length": totals["length"], "points_at_once": totals["points_at_once"],
        "ground_points": store.count, "ground_points_loaded": loaded,
        "ground_spacing": spacing, "ground_density_per_m2": density,
        "points_read": ground["points_read"],
        "withheld_ground_points": ground["withheld"],
        "files_read": ground["files_read"], "files_skipped": ground["files_skipped"],
        "corridor_classes": ground["corridor_classes"],
        "ground_classes": ground["ground_classes"],
        "max_edge": max_edge, "max_circle": max_circle, "tolerance": tolerance,
        "max_points": max_points,
        "table_step": table_step,
        "units": {"xy_to_m": units.xy_to_m, "z_to_m": units.z_to_m,
                  "detected": bool(units.detected), "source": units.source,
                  "conflict": units.conflict,
                  "xy": units_module.unit_plural(units.xy_to_m),
                  "z": units_module.unit_plural(units.z_unit_m)},
        "decimals": {"xy": xy_decimals, "z": z_decimals},
        "csv": {"points": write_csv, "table": write_csv and table_step > 0},
        "seconds": round(time.monotonic() - started, 2),
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)

    def emit(kind, value):
        sys.stdout.write(json.dumps({kind: value}) + "\n")
        sys.stdout.flush()

    if len(argv) != 2 or argv[0] not in ("probe", "run"):
        emit("error", "Usage: profile_sections.py probe|run JOB.json")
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
        emit("error", "The computer ran out of memory while the ground points near the "
                      "profiles were loaded. Run fewer or shorter profiles at a time, or "
                      "close other programs. Nothing was written.")
        return 1
    except Exception as exc:
        emit("error", f"{type(exc).__name__}: {exc}")
        return 1
    emit("result", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
