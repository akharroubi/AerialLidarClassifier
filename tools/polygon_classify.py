"""Give a class to the LAS / LAZ points inside (or outside) polygons.

The engine of the "Class from polygons" tool. It runs in the plugin's own
Python environment (numpy, laspy, shapely) as a separate process, started
by processing/polygon_class_algorithm.py:

    python polygon_classify.py JOB.json

The job file is JSON:

    input          LAS / LAZ / COPC file to read (never modified)
    output         LAS / LAZ file to write (must be another file)
    polygons       [{"wkb": hex WKB, "class": 0..255, "label": text}, ...]
                   in the coordinates of the point cloud, in the order that
                   decides overlaps (the first polygon containing a point
                   gives its class)
    mode           "inside" (default) or "outside"
    outside_class  the class given in "outside" mode
    source_classes classes that may be changed; null or missing = all
    buffer         distance added around every polygon (negative shrinks),
                   in the units of the point cloud; 0 = none
    chunk_points   points per block (default 2,000,000)

What is guaranteed, and checked before the output is published:
  - the output has exactly the points of the input, in the same order,
    with every field unchanged except the classification of the points
    the rule selects;
  - the output is written under a temporary name and takes its final name
    only when it is complete, so a failure or a cancelled run leaves no
    partial file and keeps an earlier file of the same name;
  - an input that changed while it was read is refused.

A point exactly on the edge of a polygon counts as inside. Holes of a
polygon are respected: points in a hole are outside.

Messages go to standard output, one JSON object per line: {"progress": p},
{"info": text}, {"warning": text}, {"error": text} and, last, {"result":
{...}}. Exit code 0: output written; 2: input refused, nothing written;
1: failure (the caller compares the output file before and after the run
to say whether the complete result had already replaced it).
"""
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_CHUNK_POINTS = 2_000_000
# Legacy point formats (0 to 5) store the class in 5 bits.
LEGACY_MAX_CLASS = 31
MAX_CLASS = 255


class Refused(Exception):
    """The job cannot run as asked (exit code 2). The message says why."""


# ---------------------------------------------------------------------------
# Polygons
# ---------------------------------------------------------------------------

def _polygonal(geometry, shapely):
    """The polygon part of ``geometry`` (None when it has no area)."""
    if geometry is None or geometry.is_empty:
        return None
    kind = geometry.geom_type
    if kind in ("Polygon", "MultiPolygon"):
        return geometry
    if kind == "GeometryCollection":
        parts = [part for part in geometry.geoms if part.geom_type in ("Polygon", "MultiPolygon")
                 and not part.is_empty]
        if not parts:
            return None
        merged = shapely.union_all(parts)
        return merged if not merged.is_empty else None
    return None


def load_polygons(items, buffer_distance=0.0):
    """[(geometry, class, label)] ready for the point tests, plus counts.

    Invalid polygons (self-intersections, unclosed rings) are repaired
    with GEOS MakeValid and counted. Features without area, and polygons
    that a negative buffer removes, are dropped and counted.
    """
    import shapely

    polygons = []
    stats = {"total": len(items), "repaired": 0, "dropped": 0}
    for position, item in enumerate(items):
        label = str(item.get("label") or f"polygon {position + 1}")
        try:
            target = int(item["class"])
        except (KeyError, TypeError, ValueError):
            raise Refused(f"{label}: the class is missing or is not a whole number.")
        if not 0 <= target <= MAX_CLASS:
            raise Refused(f"{label}: class {target} is outside 0 to {MAX_CLASS}.")
        try:
            geometry = shapely.from_wkb(bytes.fromhex(item["wkb"]))
        except Exception as exc:
            raise Refused(f"{label}: the geometry could not be read ({exc}).")
        geometry = _polygonal(geometry, shapely)
        if geometry is None:
            stats["dropped"] += 1
            continue
        geometry = shapely.force_2d(geometry)
        if not geometry.is_valid:
            geometry = _polygonal(shapely.make_valid(geometry), shapely)
            stats["repaired"] += 1
            if geometry is None:
                stats["dropped"] += 1
                continue
        if buffer_distance:
            geometry = _polygonal(geometry.buffer(float(buffer_distance)), shapely)
            if geometry is None:
                stats["dropped"] += 1
                continue
        polygons.append((geometry, target, label))
    return polygons, stats


def overlap_conflicts(polygons, limit=5):
    """(count, examples) of the pairs of polygons that have different
    classes and share an area. There the order of the features decides
    (the first one gives its class), which the user should know about."""
    import shapely

    targets = [target for _geometry, target, _label in polygons]
    if len(set(targets)) < 2:
        return 0, []
    geometries = [geometry for geometry, _target, _label in polygons]
    tree = shapely.STRtree(geometries)
    left, right = tree.query(geometries, predicate="intersects")
    count = 0
    examples = []
    for first, second in zip(left.tolist(), right.tolist()):
        if first >= second or targets[first] == targets[second]:
            continue
        if geometries[first].intersection(geometries[second]).area <= 0.0:
            continue
        count += 1
        if len(examples) < limit:
            examples.append(f"{polygons[first][2]} (class {targets[first]}) and "
                            f"{polygons[second][2]} (class {targets[second]})")
    return count, examples


# ---------------------------------------------------------------------------
# Point index of one block
# ---------------------------------------------------------------------------

class _BlockIndex:
    """Points of a block sorted by grid cell, to fetch those of a box quickly.

    With thousands of small polygons (building footprints) a test of
    every point against the box of every polygon would dominate the run;
    the grid makes each lookup proportional to the points near the box.
    """

    def __init__(self, x, y):
        self.x = x
        self.y = y
        count = int(x.size)
        self.count = count
        if count == 0:
            return
        self.min_x = float(x.min())
        self.min_y = float(y.min())
        max_x = float(x.max())
        max_y = float(y.max())
        side = int(min(2048, max(1, math.sqrt(count / 32.0))))
        self.nx = self.ny = side
        self.scale_x = side / max(max_x - self.min_x, 1e-9)
        self.scale_y = side / max(max_y - self.min_y, 1e-9)
        ix = np.minimum(((x - self.min_x) * self.scale_x).astype(np.int64), side - 1)
        iy = np.minimum(((y - self.min_y) * self.scale_y).astype(np.int64), side - 1)
        cell = iy * side + ix
        self.order = np.argsort(cell, kind="stable")
        self.cells = cell[self.order]
        self.bounds = (self.min_x, self.min_y, max_x, max_y)

    def in_box(self, box):
        """Indices (into the block) of the points inside ``box`` (closed)."""
        if self.count == 0:
            return np.empty(0, dtype=np.int64)
        min_x, min_y, max_x, max_y = box
        if (max_x < self.bounds[0] or min_x > self.bounds[2]
                or max_y < self.bounds[1] or min_y > self.bounds[3]):
            return np.empty(0, dtype=np.int64)
        ix0 = int(min(self.nx - 1, max(0, math.floor((min_x - self.min_x) * self.scale_x))))
        ix1 = int(min(self.nx - 1, max(0, math.floor((max_x - self.min_x) * self.scale_x))))
        iy0 = int(min(self.ny - 1, max(0, math.floor((min_y - self.min_y) * self.scale_y))))
        iy1 = int(min(self.ny - 1, max(0, math.floor((max_y - self.min_y) * self.scale_y))))
        rows = np.arange(iy0, iy1 + 1, dtype=np.int64) * self.nx
        low = np.searchsorted(self.cells, rows + ix0, side="left")
        high = np.searchsorted(self.cells, rows + ix1, side="right")
        counts = high - low
        total = int(counts.sum())
        if total == 0:
            return np.empty(0, dtype=np.int64)
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        positions = np.repeat(low - starts, counts) + np.arange(total, dtype=np.int64)
        found = self.order[positions]
        x = self.x[found]
        y = self.y[found]
        keep = (x >= min_x) & (x <= max_x) & (y >= min_y) & (y <= max_y)
        return found[keep]


def polygon_of_points(x, y, polygons, tree, shapely):
    """Index of the first polygon containing each point (-1: none).

    ``polygons`` are prepared geometries in priority order and ``tree``
    their STRtree. Points on an edge count as inside.
    """
    owner = np.full(x.size, -1, dtype=np.int64)
    if x.size == 0 or not polygons:
        return owner
    index = _BlockIndex(x, y)
    block_box = shapely.box(*index.bounds)
    for position in np.sort(tree.query(block_box)):
        geometry = polygons[int(position)]
        candidates = index.in_box(geometry.bounds)
        if candidates.size == 0:
            continue
        candidates = candidates[owner[candidates] < 0]
        if candidates.size == 0:
            continue
        inside = shapely.intersects_xy(geometry, x[candidates], y[candidates])
        owner[candidates[inside]] = int(position)
    return owner


class PolygonGrid:
    """Which polygon owns each cell of a grid laid over the polygons,
    wherever that is certain, so that most points need no geometric test.

    For every polygon, in priority order, the cells its outline passes
    through (or near) are "edge" cells, and the other cells of its box
    whose centre is inside it are entirely inside it. Two numbers are kept
    per cell: the first polygon that touches the cell at all, and the first
    polygon that contains the whole cell. A point then needs no test when
    its cell is touched by no polygon (it is outside every polygon), or
    when the first polygon touching its cell contains the whole cell (it
    belongs to that one). Only the points of the remaining cells, those
    near an outline, get an exact test: first against the first polygon
    touching their cell, then, in the cells that several polygons touch,
    against the others with ``polygon_of_points``.
    The result is the same as testing every point; only the time differs.

    Edge cells are found by walking each outline in steps of half a cell
    and marking the cell of every step with its eight neighbours, which
    covers every cell the outline crosses with a margin of half a cell,
    far more than the rounding of a coordinate.
    """

    MAX_CELLS = 4_000_000
    MIN_CELLS = 65_536

    def __init__(self, geometries, cloud_bounds, point_count, shapely):
        self.shapely = shapely
        self.nx = self.ny = 0
        self.total_bounds = None
        self.polygon_array = np.empty(len(geometries), dtype=object)
        self.polygon_array[:] = list(geometries)
        if not geometries:
            return
        boxes = np.array([geometry.bounds for geometry in geometries], dtype=np.float64)
        total = (float(boxes[:, 0].min()), float(boxes[:, 1].min()),
                 float(boxes[:, 2].max()), float(boxes[:, 3].max()))
        self.total_bounds = total
        min_x = max(total[0], float(cloud_bounds[0]))
        min_y = max(total[1], float(cloud_bounds[1]))
        max_x = min(total[2], float(cloud_bounds[2]))
        max_y = min(total[3], float(cloud_bounds[3]))
        width, height = max_x - min_x, max_y - min_y
        if not (width > 0 and height > 0 and math.isfinite(width) and math.isfinite(height)):
            return
        cells = int(min(self.MAX_CELLS, max(self.MIN_CELLS, int(point_count) // 8)))
        cell = math.sqrt(width * height / cells)
        cell = max(cell, max(width, height) / 8192.0)
        if not (cell > 0 and math.isfinite(cell)):
            return
        # One cell of margin, so points on the limit of the extent are inside the grid.
        self.x0 = min_x - cell
        self.y0 = min_y - cell
        self.inv = 1.0 / cell
        self.cell = cell
        self.nx = int(math.ceil(width / cell)) + 2
        self.ny = int(math.ceil(height / cell)) + 2
        self.first_touch = np.full((self.ny, self.nx), -1, dtype=np.int32)
        self.full_owner = np.full((self.ny, self.nx), -1, dtype=np.int32)
        # The second polygon touching a cell (neighbours, overlaps), and the
        # cells that three or more touch.
        self.second_touch = np.full((self.ny, self.nx), -1, dtype=np.int32)
        self.several = np.zeros((self.ny, self.nx), dtype=bool)
        for position, geometry in enumerate(geometries):
            self._add(position, geometry)

    def _add(self, position, geometry):
        shapely = self.shapely
        g_min_x, g_min_y, g_max_x, g_max_y = geometry.bounds
        ix0 = max(0, int(math.floor((g_min_x - self.x0) * self.inv)) - 1)
        iy0 = max(0, int(math.floor((g_min_y - self.y0) * self.inv)) - 1)
        ix1 = min(self.nx - 1, int(math.floor((g_max_x - self.x0) * self.inv)) + 1)
        iy1 = min(self.ny - 1, int(math.floor((g_max_y - self.y0) * self.inv)) + 1)
        if ix0 > ix1 or iy0 > iy1:
            return
        width, height = ix1 - ix0 + 1, iy1 - iy0 + 1
        # Edge cells, on a window padded by one cell for the neighbours.
        edge = np.zeros((height + 2, width + 2), dtype=bool)
        outline = shapely.segmentize(geometry.boundary, self.cell * 0.5)
        coordinates = shapely.get_coordinates(outline)
        column = np.floor((coordinates[:, 0] - self.x0) * self.inv).astype(np.int64) - ix0 + 1
        row = np.floor((coordinates[:, 1] - self.y0) * self.inv).astype(np.int64) - iy0 + 1
        keep = (column >= 0) & (column <= width + 1) & (row >= 0) & (row <= height + 1)
        edge[row[keep], column[keep]] = True
        grown = edge.copy()
        grown[1:, :] |= edge[:-1, :]
        grown[:-1, :] |= edge[1:, :]
        edge = grown.copy()
        edge[:, 1:] |= grown[:, :-1]
        edge[:, :-1] |= grown[:, 1:]
        edge = edge[1:-1, 1:-1]
        # The other cells are entirely inside or entirely outside: the centre decides.
        centre_x = self.x0 + (np.arange(ix0, ix1 + 1) + 0.5) * self.cell
        centre_y = self.y0 + (np.arange(iy0, iy1 + 1) + 0.5) * self.cell
        full = np.zeros((height, width), dtype=bool)
        rows, columns = np.nonzero(~edge)
        if rows.size:
            full[rows, columns] = shapely.contains_xy(geometry, centre_x[columns], centre_y[rows])
        touched = edge | full
        view = self.first_touch[iy0:iy1 + 1, ix0:ix1 + 1]
        second = self.second_touch[iy0:iy1 + 1, ix0:ix1 + 1]
        later = touched & (view >= 0)
        self.several[iy0:iy1 + 1, ix0:ix1 + 1] |= later & (second >= 0)
        second[later & (second < 0)] = position
        view[(view < 0) & touched] = position
        view = self.full_owner[iy0:iy1 + 1, ix0:ix1 + 1]
        view[(view < 0) & full] = position

    def owners(self, x, y, polygons, tree):
        """Index of the first polygon containing each point (-1: none)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        return self._owners(x.size, (x - self.x0) * self.inv if self.nx else None,
                            (y - self.y0) * self.inv if self.nx else None,
                            lambda index: (x[index], y[index]), polygons, tree)

    def owners_scaled(self, raw_x, raw_y, scales, offsets, polygons, tree):
        """The same from the integer coordinates of a LAS record and the
        scale and offset of its header. The real coordinates are only
        computed for the points that need an exact test."""
        scale_x, scale_y = float(scales[0]), float(scales[1])
        offset_x, offset_y = float(offsets[0]), float(offsets[1])

        def coordinates(index):
            return (raw_x[index] * scale_x + offset_x, raw_y[index] * scale_y + offset_y)

        if not self.nx:
            return self._owners(raw_x.size, None, None, coordinates, polygons, tree)
        fx = raw_x * (scale_x * self.inv) + (offset_x - self.x0) * self.inv
        fy = raw_y * (scale_y * self.inv) + (offset_y - self.y0) * self.inv
        return self._owners(raw_x.size, fx, fy, coordinates, polygons, tree)

    def _owners(self, count, fx, fy, coordinates, polygons, tree):
        shapely = self.shapely
        owner = np.full(count, -1, dtype=np.int64)
        if count == 0 or not polygons:
            return owner
        if fx is None:
            # No usable grid (the polygons do not meet the declared extent):
            # test the points that lie in the box of the polygons, if any.
            x, y = coordinates(slice(None))
            candidates = self._in_total_bounds(x, y)
            if candidates.size:
                owner[candidates] = polygon_of_points(x[candidates], y[candidates], polygons,
                                                      tree, shapely)
            return owner
        if (fx.min() >= 0 and fx.max() < self.nx and fy.min() >= 0 and fy.max() < self.ny):
            inside = None
            column = fx.astype(np.int64)
            row = fy.astype(np.int64)
        else:
            in_grid = (fx >= 0) & (fx < self.nx) & (fy >= 0) & (fy < self.ny)
            inside = np.flatnonzero(in_grid)
            column = fx[inside].astype(np.int64)
            row = fy[inside].astype(np.int64)
        first = self.first_touch[row, column]
        touched = np.flatnonzero(first >= 0)
        if touched.size:
            first = first[touched]
            row, column = row[touched], column[touched]
            where = touched if inside is None else inside[touched]
            certain = first == self.full_owner[row, column]
            owner[where[certain]] = first[certain]
            open_cases = np.flatnonzero(~certain)
            if open_cases.size:
                where = where[open_cases]
                first = first[open_cases]
                row, column = row[open_cases], column[open_cases]
                x, y = coordinates(where)
                # Each point against the first polygon touching its cell,
                # all in one call (the polygons are prepared).
                found = shapely.intersects_xy(self.polygon_array[first], x, y)
                owner[where[found]] = first[found]
                # Not in that polygon: then the second one touching the
                # cell, if there is one, the same way.
                rest = np.flatnonzero(~found)
                if rest.size:
                    second = self.second_touch[row[rest], column[rest]]
                    has_second = np.flatnonzero(second >= 0)
                    if has_second.size:
                        rest, second = rest[has_second], second[has_second]
                        found = shapely.intersects_xy(self.polygon_array[second],
                                                      x[rest], y[rest])
                        owner[where[rest[found]]] = second[found]
                        # Still nothing: only a cell three or more polygons
                        # touch can hold a point of yet another one.
                        rest = rest[~found]
                        rest = rest[self.several[row[rest], column[rest]]]
                        if rest.size:
                            owner[where[rest]] = polygon_of_points(
                                x[rest], y[rest], polygons, tree, shapely)
        if inside is not None and inside.size < count:
            # A point outside the declared extent of the file (a wrong
            # header) may still lie in a polygon: test it.
            outside = np.flatnonzero(~in_grid)
            x, y = coordinates(outside)
            stray = self._in_total_bounds(x, y)
            if stray.size:
                owner[outside[stray]] = polygon_of_points(x[stray], y[stray], polygons, tree,
                                                          shapely)
        return owner

    def _in_total_bounds(self, x, y):
        if self.total_bounds is None:
            return np.empty(0, dtype=np.int64)
        min_x, min_y, max_x, max_y = self.total_bounds
        return np.flatnonzero((x >= min_x) & (x <= max_x) & (y >= min_y) & (y <= max_y))


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def _plugin_helpers():
    """utils/output_safety.py of the plugin, loaded by path (it needs only
    numpy, and this script runs outside the plugin package)."""
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "utils" / "output_safety.py"
    spec = importlib.util.spec_from_file_location("_alc_output_safety", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _strip_copc(header):
    """The output is not a COPC file: drop the COPC records of the input."""
    for name in ("vlrs", "evlrs"):
        container = getattr(header, name, None)
        if container is None or not hasattr(container, "clear"):
            continue
        kept = [record for record in container
                if str(getattr(record, "user_id", "")).lower() != "copc"]
        container.clear()
        container.extend(kept)


def _record_bytes(record):
    try:
        return bytes(record.record_data_bytes())
    except Exception:
        return bytes(getattr(record, "record_data", b"") or b"")


def _metadata_records(header):
    """(kind, user id, record id, bytes) of every record the output must carry:
    the VLRs and the extended records (EVLRs) of a LAS 1.4 file. The LAZ
    compression record is the writer's own and is left out; the extra-bytes
    description is rewritten by laspy from the point format (whose dimensions
    the output keeps), so only its presence is compared. Sorted: the writer
    may change the order of the records."""
    records = []
    for kind in ("vlrs", "evlrs"):
        for record in getattr(header, kind, None) or []:
            user_id = str(getattr(record, "user_id", "")).strip("\x00 ").lower()
            record_id = int(getattr(record, "record_id", -1))
            if user_id == "laszip encoded":
                continue
            data = b"" if (user_id, record_id) == ("lasf_spec", 4) else _record_bytes(record)
            records.append((kind, user_id, record_id, data))
    return sorted(records)


def _as_laspy_writes_them(header):
    """The records of ``header`` written by laspy and read back, in memory.
    laspy parses a record it knows (a CRS record, for example) into its own
    form when it reads a file: a record kept raw in the input, because its
    name was not exactly the standard one, comes back from the output in that
    form. The expected records are put through the same round trip so that
    the check compares like with like."""
    import io
    from types import SimpleNamespace
    from laspy.vlrs.vlrlist import VLRList

    kinds = {}
    for kind, extended in (("vlrs", False), ("evlrs", True)):
        records = [record for record in getattr(header, kind, None) or []
                   if str(getattr(record, "user_id", "")).strip("\x00 ").lower() != "laszip encoded"]
        stream = io.BytesIO()
        VLRList(records).write_to(stream, as_extended=extended)
        stream.seek(0)
        kinds[kind] = VLRList.read_from(stream, len(records), extended=extended)
    return SimpleNamespace(**kinds)


EVLR_HEADER_BYTES = 60


def _require_complete_evlrs(path, header):
    """Refuse a LAS 1.4 file whose extended records (EVLR, after the points)
    are not all in the file. laspy does not fail on them: past the end of a
    cut file it makes empty or shortened records, so the output would carry
    those instead of the coordinate reference system they can hold. The
    records are walked in the file's own bytes."""
    declared = int(getattr(header, "number_of_evlrs", 0) or 0)
    version = getattr(header, "version", None)
    if not declared or getattr(version, "minor", 0) < 4:
        return
    path = Path(path)

    def refuse(reason):
        raise Refused(
            f"{path.name} declares {declared} extended record(s) (EVLR) after its points, "
            f"but {reason}: the file is cut or damaged. These records can hold the "
            "coordinate reference system, so the output would lose it. Nothing is written; "
            "repair the file or export it again.")

    if len(getattr(header, "evlrs", None) or []) != declared:
        refuse("they could not be read")
    size = path.stat().st_size
    position = int(getattr(header, "start_of_first_evlr", 0) or 0)
    if position < int(getattr(header, "offset_to_point_data", 0) or 0):
        refuse("the file says they start before its points")
    with open(path, "rb") as stream:
        for number in range(1, declared + 1):
            if position + EVLR_HEADER_BYTES > size:
                refuse(f"record {number} lies beyond the end of the file")
            stream.seek(position)
            record_header = stream.read(EVLR_HEADER_BYTES)
            length = int.from_bytes(record_header[20:28], "little", signed=False)
            if position + EVLR_HEADER_BYTES + length > size:
                refuse(f"record {number} ends beyond the end of the file")
            position += EVLR_HEADER_BYTES + length


USER_ID_CHARS = 15        # 16 bytes in the file, the last one a null for laspy
DESCRIPTION_CHARS = 31    # 32 bytes, the same


def _ascii_text(value, limit):
    """``value`` as laspy can write it: ASCII, at most ``limit`` characters."""
    raw = value if isinstance(value, (bytes, bytearray)) else str(value).encode("utf-8", "replace")
    text = "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in bytes(raw).decode("latin-1"))
    return text[:limit]


def _make_records_writable(header):
    """laspy writes a record's user id on 15 characters and its description
    on 31, in ASCII only; a longer or non-ASCII one makes the writer cut it or
    stop with an error at the very end of the run. Shorten them now (the data
    of the records is not touched) and return the user ids that changed."""
    changed = []
    for kind in ("vlrs", "evlrs"):
        for record in getattr(header, kind, None) or []:
            if hasattr(record, "_user_id"):
                user_id = record._user_id
                writable = _ascii_text(user_id, USER_ID_CHARS)
                if writable != user_id:
                    record._user_id = writable
                    changed.append(f"'{user_id}' (record {getattr(record, 'record_id', '?')}) "
                                   f"written as '{writable}'")
            if hasattr(record, "_description"):
                description = record._description
                writable = _ascii_text(description, DESCRIPTION_CHARS)
                if writable != description:
                    record._description = writable
                    shown = (description.decode("latin-1") if isinstance(description, (bytes, bytearray))
                             else str(description))
                    changed.append(f"description '{shown}' of record "
                                   f"'{getattr(record, 'user_id', '')}' "
                                   f"{getattr(record, 'record_id', '?')} written as '{writable}'")
    return changed


def _class_list(values):
    if values is None:
        return None
    classes = sorted({int(value) for value in values})
    for value in classes:
        if not 0 <= value <= MAX_CLASS:
            raise Refused(f"Source class {value} is outside 0 to {MAX_CLASS}.")
    return classes


def classify(job, report=None, cancelled=None):
    """Run ``job`` (see the module text) and return the statistics.

    ``report(kind, value)`` receives "progress" (0 to 100), "info" and
    "warning"; ``cancelled()`` returning True stops the run (nothing is
    written). Raises ``Refused`` for a job that cannot run as asked.
    """
    import laspy
    import shapely

    safety = _plugin_helpers()
    report = report or (lambda kind, value: None)
    cancelled = cancelled or (lambda: False)
    started = time.monotonic()

    source = Path(job["input"])
    destination = Path(job["output"])
    if not source.is_file():
        raise Refused(f"The point cloud {source} does not exist.")
    if safety.paths_alias(source, destination):
        raise Refused(f"The output is the input file ({source}). Choose another output "
                      "name: the input is never overwritten.")
    if destination.suffix.lower() not in (".las", ".laz"):
        raise Refused(f"The output must be a .las or .laz file ({destination.name}).")
    if destination.name.lower().endswith(".copc.laz"):
        raise Refused("The output is written as LAS / LAZ, not as COPC: choose a name "
                      "that does not end with .copc.laz.")

    if destination.exists():
        # Replacing a file another program holds open fails on Windows, and
        # only at the very end of the run: find out now. Renaming a file to
        # itself changes nothing and needs the same right.
        try:
            os.rename(str(destination), str(destination))
        except PermissionError:
            raise Refused(
                f"The output file {destination.name} is in use (a layer of the QGIS project "
                "reads it, or another program has it open). Remove that layer or choose "
                "another output name.")
        except OSError as exc:
            report("info", f"The existing output could not be checked ({exc}); continuing.")

    mode = str(job.get("mode") or "inside").lower()
    if mode not in ("inside", "outside"):
        raise Refused(f"Unknown mode '{mode}': use inside or outside.")
    source_classes = _class_list(job.get("source_classes"))
    chunk_points = int(job.get("chunk_points") or DEFAULT_CHUNK_POINTS)
    if chunk_points < 1:
        raise Refused("chunk_points must be at least 1.")

    polygons, polygon_stats = load_polygons(job.get("polygons") or [],
                                            float(job.get("buffer") or 0.0))
    if polygon_stats["repaired"]:
        report("warning", f"{polygon_stats['repaired']} polygon(s) had an invalid geometry "
                          "(self-intersection or unclosed ring) and were repaired before use. "
                          "Check them in the layer if the result looks wrong there.")
    if polygon_stats["dropped"]:
        report("warning", f"{polygon_stats['dropped']} feature(s) have no area "
                          "(empty, a line, or removed by the negative buffer) and were not used.")
    if not polygons:
        raise Refused("No polygon to use: the layer (or the selection) has no feature with an area.")

    targets = [target for _geometry, target, _label in polygons]
    conflicts = 0
    if mode == "inside":
        conflicts, examples = overlap_conflicts(polygons)
        if conflicts:
            report("warning",
                   f"{conflicts} pair(s) of polygons with different classes overlap. Where they "
                   "do, a point takes the class of the first of the two in the layer order. "
                   "For example: " + "; ".join(examples) + ".")
    if mode == "outside":
        try:
            outside_class = int(job["outside_class"])
        except (KeyError, TypeError, ValueError):
            raise Refused("The class to give outside the polygons is missing.")
        if not 0 <= outside_class <= MAX_CLASS:
            raise Refused(f"Class {outside_class} is outside 0 to {MAX_CLASS}.")
        written_classes = [outside_class]
    else:
        outside_class = None
        written_classes = sorted(set(targets))

    signature = safety.file_signature(source)
    with laspy.open(str(source)) as reader:
        header = reader.header
        safety.validate_waveform_storage(header)
        _require_complete_evlrs(source, header)
        declared = int(header.point_count)
        format_id = int(header.point_format.id)
        if format_id < 6 and max(written_classes) > LEGACY_MAX_CLASS:
            raise Refused(
                f"Class {max(written_classes)} cannot be stored in this file: its point format "
                f"({format_id}, LAS {header.version}) holds classes 0 to {LEGACY_MAX_CLASS} only. "
                "Use a class up to 31, or convert the file to LAS 1.4 (point format 6 or later) first.")

        cloud_box = shapely.box(float(header.mins[0]), float(header.mins[1]),
                                float(header.maxs[0]), float(header.maxs[1]))
        geometries = [geometry for geometry, _target, _label in polygons]
        overlapping = [position for position, geometry in enumerate(geometries)
                       if geometry.intersects(cloud_box)]
        if not overlapping:
            report("warning",
                   "No polygon overlaps the extent of the point cloud "
                   f"(X {header.mins[0]:.2f} to {header.maxs[0]:.2f}, "
                   f"Y {header.mins[1]:.2f} to {header.maxs[1]:.2f}). "
                   + ("Every point is outside the polygons." if mode == "outside" else
                      "No point changes class: the output is a copy of the input.")
                   + " If the polygons should cover this file, check the coordinate "
                     "reference systems of both layers.")
        for geometry in geometries:
            shapely.prepare(geometry)
        tree = shapely.STRtree(geometries)
        grid = PolygonGrid(geometries,
                           (header.mins[0], header.mins[1], header.maxs[0], header.maxs[1]),
                           declared, shapely)
        target_of = np.asarray(targets, dtype=np.uint8)
        allowed_class = np.ones(256, dtype=bool)
        if source_classes is not None:
            allowed_class[:] = False
            allowed_class[source_classes] = True
        scales, offsets = header.scales, header.offsets

        out_header = copy.deepcopy(header)
        _strip_copc(out_header)
        renamed = _make_records_writable(out_header)
        if renamed:
            report("warning",
                   f"{len(renamed)} name(s) or description(s) of metadata records of the input "
                   "can only be written shorter or in plain ASCII by the LAS library: "
                   + "; ".join(renamed[:3])
                   + (f" (and {len(renamed) - 3} more)" if len(renamed) > 3 else "")
                   + ". Check these records if another program relies on them.")
        # Every record of the input except the COPC index is carried over,
        # the extended ones (EVLR, after the points) included.
        expected_records = _metadata_records(_as_laspy_writes_them(out_header))
        evlrs = getattr(out_header, "evlrs", None) or []

        read = inside_total = changed = already = 0
        by_source = np.zeros(256, dtype=np.int64)
        by_target = np.zeros(256, dtype=np.int64)
        used = np.zeros(len(polygons), dtype=bool)

        def before_publish():
            if cancelled():
                raise RuntimeError("Cancelled")
            if read != declared:
                # A refusal of the input (exit code 2): the message alone,
                # without an exception name.
                raise Refused(
                    f"{source.name}: its header declares {declared:,} points but {read:,} were "
                    "read: the file is truncated or damaged. No output is written; repair or "
                    "export the file again.")
            safety.require_unchanged(source, signature)
            # The finished file must carry the metadata of the input (the
            # coordinate reference system among it) before it replaces
            # anything.
            with laspy.open(str(temporary)) as written:
                carried = _metadata_records(written.header)
                points_written = int(written.header.point_count)
            if points_written != declared:
                raise RuntimeError(
                    f"The output declares {points_written:,} points for {declared:,} in the "
                    "input. No output is written; report this with the log.")
            if carried != expected_records:
                missing = [f"{user_id} {record_id}" for kind, user_id, record_id, data
                           in expected_records if (kind, user_id, record_id, data) not in carried]
                raise RuntimeError(
                    "The output does not carry the metadata records of the input "
                    f"({', '.join(missing[:4]) or 'records differ'}); they can hold the "
                    "coordinate reference system. No output is written; report this with the log.")
            # The last report and the last look at Cancel come before the
            # output replaces anything: after the replacement nothing that
            # can fail is left in this function.
            report("progress", 100.0)
            if cancelled():
                raise RuntimeError("Cancelled")

        with safety.atomic_output_path(destination, before_publish) as temporary:
            with laspy.open(str(temporary), mode="w", header=out_header) as writer:
                for points in reader.chunk_iterator(chunk_points):
                    if cancelled():
                        raise RuntimeError("Cancelled")
                    count = len(points)
                    if count == 0:
                        continue
                    classes = np.array(points.classification, dtype=np.uint8)
                    owner = grid.owners_scaled(np.asarray(points.X), np.asarray(points.Y),
                                               scales, offsets, geometries, tree)
                    inside = owner >= 0
                    inside_index = np.flatnonzero(inside)
                    inside_total += int(inside_index.size)
                    if inside_index.size:
                        used[owner[inside_index]] = True
                    if mode == "inside":
                        selected = inside_index[allowed_class[classes[inside_index]]]
                        wanted = target_of[owner[selected]]
                    else:
                        selected = np.flatnonzero(~inside & allowed_class[classes])
                        wanted = np.full(selected.size, outside_class, dtype=np.uint8)
                    differs = wanted != classes[selected]
                    already += int(selected.size - np.count_nonzero(differs))
                    if differs.any():
                        modified = selected[differs]
                        wanted = wanted[differs]
                        changed += int(modified.size)
                        by_source += np.bincount(classes[modified], minlength=256)
                        by_target += np.bincount(wanted, minlength=256)
                        classes[modified] = wanted
                        points.classification = classes
                    writer.write_points(points)
                    read += count
                    if declared:
                        report("progress", min(99.0, 100.0 * read / declared))
                if cancelled():
                    raise RuntimeError("Cancelled")
                if evlrs:
                    writer.write_evlrs(evlrs)

    # The file that replaced the output is the one whose points and records
    # were checked in before_publish (same folder, one rename).
    return {
        "input": str(source),
        "output": str(destination),
        "points": declared,
        "mode": mode,
        "inside_polygons": inside_total,
        "changed": changed,
        "already_in_class": already,
        "changed_by_source_class": {str(code): int(number)
                                    for code, number in enumerate(by_source) if number},
        "changed_by_new_class": {str(code): int(number)
                                 for code, number in enumerate(by_target) if number},
        "polygons": polygon_stats["total"],
        "polygons_used": len(polygons),
        "polygons_with_points": int(used.sum()),
        "polygons_repaired": polygon_stats["repaired"],
        "polygons_dropped": polygon_stats["dropped"],
        "polygons_overlapping_extent": len(overlapping),
        "overlap_conflicts": conflicts,
        "seconds": round(time.monotonic() - started, 2),
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)

    def emit(kind, value):
        sys.stdout.write(json.dumps({kind: value}) + "\n")
        sys.stdout.flush()

    if len(argv) != 1:
        emit("error", "Usage: polygon_classify.py JOB.json")
        return 2
    try:
        job = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        emit("error", f"The job file could not be read: {exc}")
        return 2
    try:
        result = classify(job, emit)
    except Refused as exc:
        emit("error", str(exc))
        return 2
    except Exception as exc:
        emit("error", f"{type(exc).__name__}: {exc}")
        return 1
    emit("result", result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
