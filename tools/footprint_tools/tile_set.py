"""Plan the extraction of a set of tiles of one survey: checks, cores and one index.

    python tile_set.py --tiles TILES.json --out INDEX.json [--epsg CODE] [--crs-override]

TILES.json lists the tiles: [{"id": "name", "path": "file.laz"}, ...]; every id names the
files of its tile's run, so the ids must differ. Only the headers of the tiles are read (bounds,
number of points, CRS); no point is read.

Refused, with a message naming the tiles, and nothing written (exit code 2):
  * tiles in different CRSs, or some tiles with a CRS and others without one (and no --epsg);
    every check of footprints.cli.resolve_crs applies to the set as to one file;
  * two tiles that hold the same ground: the same file under two names, a copy, or a tile lying
    mostly inside another (their overlap is more than half of the smaller tile);
  * tiles whose extents cannot be split into one rectangle each that covers the set once
    (see below).
A tile without any point is left out and named in the notes: its header bounds mean nothing.

Every tile gets two rectangles:
  * its core, the part of the area it owns: a building is exported by the tile whose core holds
    the representative point of its complete roof. The cores partition the area with data.
  * its claim, where its points are read: tiles that overlap give every point once.
Both start as the extent of the tile's points (header bounds) grown by `margin` (1 m) on every
side, so that the last points of the set lie inside. Two tiles side by side (their contact is
more than twice as long as their overlap is deep, or than 2 m when they do not overlap) and two
tiles that overlap at a corner get a line between them, in the middle of their overlap strip
or of the gap between them (a gap of at most 2 x margin; tiles further apart need no line).
Lines that can be one line are one: the lines of the tiles of a column, whose header bounds
differ by a few centimetres, are put at the middle of the part where all of them may go, so
that the cores of four tiles meet at one point. A core stops at every line of its tile. A claim
stops only at the lines with an overlapping neighbour: tiles that do not overlap hold different
points, and each keeps all of its own, also a point lying exactly on the line.

Inside an overlap strip the points are taken from the tile on each side of the line. That is
right for tiles cut with a buffer, which hold the same points there; when two tiles hold
different points there (different flight lines, for example), each side of the line keeps the
points of one tile.

On a regular grid of tiles, with or without overlap, the rectangles fit. Irregular layouts are
checked, not assumed, where there are data: the cores must not overlap and must cover every
tile; no point may be read twice, and every point must be read from a tile that holds it
(header bounds are the bounds of the points, so two tiles holding the same overlap strip end a
point spacing apart; a tile is taken to hold data up to `margin` beyond its bounds there). A
layout that fails a check is refused with the tiles concerned; for example rows of tiles
shifted against each other (laid like bricks) WITH an overlap between the rows, or two tiles
that overlap while their data end at different places along an edge that crosses the overlap
(an outer edge of the survey that steps in or out at an overlap strip): the part of the strip
beyond the shorter tile would need an L-shaped core. Such a refusal names the two tiles, the
edge and where each one ends (uneven_ends). Tiles laid like bricks without overlap, tiles
without overlap whose outer edges step in or out, and columns whose overlap strips do not line
up from one row to the next, are accepted.

INDEX.json holds the tiles sorted by id with their path, bounds, number of points, core, claim
and the tiles each one is expected to read (`neighbours`: tiles whose bounds meet the core grown
by the halo and `keep_margin`, the window an extraction usually reads); footprints.cli extract
--tile-set reads it. The last line printed is
    TILESET {"tiles": n, "points": ..., "point_reads": ..., "left_out": [...], "crs": "..."}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # tools/: the footprints package

MARGIN = 1.0            # m: a core reaches this far beyond the last point of the set
HALO = 30.0             # m: the halo of footprints.cli extract (its default)
KEEP_MARGIN = 130.0     # m beyond the halo: the window whose points a tile's run keeps once read
AREA_EPS = 1e-6         # m2


class SetError(SystemExit):
    """A refusal of the set, with a message for the user (exit code 2)."""

    def __init__(self, msg: str):
        super().__init__(2)
        self.msg = msg

    def __str__(self):
        return self.msg


def _name(t) -> str:
    return Path(t["path"]).name


def _pairs(boxes: list, margin: float) -> list[tuple]:
    """The pairs of tiles that need a line between them: (axis, low tile, high tile, a, b,
    overlapping). axis 0: a vertical line (x), the low tile on the left; axis 1: a horizontal
    line (y). [a, b] is where the line may go: the overlap strip of two overlapping tiles (both
    hold the points there), or the gap between two that do not (neither holds a point there)."""
    out = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            p, q = boxes[i], boxes[j]
            ox = min(p[2], q[2]) - max(p[0], q[0])      # overlap of the x ranges (< 0: a gap)
            oy = min(p[3], q[3]) - max(p[1], q[1])
            if ox <= -2 * margin or oy <= -2 * margin:
                continue                                # apart: their cores cannot meet
            overlapping = ox > 0 and oy > 0
            if oy > 2 * max(ox, margin):              # side by side: a long contact along y
                axis = 0
            elif ox > 2 * max(oy, margin):              # one above the other
                axis = 1
            elif overlapping:                           # overlapping at a corner: the shallower way
                axis = 0 if ox <= oy else 1
            else:
                continue                                # apart, or touching at a corner only
            lo, hi = (i, j) if p[axis] + p[axis + 2] < q[axis] + q[axis + 2] else (j, i)
            end, start = boxes[lo][axis + 2], boxes[hi][axis]
            out.append((axis, lo, hi, min(end, start), max(end, start), overlapping))
    return out


def plan_cores(boxes: list, margin: float = MARGIN) -> tuple[list, list]:
    """(cores, claims) of tiles with the extents `boxes`, as [xmin, ymin, xmax, ymax].

    The core of a tile is what it owns; its claim is where its points are read. Both start as
    the extent grown by `margin`. Between two tiles side by side (or overlapping) there is a
    line, in the middle of their overlap strip or of the gap between them. Lines of different
    pairs that can be one line (the places they may go have a common part: the two seams of a
    column of tiles, whose header bounds differ by a few centimetres) are made one, in the
    middle of that common part, so the cores of four tiles meet at one point. The core of
    each tile stops at its lines. The claim stops only at the lines with an overlapping
    neighbour: tiles that do not overlap hold different points, and each keeps all of its own.
    Not checked here: `check_cores` does it."""
    pairs = _pairs(boxes, margin)
    seam = {}
    for axis in (0, 1):
        group, common = [], None
        for k in sorted((k for k, p in enumerate(pairs) if p[0] == axis), key=lambda k: pairs[k][3:5]):
            a, b = pairs[k][3], pairs[k][4]
            if common is not None and max(common[0], a) <= min(common[1], b):
                common = (max(common[0], a), min(common[1], b))
                group.append(k)
                continue
            for g in group:
                seam[g] = 0.5 * (common[0] + common[1])
            group, common = [k], (a, b)
        for g in group:
            seam[g] = 0.5 * (common[0] + common[1])
    cores = [[b[0] - margin, b[1] - margin, b[2] + margin, b[3] + margin] for b in boxes]
    claims = [list(c) for c in cores]
    for k, (axis, lo, hi, _a, _b, overlapping) in enumerate(pairs):
        line = seam[k]
        targets = (cores, claims) if overlapping else (cores,)
        for boxes_ in targets:
            boxes_[lo][axis + 2] = min(boxes_[lo][axis + 2], line)
            boxes_[hi][axis] = max(boxes_[hi][axis], line)
    return cores, claims


def check_duplicates(tiles: list[dict]) -> None:
    """Refuse two tiles that hold the same ground."""
    for i, a in enumerate(tiles):
        for b in tiles[i + 1:]:
            p, q = a["bounds"], b["bounds"]
            ox = min(p[2], q[2]) - max(p[0], q[0])
            oy = min(p[3], q[3]) - max(p[1], q[1])
            if ox <= 0 or oy <= 0:
                continue
            area = lambda r: max(r[2] - r[0], 0.0) * max(r[3] - r[1], 0.0)    # noqa: E731
            smaller = min(area(p), area(q))
            if all(abs(u - v) < 1e-6 for u, v in zip(p, q)) and a["points"] == b["points"]:
                raise SetError(f"{_name(a)} and {_name(b)} have the same extent and the same number of "
                               "points: the same tile given twice. Give each tile once.")
            if smaller > 0 and ox * oy > 0.5 * smaller:
                raise SetError(f"{_name(a)} and {_name(b)} hold the same ground (their overlap is "
                               f"{100.0 * ox * oy / smaller:.0f} percent of the smaller tile): the same tile "
                               "given twice, a copy, or a tile lying inside another. Give each part of the "
                               "survey once.")


ADVICE = ("Give tiles of a regular grid (side by side in rows and columns, with or without an "
          "overlap of the same width), or extract these tiles one by one.")
UNEVEN_ADVICE = ("A set is accepted when tiles that overlap end at the same line along the edges that "
                 "cross their overlap, or when the tiles do not overlap (cut edge to edge, whatever "
                 "their outer edges). Give such tiles, or extract these tiles one by one.")


def uneven_ends(tiles: list[dict], margin: float = MARGIN) -> list[dict]:
    """Pairs of overlapping tiles whose data end at different places along an edge that crosses
    their overlap strip. Two tiles side by side (west and east) that overlap must end at the same
    south line and at the same north line; two tiles one above the other at the same west and
    east lines. Where one of them goes on beyond the other by more than `margin`, the part of
    their overlap strip beyond the end of the shorter tile holds data of the longer tile only,
    on both sides of the line between them: one rectangle per tile cannot give it to a tile.

    Each entry: longer, shorter (the tiles), edge (south, north, west or east), coordinate
    ("x" or "y"), long_end, short_end (where their data end on that edge) and strip, the
    rectangle [xmin, ymin, xmax, ymax] of the overlap strip beyond the shorter tile."""
    boxes = [t["bounds"] for t in tiles]
    found = []
    for axis, lo, hi, a, b, overlapping in _pairs(boxes, margin):
        if not overlapping:
            continue
        other = 1 - axis
        low_edge, high_edge = ("south", "north") if axis == 0 else ("west", "east")
        for k, edge in ((other, low_edge), (other + 2, high_edge)):
            p, q = boxes[lo][k], boxes[hi][k]
            if abs(p - q) <= margin:
                continue
            further_low = k == other           # on the low edge, the tile that goes further is lower
            longer, shorter = (lo, hi) if (p < q) == further_low else (hi, lo)
            long_end, short_end = boxes[longer][k], boxes[shorter][k]
            span = (min(long_end, short_end), max(long_end, short_end))
            strip = [a, span[0], b, span[1]] if axis == 0 else [span[0], a, span[1], b]
            found.append(dict(longer=tiles[longer], shorter=tiles[shorter], edge=edge,
                              coordinate="y" if axis == 0 else "x", long_end=long_end,
                              short_end=short_end, strip=strip))
    return found


def _explain(tiles: list[dict], margin: float, failed) -> str | None:
    """The refusal of an uneven pair (uneven_ends) whose strip lies where the check failed
    (`failed`, a geometry), or None when no such pair explains it."""
    from shapely.geometry import box
    for u in uneven_ends(tiles, margin):
        if failed is not None and box(*u["strip"]).intersection(failed).area <= AREA_EPS:
            continue
        longer, shorter, c = _name(u["longer"]), _name(u["shorter"]), u["coordinate"]
        return (f"{longer} and {shorter} overlap, but their data end at different places along "
                f"their {u['edge']} edge: {longer} reaches {c} = {u['long_end']:.2f} and {shorter} "
                f"only {c} = {u['short_end']:.2f}. Each tile owns one rectangle of the area, so the "
                f"part of their overlap strip from {c} = {u['short_end']:.2f} to "
                f"{c} = {u['long_end']:.2f}, where only {longer} has data, would belong to no tile. "
                f"{UNEVEN_ADVICE}")
    return None


def check_cores(tiles: list[dict], margin: float = MARGIN) -> None:
    """The cores partition the set and take every point from a tile that has it; else refuse.
    A refusal caused by two overlapping tiles that end at different places names them and the
    edge (uneven_ends)."""
    import shapely
    from shapely.geometry import box
    ext = [box(*t["bounds"]) for t in tiles]
    cor = [box(*t["core"]) for t in tiles]
    advice = ADVICE

    def refuse(message, failed):
        raise SetError(_explain(tiles, margin, failed) or message)

    for t in tiles:
        c = t["core"]
        if c[0] >= c[2] or c[1] >= c[3]:
            refuse(f"{_name(t)} keeps no area of its own once the overlaps with its neighbours are "
                   f"split. {advice}", box(*t["bounds"]))
    # only where there are data: two cores may meet beyond the points (at the corner of four
    # tiles whose header bounds differ by a few centimetres) without harm
    data = shapely.union_all(ext)
    for i, a in enumerate(tiles):
        for j in range(i + 1, len(tiles)):
            both = cor[i].intersection(cor[j]).intersection(data)
            if both.area > AREA_EPS:
                refuse(f"The tiles {_name(a)} and {_name(tiles[j])} overlap in a way that cannot be "
                       f"split into one rectangle per tile. {advice}", both)
    rest = data.difference(shapely.union_all(cor))
    if rest.area > AREA_EPS:
        near = [_name(t) for t, e in zip(tiles, ext) if e.intersection(rest).area > AREA_EPS]
        refuse(f"Part of {', '.join(near)} would belong to no tile once the overlaps are split "
               f"(the tiles overlap irregularly). {advice}", rest)
    # every point is read once: no two claims meet where both tiles have data, and every place
    # with data is claimed by a tile that has data there. Header bounds are the bounds of the
    # points, so two tiles holding the same overlap strip end a point spacing apart at its ends:
    # a tile's data are taken to reach `margin` beyond its bounds there.
    claim = [box(*t["claim"]) for t in tiles]
    for i, a in enumerate(tiles):
        for j in range(i + 1, len(tiles)):
            both = claim[i].intersection(ext[i]).intersection(claim[j]).intersection(ext[j])
            if both.area > AREA_EPS:
                refuse(f"The points that {_name(a)} and {_name(tiles[j])} both hold would be read "
                       f"twice (the tiles overlap irregularly). {advice}", both)
    served = shapely.union_all([c.intersection(e.buffer(margin, join_style="mitre"))
                                for c, e in zip(claim, ext)])
    lost = data.difference(served)
    if lost.area > AREA_EPS:
        near = [_name(t) for t, e in zip(tiles, ext) if e.intersection(lost).area > AREA_EPS]
        refuse(f"Points of {', '.join(near)} would be read from no tile (the tiles overlap "
               f"irregularly). {advice}", lost)


def _crs_label(c) -> str:
    e = c.to_epsg()
    return f"EPSG:{e} ({c.name})" if e else (c.name or "unnamed CRS")


def check_crs(tiles: list[dict], epsg, override: bool):
    """One CRS for the set: the groups of tiles by CRS are named when they differ."""
    from pyproj import CRS
    from footprints.cli import InputError, _horizontal, _same_crs, resolve_crs
    from footprints.io_las import las_crs
    groups: list[tuple[object, list[str]]] = []
    without = []
    for t in tiles:
        w = las_crs(t["path"])
        if w is None:
            without.append(_name(t))
            continue
        c = _horizontal(CRS.from_wkt(w))
        for c0, names in groups:
            if _same_crs(c0, c):
                names.append(_name(t))
                break
        else:
            groups.append((c, [_name(t)]))
    if len(groups) > 1:
        raise SetError("The tiles are in different CRSs: "
                       + "; ".join(f"{_crs_label(c)}: {', '.join(names)}" for c, names in groups)
                       + ". Nothing is reprojected: give tiles in one CRS (reproject the others first).")
    if groups and without and not epsg:
        raise SetError(f"Some tiles have a CRS ({_crs_label(groups[0][0])}) and others none: "
                       f"{', '.join(without)}. Write the CRS into those files, or give the CRS of the set.")
    xs = [t["bounds"] for t in tiles]
    allb = (min(b[0] for b in xs), min(b[1] for b in xs), max(b[2] for b in xs), max(b[3] for b in xs))
    try:
        _wkt, rec = resolve_crs([t["path"] for t in tiles], epsg, allb, override)
    except InputError as ex:
        raise SetError(f"The CRS of the tiles cannot be used: {ex}") from None
    return rec


def plan(entries: list[dict], epsg=None, override: bool = False, halo: float = HALO,
         keep_margin: float = KEEP_MARGIN, margin: float = MARGIN) -> dict:
    """The index of the set (see the module description)."""
    from footprints.io_las import las_bounds, las_count
    ids = [str(e["id"]) for e in entries]
    if len(set(i.lower() for i in ids)) != len(ids):
        raise SetError("two tiles have the same name; every tile needs its own: " + ", ".join(sorted(ids)))
    tiles, left_out = [], []
    for e in entries:
        path = str(e["path"])
        if not Path(path).is_file():
            raise SetError(f"{path} is not a file")
        n = las_count(path)
        if n <= 0:
            left_out.append(Path(path).name)
            continue
        tiles.append(dict(id=str(e["id"]), path=path, points=int(n), bounds=[float(v) for v in las_bounds(path)]))
    if not tiles:
        raise SetError("none of the tiles holds any point")
    tiles.sort(key=lambda t: t["id"])
    rec = check_crs(tiles, epsg, override)
    check_duplicates(tiles)
    cores, claims = plan_cores([t["bounds"] for t in tiles], margin)
    for t, c, r in zip(tiles, cores, claims):
        t["core"] = [float(v) for v in c]
        t["claim"] = [float(v) for v in r]
    check_cores(tiles, margin)
    reach = halo + keep_margin
    total_reads = 0
    for t in tiles:
        c = t["core"]
        w = (c[0] - reach, c[1] - reach, c[2] + reach, c[3] + reach)
        met = [o for o in tiles if not (o["bounds"][0] > w[2] or o["bounds"][2] < w[0]
                                        or o["bounds"][1] > w[3] or o["bounds"][3] < w[1])]
        t["neighbours"] = [o["id"] for o in met if o is not t]
        total_reads += sum(o["points"] for o in met)
    return dict(version=1, halo=halo, keep_margin=keep_margin, margin=margin,
                crs=rec.get("header") or rec.get("output"),
                tiles=tiles, left_out=left_out, points=int(sum(t["points"] for t in tiles)),
                point_reads=int(total_reads))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles", required=True, help="JSON list of the tiles: [{\"id\": ..., \"path\": ...}, ...]")
    ap.add_argument("--out", required=True, help="the index to write")
    ap.add_argument("--epsg", type=int, help="CRS of tiles that have none in their header")
    ap.add_argument("--crs-override", action="store_true", help="the CRS in the headers is wrong: use --epsg")
    ap.add_argument("--halo", type=float, default=HALO)
    a = ap.parse_args(argv)
    try:
        entries = json.loads(Path(a.tiles).read_text(encoding="utf-8"))
        index = plan(entries, a.epsg, a.crs_override, a.halo)
    except SetError as ex:
        print(f"tile set: {ex}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(index, indent=1), encoding="utf-8")
    tmp.replace(out)
    print("TILESET " + json.dumps(dict(tiles=len(index["tiles"]), points=index["points"],
                                       point_reads=index["point_reads"], left_out=index["left_out"],
                                       crs=index["crs"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
