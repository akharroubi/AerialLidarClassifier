"""Distances between conductors and what is around them (numpy and scipy).

The distance of a point is measured to the curve of the conductor, not to
the nearest point of the wire class: it is right also where the scanner
got few returns from the cable.

Coordinates are metres, heights up.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

STEP = 0.5                      # length of the straight pieces of a curve, for the search
# Assumed positions of a conductor are this far apart at most: an object
# between two of them is at most half of it closer than reported.
APART = 0.5
MOST_POSITIONS = 400
# A point this close to the curve may be a return from the cable itself that
# has another class.
OWN_RETURN = 0.25
UNDER, BESIDE, ABOVE = 0, 1, 2
WHERE = ("under", "beside", "above")


def positions(line, low, high, sag=0.0, swing=0.0, step=STEP):
    """The places of a conductor, as paths (n, 3): as surveyed first, then
    every position between that and the largest extra sag (metres at
    mid-span) and swing (degrees, to both sides) assumed by the user."""
    count = max(int(math.ceil((high - low) / step)), 1)
    u = np.linspace(low, high, count + 1)
    v, z = line.curve.v(u), line.curve.z(u)
    share = np.linspace(0.0, 1.0, count + 1)
    chord = z[0] + (z[-1] - z[0]) * share
    paths = [line.world(u)]
    if sag <= 0 and swing <= 0:
        return paths
    deepest = float(np.max(chord - z)) + sag
    apart = APART
    while True:
        lower = np.linspace(0.0, sag, max(int(math.ceil(sag / apart)), 1) + 1) if sag > 0 else np.zeros(1)
        sides = max(int(math.ceil(math.radians(swing) * deepest / apart)), 1) if swing > 0 else 0
        if len(lower) * (2 * sides + 1) <= MOST_POSITIONS:
            break
        apart *= 1.25
    for extra in lower:
        path_z = z - 4.0 * extra * share * (1.0 - share)
        depth = np.maximum(chord - path_z, 0.0)
        for a in np.radians(np.linspace(-swing, swing, 2 * sides + 1)) if sides else (0.0,):
            if extra == 0.0 and a == 0.0:
                continue
            paths.append(line.world(u, v + math.sin(a) * depth, path_z + (1.0 - math.cos(a)) * depth))
    return paths


class Lines:
    """The curves of the conductors, cut into short straight pieces."""

    def __init__(self, conductors, drawn, sag=0.0, swing=0.0):
        """``drawn``: (first, last) of each conductor along its axis. With
        ``sag`` and ``swing`` (see ``positions``) the distance is the smallest
        over the surveyed and the assumed positions."""
        starts, ends, owner, first_u, last_u = [], [], [], [], []
        self.assumed = sag > 0 or swing > 0
        self.step = 2 * STEP if self.assumed else STEP
        for k, (line, (low, high)) in enumerate(zip(conductors, drawn)):
            for path in positions(line, low, high, sag, swing, self.step):
                u = np.linspace(low, high, len(path))
                starts.append(path[:-1])
                ends.append(path[1:])
                owner.append(np.full(len(path) - 1, k))
                first_u.append(u[:-1])
                last_u.append(u[1:])
        if starts:
            self.a, self.b = np.vstack(starts), np.vstack(ends)
            self.owner = np.concatenate(owner)
            self.u0, self.u1 = np.concatenate(first_u), np.concatenate(last_u)
            self.tree = cKDTree(0.5 * (self.a + self.b))
        else:
            self.a = self.b = np.empty((0, 3))
            self.owner = np.empty(0, np.int64)
            self.tree = None

    def __len__(self):
        return len(self.a)

    def nearest(self, xyz, reach, k=None):
        """For each point: distance to the nearest conductor (inf beyond
        ``reach``), the conductor, the place along it and that place."""
        n = len(xyz)
        distance = np.full(n, np.inf)
        owner = np.full(n, -1, dtype=np.int64)
        u = np.full(n, np.nan)
        place = np.full((n, 3), np.nan)
        if self.tree is None or n == 0:
            return distance, owner, u, place
        # The nearest piece is among the pieces whose middles are nearest; more
        # of them are looked at where positions lie side by side.
        k = min(k or (24 if self.assumed else 8), len(self.a))
        far, index = self.tree.query(xyz, k=k, distance_upper_bound=reach + self.step, workers=-1)
        if k == 1:
            far, index = far[:, None], index[:, None]
        rows = np.flatnonzero(np.isfinite(far[:, 0]))
        if len(rows) == 0:
            return distance, owner, u, place
        far, index = far[rows], index[rows]
        ok = np.isfinite(far)
        index = np.where(ok, index, 0)
        a, d = self.a[index], self.b[index] - self.a[index]
        rel = xyz[rows][:, None, :] - a
        t = np.clip((rel * d).sum(2) / np.maximum((d * d).sum(2), 1e-12), 0.0, 1.0)
        square = ((rel - t[..., None] * d) ** 2).sum(2)
        square[~ok] = np.inf
        best = np.argmin(square, axis=1)
        line = np.arange(len(rows))
        found = np.sqrt(square[line, best])
        near = found <= reach
        rows, line, best = rows[near], line[near], best[near]
        piece, t = index[line, best], t[line, best]
        distance[rows] = found[near]
        owner[rows] = self.owner[piece]
        u[rows] = self.u0[piece] + t * (self.u1[piece] - self.u0[piece])
        place[rows] = self.a[piece] + t[:, None] * (self.b[piece] - self.a[piece])
        return distance, owner, u, place


class Shortcut:
    """Says which points need their exact distance.

    A point of a cell of half a metre is at most half its diagonal closer to
    a conductor than the middle of the cell. Points that cannot be closer
    than the distances asked for, nor closer than what was already found for
    the conductors near their cell, change nothing in the result. In a dense
    cloud that is nearly every leaf."""

    def __init__(self, lines, reach, cell=0.5):
        self.lines, self.reach, self.cell = lines, reach, cell
        self.half = 0.5 * math.sqrt(3.0) * cell

    def needed(self, xyz, kind, limits, best):
        """Mask of the points to measure. ``limits``: per kind, the distance
        under which every point counts. ``best``: see keep_closest."""
        index = np.floor(xyz / self.cell).astype(np.int64)
        index -= index.min(axis=0)
        size = index.max(axis=0) + 1
        key = (index[:, 0] * size[1] + index[:, 1]) * size[2] + index[:, 2]
        _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
        inverse = inverse.ravel()
        middle = (np.floor(xyz[first] / self.cell) + 0.5) * self.cell
        lines = self.lines
        k = min(24 if lines.assumed else 8, len(lines.a))
        far, piece = lines.tree.query(middle, k=k, distance_upper_bound=self.reach + self.half + lines.step,
                                      workers=-1)
        far, piece = far.reshape(len(middle), k), piece.reshape(len(middle), k)
        ok = np.isfinite(far)
        # A piece of a conductor is within half its length of its middle.
        least = far[:, 0] - 0.5 * lines.step - self.half
        table = np.full((len(limits), int(lines.owner.max()) + 1), np.inf)
        for (owner, number), value in best.items():
            table[number, owner] = value
        owners = lines.owner[np.where(ok, piece, 0)]
        need = np.zeros(len(xyz), dtype=bool)
        for number, limit in enumerate(limits):
            own = kind == number
            if own.any():
                found = np.where(ok, table[number][owners], -np.inf).max(axis=1)
                bound = np.maximum(found, limit)
                need[own] = (least < bound)[inverse[own]] & ok[:, 0][inverse[own]]
        return need


def keep_closest(best, owner, kind, distance, least):
    """Update {(conductor, kind): smallest distance} with points at ``least`` or more."""
    use = distance >= least
    owner, kind, distance = owner[use], kind[use], distance[use]
    if len(owner) == 0:
        return
    number = owner * 16 + kind
    order = np.lexsort((distance, number))
    first = np.append(True, number[order][1:] != number[order][:-1])
    for i in order[first]:
        name = (int(owner[i]), int(kind[i]))
        best[name] = min(best.get(name, math.inf), float(distance[i]))


def returns_of_the_cable(xyz, distance, kind, around=((0.8, 5), (2.0, 3))):
    """The points on a cable that belong to it, whatever their class: no
    object of their kind stands around them. A branch that touches the cable
    has points beside it as well: at least five within 0.8 m, or three within
    2 m in a sparse cloud. In doubt the point is an object."""
    own = np.zeros(len(distance), dtype=bool)
    on = np.flatnonzero(distance < OWN_RETURN)
    if len(on) == 0:
        return own
    for value in np.unique(kind[on]):
        mine = on[kind[on] == value]
        beside = np.flatnonzero((distance >= OWN_RETURN) & (kind == value))
        if len(beside) == 0:
            own[mine] = True
            continue
        tree = cKDTree(xyz[beside])
        alone = np.ones(len(mine), dtype=bool)
        for radius, others in around:
            alone &= tree.query_ball_point(xyz[mine], radius, return_length=True) < others
        own[mine[alone]] = True
    return own


def split_distance(xyz, place):
    """Horizontal and vertical parts of the distance (positive: the
    conductor is higher), and where the point is: under, beside or above
    (under and above: within 45 degrees of the vertical)."""
    d = place - xyz
    horizontal = np.hypot(d[:, 0], d[:, 1])
    vertical = d[:, 2]
    where = np.full(len(xyz), BESIDE, dtype=np.int8)
    where[(vertical > 0) & (horizontal <= vertical)] = UNDER
    where[(vertical < 0) & (horizontal <= -vertical)] = ABOVE
    return horizontal, vertical, where


class Cells:
    """A value per square cell, gathered from many blocks of points: only
    the cells that hold a point take memory."""

    def __init__(self, cell):
        self.cell = cell
        self.parts = []

    def key(self, x, y):
        return (np.floor(x / self.cell).astype(np.int64) << 32) + (
            np.floor(y / self.cell).astype(np.int64) & 0xFFFFFFFF)

    MOST_CELLS = 40_000_000

    def numbered(self, x, y):
        """The cells of a block of points as small whole numbers, how many
        numbers there are, and what turns one back into its key: (None, ...)
        when the block spans too many cells for a table."""
        ix = np.floor(x / self.cell).astype(np.int64)
        iy = np.floor(y / self.cell).astype(np.int64)
        x0, y0 = int(ix.min()), int(iy.min())
        nx, ny = int(ix.max()) - x0 + 1, int(iy.max()) - y0 + 1
        if nx * ny > self.MOST_CELLS:
            return None, 0, None
        return ((ix - x0) * ny + (iy - y0), nx * ny,
                lambda n: ((n // ny + x0) << 32) + ((n % ny + y0) & 0xFFFFFFFF))

    def centres(self, key):
        x = (key >> 32).astype(np.float64)
        low = key & 0xFFFFFFFF
        y = np.where(low >= 2 ** 31, low - 2 ** 32, low).astype(np.float64)
        return np.column_stack([(x + 0.5) * self.cell, (y + 0.5) * self.cell])


class Ground(Cells):
    """Height of the ground: the mean of the ground points of each cell, or
    of the nearest cell that has some."""

    def __init__(self, cell=1.0):
        super().__init__(cell)
        self.tree = None

    def add(self, xyz):
        if len(xyz) == 0:
            return
        number, size, key_of = self.numbered(xyz[:, 0], xyz[:, 1])
        if number is None:
            key, inverse, count = np.unique(self.key(xyz[:, 0], xyz[:, 1]), return_inverse=True,
                                            return_counts=True)
            self.parts.append((key, np.bincount(inverse.ravel(), weights=xyz[:, 2]), count))
            return
        count = np.bincount(number, minlength=size)
        total = np.bincount(number, weights=xyz[:, 2], minlength=size)
        some = np.flatnonzero(count)
        self.parts.append((key_of(some), total[some], count[some]))

    def finish(self):
        if not self.parts:
            return self
        key = np.concatenate([p[0] for p in self.parts])
        total = np.concatenate([p[1] for p in self.parts])
        count = np.concatenate([p[2] for p in self.parts])
        key, inverse = np.unique(key, return_inverse=True)
        inverse = inverse.ravel()
        self.height = np.bincount(inverse, weights=total) / np.bincount(inverse, weights=count)
        self.places = self.centres(key)
        self.tree = cKDTree(self.places)
        self.parts = []
        return self

    def at(self, x, y, farthest=6.0):
        """Height at plan places; nan where no ground was seen within
        ``farthest`` metres (the middle of its cell). The four nearest cells
        are weighted, so that a slope is followed."""
        out = np.full(len(x), np.nan)
        if self.tree is None or len(x) == 0:
            return out
        k = min(4, len(self.places))
        distance, index = self.tree.query(np.column_stack([x, y]), k=k,
                                          distance_upper_bound=farthest, workers=-1)
        if k == 1:
            distance, index = distance[:, None], index[:, None]
        ok = np.isfinite(distance)
        weight = np.where(ok, 1.0 / (np.where(ok, distance, 1.0) + 0.05) ** 2, 0.0)
        # Cells much farther than the nearest one say little about this place.
        weight = np.where(distance <= distance[:, :1] + 1.5 * self.cell, weight, 0.0)
        height = self.height[np.where(ok, index, 0)]
        some = ok[:, 0]
        out[some] = (weight * height).sum(1)[some] / weight.sum(1)[some]
        return out


class Presence(Cells):
    """Where there are points at all."""

    def add(self, xyz):
        if len(xyz):
            self.parts.append(np.unique(self.key(xyz[:, 0], xyz[:, 1])))

    def finish(self):
        self.cells = np.unique(np.concatenate(self.parts)) if self.parts else np.empty(0, np.int64)
        self.parts = []
        self.tree = cKDTree(self.centres(self.cells)) if len(self.cells) else None
        return self

    def has(self, xyz):
        key = self.key(xyz[:, 0], xyz[:, 1])
        if len(self.cells) == 0:
            return np.zeros(len(key), dtype=bool)
        at = np.minimum(np.searchsorted(self.cells, key), len(self.cells) - 1)
        return self.cells[at] == key

    def near(self, place, distance):
        """Whether a cell with points lies within ``distance`` of a place."""
        return self.tree is not None and self.tree.query(np.asarray(place)[:2])[0] <= distance + 0.7 * self.cell


class Highest(Cells):
    """The highest point of each cell."""

    def __init__(self, cell=1.0):
        super().__init__(cell)

    @staticmethod
    def _top(key, xyz):
        order = np.lexsort((xyz[:, 2], key))
        last = np.append(key[order][1:] != key[order][:-1], True)
        return key[order][last], xyz[order][last]

    def add(self, xyz):
        if len(xyz) == 0:
            return
        number, size, key_of = self.numbered(xyz[:, 0], xyz[:, 1])
        if number is not None:
            top = np.full(size, -np.inf)
            np.maximum.at(top, number, xyz[:, 2])
            # Of the points at the height of their cell, one per cell.
            index = np.flatnonzero(xyz[:, 2] == top[number])
            number, first = np.unique(number[index], return_index=True)
            self.parts.append((key_of(number), xyz[index[first]]))
            return
        self.parts.append(self._top(self.key(xyz[:, 0], xyz[:, 1]), xyz))

    def finish(self):
        if not self.parts:
            return np.empty((0, 3))
        return self._top(np.concatenate([p[0] for p in self.parts]),
                         np.vstack([p[1] for p in self.parts]))[1]


class Sample:
    """One point per small cube, for the drawings of the review panel."""

    def __init__(self, cell=0.2, most=4_000_000):
        self.cell, self.most = cell, most
        self.xyz, self.code, self.held = [], [], 0

    def add(self, xyz, code):
        if len(xyz) == 0:
            return
        keep = self._first(xyz)
        self.xyz.append(xyz[keep].astype(np.float32))
        self.code.append(code[keep])
        self.held += len(keep)
        if self.held > 2 * self.most:
            self._shrink()

    def _first(self, xyz):
        index = np.floor(np.asarray(xyz, dtype=np.float64) / self.cell).astype(np.int64)
        key = ((index[:, 0] & 0x1FFFFF) << 42) + ((index[:, 1] & 0x1FFFFF) << 21) + (index[:, 2] & 0x1FFFFF)
        return np.unique(key, return_index=True)[1]

    def _shrink(self):
        xyz, code = np.vstack(self.xyz), np.concatenate(self.code)
        while True:
            keep = self._first(xyz)
            xyz, code = xyz[keep], code[keep]
            if len(xyz) <= self.most:
                break
            self.cell *= 1.25
        self.xyz, self.code, self.held = [xyz], [code], len(xyz)

    def finish(self):
        if not self.xyz:
            return np.empty((0, 3), np.float32), np.empty(0, np.uint8)
        self._shrink()
        return self.xyz[0], self.code[0]


def tree_tops(tops, ground, lines, reach, margin, least=3.0, apart=3.0):
    """Vegetation tall enough to reach a conductor if it fell.

    Each highest point of a cell is taken as a treetop whose foot is on the
    ground below it. A tree of height h whose foot is at the distance d from
    the conductor (in space) reaches it when h + margin >= d: that is a tree
    turning about its foot. Returns one entry per top that is the highest
    within ``apart`` metres."""
    if len(tops) == 0 or not len(lines):
        return []
    foot = ground.at(tops[:, 0], tops[:, 1])
    height = tops[:, 2] - foot
    ok = np.isfinite(height) & (height >= least)
    tops, foot, height = tops[ok], foot[ok], height[ok]
    if len(tops) == 0:
        return []
    base = np.column_stack([tops[:, :2], foot])
    distance, owner, u, _ = lines.nearest(base, reach)
    hit = np.flatnonzero(height + margin >= distance)
    if len(hit) == 0:
        return []
    order = hit[np.argsort(-tops[hit, 2])]
    tree = cKDTree(tops[order, :2])
    kept, taken = [], np.zeros(len(order), bool)
    for i in range(len(order)):
        if taken[i]:
            continue
        near = tree.query_ball_point(tops[order[i], :2], apart)
        taken[near] = True
        kept.append(order[i])
    return [{"xyz": tops[i], "height": float(height[i]), "foot": float(distance[i]),
             "over": float(height[i] + margin - distance[i]), "conductor": int(owner[i]),
             "u": float(u[i])} for i in kept]


def places(xyz, distance, span, along, kind, cell=0.5, link=1.5, longest=20.0):
    """Groups of the points closer than the user's distance: one group per
    span, kind of object and connected patch, at most ``longest`` metres
    along the line. Returns arrays of point indices."""
    if len(xyz) == 0:
        return []
    column = np.floor(xyz / cell).astype(np.int64)
    column -= column.min(axis=0)
    stretch = np.floor(along / longest).astype(np.int64) if longest > 0 else np.zeros(len(xyz), np.int64)
    stretch -= stretch.min()
    table = np.column_stack([span, kind, stretch, column])
    cells, inverse = np.unique(table, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    middle = (cells[:, 3:6] + 0.5) * cell
    # Another span, kind or stretch is far away in a fourth dimension.
    other = np.unique(cells[:, :3], axis=0, return_inverse=True)[1].ravel() * (10.0 * link)
    pairs = cKDTree(np.column_stack([middle, other])).query_pairs(link, output_type="ndarray")
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    graph = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(cells),) * 2)
    label = connected_components(graph, directed=False)[1][inverse]
    order = np.argsort(label, kind="stable")
    _, first = np.unique(label[order], return_index=True)
    groups = np.split(order, first[1:])
    return sorted(groups, key=lambda g: float(distance[g].min()))


def outline(xy, size=0.5):
    """Outline of a group of points: squares around them, joined and rounded."""
    import shapely
    from shapely.geometry import MultiPolygon, Polygon
    centre = (np.unique(np.floor(xy / size).astype(np.int64), axis=0) + 0.5) * size
    half = 0.5 * size
    squares = shapely.box(centre[:, 0] - half, centre[:, 1] - half, centre[:, 0] + half,
                          centre[:, 1] + half)
    shape = shapely.union_all(squares).buffer(1.5 * size).buffer(-1.2 * size).simplify(0.2 * size)
    if isinstance(shape, Polygon):
        shape = MultiPolygon([shape])
    return shape
