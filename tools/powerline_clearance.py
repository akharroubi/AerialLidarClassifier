"""Distances between conductors and what is around them (numpy and scipy).

The distance of a point is measured to the curve of the conductor, not to
the nearest point of the wire class: it is right also where the scanner
got few returns from the cable.

Coordinates are metres, heights up.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

STEP = 0.5                      # length of the straight pieces of a curve, for the search
# Assumed positions this far apart are looked at for the height above ground.
APART = 0.5
MOST_POSITIONS = 400
# A point this close to the curve may be a return from the cable itself that
# has another class.
OWN_RETURN = 0.25
AROUND_CABLE = 2.3              # points up to here decide what is a return from the cable
UNDER, BESIDE, ABOVE = 0, 1, 2
WHERE = ("under", "beside", "above")


def _workers(count) -> int:
    """Threads for a search of ``count`` points: starting them takes longer
    than a small search."""
    return -1 if count >= 20_000 else 1


class Tiles:
    """Points of a block sorted into square tiles: the ones in a box are
    found without looking at all of them."""

    def __init__(self, xyz, size=20.0):
        self.xyz, self.size = xyz, size
        ij = np.floor(xyz[:, :2] / size).astype(np.int64)
        self.first = ij.min(axis=0)
        self.count = ij.max(axis=0) - self.first + 1
        key = (ij[:, 0] - self.first[0]) * self.count[1] + (ij[:, 1] - self.first[1])
        self.order = np.argsort(key, kind="stable")
        self.key = key[self.order]

    def inside(self, low, high):
        """Numbers of the points in a box, in their order."""
        a = np.maximum(np.floor(low[:2] / self.size).astype(np.int64) - self.first, 0)
        b = np.minimum(np.floor(high[:2] / self.size).astype(np.int64) - self.first, self.count - 1)
        if (a > b).any():
            return np.empty(0, dtype=np.int64)
        rows = np.arange(a[0], b[0] + 1) * self.count[1]
        starts, ends = np.searchsorted(self.key, rows + a[1]), np.searchsorted(self.key, rows + b[1], "right")
        parts = [self.order[i:j] for i, j in zip(starts, ends) if j > i]
        if not parts:
            return np.empty(0, dtype=np.int64)
        index = np.concatenate(parts)
        p = self.xyz[index]
        return np.sort(index[np.all((p >= low) & (p <= high), axis=1)])


class Hung(NamedTuple):
    """Where a cable hangs from, along its axis (``first``, ``last``), and
    the stretch that is known of it. ``guessed``: one of the two places is an
    estimate, because the cloud ends before its support."""
    first: float
    last: float
    low: float
    high: float
    guessed: bool = False

    def bump(self, u):
        """The share of the extra sag at places ``u``: 1 in the middle of the
        span, 0 at its ends. Where the span may be shorter than estimated,
        the larger one of the two."""
        share = np.clip((u - self.first) / max(self.last - self.first, 1e-9), 0.0, 1.0)
        out = 4.0 * share * (1.0 - share)
        if self.guessed:
            share = np.clip((u - self.low) / max(self.high - self.low, 1e-9), 0.0, 1.0)
            out = np.maximum(out, 4.0 * share * (1.0 - share))
        return out


def hung(low, high):
    return Hung(low, high, low, high)


def attachments(line, low, high, held=(True, True)):
    """Where the cable hangs from, along its axis, when it is known from
    ``low`` to ``high``. ``held``: whether these two places are supports.
    Where one is not (the cloud ends there), the support is taken where the
    curve comes back to the height of the other end, at least a little
    beyond what is known."""
    if all(held):
        return low, high
    size, lowest = high - low, line.curve.lowest
    if not (low - size < lowest < high + size):
        lowest = high if held[0] else low if held[1] else 0.5 * (low + high)
    if held[0]:
        return low, min(max(2.0 * lowest - low, high + 0.05 * size), high + 2.0 * size)
    if held[1]:
        return max(min(2.0 * lowest - high, low - 0.05 * size), low - 2.0 * size), high
    half = 1.05 * max(high - lowest, lowest - low)
    return lowest - half, lowest + half


def positions(line, low, high, sag=0.0, swing=0.0, step=STEP, ends=None):
    """The places of a conductor, as paths (n, 3): as surveyed first, then
    every position between that and the largest extra sag (metres at
    mid-span) and swing (degrees, to both sides) assumed by the user.
    ``ends``: where the cable hangs from (None: at ``low`` and ``high``)."""
    count = max(int(math.ceil((high - low) / step)), 1)
    u = np.linspace(low, high, count + 1)
    v, z = line.curve.v(u), line.curve.z(u)
    ends = ends or hung(low, high)
    a, b = ends.first, ends.last
    share = np.clip((u - a) / (b - a), 0.0, 1.0)
    first, last = float(line.curve.z(a)), float(line.curve.z(b))
    chord = first + (last - first) * share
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
        path_z = z - extra * ends.bump(u)
        depth = np.maximum(chord - path_z, 0.0)
        for a in np.radians(np.linspace(-swing, swing, 2 * sides + 1)) if sides else (0.0,):
            if extra == 0.0 and a == 0.0:
                continue
            paths.append(line.world(u, v + math.sin(a) * depth, path_z + (1.0 - math.cos(a)) * depth))
    return paths


def widest(line, low, high, sag=0.0, swing=0.0, ends=None):
    """The farthest an assumed position goes to the side (metres)."""
    if swing <= 0:
        return 0.0
    return math.sin(math.radians(min(swing, 90.0))) * (max(line.sag(*(ends or hung(low, high))[:2]), 0.0) + sag)


def curves_of(conductors, drawn, sag=0.0, swing=0.0, ends=None):
    """What measures the distance to these conductors: to their curves as
    surveyed, or to all their positions up to an assumed sag and swing.
    ``ends``: per conductor, where it hangs from (None: at its drawn ends)."""
    if sag > 0 or swing > 0:
        return Swept(conductors, drawn, sag, swing, ends)
    return Lines(conductors, drawn)


class Lines:
    """The curves of the conductors, cut into short straight pieces."""

    def __init__(self, conductors, drawn):
        """``drawn``: (first, last) of each conductor along its axis."""
        starts, ends, owner, first_u, last_u = [], [], [], [], []
        for k, (line, (low, high)) in enumerate(zip(conductors, drawn)):
            u = np.linspace(low, high, max(int(math.ceil((high - low) / STEP)), 1) + 1)
            path = line.world(u)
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

    def box(self):
        return np.minimum(self.a.min(axis=0), self.b.min(axis=0)), np.maximum(self.a.max(axis=0), self.b.max(axis=0))

    def least(self, xyz, reach, k=8):
        """For each point: distances not larger than the true ones to the
        nearest conductors (inf beyond ``reach``), and which these are."""
        k = min(k, len(self.a))
        far, piece = self.tree.query(xyz, k=k, distance_upper_bound=reach + STEP, workers=_workers(len(xyz)))
        far, piece = far.reshape(len(xyz), k), piece.reshape(len(xyz), k)
        ok = np.isfinite(far)
        # A piece of a conductor is within half its length of its middle.
        return far - 0.5 * STEP, self.owner[np.where(ok, piece, 0)]

    def nearest(self, xyz, reach, k=8):
        """For each point: distance to the nearest conductor (inf beyond
        ``reach``), the conductor, the place along it and that place."""
        n = len(xyz)
        distance = np.full(n, np.inf)
        owner = np.full(n, -1, dtype=np.int64)
        u = np.full(n, np.nan)
        place = np.full((n, 3), np.nan)
        if self.tree is None or n == 0:
            return distance, owner, u, place
        # The nearest piece is among the pieces whose middles are nearest.
        k = min(k, len(self.a))
        far, index = self.tree.query(xyz, k=k, distance_upper_bound=reach + STEP, workers=_workers(len(xyz)))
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


class Swept:
    """The conductors with every position between the surveyed one and an
    assumed extra sag (metres at mid-span) and swing (degrees, to both
    sides). At each place along the span these positions fill a piece of a
    ring around the chord, and the distance to it is exact: an object that
    one of the positions would touch is at 0."""

    CHUNK = 50_000

    def __init__(self, conductors, drawn, sag, swing, ends=None):
        self.sag, self.angle = float(sag), math.radians(min(float(swing), 90.0))
        self.lines, self.limits = list(conductors), [tuple(map(float, d)) for d in drawn]
        self.ends = [e or hung(*limit) for e, limit in zip(ends or [None] * len(self.lines), self.limits)]
        lows, highs = [], []
        for line, (low, high), end in zip(self.lines, self.limits, self.ends):
            path = line.world(np.linspace(low, high, max(int((high - low) / 2.0), 8) + 1))
            aside = widest(line, low, high, sag, swing, end)
            lows.append(path.min(axis=0) - [aside, aside, self.sag])
            top = max(float(line.curve.z(end.first)), float(line.curve.z(end.last)), path[:, 2].max())
            highs.append(np.append(path[:, :2].max(axis=0) + aside, top))
        self.lows, self.highs = np.array(lows).reshape(-1, 3), np.array(highs).reshape(-1, 3)

    def __len__(self):
        return len(self.lines)

    def box(self):
        return self.lows.min(axis=0), self.highs.max(axis=0)

    def _ring(self, k, u, v, z):
        """(distance across the span, v and z of the nearest position) at the
        places ``u`` of conductor k."""
        curve, ends = self.lines[k].curve, self.ends[k]
        low, high = ends.first, ends.last
        first, last = float(curve.z(low)), float(curve.z(high))
        share = np.clip((u - low) / max(high - low, 1e-9), 0.0, 1.0)
        chord = first + (last - first) * share
        middle = curve.v(u)
        inner = np.maximum(chord - curve.z(u), 0.0)
        outer = inner + self.sag * ends.bump(u)
        side, down = v - middle, chord - z
        angle = np.clip(np.arctan2(side, down), -self.angle, self.angle)
        sin, cos = np.sin(angle), np.cos(angle)
        # Along the ray at this angle (the nearest side of the ring when the
        # point is beyond it), at the nearest depth between the two.
        depth = np.clip(side * sin + down * cos, inner, outer)
        near_v, near_z = middle + sin * depth, chord - cos * depth
        return np.hypot(v - near_v, z - near_z), near_v, near_z

    def _one(self, k, xyz, reach, steps=14):
        """Distance, place along and place of the nearest position of
        conductor k. ``steps``: of the search along the cable; each takes 0.6
        of what is left (the distance is right to its square)."""
        low, high = self.limits[k]
        distance = np.full(len(xyz), np.inf)
        along = np.full(len(xyz), np.nan)
        place = np.full((len(xyz), 3), np.nan)
        rows = np.flatnonzero(np.all((xyz >= self.lows[k] - reach) & (xyz <= self.highs[k] + reach), axis=1))
        if len(rows) == 0:
            return distance, along, place
        pu, pv, pz = self.lines[k].local(xyz[rows])

        def far(u):
            return np.hypot(pu - u, self._ring(k, u, pv, pz)[0])

        # The nearest place is not farther along than the distance straight across.
        centre = np.clip(pu, low, high)
        across = np.minimum(far(centre), reach + np.abs(centre - pu)) + 1e-9
        best, value = centre, far(centre)
        for step in (-1.0, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1.0):
            u = np.clip(centre + step * across, low, high)
            now = far(u)
            better = now < value
            best, value = np.where(better, u, best), np.where(better, now, value)
        a = np.clip(best - 0.25 * across, low, high)
        b = np.clip(best + 0.25 * across, low, high)
        ratio = 0.5 * (math.sqrt(5.0) - 1.0)
        c, d = b - ratio * (b - a), a + ratio * (b - a)
        fc, fd = far(c), far(d)
        for _ in range(steps):
            left = fc < fd
            a, b = np.where(left, a, c), np.where(left, d, b)
            c, d = b - ratio * (b - a), a + ratio * (b - a)
            fc, fd = far(c), far(d)
        middle = 0.5 * (a + b)
        now = far(middle)
        best, value = np.where(now < value, middle, best), np.minimum(now, value)
        near = value <= reach
        rows, best = rows[near], best[near]
        _across, v, z = self._ring(k, best, pv[near], pz[near])
        distance[rows], along[rows] = value[near], best
        place[rows] = self.lines[k].world(best, v, z)
        return distance, along, place

    def _in_parts(self, work, count):
        """``work(numbers of points)`` for blocks of points, side by side."""
        parts = [np.arange(start, min(start + self.CHUNK, count)) for start in range(0, count, self.CHUNK)]
        if len(parts) < 2:
            return [work(part) for part in parts]
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            return list(pool.map(work, parts))

    def least(self, xyz, reach):
        def work(part):
            # (A search this short is right to a few millimetres.)
            return np.column_stack([self._one(k, xyz[part], reach, 7)[0] - 0.01 for k in range(len(self))])

        parts = self._in_parts(work, len(xyz))
        table = np.vstack(parts) if parts else np.empty((0, len(self)))
        return table, np.broadcast_to(np.arange(len(self)), table.shape)

    def nearest(self, xyz, reach):
        def work(part):
            n = len(part)
            distance, owner = np.full(n, np.inf), np.full(n, -1, dtype=np.int64)
            u, place = np.full(n, np.nan), np.full((n, 3), np.nan)
            for k in range(len(self)):
                found, along, at = self._one(k, xyz[part], reach)
                closer = found < distance
                distance[closer], owner[closer], u[closer], place[closer] = found[closer], k, along[closer], at[closer]
            return distance, owner, u, place

        parts = self._in_parts(work, len(xyz))
        if not parts:
            return np.empty(0), np.empty(0, np.int64), np.empty(0), np.empty((0, 3))
        return tuple(np.concatenate(values) for values in zip(*parts))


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
        far, owners = self.lines.least(middle, self.reach + self.half)
        ok = np.isfinite(far)
        least = np.where(ok, far, np.inf).min(axis=1) - self.half
        table = np.full((len(limits), int(owners.max(initial=0)) + 1), np.inf)
        for (owner, number), value in best.items():
            if owner < table.shape[1]:
                table[number, owner] = value
        some = ok.any(axis=1)
        need = np.zeros(len(xyz), dtype=bool)
        for number, limit in enumerate(limits):
            own = kind == number
            if own.any():
                found = np.where(ok, table[number][owners], -np.inf).max(axis=1)
                bound = np.maximum(found, limit)
                need[own] = ((least < bound) & some)[inverse[own]]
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


def returns_of_the_cable(xyz, distance, kind, dense=40, alone=()):
    """The points on a cable that belong to it, whatever their class: no
    object of their kind stands around them. A branch that touches the cable
    has points beside it as well: at least five within 0.8 m, or three within
    2 m in a sparse cloud. Where ``dense`` points of the kind lie within 3 m
    and hardly one within 0.8 m, there is a gap between the tree and the
    cable: the point on the cable is not of the tree. Of the kinds in
    ``alone`` one point beside the cable within 2 m is enough for an object:
    a post is thin."""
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
        near, wide, around = (tree.query_ball_point(xyz[mine], radius, return_length=True) for radius in (0.8, 2.0, 3.0))
        own[mine[wide == 0 if value in alone else (near < 5) & ((wide < 3) | (around >= dense))]] = True
    return own


def few_per_cell(xyz, kind, cell=0.25, most=5):
    """Numbers of at most ``most`` points per small cell and kind: enough to
    count the neighbours of a point up to that number."""
    key = np.column_stack([kind, np.floor(xyz / cell).astype(np.int64)])
    order = np.lexsort(key.T)
    key = key[order]
    new = np.append(True, (key[1:] != key[:-1]).any(axis=1))
    first = np.flatnonzero(new)
    rank = np.arange(len(key)) - first[np.cumsum(new) - 1]
    return np.sort(order[rank < most])


class Beside:
    """What lies within AROUND_CABLE of a cable as surveyed: every point on
    it, and a few of the others per small cell."""

    def __init__(self, most=1_000_000):
        self.most, self.parts, self.held = most, [], 0

    def add(self, xyz, distance, kind, number):
        self.parts.append((xyz, distance, kind, number))
        self.held += len(xyz)
        if self.held > 2 * self.most:
            self.finish()

    def finish(self):
        """(xyz, distance, kind, number) of the points kept."""
        if not self.parts:
            return np.empty((0, 3)), np.empty(0), np.empty(0, np.int64), np.empty(0, np.int64)
        joined = [np.concatenate([part[i] for part in self.parts]) for i in range(4)]
        on = joined[1] < OWN_RETURN
        beside = np.flatnonzero(~on)
        keep = np.sort(np.concatenate([np.flatnonzero(on), beside[few_per_cell(joined[0][beside], joined[2][beside])]]))
        self.parts = [tuple(value[keep] for value in joined)]
        self.held = len(keep)
        return self.parts[0]


class Close:
    """The points closer than the distances of the user, as one entry per
    cell of half a metre, span and kind of object: its closest point as it
    is, the number of points, the highest of them, and the stretch along the
    span. In dense vegetation that is a small share of the points.
    ``longest``: as for places(), so that a cell is never in two of them."""

    CELL = 0.5
    NAMES = ("xyz", "distance", "owner", "u", "place", "group", "kind", "count", "top", "first", "last")

    def __init__(self, longest=20.0, most=500_000):
        self.longest, self.most, self.parts, self.held = longest, most, [], 0

    def add(self, group, kind, xyz, distance, owner, u, place, station):
        if len(xyz) == 0:
            return
        self._keep(self._joined([dict(
            xyz=xyz, distance=distance, owner=owner, u=u, place=place, group=np.full(len(xyz), group, dtype=np.int64),
            kind=kind, count=np.ones(len(xyz), np.int64), top=xyz, first=station, last=station)]))

    def _keep(self, entries):
        self.parts.append(entries)
        self.held += len(entries["distance"])
        if self.held > 2 * self.most:
            joined = self.finish()
            self.parts, self.held = [joined], len(joined["distance"])

    def _joined(self, parts):
        whole = {name: np.concatenate([part[name] for part in parts]) for name in self.NAMES}
        cell = np.floor(whole["xyz"] / self.CELL).astype(np.int64)
        stretch = np.floor(whole["first"] / self.longest).astype(np.int64) if self.longest > 0 else np.zeros(len(cell), np.int64)
        key = np.column_stack([cell, stretch, whole["kind"], whole["group"]])
        order = np.lexsort((whole["distance"], *key.T))
        new = np.append(True, (key[order][1:] != key[order][:-1]).any(axis=1))
        first = np.flatnonzero(new)
        out = {name: whole[name][order[first]] for name in ("xyz", "distance", "owner", "u", "place", "group", "kind")}
        out["count"] = np.add.reduceat(whole["count"][order], first)
        out["first"] = np.minimum.reduceat(whole["first"][order], first)
        out["last"] = np.maximum.reduceat(whole["last"][order], first)
        highest = np.lexsort((-whole["top"][:, 2], *key.T))
        out["top"] = whole["top"][highest[first]]
        return out

    def finish(self):
        if not self.parts:
            return {name: np.empty((0, 3) if name in ("xyz", "place", "top") else 0,
                                   dtype=np.int64 if name in ("owner", "group", "kind", "count") else np.float64)
                    for name in self.NAMES}
        return self.parts[0] if len(self.parts) == 1 else self._joined(self.parts)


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
    """Height of the ground: the mean of the ground points of each cell, at
    their mean place, or of the nearest cell that has some."""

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
            inverse = inverse.ravel()
            self.parts.append((key, np.column_stack([np.bincount(inverse, weights=xyz[:, i]) for i in range(3)]), count))
            return
        count = np.bincount(number, minlength=size)
        some = np.flatnonzero(count)
        total = np.column_stack([np.bincount(number, weights=xyz[:, i], minlength=size)[some] for i in range(3)])
        self.parts.append((key_of(some), total, count[some]))

    def finish(self):
        if not self.parts:
            return self
        key = np.concatenate([p[0] for p in self.parts])
        total = np.vstack([p[1] for p in self.parts])
        count = np.concatenate([p[2] for p in self.parts])
        key, inverse = np.unique(key, return_inverse=True)
        inverse = inverse.ravel()
        points = np.bincount(inverse, weights=count)
        x, y, self.height = (np.bincount(inverse, weights=total[:, i]) / points for i in range(3))
        self.places = np.column_stack([x, y])
        self.tree = cKDTree(self.places)
        self.parts = []
        return self

    def at(self, x, y, farthest=6.0, careful=0):
        """Height at plan places; nan where no ground was seen within
        ``farthest`` metres (the middle of the points of a cell). The four nearest cells
        are weighted, and the slope of the ground around is followed from them
        to the place. A bank may end in between: more than a metre from the
        cells, ``careful`` 1 takes the higher of the two (for the height of a
        cable), -1 the lower one (for the height of a tree)."""
        out = np.full(len(x), np.nan)
        if self.tree is None or len(x) == 0:
            return out
        xy = np.column_stack([x, y])
        k = min(4, len(self.places))
        distance, index = self.tree.query(xy, k=k, distance_upper_bound=farthest, workers=_workers(len(xy)))
        if k == 1:
            distance, index = distance[:, None], index[:, None]
        ok = np.isfinite(distance)
        weight = np.where(ok, 1.0 / (np.where(ok, distance, 1.0) + 0.05) ** 2, 0.0)
        # Cells much farther than the nearest one say little about this place.
        weight = np.where(distance <= distance[:, :1] + 1.5 * self.cell, weight, 0.0)
        index = np.where(ok, index, 0)
        some = ok[:, 0]
        total = np.where(some, weight.sum(1), 1.0)
        out[some] = ((weight * self.height[index]).sum(1) / total)[some]
        aside = np.flatnonzero(some & (distance[:, 0] > 0.3 * self.cell) & (distance[:, 0] <= 6.0))
        for start in range(0, len(aside), 200_000):
            rows = aside[start:start + 200_000]
            centre = (weight[rows][..., None] * self.places[index[rows]]).sum(1) / total[rows][:, None]
            rise = ((xy[rows] - centre) * self._slope(xy[rows])).sum(1)
            if careful:
                beyond = distance[rows, 0] > self.cell
                rise = np.where(beyond, np.maximum(rise, 0.0) if careful > 0 else np.minimum(rise, 0.0), rise)
            out[rows] += rise
        return out

    def seen(self, x, y, within):
        """Whether ground was seen this close to plan places."""
        if self.tree is None or len(x) == 0:
            return np.zeros(len(x), dtype=bool)
        return np.isfinite(self.tree.query(np.column_stack([x, y]), distance_upper_bound=within,
                                           workers=_workers(len(x)))[0])

    def _slope(self, xy, around=8.0, most=1.2):
        """Rise of the ground by x and y near plan places, from the cells
        within ``around`` metres; 0 across a direction they do not show."""
        k = min(24, len(self.places))
        distance, index = self.tree.query(xy, k=k, distance_upper_bound=around, workers=_workers(len(xy)))
        distance, index = distance.reshape(len(xy), k), index.reshape(len(xy), k)
        ok = np.isfinite(distance)
        count = np.maximum(ok.sum(1), 1)
        index = np.where(ok, index, 0)
        p, h = self.places[index] * ok[..., None], self.height[index] * ok
        d = (p - (p.sum(1) / count[:, None])[:, None, :]) * ok[..., None]
        z = (h - (h.sum(1) / count)[:, None]) * ok
        spread = np.einsum("nki,nkj->nij", d, d) / count[:, None, None]
        rise = np.einsum("nki,nk->ni", d, z) / count[:, None]
        value, vector = np.linalg.eigh(spread)
        # Cells in one row say nothing about the ground beside the row.
        inverse = np.where(value > (0.6 * self.cell) ** 2, 1.0 / np.maximum(value, 1e-9), 0.0)
        slope = np.einsum("nij,nj,nkj,nk->ni", vector, inverse, vector, rise)
        size = np.linalg.norm(slope, axis=1)
        return slope * np.minimum(1.0, most / np.maximum(size, 1e-9))[:, None]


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

    def near(self, xyz, distance):
        """Which places have a cell with points within ``distance``."""
        if self.tree is None:
            return np.zeros(len(xyz), dtype=bool)
        return self.tree.query(xyz[:, :2], distance_upper_bound=distance + 0.7 * self.cell)[0] < np.inf


class InTheAir:
    """Long thin rows of building points high above everything else that was
    seen there: conductors that a classifier took for a building look like
    that. Kept: the lowest and the highest building point per square metre,
    and the lowest point of anything else per cell of two metres, in tiles of
    a grid that are made where there are points."""

    SIDE = 256                     # metres
    FREE, STANDS = 4.0, 1.5        # so much is free below the lowest building point of a cell; less than that: it stands
    ROW, GAP = 30.0, 6.5           # a row is this long, and its cells are this close
    AREA, WIDE = 100, 11           # so many cells of a square of 11 m: a canopy or a wide bridge, no row
    BESIDE, LEVEL = 3.2, 0.8       # a cell of a cable has two others this close, at the same height; stray points do not
    EDGE = 12                      # metres of the tiles around that decide about a cell

    def __init__(self):
        self.built, self.tops, self.other = {}, {}, {}

    def add(self, xyz, which):
        """``which``: 0 for points of buildings, 1 for those that show what lies below, -1 for the others."""
        for value, tiles, cell, sign in ((0, self.built, 1, 1), (0, self.tops, 1, -1), (1, self.other, 2, 1)):
            mine = np.flatnonzero(which == value)
            if len(mine) == 0:
                continue
            side = self.SIDE // cell
            x, y = (np.floor(xyz[mine, i] / cell).astype(np.int64) for i in (0, 1))
            tile_x, tile_y = x // side, y // side
            place, z = (x - tile_x * side) * side + y - tile_y * side, (sign * xyz[mine, 2]).astype(np.float32)
            first_x, first_y, wide = int(tile_x.min()), int(tile_y.min()), int(np.ptp(tile_y)) + 1
            number = (tile_x - first_x) * wide + tile_y - first_y
            # (Small whole numbers are sorted much faster.)
            order = np.argsort(number.astype(np.uint16) if number.max() < 2 ** 16 else number, kind="stable")
            cuts = np.flatnonzero(np.diff(number[order], prepend=-1, append=-1))
            for low, high in zip(cuts[:-1], cuts[1:]):
                here = order[low:high]
                one = divmod(int(number[here[0]]), wide)
                tile = tiles.setdefault((one[0] + first_x, one[1] + first_y), np.full(side * side, np.inf, dtype=np.float32))
                np.minimum.at(tile, place[here], z[here])

    def _with_edge(self, tiles, x, y, cell):
        """A tile with the cells around it."""
        side, edge = self.SIDE // cell, self.EDGE // cell
        out = np.full((3 * side, 3 * side), np.inf, dtype=np.float32)
        for i in range(3):
            for j in range(3):
                tile = tiles.get((x + i - 1, y + j - 1))
                if tile is not None:
                    out[i * side:(i + 1) * side, j * side:(j + 1) * side] = tile.reshape(side, side)
        return out[side - edge:2 * side + edge, side - edge:2 * side + edge]

    @staticmethod
    def _around(mask, wide):
        """How many cells are marked in the square of ``wide`` cells around each cell."""
        half = wide // 2
        total = np.pad(mask.astype(np.int32), (half + 1, half)).cumsum(axis=0).cumsum(axis=1)
        return total[wide:, wide:] - total[:-wide, wide:] - total[wide:, :-wide] + total[:-wide, :-wide]

    def cells(self, progress=None, cancelled=None):
        """x, y and height of the building points that hang in the air, away
        from real buildings: the lowest of each square metre, and the highest
        when it is another one (a cable above a cable)."""
        found, inner = [np.empty((0, 3))], slice(self.EDGE, -self.EDGE)
        for n, (x, y) in enumerate(sorted(self.built)):
            if cancelled is not None and cancelled():
                raise RuntimeError("Cancelled")
            if progress is not None:
                progress(n / len(self.built))
            low = self._with_edge(self.built, x, y, 1)
            other = self._with_edge(self.other, x, y, 2).repeat(2, axis=0).repeat(2, axis=1)
            built = np.isfinite(low)
            above = np.where(built, low, 0.0) - other
            free = built & (above >= self.FREE)
            # A building stands on the ground, or hides what lies below it: such cells are together, also in a wall
            # that is one cell wide, and those at its edge belong to it. (A cable can pass 2 m above a tree.)
            hides = built & ~np.isfinite(other)
            stands = built & ~hides & (above < self.STANDS)
            solid = (stands & (self._around(stands, 3) >= 3)) | (hides & (self._around(stands | hides, 3) >= 4))
            area = self._around(free, self.WIDE) >= self.AREA
            row = free & (self._around(solid, 7) == 0) & (self._around(area, self.WIDE + 2) == 0)
            i, j = np.nonzero(row[inner, inner])
            if len(i):
                low = low[inner, inner][i, j]
                high = -self.tops[(x, y)].reshape(self.SIDE, self.SIDE)[i, j]
                place = np.column_stack([x * self.SIDE + i + 0.5, y * self.SIDE + j + 0.5])
                found += [np.column_stack([place, low]), np.column_stack([place, high])[high - low > 1.0]]
        return np.vstack(found)

    @classmethod
    def rows(cls, cells):
        """(the cells that make up long rows, the number of their row, the length of each row)."""
        if len(cells):
            place = cells * [1.0, 1.0, cls.BESIDE / cls.LEVEL]
            cells = cells[cKDTree(place).query_ball_point(place, cls.BESIDE, return_length=True) > 2]
        if len(cells) == 0:
            return np.empty((0, 3)), np.empty(0, np.int64), np.empty(0)
        row = cls._joined(cells[:, :2])
        number = int(row.max()) + 1
        low, high = np.full((number, 2), np.inf), np.full((number, 2), -np.inf)
        np.minimum.at(low, row, cells[:, :2])
        np.maximum.at(high, row, cells[:, :2])
        length = np.hypot(*(high - low).T) + 1.0
        long = length >= cls.ROW
        keep = long[row]
        return cells[keep], (np.cumsum(long) - 1)[row[keep]], length[long]

    @classmethod
    def _joined(cls, xy):
        """Number of the row of each place: those closer than GAP are in one."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        coarse, inverse = np.unique(np.floor(xy / 2.0).astype(np.int64), axis=0, return_inverse=True)
        pairs = cKDTree(2.0 * coarse).query_pairs(cls.GAP, output_type="ndarray")
        graph = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), shape=(len(coarse),) * 2)
        return connected_components(graph, directed=False)[1][inverse.ravel()]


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


class Treetops:
    """The highest points of the vegetation as treetops, each with its foot
    on the ground below it. Where no ground was seen, as in dense forest, the
    foot is taken from the ground beside it, up to ``farther`` metres away,
    and the entry says so."""

    def __init__(self, tops, ground, least=3.0, farther=30.0):
        order = np.argsort(tops[:, 0]) if len(tops) else np.empty(0, np.int64)
        tops = np.asarray(tops, dtype=np.float64).reshape(-1, 3)[order]
        foot = ground.at(tops[:, 0], tops[:, 1], careful=-1)
        unseen = ~np.isfinite(foot)
        if unseen.any():
            foot[unseen] = ground.at(tops[unseen, 0], tops[unseen, 1], farther)
        # Below the tree itself the ground was seen, or was it taken from beside it?
        guessed = ~ground.seen(tops[:, 0], tops[:, 1], 2.0)
        known = np.isfinite(foot)
        self.unknown = tops[~known]
        ok = known & (np.where(known, tops[:, 2] - foot, 0.0) >= least)
        self.tops, self.foot, self.guessed = tops[ok], foot[ok], guessed[ok]

    @staticmethod
    def _around(tops, lines, reach):
        """Numbers of the tops in the box around the conductors."""
        low, high = lines.box()
        first, last = np.searchsorted(tops[:, 0], [low[0] - reach, high[0] + reach])
        y = tops[first:last, 1]
        return first + np.flatnonzero((y >= low[1] - reach) & (y <= high[1] + reach))

    def reaching(self, lines, reach, margin, apart=3.0):
        """The trees tall enough to reach a conductor if they fell: a tree of
        height h whose foot is at the distance d from the conductor (in
        space) reaches it when h + margin >= d, that is a tree turning about
        its foot. One entry per top that is the highest within ``apart``."""
        if not len(lines) or not len(self.tops):
            return []
        index = self._around(self.tops, lines, reach)
        if len(index) == 0:
            return []
        tops, foot = self.tops[index], self.foot[index]
        height = tops[:, 2] - foot
        distance, owner, u, _ = lines.nearest(np.column_stack([tops[:, :2], foot]), reach)
        hit = np.flatnonzero(height + margin >= distance)
        return [{"xyz": tops[i], "height": float(height[i]), "foot": float(distance[i]),
                 "over": float(height[i] + margin - distance[i]), "conductor": int(owner[i]),
                 "u": float(u[i]), "guessed": bool(self.guessed[index[i]])} for i in hit[_apart(tops[hit], apart)]]

    def lost(self, lines, reach):
        """Numbers of the tops near the conductors whose height is not known."""
        if not len(lines) or not len(self.unknown):
            return np.empty(0, dtype=np.int64)
        index = self._around(self.unknown, lines, reach)
        return index[np.isfinite(lines.nearest(self.unknown[index], reach)[0])] if len(index) else index


def _apart(tops, apart):
    """Numbers of the points that are the highest within ``apart`` metres."""
    if len(tops) == 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(-tops[:, 2])
    tree = cKDTree(tops[order, :2])
    kept, taken = [], np.zeros(len(order), bool)
    for i in range(len(order)):
        if taken[i]:
            continue
        taken[tree.query_ball_point(tops[order[i], :2], apart)] = True
        kept.append(order[i])
    return np.array(kept, dtype=np.int64)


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
