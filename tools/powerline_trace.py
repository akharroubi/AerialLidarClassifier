"""Conductors from the points of the wire class (numpy and scipy).

Wires first: no pole, tower or guide line is needed.

1. The direction of the cable at each point is the line through the point
   and one of its neighbours that holds the most neighbours. A cable that
   runs beside it does not pull that line, as it pulls a principal axis.
2. Points linked along their direction make strands.
3. A strand is cut into spans by the best piecewise fit: straight in plan
   and a parabola that sags in profile, with a cost for every cut. The cuts
   fall on the attachments, where the slope of the cable jumps.
4. A strand can hold several cables (a stack on low poles, a bundle): they
   are taken apart by curves that share its points. Two curves are two
   cables only when a real gap in the points separates them; the streak a
   scanner makes of one cable, up to 40 cm wide, has none.
5. Pieces of one cable are joined over a gap when one curve holds both.

Coordinates are metres, heights up.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

THIN = 0.12                     # cell of the thinned wire points
STEEPEST = 50.0                 # degrees; steeper is a jumper, a guy or an insulator
# (half thickness of a cable, how far to look along it) of each pass; every
# pass takes what the ones before left. The last is for sparse clouds.
PASSES = ((0.12, 3.0), (0.25, 3.0), (0.30, 10.0))
# A second line at least this far from the direction of the cable, with this
# share of its points: not a cable but a surface or a tree labelled as wire.
RIVAL_ANGLE, RIVAL, RIVAL_LENGTH = 30.0, 0.6, 0.7
GAP = 40.0                      # longest gap over which one cable is joined
JOIN = 0.12                     # and the scatter allowed when joining
MIN_LENGTH = 4.0
BLOCK_POINTS = 60_000          # points whose neighbours are looked for at once


def groups(count, pairs):
    """Labels of the connected groups of ``count`` items linked by ``pairs``."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if len(pairs) == 0:
        return np.arange(count)
    graph = coo_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])),
                       shape=(count, count))
    return connected_components(graph, directed=False)[1]


def cell_numbers(xyz, cell):
    index = np.floor((xyz - xyz.min(axis=0)) / cell).astype(np.int64)
    size = index.max(axis=0) + 1
    return (index[:, 0] * size[1] + index[:, 1]) * size[2] + index[:, 2]


def thin(xyz, cell):
    """The mean point of each cell, and the number of points it stands for."""
    _, inverse, count = np.unique(cell_numbers(xyz, cell), return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    mean = np.column_stack([np.bincount(inverse, weights=xyz[:, i]) / count for i in range(3)])
    return mean, count


def even(xyz, cell=0.5, most=6, seed=0):
    """At most ``most`` points per cell: a thick cable weighs no more than a thin one."""
    order = np.random.default_rng(seed).permutation(len(xyz))
    number = cell_numbers(xyz, cell)[order]
    by_cell = np.argsort(number, kind="stable")
    number = number[by_cell]
    rank = np.arange(len(number)) - np.searchsorted(number, number)
    return np.sort(order[by_cell[rank < most]])


def directions(p, reach, radius, near=0.6, candidates=20, most=96, chunk=8000, at=None, stop=None):
    """Direction of the cable at each point, the number of points on that
    line within ``reach``, the length of the line they cover, and how well
    the best line in another direction does against it: near 0 on a cable,
    near 1 on a roof, a wall or a tree, where every direction has points.
    ``at``: the numbers of the points to look at (None: all of them).
    ``stop()``: called often; it raises to end the work."""
    tree = cKDTree(p)
    here = p if at is None else p[at]
    n = len(here)
    axis = np.zeros((n, 3))
    votes = np.zeros(n, np.int32)
    spread = np.zeros(n)
    rival = np.zeros(n)
    most = min(most, len(p))
    if most < 2:
        return axis, votes, spread, rival
    for start in range(0, n, chunk):
        if stop is not None:
            stop()
        q = here[start:start + chunk]
        distance, index = tree.query(q, k=most, distance_upper_bound=reach, workers=-1)
        ok = np.isfinite(distance)
        rel = np.where(ok[..., None], p[np.where(ok, index, 0)] - q[:, None, :], 0.0)
        far = ok & (distance > near)
        count = far.sum(axis=1)
        order = np.argsort(~far, axis=1, kind="stable")
        pick = (np.linspace(0, 1, candidates)[None, :]
                * np.maximum(count - 1, 0)[:, None]).astype(np.int64)
        d = np.take_along_axis(rel, np.take_along_axis(order, pick, 1)[..., None], 1)
        d /= np.maximum(np.linalg.norm(d, axis=2), 1e-9)[..., None]
        along = np.matmul(rel, d.transpose(0, 2, 1))
        inside = ((rel ** 2).sum(axis=2)[..., None] - along ** 2 < radius ** 2) & ok[..., None]
        rows = np.arange(len(q))
        score = inside.sum(axis=1)
        best = np.argmax(score, axis=1)
        chosen = inside[rows, :, best]
        other = np.abs((d * d[rows, best][:, None, :]).sum(axis=2)) < np.cos(np.radians(RIVAL_ANGLE))
        # A stack of cables has points in other directions too, but not far:
        # a rival line is nearly as long as the best one. (The point itself
        # is on every line: it does not count.)
        length = (np.where(inside, along, -np.inf).max(axis=1)
                  - np.where(inside, along, np.inf).min(axis=1))
        other &= length > RIVAL_LENGTH * length[rows, best][:, None]
        rival[start:start + chunk] = (np.where(other, score - 1, 0).max(axis=1)
                                      / np.maximum(score[rows, best] - 1, 1))
        number = np.maximum(chosen.sum(axis=1), 1)
        mean = (chosen[..., None] * rel).sum(axis=1) / number[:, None]
        centred = np.where(chosen[..., None], rel - mean[:, None, :], 0.0)
        _, vectors = np.linalg.eigh(np.matmul(centred.transpose(0, 2, 1), centred))
        axis[start:start + chunk] = vectors[:, :, 2]
        votes[start:start + chunk] = np.where(count > 0, chosen.sum(axis=1), 0)
        t = np.where(chosen, along[rows, :, best], 0.0)
        spread[start:start + chunk] = np.where(count > 0, t.max(axis=1) - t.min(axis=1), 0.0)
    return axis, votes, spread, rival


def strands(p, axis, usable, reach, offset, angle=7.0):
    """A label per point: the points of one label are linked along their
    directions. -1 for the points that are not usable."""
    index = np.flatnonzero(usable)
    label = np.full(len(p), -1, dtype=np.int64)
    if len(index) < 2:
        return label
    q, a = p[index], axis[index]
    way = int(np.argmax(np.ptp(q, axis=0)))
    order = np.argsort(q[:, way], kind="stable")
    q, a = q[order], a[order]
    # Block by block along the survey: only the links are kept, not every
    # pair of neighbours.
    links = []
    for start in range(0, len(q), BLOCK_POINTS):
        last = np.searchsorted(q[:, way], q[min(start + BLOCK_POINTS, len(q)) - 1, way] + reach, "right")
        pairs = start + cKDTree(q[start:last]).query_pairs(reach, output_type="ndarray")
        pairs = pairs[pairs.min(axis=1) < start + BLOCK_POINTS]
        first, second = a[pairs[:, 0]], a[pairs[:, 1]]
        same = np.abs((first * second).sum(axis=1)) > np.cos(np.radians(angle))
        pairs, first, second = pairs[same], first[same], second[same]
        d = q[pairs[:, 1]] - q[pairs[:, 0]]
        square = (d ** 2).sum(axis=1)
        apart = np.maximum(square - (d * first).sum(axis=1) ** 2, square - (d * second).sum(axis=1) ** 2)
        allowed = offset * (1.0 + 0.25 * np.sqrt(square))
        links.append(pairs[apart < allowed ** 2].astype(np.int32))
    label[index[order]] = groups(len(index), np.vstack(links))
    return label


def cut(s, v, z, sigma, penalty=40.0, longest=1500.0, shortest=6.0):
    """The best cut of a strand into spans. ``s``, ``v``, ``z``: along, across
    and height of its bins, ``s`` growing. Returns (first, last + 1) ranges."""
    n = len(s)
    if n < 4:
        return [(0, n)]
    best = np.full(n + 1, np.inf)
    best[0] = 0.0
    back = np.zeros(n + 1, dtype=np.int64)
    start, until = 0, -np.inf
    for j in range(3, n + 1):
        if s[j - 1] > until:
            # The sums are taken from a place near by: seen from the middle of a line of
            # many kilometres, the sag of one span is lost in their rounding.
            start, until = int(np.searchsorted(s, s[j - 1] - longest)), s[j - 1] + longest
            part = slice(start, int(np.searchsorted(s, until, "right")))
            x, vs, zs = (s[part] - s[j - 1]) / longest, v[part], z[part]
            vs, zs = vs - vs.mean(), zs - zs.mean()
            table = np.column_stack([np.ones(len(x)), x, x ** 2, x ** 3, x ** 4, vs, vs * x, vs * vs,
                                     zs, zs * x, zs * x * x, zs * zs])
            table = np.vstack([np.zeros(table.shape[1]), np.cumsum(table, axis=0)]) / sigma ** 2
        i = np.arange(np.searchsorted(s, s[j - 1] - longest), j - 2)
        i = i[np.isfinite(best[i])]
        if len(i) == 0:
            continue
        s0, s1, s2, s3, s4, v0, v1, vv, z0, z1, z2, zz = (table[j - start] - table[i - start]).T
        det = s0 * s2 - s1 ** 2 + 1e-12
        cost_v = vv - (s2 * v0 ** 2 - 2 * s1 * v0 * v1 + s0 * v1 ** 2) / det
        line = zz - (s2 * z0 ** 2 - 2 * s1 * z0 * z1 + s0 * z1 ** 2) / det
        # The parabola by elimination: what x^2 explains beyond the line.
        c1 = (s1 * s3 - s2 * s2) / det
        c2 = (s1 * s2 - s0 * s3) / det
        pivot = s4 + c1 * s2 + c2 * s3
        extra = z2 + c1 * z0 + c2 * z1
        good = pivot > 1e-11 * (s4 + 1e-12)                      # (from about 10 m on)
        bend = np.where(good, extra / np.where(good, pivot, 1.0), 0.0)
        gain = np.where(good & (bend > 0), bend * extra, 0.0)    # a span does not bulge upwards
        total = (best[i] + np.maximum(cost_v, 0) + np.maximum(line - gain, 0) + penalty
                 + np.where(s[j - 1] - s[i] < shortest, penalty, 0.0))
        k = int(np.argmin(total))
        best[j], back[j] = total[k], i[k]
    if not np.isfinite(best[n]):
        return [(0, n)]
    ranges, j = [], n
    while j > 0:
        ranges.append((int(back[j]), j))
        j = int(back[j])
    return ranges[::-1]


class Piece:
    """A conductor with the points it was fitted to."""

    count = 0
    fit = None                    # set by the engine: core.conductor.fit_conductor

    def __init__(self, xyz, weight, conductor=None):
        self.xyz, self.weight = xyz, weight
        self.line = conductor if conductor is not None else Piece.fit(xyz, weight)
        Piece.count += 1
        self.number = Piece.count

    @property
    def curve(self):
        return self.line.curve

    @property
    def axis(self):
        return np.asarray(self.line.axis)

    @property
    def length(self):
        return self.line.length

    def ends(self):
        return self.line.ends()

    def some(self, most=150):
        n = len(self.xyz)
        return self.xyz if n <= most else self.xyz[np.linspace(0, n - 1, most).astype(np.int64)]


def piece(xyz, weight):
    made = Piece(xyz, weight)
    return made if made.line is not None else None


def _parabolas(base, rz, rv):
    q = np.linalg.lstsq(base, np.column_stack([rz, rv]), rcond=None)[0]
    return q[:, 0], q[:, 1]


def _take_curves(base, x, rv, rz, stations, radius, tries, sample, most, coverage, rng):
    """Curves one by one, each the parabola with the most points within ``radius``."""
    total = len(np.unique(stations))
    free = np.arange(len(x))
    models = []
    while len(free) >= 8 and len(models) < most:
        some = free if len(free) <= sample else rng.choice(free, sample, replace=False)
        order = some[np.argsort(x[some])]
        n = len(order)
        if np.ptp(x[order]) < 0.3:
            break
        third = max(n // 3, 1)
        trio = order[np.stack([rng.integers(0, third, tries),
                               rng.integers(third, max(2 * third, third + 1), tries),
                               rng.integers(2 * n // 3, n, tries)], axis=1)]
        matrix = base[trio]
        good = np.abs(np.linalg.det(matrix)) > 0.05
        trio, matrix = trio[good], matrix[good]
        if len(trio) == 0:
            break
        cz = np.linalg.solve(matrix, rz[trio][..., None])[..., 0]
        cv = np.linalg.solve(matrix, rv[trio][..., None])[..., 0]
        good = (np.abs(cz[:, 2]) < 1.5) & (np.abs(cv[:, 2]) < 0.25)
        cz, cv = cz[good], cv[good]
        if len(cz) == 0:
            break
        square = (cz @ base[some].T - rz[some]) ** 2 + (cv @ base[some].T - rv[some]) ** 2
        k = int(np.argmax((square < radius ** 2).sum(axis=1)))
        mz, mv = cz[k], cv[k]
        for _ in range(3):
            on = np.hypot(base[free] @ mz - rz[free], base[free] @ mv - rv[free]) < radius
            if on.sum() < 6:
                break
            mz, mv = _parabolas(base[free[on]], rz[free[on]], rv[free[on]])
        distance = np.hypot(base[free] @ mz - rz[free], base[free] @ mv - rv[free])
        on = distance < radius
        if on.sum() < 6 or len(np.unique(stations[free[on]])) / total < coverage:
            break
        models.append((mz, mv))
        free = free[distance >= 1.25 * radius]
    return models


def _settle(models, base, rv, rz, within, rounds=5):
    """Points to their nearest curve and curves to their points, until they agree."""
    rows = np.arange(len(rz))
    for turn in range(rounds + 1):
        d = np.stack([np.hypot(base @ mz - rz, base @ mv - rv) for mz, mv in models])
        near = np.argmin(d, axis=0)
        distance = d[near, rows]
        if turn == rounds:
            return models, near, distance
        for k in range(len(models)):
            own = (distance < within) & (near == k)
            if own.sum() >= 6:
                models[k] = _parabolas(base[own], rz[own], rv[own])


def _filled(a, b, base, rv, rz):
    """How full the space between two curves is: 0 a clean gap between two
    cables, 1 or more none (one cable), measured where they are the farthest
    apart."""
    az, av = base @ a[0], base @ a[1]
    dz, dv = base @ b[0] - az, base @ b[1] - av
    square = dz ** 2 + dv ** 2
    far = square >= max(float(np.percentile(square, 55)), 0.10 ** 2)
    if far.sum() < 0.2 * len(far):
        return 1.0
    pz, pv, dz, dv, square = (rz - az)[far], (rv - av)[far], dz[far], dv[far], square[far]
    t = (pz * dz + pv * dv) / square
    t = t[np.abs(pz * dv - pv * dz) / np.sqrt(square) < 0.2]
    # (Beyond half a distance on each side, a third cable of the stack begins.)
    left, right = t[(t < 0.5) & (t > -0.5)], t[(t >= 0.5) & (t < 1.5)]
    if len(left) < 6 or len(right) < 6:
        return 1.0
    # A streak cut in two halves is at most 3.5 times as far apart as each
    # half is wide (standard deviation). Two cables are farther apart.
    width = np.sqrt(0.5 * (left.var() + right.var()))
    if right.mean() - left.mean() < 3.8 * width:
        return 1.0
    first, middle, second = (np.count_nonzero(np.abs(t - c) < 0.12) for c in (0.0, 0.5, 1.0))
    return middle / max(min(first, second), 1)


def _neighbours(models, base):
    """Pairs of curves less than 1 m apart with no third curve between them."""
    path = np.stack([np.column_stack([base @ mz, base @ mv]) for mz, mv in models])
    pairs = []
    for i in range(len(models)):
        for j in range(i):
            d = path[j] - path[i]
            square = np.maximum((d ** 2).sum(axis=1), 1e-9)
            if np.median(square) >= 1.0:
                continue
            between = False
            for k in range(len(models)):
                if k not in (i, j):
                    t = ((path[k] - path[i]) * d).sum(axis=1) / square
                    off = np.linalg.norm(path[k] - path[i] - t[:, None] * d, axis=1)
                    between |= (0.2 < np.median(t) < 0.8
                                and np.median(off / np.sqrt(square)) < 0.3)
            if not between:
                pairs.append((i, j))
    return pairs


def _without_diagonals(models, near, distance, base, rv, rz, close=0.22, share=0.9):
    """Leave out a curve whose points the other curves explain: it runs from
    one cable to the next, taking the edge of both."""
    removed = True
    while removed and len(models) > 2:
        removed = False
        d = np.stack([np.hypot(base @ mz - rz, base @ mv - rv) for mz, mv in models])
        explained = []
        for k in range(len(models)):
            own = (near == k) & (distance < 0.35)
            others = np.delete(d[:, own], k, axis=0).min(axis=0) if own.any() else np.zeros(1)
            explained.append(float(np.mean(others < close)))
        for k in np.argsort(explained)[::-1]:
            if explained[k] < 0.5:
                break
            # It also pushed the real cables aside: they settle without it first.
            own = (near == k) & (distance < 0.35)
            trial = _settle([m for j, m in enumerate(models) if j != k], base, rv, rz, 0.3)
            if not own.any() or np.mean(trial[2][own] < close) > share:
                models, near, distance = trial
                removed = True
                break
    return models, near, distance


def separate(xyz, weight, radii=(0.11, 0.2), tries=1000, sample=1500, most=12, coverage=0.55,
             full=0.85, seed=0):
    """The conductors a piece of a strand holds: one, or several that touch."""
    whole = piece(xyz, weight)
    if whole is None:
        return []
    u, v, z = whole.line.local(xyz)
    rv, rz = v - whole.curve.v(u), z - whole.curve.z(u)
    if np.percentile(np.hypot(rv, rz), 90) < 0.14:
        return [whole]
    low, high = float(u.min()), float(u.max())
    x = 2 * (u - low) / max(high - low, 1e-9) - 1
    base = np.stack([np.ones_like(x), x, x * x], axis=1)
    number = max(int((high - low) / 3.0), 4)
    stations = np.minimum((x + 1) * 0.5 * number, number - 1).astype(np.int64)
    best = None
    for radius in radii:
        models = _take_curves(base, x, rv, rz, stations, radius, tries, sample, most, coverage,
                              np.random.default_rng(seed))
        if not models:
            continue
        models, near, distance = _settle(models, base, rv, rz, 2 * radius)
        while len(models) > 1:
            worst = (0.0, 0, 0)
            for i, j in _neighbours(models, base):
                worst = max(worst, (_filled(models[i], models[j], base, rv, rz), i, j))
            if worst[0] < full:
                break
            _, i, j = worst
            both = ((near == i) | (near == j)) & (distance < 0.4)
            if both.sum() >= 6:
                models[j] = _parabolas(base[both], rz[both], rv[both])
            del models[i]
            models, near, distance = _settle(models, base, rv, rz, max(2 * radius, 0.3), 3)
        models, near, distance = _without_diagonals(models, near, distance, base, rv, rz)
        explained = float(np.mean(distance < 0.3))
        if best is None or explained > best[0] + 0.05:
            best = (explained, models, near, distance)
        if explained > 0.92:
            break
    if best is None or len(best[1]) < 2:
        return [whole]
    _, models, near, distance = best
    out = []
    for k in range(len(models)):
        own = (near == k) & (distance < 0.35)
        if own.sum() >= 6 and np.ptp(u[own]) > MIN_LENGTH:
            made = piece(xyz[own], weight[own])
            if made is not None:
                out.append(made)
    return out or [whole]


def pieces_of(p, weight, label, sigma, bin_length=1.0):
    """The conductors of every strand."""
    out = []
    order = np.argsort(label, kind="stable")
    names, first = np.unique(label[order], return_index=True)
    last = np.append(first[1:], len(order))
    for name, a, b in zip(names, first, last):
        if name < 0 or b - a < 6:
            continue
        index = order[a:b]
        q, w = p[index], np.minimum(weight[index].astype(np.float64), 5.0)
        d = q[:, :2] - np.average(q[:, :2], axis=0, weights=w)
        _, vectors = np.linalg.eigh((d * w[:, None]).T @ d)
        s, v = d @ vectors[:, 1], d @ vectors[:, 0]
        if np.ptp(s) < MIN_LENGTH:
            continue
        _, inverse = np.unique(np.floor((s - s.min()) / bin_length).astype(np.int64),
                               return_inverse=True)
        inverse = inverse.ravel()
        total = np.bincount(inverse, weights=w)
        bins = [np.bincount(inverse, weights=w * value) / total for value in (s, v, q[:, 2])]
        for i, j in cut(*bins, sigma=sigma):
            own = (inverse >= i) & (inverse < j)
            if own.sum() >= 6 and np.ptp(s[own]) >= MIN_LENGTH:
                out += separate(q[own], w[own])
    return out


def _one_parabola(a, b, scatter):
    """Quick test before the full fit: may one curve hold the points of both?"""
    pa, pb = a.some(), b.some()
    ua, va, za = a.line.local(pa)
    ub, vb, zb = a.line.local(pb)
    u, v, z = np.concatenate([ua, ub]), np.concatenate([va, vb]), np.concatenate([za, zb])
    size = max(float(np.ptp(u)) / 2.0, 1.0)
    x = (u - u.mean()) / size
    base = np.stack([np.ones_like(x), x, x * x], axis=1)
    qz, qv = _parabolas(base, z, v)
    r = np.hypot(base @ qz - z, base @ qv - v)
    return (max(np.median(r[:len(pa)]), np.median(r[len(pa):])) < 2.0 * scatter
            and qz[2] > -0.05 * size)


def bends(piece, least=0.05):
    """Whether the points leave the curve of the piece together by more than
    ``least`` somewhere: one catenary does not hold them all, and the cable
    is held in between."""
    curve = piece.curve
    least = max(least, 0.7 * curve.scatter_z)
    u, v, z = piece.line.local(piece.xyz)
    size = max(3.0, piece.length / 20.0)
    column = np.floor((u - u.min()) / size).astype(np.int64)
    order = np.argsort(column, kind="stable")
    _, first = np.unique(column[order], return_index=True)
    # (Sideways a scanner's streak moves with its passes: only a clear bend counts.)
    off = np.column_stack([z - curve.z(u), (v - curve.v(u)) / 3.0])
    for part in np.split(order, first[1:]):
        if len(part) >= 5 and np.abs(np.median(off[part], axis=0)).max() > least:
            return True
    return False


def join(pieces, gap=GAP, scatter=JOIN):
    """Join the pieces of one cable over the gaps between them."""
    pieces = sorted(pieces, key=lambda q: -q.length)
    changed = len(pieces) > 1
    refused = set()
    while changed:
        changed = False
        ends = np.array([q.ends() for q in pieces])
        middle = ends.mean(axis=1)
        tree = cKDTree(ends.reshape(-1, 3))
        for i, a in enumerate(pieces):
            if a is None:
                continue
            near = {k // 2 for end in ends[i] for k in tree.query_ball_point(end, gap)}
            for j in sorted(near, key=lambda j: float(np.linalg.norm(middle[j] - middle[i]))):
                b = pieces[j]
                if b is None or j == i or b.length > a.length or (a.number, b.number) in refused:
                    continue
                refused.add((a.number, b.number))
                if abs(a.axis @ b.axis) < np.cos(np.radians(12.0)):
                    continue
                u = np.sort(a.line.local(b.ends())[0])
                space = max(u[0] - a.curve.end, a.curve.start - u[1])
                if space > min(gap, max(8.0, 0.8 * a.length)):
                    continue
                if space < -1.0:
                    # Side by side: one cable only when one lies on the other.
                    shared = a.line.world(np.linspace(max(u[0], a.curve.start),
                                                      min(u[1], a.curve.end), 7))
                    if np.median(b.line.aside(shared)[1]) > 0.08:
                        continue
                off = a.line.aside(b.line.world(np.linspace(b.curve.start, b.curve.end, 5)))[1]
                if off.min() > 0.6 + 0.05 * max(space, 0.0) or not _one_parabola(a, b, scatter):
                    continue
                both = piece(np.vstack([a.xyz, b.xyz]), np.concatenate([a.weight, b.weight]))
                if both is None:
                    continue
                if both.curve.scatter > max(scatter, 1.6 * max(a.curve.scatter, b.curve.scatter)):
                    continue
                if max(np.median(both.line.aside(part.xyz)[1]) for part in (a, b)) > scatter:
                    continue
                if bends(both) and not (bends(a) or bends(b)):
                    continue
                pieces[i] = a = both
                pieces[j] = None
                ends[i], middle[i] = both.ends(), both.ends().mean(axis=0)
                changed = True
        pieces = [q for q in pieces if q is not None]
    return pieces


def nearest(xyz, lines, beyond=0.5, drawn=None):
    """Distance of each point to the nearest of ``lines`` (Conductors), and
    which one it is (-1: none passes there). ``drawn``: how far each goes
    (None: from its first to its last fitted point)."""
    best = np.full(len(xyz), np.inf)
    which = np.full(len(xyz), -1, dtype=np.int64)
    order = np.argsort(xyz[:, 0])
    x = xyz[order, 0]
    for k, line in enumerate(lines):
        start, end = (line.curve.start, line.curve.end) if drawn is None else drawn[k]
        path = line.world(np.linspace(start - beyond, end + beyond, 20))
        low, high = path.min(axis=0) - 1.0, path.max(axis=0) + 1.0
        i = order[np.searchsorted(x, low[0]):np.searchsorted(x, high[0], "right")]
        i = i[np.all((xyz[i, 1:] >= low[1:]) & (xyz[i, 1:] <= high[1:]), axis=1)]
        u, distance = line.aside(xyz[i])
        distance = np.where((u > start - beyond) & (u < end + beyond), distance, np.inf)
        closer = distance < best[i]
        best[i[closer]] = distance[closer]
        which[i[closer]] = k
    return best, which


def _on_surfaces(xyz, p, surface, cell=0.5):
    """Mask of the points ``xyz`` in the cells where most of the points
    ``p`` that were looked at lie on a surface."""
    low = np.minimum(xyz.min(axis=0), p.min(axis=0))
    index = np.floor((np.vstack([p, xyz]) - low) / cell).astype(np.int64)
    size = index.max(axis=0) + 1
    number = (index[:, 0] * size[1] + index[:, 1]) * size[2] + index[:, 2]
    cells, inverse = np.unique(number, return_inverse=True)
    inverse = inverse.ravel()
    seen = np.bincount(inverse[:len(p)], minlength=len(cells))
    flagged = np.bincount(inverse[:len(p)], weights=surface, minlength=len(cells))
    return ((seen > 0) & (flagged > 0.6 * seen))[inverse[len(p):]]


def trace(xyz, report=None, cancelled=None, facts=None):
    """Every conductor in the wire points ``xyz`` (metres). Returns the pieces
    and the points that belong to none. ``facts`` (a dictionary) receives
    "surface": how many points lie on roofs, walls and the like, and
    "on_surface": which ones."""
    pieces, left = [], np.asarray(xyz, dtype=np.float64)
    number, on_surface = np.arange(len(left)), np.zeros(len(left), dtype=bool)

    def stop():
        if cancelled is not None and cancelled():
            raise RuntimeError("Cancelled")

    for turn, (radius, reach) in enumerate(PASSES):
        if len(left) < 6:
            break
        stop()
        p, weight = thin(left, THIN)
        some = even(p)
        p, weight = p[some], weight[some]
        axis, votes, spread, rival = directions(p, reach, radius, stop=stop)
        # A stack of many cables fills the first look with near points and
        # passes for a wall: those points are looked at again, farther out.
        again = np.flatnonzero(rival >= RIVAL)
        if len(again):
            wider = directions(p, reach, radius, most=180, chunk=5000, at=again, stop=stop)
            for old, new in zip((axis, votes, spread, rival), wider):
                old[again] = new
        usable = ((np.abs(axis[:, 2]) < np.sin(np.radians(STEEPEST))) & (votes >= 4)
                  & (spread > 0.5 * reach) & (rival < RIVAL))
        label = strands(p, axis, usable, reach, radius)
        found = join(pieces_of(p, weight, label, 0.5 * radius), scatter=max(radius, JOIN))
        found = [q for q in found if q.length > max(MIN_LENGTH, 25.0 * q.curve.scatter)
                 and q.curve.scatter < 0.25]
        pieces += found
        distance, which = nearest(left, [q.line for q in pieces])
        scatter = np.array([q.curve.scatter for q in pieces] + [0.0])
        rest = distance >= np.maximum(4.0 * scatter[which], 0.15)
        left, number = left[rest], number[rest]
        surface = rival >= RIVAL
        if len(left) and surface.any():
            wide = _on_surfaces(left, p, surface)
            on_surface[number[wide]] = True
            left, number = left[~wide], number[~wide]
        if report is not None:
            report((turn + 1) / len(PASSES))
    if facts is not None:
        facts["surface"], facts["on_surface"] = int(np.count_nonzero(on_surface)), on_surface
    return join(pieces), left
