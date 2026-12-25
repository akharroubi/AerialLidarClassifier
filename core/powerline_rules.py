"""When a conductor or a span of a power line result needs a look.

One set of rules for the engine (tools/powerline_worker.py) and for the
review panel (utils/powerline_review.py): the status shown while a result is
corrected is the one the next measure gives.

numpy only. Lengths are metres.
"""
from __future__ import annotations

import math
import re

import numpy as np

# What makes a conductor worth a look (see quality_of).
SCATTER_LIMIT = 0.15            # metres, in height
SEEN_LIMIT = 0.5                # share of its length with points
GAP_LIMIT = 40.0                # metres
UNSURE_LIMIT = 0.30             # metres, standard deviation of the height
FEW_POINTS = 20
SWING_LIMIT = 10.0              # degrees
# What makes a span one that was not assessed, or not in full.
MOSTLY_UNSEEN = 0.25            # share of a conductor with points
# Share of a span with any points below its cables, and with ground points
# there; and the longest stretch without them that says nothing (metres).
CLOUD_LEAST, SEEN_FULL, GAP_BELOW = 0.5, 0.9, 10.0
SHORT_OF_SUPPORT = 1.5          # metres between a cable and its support that say nothing
ONE_CURVE = 0.3                 # parts of one cable lie this close to one curve
# Wire points that are on no conductor: asked about this close to one,
# whatever they lie on; farther out, in the corridor of the span (metres
# beside, below and above its cables), when they do not lie on a surface.
CLOSE_BY = 1.5
CORRIDOR, BELOW, ABOVE = 6.0, 8.0, 10.0         # (an earth wire hangs well above the others)
AIR_LEAST = 10.0                # metres of a span beside which building points hang in the air
STRETCH, IN_STRETCH, APART = 10.0, 3, 0.3       # a cable in pieces has some in many stretches of the span
ALONG_LEAST = 0.25
AT_SUPPORT = 3.0                # insulators and jumpers with the wire class lie this close to a support
BESIDE_CLOSE = 1.0              # noise around a cable reaches this far
STRAY = 1.2                     # farther from its cable than this no stray point lies
OBJECT_LEAST = 10               # points of a tree or a roof with the wire class, in one stretch
PIECE_LEAST = 6                 # a short piece of wire with fewer points of its own is none any more
CROSSING = 0.34                 # sine of 20 degrees: a piece of wire that lies more across a span crosses it

_LENGTH = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?) m\b")


def in_unit(text, unit) -> str:
    """A sentence of the engine, whose lengths are metres, in the unit of the
    tables. One with three decimals is a distance of the user (as_typed) and
    comes back as it was typed."""
    factor = 1.0 / 0.3048 if unit == "ft" else 1.0

    def length(match):
        value, digits = float(match.group(1)), len(match.group(1).partition(".")[2])
        if digits > 2:
            return f"{round(value * factor, 2 if unit == 'ft' else 3):g} {unit}"
        return f"{value * factor:.{digits}f} {unit}"

    return _LENGTH.sub(length, text)


def as_typed(metres) -> str:
    """A distance of the user, for in_unit."""
    return f"{metres:.3f} m"


MEASURED, PARTLY, TO_CHECK, NOT_ASSESSED = "measured", "partly measured", "to check", "not assessed"
MISSING, WIRE, EMPTY = "missing", "wire", "empty"           # the questions about a span
ANSWERED = (" (accepted in the review)", " (there is no line here: the row goes at the next update)")


def reach_of(line) -> float:
    """How far from its curve the points of a conductor lie at most."""
    scatter = max(line.curve.scatter, 0.02) if math.isfinite(line.curve.scatter) else 0.1
    return max(4.0 * scatter, 0.15)


def longest_run(missing, step):
    """Length of the longest run of True in a row of places ``step`` apart."""
    missing = np.concatenate([[False], np.asarray(missing, dtype=bool), [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(missing))
    return float((edges[1::2] - edges[::2]).max(initial=0) * step)


def coverage_of(u, low, high):
    """(share of the drawn length with points, longest gap, length without
    any point beyond the seen part) for points at the places ``u``."""
    length = max(high - low, 1e-6)
    # (The ends of a cable are its first and last point, to a few micrometres.)
    inside = np.sort(np.clip(u[(u >= low - 0.01) & (u <= high + 0.01)], low, high))
    if len(inside) == 0:
        return 0.0, length, length
    count = max(int(math.ceil(length)), 1)
    seen = len(np.unique(np.minimum(((inside - low) / length * count).astype(np.int64), count - 1)))
    places = np.concatenate([[low], inside, [high]])
    return seen / count, float(np.max(np.diff(places))), float((inside[0] - low) + (high - inside[-1]))


def quality_of(curve, low, high, seen, gap, beyond):
    """The reasons to look at a conductor, in plain words, and the largest
    uncertainty of its height."""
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
    unsure = 0.0
    if curve.cov is not None:
        sigma = curve.sigma_z(np.linspace(low, high, 41))
        unsure = float(np.nanmax(sigma)) if np.isfinite(sigma).any() else 0.0
    if unsure > UNSURE_LIMIT:
        reasons.append(f"height uncertain by {unsure:.1f} m")
    if abs(curve.swing) > SWING_LIMIT:
        reasons.append(f"plane leaning by {abs(curve.swing):.0f} degrees")
    return reasons, unsure


STOPS, CROSSES, LOOSER = "stops ", "crosses ", "points scattered more than"     # how the reasons of the ends and
#                                                                                 of the neighbours begin
CLOSE_TOGETHER = 3.0            # cables of a span this close can be mixed up by the tracing
TOUCHING = 0.12                 # real cables that change places keep farther from each other


def assumed_text(settings, unit="m") -> str:
    """The positions of the conductors a result stands for."""
    size = 0.3048 if unit == "ft" else 1.0
    sag, swing = float(settings.get("extra_sag") or 0.0), float(settings.get("swing") or 0.0)
    more = ([f"{sag / size:.2f} {unit} more sag"] if sag else []) + ([f"a swing of {swing:g} degrees"] if swing else [])
    return "as surveyed" + (f", and assumed with up to {' and '.join(more)}" if more else "")


def side_of(line, low, high, support):
    """The end of a conductor at a support (0: its start), and by how much it
    stops before it."""
    at = float(line.local(np.array([support["x"], support["y"], 0.0]))[0])
    side = 0 if abs(at - low) < abs(at - high) else 1
    return side, (low - at) if side == 0 else (at - high)


def continuations(own, state, line_of) -> dict:
    """{(conductor, side): (conductor, side)}: the ends (side 0 or 1) of
    parts of one cable that meet and lead away from each other, on one curve.
    An end has one continuation at most: the end of a cable beside it is
    none, also where both were divided at the same place."""
    ends = {k: line_of(k).ends_at(state["conductors"][k]["drawn"]) for k in own}
    found = []
    for n, k in enumerate(own):
        for m in own[:n]:
            for a in (0, 1):
                for b in (0, 1):
                    gap = float(np.linalg.norm(ends[k][a] - ends[m][b]))
                    if gap > SHORT_OF_SUPPORT or float(
                            (ends[k][1 - a] - ends[k][a])[:2] @ (ends[m][1 - b] - ends[m][b])[:2]) >= 0:
                        continue
                    off = min(float(line_of(k).aside(ends[m][b])[1]), float(line_of(m).aside(ends[k][a])[1]))
                    # Where a curve goes on beyond its points it is less sure.
                    unsure = sum(_sigma_at(line_of(n), state["conductors"][n]["drawn"][side]) for n, side in ((k, a), (m, b)))
                    if off <= max(ONE_CURVE, 2.0 * unsure):
                        found.append((gap + off, (k, a), (m, b)))
    out = {}
    for _far, first, second in sorted(found):
        if first not in out and second not in out:
            out[first], out[second] = second, first
    return out


def _sigma_at(line, u) -> float:
    """Standard deviation of the height of a curve at a place (0: not known)."""
    if line.curve.cov is None:
        return 0.0
    value = float(np.asarray(line.curve.sigma_z(np.array([float(u)])))[0])
    return value if math.isfinite(value) else 0.0


def short_of(k, state, line_of, measured, known=None):
    """Why a conductor that stops before its support needs a look: not when
    another piece of the same cable goes on from there. ``known``: {span:
    its continuations}, kept by the caller."""
    record, line = state["conductors"][k], line_of(k)
    if record["span"] < 0:
        return []
    reasons, goes_on = [], None
    low, high = record["drawn"]
    for s in state["spans"][record["span"]]["supports"]:
        if s < 0:
            continue
        side, short = side_of(line, low, high, state["supports"][s])
        if short <= SHORT_OF_SUPPORT:
            continue
        if goes_on is None:
            known = {} if known is None else known
            if record["span"] not in known:
                known[record["span"]] = continuations(
                    [m for m in measured if state["conductors"][m]["span"] == record["span"]], state, line_of)
            goes_on = known[record["span"]]
        if (k, side) not in goes_on:
            reasons.append(f"{STOPS}{short:.0f} m before the support {state['supports'][s]['name']}")
    return reasons


def open_ends(state, measured, line_of) -> list:
    """(conductor, side, place) of the ends that no support holds and where
    no other piece of the same cable goes on."""
    members, out = {}, []
    for k in measured:
        members.setdefault(state["conductors"][k]["span"], []).append(k)
    for span, own in members.items():
        if span < 0 or min(state["spans"][span]["supports"]) >= 0:
            continue
        goes_on = continuations(own, state, line_of)
        for k in own:
            low, high = state["conductors"][k]["drawn"]
            held = {side_of(line_of(k), low, high, state["supports"][s])[0]
                    for s in state["spans"][span]["supports"] if s >= 0}
            for side in {0, 1} - held:
                if (k, side) not in goes_on:
                    out.append((k, side, line_of(k).world(np.array([(low, high)[side]]))[0]))
    return out


def among_others(k, state, line_of, measured):
    """Why a conductor needs a look for what the others of its span do: the
    cables of a span do not cross, and are seen equally sharp. A curve that
    follows one cable at one end and another at the other does."""
    record, line = state["conductors"][k], line_of(k)
    others = [m for m in measured if m != k and record["span"] >= 0 and state["conductors"][m]["span"] == record["span"]]
    if not others:
        return []
    low, high = record["drawn"]
    size = high - low
    path = line.world(np.linspace(low + 0.05 * size, high - 0.05 * size, 49))
    reasons, crossed, scatter = [], [], []
    for m in others:
        other, (first, last) = line_of(m), state["conductors"][m]["drawn"]
        value = state["conductors"][m].get("scatter_z")
        if value is not None and math.isfinite(value):
            scatter.append(value)
        u = other.local(path)[0]
        both = (u > first) & (u < last)
        if both.sum() < 5:
            continue
        # From the other cable to this one, in the frame of the other one.
        here, there = path[both], other.world(u[both])
        aside = (here - there)[:, :2] @ np.array(other.normal)
        apart = np.column_stack([aside, (here - there)[:, 2]])
        far = np.linalg.norm(apart, axis=1)
        if far.max() > CLOSE_TOGETHER or far[0] < 0.1 or far[-1] < 0.1:
            continue
        if float(apart[0] @ apart[-1]) < 0 and float(far.min()) < TOUCHING:
            crossed.append(state["conductors"][m]["name"].rsplit(" / ", 1)[-1])
    if crossed:
        reasons.append(f"{CROSSES}conductor {', '.join(crossed)} of this span: it may follow two cables")
    own = record.get("scatter_z")
    if len(scatter) >= 2 and own is not None and own > 0.10 and own > 2.5 * float(np.median(scatter)):
        reasons.append(f"{LOOSER} on the other cables of the span ({own:.2f} m)")
    return reasons


# ---------------------------------------------------------------------------
# Spans
# ---------------------------------------------------------------------------

def drawn_over(line, drawn, first, last):
    """The part of the way between two supports (plan places) that a
    conductor is drawn over, as shares of it."""
    a, b = (float(line.local(np.array([p[0], p[1], 0.0]))[0]) for p in (first, last))
    if abs(b - a) < 1.0:
        return 0.0, 1.0
    return tuple(sorted((u - a) / (b - a) for u in drawn))


def joined_ends(own, state, line_of) -> list:
    """The conductors of a span as cables: lists of the parts of each."""
    group = list(range(len(own)))
    place = {k: i for i, k in enumerate(own)}
    for (k, _a), (m, _b) in continuations(own, state, line_of).items():
        old, new = group[place[k]], group[place[m]]
        group = [new if g == old else g for g in group]
    return [[k for k, g in zip(own, group) if g == number] for number in sorted(set(group))]


def cables_of(parts, length):
    """(number of cables of a span, metres of it where fewer are drawn).

    ``parts``: per cable, what drawn_over gives for each of its parts. A
    short overlap of two pieces is not a cable more."""
    if not parts:
        return 0, 0.0
    if length < 1.0:
        return len(parts), 0.0
    count = max(int(math.ceil(length / 0.5)), 4)
    middle = (np.arange(count) + 0.5) / count
    allowed = SHORT_OF_SUPPORT / length
    drawn = np.zeros(count, dtype=np.int64)
    for cable in parts:
        # A cable that ends close to its support, or to its other half, is whole.
        there = np.zeros(count, dtype=bool)
        for low, high in cable:
            there |= (middle >= low - allowed) & (middle <= high + allowed)
        drawn += there
    enough = min(max(5.0 / length, 0.1), 0.5)
    most = 0
    for value in range(int(drawn.max()), 0, -1):
        if (drawn >= value).mean() >= enough:
            most = value
            break
    return most, float((drawn < most).mean() * length)


def holes_of(cable, state, line_of, support) -> float:
    """Metres that are not drawn of a cable of an open span, between its
    support (None: its first part) and the farthest place it is drawn to."""
    axis = line_of(cable[0])
    origin = 0.0 if support is None else float(axis.local(np.array([support["x"], support["y"], 0.0]))[0])
    parts = []
    for k in cable:
        ends = line_of(k).world(np.array(state["conductors"][k]["drawn"], dtype=float))
        parts.append(sorted(axis.local(ends)[0] - origin))
    if sum(low + high for low, high in parts) < 0:
        parts = [(-high, -low) for low, high in parts]              # the way the cable leads from its support
    parts.sort()
    missing, reached = 0.0, 0.0 if support is not None else parts[0][0]
    for low, high in parts:
        if low - reached > SHORT_OF_SUPPORT:
            missing += low - reached
        reached = max(reached, high)
    return float(missing)


def _next_with_cables(spans, cables) -> list:
    """Per span, for each of its supports: the spans with cables that its
    line reaches next. A span without any is not known: the way goes through
    it. (An empty list: the line ends there.)"""
    at = {}
    for i, span in enumerate(spans):
        for s in span["supports"]:
            if s >= 0:
                at.setdefault((span["line"], s), []).append(i)
    out = []
    for i, span in enumerate(spans):
        sides = []
        for first in span["supports"]:
            found, seen, todo = [], {i}, [(first, i)]
            while todo:
                s, came = todo.pop()
                for k in at.get((span["line"], s), ()) if s >= 0 else ():
                    if k == came or k in seen:
                        continue
                    seen.add(k)
                    if cables[k]:
                        found.append(k)
                    else:
                        todo += [(t, k) for t in spans[k]["supports"] if t != s]
            sides.append(found)
        out.append(sides)
    return out


def fewer_than_beside(spans, cables):
    """Spans with fewer cables than their line has on the way:
    {span: number of cables next to it}. A run of spans with too few cables
    is looked at as one; a line that carries fewer cables from some support
    to its end is taken as it is when that is more than two spans."""
    beyond, found = _next_with_cables(spans, cables), {}
    for i in range(len(spans)):
        if not cables[i]:
            continue
        run, beside, todo, ends = {i}, set(), [i], False
        while todo:
            for others in beyond[todo.pop()]:
                ends = ends or not others
                for k in others:
                    if cables[k] > cables[i]:
                        beside.add(k)
                    elif k not in run:
                        run.add(k)
                        todo.append(k)
        if beside and (not ends or len(run) <= 2):
            found[i] = min(cables[k] for k in beside)
    return found


def fewer_from_here(spans, cables, asked):
    """Where a line carries fewer cables from some support to its end:
    {span: the span next to it that has more}, for the spans
    fewer_than_beside does not ask about."""
    found = {}
    for i, sides in enumerate(_next_with_cables(spans, cables)):
        more = [(cables[k], k) for others in sides for k in others if cables[k] > cables[i]]
        if more and cables[i] and i not in asked:
            found[i] = min(more)[1]
    return found


# ---------------------------------------------------------------------------
# Wire points on no conductor
# ---------------------------------------------------------------------------

def nearest_curve(xyz, lines, drawn, beyond=1.0):
    """Distance of each point to the nearest of ``lines`` (Conductors), and
    which one it is (-1: none passes there). ``drawn``: how far each goes."""
    best, which = np.full(len(xyz), np.inf), np.full(len(xyz), -1, dtype=np.int64)
    order = np.argsort(xyz[:, 0])
    x = xyz[order, 0]
    for k, (line, (start, end)) in enumerate(zip(lines, drawn)):
        path = line.world(np.linspace(start - beyond, end + beyond, 20))
        low, high = path.min(axis=0) - 1.0, path.max(axis=0) + 1.0
        i = order[np.searchsorted(x, low[0]):np.searchsorted(x, high[0], "right")]
        i = i[np.all((xyz[i, 1:] >= low[1:]) & (xyz[i, 1:] <= high[1:]), axis=1)]
        u, distance = line.aside(xyz[i])
        distance = np.where((u > start - beyond) & (u < end + beyond), distance, np.inf)
        closer = distance < best[i]
        best[i[closer]], which[i[closer]] = distance[closer], k
    return best, which


def is_piece(record) -> bool:
    """A short piece of wire in no span that nobody decided about: its points
    are on no conductor."""
    return record["span"] < 0 and record["kind"] == "short" and record["status"] not in ("approved", "rejected")


def keeps_points(record) -> bool:
    """Whether the points on a conductor that was rejected are its own: they
    lie on something that is no cable. One that was drawn by hand and
    rejected is only taken back, and explains none of them."""
    return not record.get("by_hand")


class _Corridor:
    """Where the wire points of a span lie: beside its cables, as far as
    another one of this line would hang."""

    def __init__(self, span, supports, paths):
        self.held = [supports[s] for s in span["supports"] if s >= 0]
        ends = [np.array([q["x"], q["y"]]) for q in self.held]
        self.length = 0.0
        if paths:
            cloud = np.vstack(paths)
            if len(ends) < 2:
                anchor = ends[0] if ends else cloud[0, :2]
                ends = [anchor, cloud[np.argmax(np.hypot(*(cloud[:, :2] - anchor).T)), :2]]
        elif len(ends) < 2:
            return
        self.first, way = ends[0], ends[1] - ends[0]
        self.length = float(np.hypot(*way))
        if self.length < 1.0:
            return
        self.way = way / self.length
        self.side = np.array([-self.way[1], self.way[0]])
        self.gap, self.wide = 0.0, CORRIDOR + 2.0
        if paths:
            self.bottom, self.top = cloud[:, 2].min() - BELOW, cloud[:, 2].max() + ABOVE
            aside = np.sort([float(((path[:, :2] - self.first) @ self.side).mean()) for path in paths])
            self.gap = 1.3 * float(np.diff(aside).max(initial=0.0))
            self.wide = max(CORRIDOR, self.gap) + float(np.abs((cloud[:, :2] - self.first) @ self.side).max())
            base = [q["base"] for q in self.held if q.get("base") is not None]
            if base:
                # (Close to the ground, a hedge or a fence is meant.)
                self.bottom = max(self.bottom, min(min(base) + 3.0, cloud[:, 2].min() - 3.0))
        else:
            tops = [q["top"] for q in self.held]
            self.bottom, self.top = min(tops) - 12.0, max(tops) + ABOVE
        corners = np.array([end + sign * self.wide * self.side for end in ends for sign in (-1, 1)])
        self.low, self.high = corners.min(axis=0), corners.max(axis=0)

    def among(self, points):
        """Of points in the order of x: the ones around the corridor, and
        where they are along and across it."""
        index = np.arange(*np.searchsorted(points[:, 0], (self.low[0], self.high[0])))
        index = index[(points[index, 1] >= self.low[1]) & (points[index, 1] <= self.high[1])]
        d = points[index, :2] - self.first
        return index, d @ self.way, np.abs(d @ self.side)

    def holds(self, along, across, z):
        return (along > 0) & (along < self.length) & (across < self.wide) & (z > self.bottom) & (z < self.top)

    def at_support(self, along, reach=AT_SUPPORT):
        near = min(reach, 0.15 * self.length)
        out = along < near if self.held else np.zeros(len(along), dtype=bool)
        return out | (along > self.length - near) if len(self.held) == 2 else out


def _to_cables(points, own, state, line_of):
    """(distance to the nearest cable, which one, distance to the next one,
    which one) of points; distances to the drawn part."""
    first, second = (np.full(len(points), np.inf) for _ in range(2))
    a, b = (np.zeros(len(points), dtype=np.int64) for _ in range(2))
    for n, k in enumerate(own):
        line, (low, high) = line_of(k), state["conductors"][k]["drawn"]
        u, v, z = line.local(points)
        near = np.clip(u, low, high)
        off = np.sqrt((u - near) ** 2 + (v - line.curve.v(near)) ** 2 + (z - line.curve.z(near)) ** 2)
        closer = off < first
        second[closer], b[closer] = first[closer], a[closer]
        first[closer], a[closer] = off[closer], n
        between = ~closer & (off < second)
        second[between], b[between] = off[between], n
    return first, a, second, b


def left_over(state, line_of, points, surface, on, only=None, piece=None) -> tuple:
    """What the wire ``points`` that are on no conductor say about each span:
    {"left": how many lie along it, "along": the share of its length where
    they do, away from its cables, "far": how far from its cables they lie,
    "clear": how many are no noise of its cables, "objects": how many lie on
    something else than a cable closer than the second distance,
    "object_at": the closest of these}. ``surface``: which
    ones lie on a roof, a wall or in a tree. ``on``: per span, how many
    points are on its conductors. ``only``: the spans to look at (all of
    them). ``piece``: for each point the short piece of wire it is on (-1:
    none); one that crosses a span is not of its cables. Second value: how
    many points are along no span, and on no surface."""
    spans, supports, conductors = state["spans"], state["supports"], state["conductors"]
    out = [{"left": 0, "along": 0.0, "far": 0.0, "clear": 0, "objects": 0, "object_at": 0.0} for _span in spans]
    if len(points) == 0 or not spans:
        return out, int(np.count_nonzero(~np.asarray(surface, dtype=bool)))
    limit = float((state.get("settings") or {}).get("far") or 0.0)
    order = np.argsort(points[:, 0], kind="stable")
    points, surface = np.asarray(points, dtype=np.float64)[order], np.asarray(surface, dtype=bool)[order]
    piece = np.asarray(piece)[order] if piece is not None else np.full(len(points), -1)
    ways = np.zeros((len(points), 2))                       # the direction of its piece
    for k in np.unique(piece[piece >= 0]):
        ways[piece == k] = line_of(int(k)).axis[:2]
    members, turned = {}, {}
    for k, record in enumerate(conductors):
        if not record.get("deleted") and (record["status"] != "rejected" or keeps_points(record)):
            (turned if record["status"] == "rejected" else members).setdefault(record["span"], []).append(k)
    nearest, counted, found = np.full(len(points), np.inf), np.zeros(len(points), dtype=bool), {}
    for i in range(len(spans)) if only is None else sorted(only):
        own = members.get(i, ())
        if not own and no_line(spans[i]):
            continue                                        # the reviewer said so: it goes at the next measure
        corridor = _Corridor(spans[i], supports, [line_of(k).world(np.linspace(*conductors[k]["drawn"], 9)) for k in own])
        if corridor.length < 1.0:
            continue
        index, along, across = corridor.among(points)
        if not len(index):
            continue
        p = points[index]
        if own:
            off, cable, next_off, next_cable = _to_cables(p, own, state, line_of)
        else:
            off, next_off = np.maximum(across, CLOSE_BY + 0.01), np.full(len(p), np.inf)
            cable = next_cable = np.zeros(len(p), dtype=np.int64)
        take = (off <= CLOSE_BY) | corridor.holds(along, across, p[:, 2])
        crossing = np.abs(ways[index] @ corridor.side) > CROSSING
        counted[index[take & crossing]] = True
        take &= ~crossing
        # Beside a conductor that was rejected there is its noise.
        away = (_to_cables(p, turned[i], state, line_of)[0] if turned.get(i) else np.full(len(p), np.inf))
        noisy = (away < BESIDE_CLOSE) & (away < off)
        index = index[take]
        found[i] = (corridor, index, *(value[take] for value in (off, along, cable, next_off, next_cable, noisy)))
        nearest[index] = np.minimum(nearest[index], off[take])
    for i, (corridor, index, off, along, cable, next_off, next_cable, noisy) in found.items():
        # A point counts for the span whose cables are nearest, and for one
        # whose next cable would hang there, when it is not noise of a cable
        # that is drawn in the first one.
        mine = (off <= nearest[index]) | ((off <= corridor.gap) & (nearest[index] > BESIDE_CLOSE))
        flat = surface[index]
        wire = mine & ((off <= CLOSE_BY) | ~flat)
        counted[index[wire]] = True
        at_support = corridor.at_support(along)
        wire &= ~at_support
        # Those of a cable in pieces lie all along the span; what is around
        # the attachments and at one object does not.
        parts, count = max(int(round(corridor.length / STRETCH)), 1), max(len(members.get(i, ())), 1)
        part = np.clip(along / corridor.length * parts, 0, parts - 1).astype(np.int64)

        def stretches(some, by=None, number=1):
            """How many of these points each stretch has (the most for one ``by``)."""
            key = part[some] * number + (by[some] if by is not None else 0)
            return np.bincount(key, minlength=parts * number).reshape(parts, number).max(axis=1)

        # Right beside a cable there is noise: as many as a tenth of what a
        # cable has there. A missing cable has them on one side of a cable or
        # between two.
        usual = float(on[i]) / count / parts
        least = max(IN_STRETCH, 0.1 * usual)
        # (A rejected conductor can have run between two cables, or from one
        # to the other: about as many points as a cable has are no noise.)
        few = noisy & (stretches(noisy) < max(IN_STRETCH, 0.25 * usual))[part]
        wire &= ~few
        out[i]["left"] = int(np.count_nonzero(wire))
        close = off < BESIDE_CLOSE
        pair = np.minimum(cable, next_cable) * count + np.maximum(cable, next_cable)
        some = wire & (off > APART)
        filled = ((stretches(some & close, cable, count) >= least)
                  | (stretches(some & close & (next_off < BESIDE_CLOSE), pair, count * count) >= least)
                  | (stretches(some & ~close) >= IN_STRETCH))
        if np.count_nonzero(filled) >= 2:
            out[i]["along"] = round(float(np.count_nonzero(filled)) / parts, 3)
            out[i]["far"] = round(float(np.percentile(off[some], 90)), 1)
        # No noise: what lies away from the cables, and on the way between
        # the supports (there: tension strings) what is on a piece of wire
        # along the span, or in heaps beside a cable, as one in pieces is.
        # (A ball or a bird diverter on a cable is shorter than a piece of one.)
        clear = wire & (~close | ((piece[index] >= 0) & ~corridor.at_support(along, STRETCH)))
        some = wire & ~flat
        some &= _on_a_run(along, some)
        heaps = ((stretches(some, cable, count) >= least)
                 | (stretches(some & (next_off < BESIDE_CLOSE), pair, count * count) >= least))
        if np.count_nonzero(heaps[1:-1]) >= 2:
            clear |= wire & heaps[part]
        out[i]["clear"] = int(np.count_nonzero(clear))
        # A tree or a roof with the wire class: its distance was not measured.
        some = mine & flat & ~at_support & ~few & (off < limit)
        beside, away = (stretches(some & close, cable, count) >= max(OBJECT_LEAST, least),
                        stretches(some & ~close) >= OBJECT_LEAST)
        if (beside | away).any() and members.get(i):
            # (Near a tree a stray point looks like a part of it: all of them count.)
            stray = mine & ~at_support & ~few & (off < STRAY) & ~(beside | away)[part]
            number, at = _objects(along[some], off[some], cable[some], part[some], beside, away, corridor.length / parts,
                                  [np.sort(off[stray & (cable == c)]) for c in range(count)])
            if number:
                out[i].update({"objects": number, "object_at": round(at, 2)})
    return out, int(np.count_nonzero(~counted & ~surface))


def _runs(filled) -> np.ndarray:
    """(first, behind the last) of each run of true values."""
    return np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(filled, dtype=np.int8), [0]]))).reshape(-1, 2)


def _on_a_run(along, some, step=0.5, least=1.5) -> np.ndarray:
    """Which places ``along`` a span lie where ``some`` of the points follow
    each other over ``least`` metres."""
    cell = np.floor((along - along.min(initial=0.0)) / step).astype(np.int64)
    size = int(cell.max(initial=0)) + 3
    low, high = np.full(size, np.inf), np.full(size, -np.inf)
    np.minimum.at(low, cell[some], along[some])
    np.maximum.at(high, cell[some], along[some])
    filled = np.isfinite(low)
    filled[1:-1] |= filled[:-2] & filled[2:]
    long = np.zeros(size, dtype=bool)
    for first, last in _runs(filled):
        long[first:last] = high[first:last].max() - low[first:last].min() >= least
    return long[cell]


def _objects(along, off, cable, part, beside, away, size, strays) -> tuple:
    """(how many, how close) of the points on a surface in the stretches,
    each ``size`` metres long, that have enough of them right ``beside`` a
    cable or farther ``away``. ``strays``: for each cable, how far from it the
    stray points of the other stretches lie. An object begins where there are
    more points up to that distance from a cable than these have on the same
    length, or beyond their reach."""
    here = beside | away
    clean = np.count_nonzero(~here) * size
    makes_it = np.where(off >= BESIDE_CLOSE, away[part], beside[part])
    number, closest = 0, np.inf
    for first, last in _runs(here):
        own = (part >= first) & (part < last)
        low, high = along[own & makes_it].min() - 0.5, along[own & makes_it].max() + 0.5
        begins = np.sort(off[own & makes_it & (off >= STRAY)])[:1].tolist()
        own &= (along >= low) & (along <= high)
        for c in np.unique(cable[own]):
            near = np.sort(off[own & (cable == c)])
            expected = np.searchsorted(strays[c], near, side="right") * (high - low) / clean if clean else np.zeros(len(near))
            least = 2 if clean and len(strays[c]) else 0                # (one or two can be stray points by chance)
            begins += near[np.arange(1, len(near) + 1) > expected + 3.0 * np.sqrt(expected) + least][:1].tolist()
        if begins:
            number += int(np.count_nonzero(own))
            closest = min(closest, *begins)
    return number, closest


def accepted(question, answers):
    """Whether the reviewer accepted this question, as it was or worse."""
    for answer in answers or ():
        if answer.get("kind") != question["kind"]:
            continue
        if question["kind"] == EMPTY:
            return True
        if question["kind"] == MISSING:
            if question["have"] >= answer["have"] and question["want"] <= answer["want"]:
                return True
        elif question["percent"] <= answer["percent"] + 2 and question.get("along", 0) <= answer.get("along", 0) + 10:
            return True
    return False


WIRE_COUNTS = ("wire_left", "wire_on", "wire_along", "wire_far", "wire_objects", "wire_object_at", "wire_clear")


def counts_of(found, on) -> tuple:
    """What left_over found of a span, in the order of WIRE_COUNTS."""
    return found["left"], int(on), found["along"], found["far"], found["objects"], found["object_at"], found["clear"]


def classes_in_words(codes) -> str:
    """class 1 / classes 1 and 64 / classes 1, 13 and 64"""
    codes = [str(code) for code in codes]
    return ("classes " if len(codes) > 1 else "class ") + " and ".join(
        ([", ".join(codes[:-1])] if len(codes) > 1 else []) + codes[-1:])


def side_unseen(span) -> bool:
    """Whether a stretch beside the cables of a span was not scanned."""
    gap, seen = span.get("side_gap") or 0.0, span.get("side_seen")
    return gap > GAP_BELOW or (seen is not None and seen < SEEN_FULL and gap >= 5.0)


def wire_between(span, supports, points) -> int:
    """How many wire points (in the order of x) lie between the two supports
    of a span without conductors."""
    corridor = _Corridor(span, supports, [])
    if corridor.length < 1.0:
        return 0
    index, along, across = corridor.among(points)
    share = along / corridor.length
    return int(np.count_nonzero((across < 4.0) & (share > 0.05) & (share < 0.95) & (points[index, 2] > corridor.bottom)
                                & (points[index, 2] < corridor.top)))


def wire_of(span) -> tuple:
    """What the last measure found of the wire points of a span (see judge)."""
    return tuple(span.get(name) or 0 for name in WIRE_COUNTS)


def no_line(span) -> bool:
    """Whether the reviewer said that no line hangs at this span."""
    return any(answer.get("kind") == EMPTY and answer.get("gone") for answer in span.get("accepted") or ())


def share_of(cable, conductors, name="seen") -> float:
    """The share of a cable that ``name`` gives for each of its parts."""
    length = [max(conductors[k]["drawn"][1] - conductors[k]["drawn"][0], 1e-6) for k in cable]
    return sum((conductors[k].get(name) or 0.0) * size for k, size in zip(cable, length)) / sum(length)


def closest_of(span, what, supports) -> str:
    """Of objects that a span only counts: in how many places, how close, and where the closest is."""
    places, where = span.get(f"{what}_places") or 1, span.get(f"{what}_where")
    text = (f" in {places} places" if places > 1 else "") + f", the closest at {span.get(f'{what}_at') or 0.0:.2f} m"
    first, last = span["supports"]
    if where and max(first, last) >= 0:               # (from which end would it be, when no support is known?)
        start = supports[first]["name"] if first >= 0 else "the open end"
        text += f", {max(where[0], 0.0):.0f} m from {start}"
    return text + (f" where {where[1]} stands" if where and where[1] else "")


def judge(state, line_of, measured, wire, known=None):
    """The status of every span: [{"status", "reasons", "questions",
    "cables", "bare"}].

    ``line_of(k)``: the Conductor of number k; ``measured``: the numbers of
    the conductors that are (or will be) measured; ``wire(i)``: how many wire
    points of span i are on no conductor and on one, and what left_over says
    of the first (see wire_of). Everything else is read from the
    records of ``state``: what was seen below and beside ("cloud_seen",
    "ground_seen", "side_seen": shares, "cloud_gap", "ground_gap",
    "side_gap": metres), the objects of a class in none of the lists
    ("unlisted": points, "unlisted_at": the closest, "unlisted_places": how
    many, "unlisted_where": metres along the span of the closest and the
    support that stands there, "unlisted_classes", "unlisted_held": the
    closest beside a support), those of the pole class away from its supports
    ("posts", "posts_at", "posts_places", "posts_where") and
    "accepted" of a span,
    "seen", "status" and "goes_on" of a conductor. ``known``: {span: what
    cables_of gave}, kept by the caller for the spans that did not change."""
    known = {} if known is None else known
    spans, supports, conductors = state["spans"], state["supports"], state["conductors"]
    reach = as_typed(float((state.get("settings") or {}).get("far") or 0.0))
    members = {}
    for k in measured:
        members.setdefault(conductors[k]["span"], []).append(k)
    found, cables, whole = [], [], []
    for i, span in enumerate(spans):
        own = members.get(i, [])
        a, b = span["supports"]
        bare = 0.0
        if a >= 0 and b >= 0:
            if i not in known:
                p, q = ((supports[s]["x"], supports[s]["y"]) for s in (a, b))
                parts = joined_ends(own, state, line_of)
                known[i] = (*cables_of([[drawn_over(line_of(k), conductors[k]["drawn"], p, q) for k in cable]
                                        for cable in parts], math.hypot(p[0] - q[0], p[1] - q[1])), parts)
        else:
            if i not in known:
                parts = joined_ends(own, state, line_of)
                support = supports[max(a, b)] if max(a, b) >= 0 else None
                known[i] = (len(parts), max((holes_of(cable, state, line_of, support) for cable in parts), default=0.0),
                            parts)
        number, bare, parts = known[i]
        whole.append(parts)
        cables.append(number)
        found.append({"cables": number, "bare": bare if bare > 1.0 else 0.0})
    fewer = fewer_than_beside(spans, cables)
    changes = fewer_from_here(spans, cables, fewer)
    named = {c["span"] for c in conductors if not c.get("deleted")}
    for i, (span, out) in enumerate(zip(spans, found)):
        records = [conductors[k] for k in members.get(i, [])]
        hard, questions, part, short, notes, near, other, unnamed, masts, guess, air = ([] for _ in range(11))
        left, on, along, far, objects, object_at, clear = wire(i)
        if not records and i not in named and min(span["supports"]) < 0:
            hard.append("its cables were joined with those of another span")
        elif not records:
            questions.append({"kind": EMPTY, "text": (
                "every conductor was rejected: nothing is measured" if i in named
                else "wire points lie between these supports, but no conductor goes from one to the other: nothing was measured"
                if left or span.get("wire_there") else
                "no wire point lies between these supports: nothing was measured")})
        elif span.get("cloud_seen") is None:
            hard.append("it was not measured yet")
        elif min(share_of(cable, conductors) for cable in whole[i]) < MOSTLY_UNSEEN:
            hard.append("a conductor is mostly without points")
        cloud, ground = span.get("cloud_seen") or 0.0, span.get("ground_seen") or 0.0
        if records and span.get("cloud_seen") is not None and cloud < CLOUD_LEAST:
            hard.append("there is no point of any object or of the ground under most of the span")
        if i in fewer and records:
            questions.append({"kind": MISSING, "have": cables[i], "want": fewer[i],
                              "text": f"{cables[i]} conductor(s), but {fewer[i]} in the span next to it: one may be "
                                      "missing"})
        # (A tenth of what one cable has is enough where it is no noise.)
        tenth = min(0.05, 0.10 / max(cables[i], 1))
        if records and (left > max(20, 0.05 * on) or clear > max(20, tenth * on) or along >= ALONG_LEAST):
            percent, share = int(round(100.0 * left / max(left + on, 1))), int(round(100.0 * along))
            where = (f"wire points along {share} % of the span, up to {far:.1f} m from its cables," if along >= ALONG_LEAST
                     else f"{percent} % of its wire points")
            questions.append({"kind": WIRE, "percent": percent, "along": share,
                              "text": f"{where} are on no conductor: one may be missing"})
        goes_on = sum(bool(r.get("goes_on")) for r in records)
        taken = sum(bool(r.get("goes_on") and r.get("taken")) for r in records)
        if records and min(span["supports"]) < 0 and state.get("assumes"):
            guess.append("the support at its open end was not seen: the assumed sag and swing are estimated there, and "
                         "can be too small or too large")
        if goes_on > taken:
            short.append(f"{goes_on - taken} conductor(s) stop inside the point cloud: what lies beyond was not measured")
        if taken:
            short.append(f"{taken} conductor(s) stop where points of another class, such as building, go on along the "
                         "cable: a classifier can take a part of a cable for something else, and what lies beyond was "
                         "not measured")
        if out["bare"]:
            short.append(f"a cable is not drawn over {out['bare']:.0f} m of the span: what is close to it there was "
                         "not measured")
        if records and cloud >= CLOUD_LEAST and (cloud < SEEN_FULL or (span.get("cloud_gap") or 0.0) > GAP_BELOW):
            part.append(f"there is no point at all under {100.0 * (1.0 - cloud):.0f} % of the span (longest stretch "
                        f"{span.get('cloud_gap') or 0.0:.0f} m)")
        if records and cloud >= CLOUD_LEAST and (ground < SEEN_FULL or (span.get("ground_gap") or 0.0) > GAP_BELOW):
            part.append(f"the ground was not seen under {100.0 * (1.0 - ground):.0f} % of the span (longest stretch "
                        f"{span.get('ground_gap') or 0.0:.0f} m): the height above ground is not known there")
        aside = span.get("side_seen") if span.get("side_seen") is not None else 1.0
        if records and cloud >= CLOUD_LEAST and side_unseen(span):
            near.append(f"nothing was scanned {reach} beside the cables, on one or both sides, along "
                        f"{100.0 * (1.0 - aside):.0f} % of the span (longest stretch {span.get('side_gap') or 0.0:.0f} m): "
                        "what is close there is not known")
        if records and (span.get("air") or 0.0) >= AIR_LEAST:
            air.append(f"points of the building class hang in the air beside the conductors along {span['air']:.0f} m of the "
                       "span: conductors that a classifier took for a building look like that; no conductor was drawn "
                       "there, and what is close to them is not known")
        if records and objects:
            other.append(f"{objects} wire points that are not on a cable, the closest about {object_at:.1f} m from a "
                         "conductor, were not measured: a tree or a roof with the wire class looks like that")
        if records and span.get("unlisted"):
            at, beside = span.get("unlisted_at") or 0.0, span.get("unlisted_held")
            unnamed.append(f"{span['unlisted']} points of {classes_in_words(span.get('unlisted_classes') or ())} lie closer "
                           f"than {reach} to a conductor away from its supports{closest_of(span, 'unlisted', supports)}"
                           + (f" (beside a support they come to {beside:.2f} m, where insulators and arms look the same)"
                              if beside is not None and beside < at else "")
                           + ", and were not measured: their class is in none of the lists")
        if records and span.get("posts"):
            masts.append(f"{span['posts']} points of the pole class lie closer than {reach} to a conductor away from "
                         f"its supports{closest_of(span, 'posts', supports)}, and were not measured: a lamp, another pole "
                         "(also one of the line itself, where the cable does not bend) or a tree with the pole class looks "
                         "like that")
        at_wall = sum(bool(r.get("at_building")) for r in records)
        if at_wall:
            notes.append(f"{at_wall} conductor(s) end at a building")
        if i in changes:
            notes.append(f"{cables[i]} cable(s) here, and {cables[changes[i]]} in the span next to it "
                         f"({spans[changes[i]]['name']})")
        approved = [r["reasons"] for r in records if r["status"] == "approved" and r.get("reasons")]
        remarks = []
        if approved:
            said = "; ".join(sorted({reason for reasons in approved for reason in reasons}))
            remarks.append(f"{len(approved)} conductor(s) approved with a remark: {said}")
        check = sum(r["status"] == TO_CHECK for r in records)
        # An answer is forgotten when its question is gone: asked again
        # later, it is about something else.
        kinds = {q["kind"] for q in questions}
        if any(answer.get("kind") not in kinds for answer in span.get("accepted") or ()):
            span["accepted"] = [answer for answer in span["accepted"] if answer.get("kind") in kinds]
        still = [q for q in questions if not accepted(q, span.get("accepted"))]
        out["questions"] = questions
        out["open"] = still
        # Why a span is measured in part: its cables, what is below or beside them, or objects of a wrong class or none.
        out["part"] = [name for name, some in (("cables", short), ("below", part), ("assumed", guess), ("beside", near),
                                               ("air", air), ("objects", other),
                                               ("unlisted", unnamed), ("posts", masts)) if some]
        gone = no_line(span)
        asked = [q["text"] + ("" if q in still else ANSWERED[q["kind"] == EMPTY and gone]) for q in questions]
        out["reasons"] = (hard + ([f"{check} conductor(s) to check"] if check else []) + short + part + guess + near + air + other + unnamed
                          + masts + notes + remarks + asked)
        if hard or not records:
            out["status"] = NOT_ASSESSED
        elif check or still:
            out["status"] = TO_CHECK
        else:
            out["status"] = PARTLY if short or part or guess or near or air or other or unnamed or masts else MEASURED
    return found
