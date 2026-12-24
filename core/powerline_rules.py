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
STRETCH, IN_STRETCH, APART = 10.0, 3, 0.3       # a cable in pieces has some in many stretches of the span
ALONG_LEAST = 0.25

_LENGTH = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?) m\b")


def in_unit(text, unit) -> str:
    """A sentence of the engine, whose lengths are metres, in the unit of the tables."""
    if unit != "ft":
        return text

    def feet(match):
        digits = len(match.group(1).partition(".")[2])
        return f"{float(match.group(1)) / 0.3048:.{digits}f} ft"

    return _LENGTH.sub(feet, text)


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
    ends = {k: line_of(k).world(np.array(state["conductors"][k]["drawn"], dtype=float)) for k in own}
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


def short_of(k, state, line_of, measured):
    """Why a conductor that stops before its support needs a look: not when
    another piece of the same cable goes on from there."""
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
            goes_on = continuations([m for m in measured if state["conductors"][m]["span"] == record["span"]], state, line_of)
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

def left_over(state, line_of, points, surface, on, only=None) -> tuple:
    """What the wire ``points`` that are on no conductor say about each span:
    {"left": how many lie along it, "along": the share of its length where
    they do, away from its cables, "far": how far from its cables they lie}.
    ``surface``: which ones lie on a roof, a wall or in a tree. A point
    counts for one span, the one whose cables are nearest. ``on``: per span,
    how many points are on its conductors. ``only``: the spans to look at
    (all of them). Second value: how many points are along
    no span, and on no surface."""
    spans, supports = state["spans"], state["supports"]
    out = [{"left": 0, "along": 0.0, "far": 0.0} for _span in spans]
    if len(points) == 0 or not spans:
        return out, int(np.count_nonzero(~np.asarray(surface, dtype=bool)))
    order = np.argsort(points[:, 0], kind="stable")
    points, surface = np.asarray(points, dtype=np.float64)[order], np.asarray(surface, dtype=bool)[order]
    members = {}
    for k, record in enumerate(state["conductors"]):
        if record["status"] != "rejected" and not record.get("deleted"):
            members.setdefault(record["span"], []).append(k)
    nearest, which, station = np.full(len(points), np.inf), np.full(len(points), -1, dtype=np.int64), np.zeros(len(points))
    lengths, cable = np.ones(len(spans)), np.zeros(len(points), dtype=np.int64)
    for i in range(len(spans)) if only is None else sorted(only):
        span, own = spans[i], members.get(i, ())
        held = [supports[s] for s in span["supports"] if s >= 0]
        ends = [np.array([q["x"], q["y"]]) for q in held]
        paths = [line_of(k).world(np.linspace(*state["conductors"][k]["drawn"], 9)) for k in own]
        if paths:
            cloud = np.vstack(paths)
            bottom, top = cloud[:, 2].min() - BELOW, cloud[:, 2].max() + ABOVE
            if len(ends) < 2:
                anchor = ends[0] if ends else cloud[0, :2]
                ends = [anchor, cloud[np.argmax(np.hypot(*(cloud[:, :2] - anchor).T)), :2]]
        elif len(ends) == 2:
            tops = [q["top"] for q in held]
            cloud, bottom, top = None, min(tops) - 12.0, max(tops) + ABOVE
        else:
            continue
        base = [q["base"] for q in held if q.get("base") is not None]
        if base and cloud is not None:
            # (Close to the ground, a hedge or a fence is meant.)
            bottom = max(bottom, min(min(base) + 3.0, cloud[:, 2].min() - 3.0))
        way = ends[1] - ends[0]
        length = lengths[i] = float(np.hypot(*way))
        if length < 1.0:
            continue
        way = way / length
        side = np.array([-way[1], way[0]])
        wide = CORRIDOR + 2.0
        if cloud is not None:
            # As far beyond the outer cable as the next one of this line would hang.
            aside = np.sort([float(((path[:, :2] - ends[0]) @ side).mean()) for path in paths])
            wide = max(CORRIDOR, 1.3 * float(np.diff(aside).max(initial=0.0))) + float(
                np.abs((cloud[:, :2] - ends[0]) @ side).max())
        corners = np.array([end + sign * wide * side for end in ends for sign in (-1, 1)])
        first, last = np.searchsorted(points[:, 0], (corners[:, 0].min(), corners[:, 0].max()))
        index = np.arange(first, last)
        index = index[(points[index, 1] >= corners[:, 1].min()) & (points[index, 1] <= corners[:, 1].max())]
        if not len(index):
            continue
        p = points[index]
        d = p[:, :2] - ends[0]
        along, across = d @ way, np.abs(d @ side)
        far, beside = np.maximum(across, CLOSE_BY + 0.01), np.zeros(len(p), dtype=np.int64)
        if own:
            far = np.full(len(p), np.inf)
            for n, k in enumerate(own):
                line, (low, high) = line_of(k), state["conductors"][k]["drawn"]
                u, v, z = line.local(p)
                near = np.clip(u, low, high)
                off = np.sqrt((u - near) ** 2 + (v - line.curve.v(near)) ** 2 + (z - line.curve.z(near)) ** 2)
                beside[off < far] = n
                far = np.minimum(far, off)
        inside = (along > 0) & (along < length) & (across < wide) & (p[:, 2] > bottom) & (p[:, 2] < top)
        take = ((far <= CLOSE_BY) | (inside & ~surface[index])) & (far < nearest[index])
        index = index[take]
        nearest[index], which[index], station[index], cable[index] = far[take], i, along[take], beside[take]
    order = np.argsort(which, kind="stable")
    cuts = np.searchsorted(which[order], np.arange(len(spans) + 1))
    for i, (first, last) in enumerate(zip(cuts[:-1], cuts[1:])):
        own = order[first:last]
        if not len(own):
            continue
        out[i]["left"] = int(len(own))
        # Those of a cable in pieces lie all along the span; what is around
        # the attachments and at one object does not.
        length = lengths[i]
        own = own[(nearest[own] > APART) & (station[own] > 3.0) & (station[own] < length - 3.0)]
        parts = max(int(round(length / STRETCH)), 1)
        part = np.clip(station[own] / length * parts, 0, parts - 1).astype(np.int64)
        # Right beside a cable there is noise: as many as a tenth of what a cable has there.
        close, count = nearest[own] < 1.0, max(len(members.get(i, ())), 1)
        some = max(IN_STRETCH, 0.1 * float(on[i]) / count / parts)
        beside = np.bincount(part[close] * count + cable[own][close], minlength=parts * count).reshape(parts, count)
        filled = int(np.count_nonzero((beside >= some).any(axis=1)
                                      | (np.bincount(part[~close], minlength=parts) >= IN_STRETCH)))
        if filled >= 2:
            out[i]["along"] = round(filled / parts, 3)
            out[i]["far"] = round(float(np.percentile(nearest[own], 90)), 1)
    return out, int(np.count_nonzero((which < 0) & ~surface))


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


def wire_of(span) -> tuple:
    """What the last measure found of the wire points of a span (see judge)."""
    return tuple(span.get(name) or 0 for name in ("wire_left", "wire_on", "wire_along", "wire_far"))


def no_line(span) -> bool:
    """Whether the reviewer said that no line hangs at this span."""
    return any(answer.get("kind") == EMPTY and answer.get("gone") for answer in span.get("accepted") or ())


def share_of(cable, conductors, name="seen") -> float:
    """The share of a cable that ``name`` gives for each of its parts."""
    length = [max(conductors[k]["drawn"][1] - conductors[k]["drawn"][0], 1e-6) for k in cable]
    return sum((conductors[k].get(name) or 0.0) * size for k, size in zip(cable, length)) / sum(length)


def judge(state, line_of, measured, wire, known=None):
    """The status of every span: [{"status", "reasons", "questions",
    "cables", "bare"}].

    ``line_of(k)``: the Conductor of number k; ``measured``: the numbers of
    the conductors that are (or will be) measured; ``wire(i)``: how many wire
    points of span i are on no conductor and on one, and what left_over says
    of the first ("along", "far"). Everything else is read from the
    records of ``state``: what was seen below ("cloud_seen", "ground_seen":
    shares, "cloud_gap", "ground_gap": metres) and "accepted" of a span,
    "seen", "status" and "goes_on" of a conductor. ``known``: {span: what
    cables_of gave}, kept by the caller for the spans that did not change."""
    known = {} if known is None else known
    spans, supports, conductors = state["spans"], state["supports"], state["conductors"]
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
        hard, questions, part, short, notes = [], [], [], [], []
        left, on, along, far = wire(i)
        if not records and i not in named and min(span["supports"]) < 0:
            hard.append("its cables were joined with those of another span")
        elif not records:
            questions.append({"kind": EMPTY, "text": (
                "every conductor was rejected: nothing is measured" if i in named
                else f"no conductor could be made of the {left} wire points between these supports: nothing was measured"
                if left else "no wire point lies between these supports: nothing was measured")})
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
        if records and (left > max(20, 0.05 * on) or along >= ALONG_LEAST):
            percent, share = int(round(100.0 * left / max(left + on, 1))), int(round(100.0 * along))
            where = (f"wire points along {share} % of the span, up to {far:.1f} m from its cables," if along >= ALONG_LEAST
                     else f"{percent} % of its wire points")
            questions.append({"kind": WIRE, "percent": percent, "along": share,
                              "text": f"{where} are on no conductor: one may be missing"})
        goes_on = sum(bool(r.get("goes_on")) for r in records)
        if records and min(span["supports"]) < 0 and state.get("assumes"):
            part.append("the support at its open end was not seen: the assumed sag and swing are estimated there, and "
                        "can be too small or too large")
        if goes_on:
            short.append(f"{goes_on} conductor(s) stop inside the point cloud: what lies beyond was not measured")
        if out["bare"]:
            short.append(f"a cable is not drawn over {out['bare']:.0f} m of the span: what is close to it there was "
                         "not measured")
        if records and cloud >= CLOUD_LEAST and (cloud < SEEN_FULL or (span.get("cloud_gap") or 0.0) > GAP_BELOW):
            part.append(f"there is no point at all under {100.0 * (1.0 - cloud):.0f} % of the span (longest stretch "
                        f"{span.get('cloud_gap') or 0.0:.0f} m)")
        if records and cloud >= CLOUD_LEAST and (ground < SEEN_FULL or (span.get("ground_gap") or 0.0) > GAP_BELOW):
            part.append(f"the ground was not seen under {100.0 * (1.0 - ground):.0f} % of the span (longest stretch "
                        f"{span.get('ground_gap') or 0.0:.0f} m): the height above ground is not known there")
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
        # Why a span is measured in part: its cables, or what is below them.
        out["part"] = (["cables"] if short else []) + (["below"] if part else [])
        gone = no_line(span)
        asked = [q["text"] + ("" if q in still else ANSWERED[q["kind"] == EMPTY and gone]) for q in questions]
        out["reasons"] = (hard + ([f"{check} conductor(s) to check"] if check else []) + short + part + notes
                          + remarks + asked)
        if hard or not records:
            out["status"] = NOT_ASSESSED
        elif check or still:
            out["status"] = TO_CHECK
        else:
            out["status"] = PARTLY if short or part else MEASURED
    return found
