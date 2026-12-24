"""Supports, spans and lines from the traced conductors (numpy and scipy).

A support comes from the pole class when a conductor ends at its points.
Where no pole was classified, it comes from the conductors: several cables
that change spans side by side are held by something. Every end of a
conductor says how it was placed: "pole", "conductors" or "open" (the cable
leaves the cloud, or its support is unknown).

Coordinates are metres, heights up.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

# Loaded under this name by the engine (it runs outside the plugin package).
trace = sys.modules["alc_powerline_trace"]

POLE_LINK = 1.6                 # points of one pole are this close in plan
POLE_POINTS = 8
POLE_HEIGHT = 3.0
REACH_POLE = 1.6                # a conductor end this close to a pole point is held there
EXTEND = 15.0                   # longest stretch without points up to a support
ACROSS_SUPPORT = 9.0            # conductors side by side on one support
SPAN_ACROSS = 15.0
SHORT_LOOSE = 12.0              # a loose piece of wire shorter than this belongs to no line


@dataclass
class Support:
    x: float
    y: float
    top: float
    base: float                 # nan when no pole point tells it
    source: str                 # "pole class" or "conductors"
    points: int = 0
    radius: float = 0.0
    name: str = ""


@dataclass
class End:
    owner: int
    side: int                   # 0: start, 1: end
    xyz: np.ndarray
    out: np.ndarray             # plan direction, away from the conductor
    support: int = -1
    mate: int = -1              # the end of another conductor that goes on from here
    how: str = "open"


@dataclass
class Span:
    supports: tuple             # (first, second); second is -1 for an open span
    members: list = field(default_factory=list)
    line: int = -1
    name: str = ""


def poles(points):
    """One support per tall group of pole points; the thinned points and the
    support each belongs to (-1: none)."""
    if len(points) == 0:
        return [], np.empty((0, 3)), np.empty(0, np.int64)
    p, count = trace.thin(points, 0.25)
    label = trace.groups(len(p), cKDTree(p[:, :2]).query_pairs(POLE_LINK, output_type="ndarray"))
    supports, owner = [], np.full(len(p), -1, dtype=np.int64)
    order = np.argsort(label, kind="stable")
    _, first = np.unique(label[order], return_index=True)
    for index in np.split(order, first[1:]):
        q = p[index]
        low, high = (np.percentile(q[:, 2], [1, 99.5]) if len(q) > 50
                     else (q[:, 2].min(), q[:, 2].max()))
        if len(q) < POLE_POINTS or high - low < POLE_HEIGHT:
            continue
        x, y = np.median(q[:, :2], axis=0)
        radius = float(np.percentile(np.hypot(q[:, 0] - x, q[:, 1] - y), 95))
        owner[index] = len(supports)
        supports.append(Support(float(x), float(y), float(high), float(low), "pole class",
                                int(count[index].sum()), radius))
    return supports, p, owner


def split_at_poles(pieces, p, owner, near=0.7, clear=5.0):
    """A conductor that runs through the points of a pole may be held by it:
    it is cut there when the two sides are two curves. (A tight cable crosses
    a pole with a small change of slope, which the cut of the strands does
    not see. A tree under the line that was classified as a pole changes
    nothing in the cable, and does not cut it.)"""
    held = owner >= 0
    if not held.any():
        return pieces
    q, own = p[held], owner[held]
    tree = cKDTree(q)
    out = []
    for piece in pieces:
        curve = piece.curve
        u = np.arange(curve.start + clear, curve.end - clear, 0.4)
        cuts = []
        if len(u):
            distance, index = tree.query(piece.line.world(u), distance_upper_bound=near)
            ok = np.isfinite(distance)
            at = np.where(ok, own[np.where(ok, index, 0)], -1)
            for k in np.unique(at[ok]):
                mine = np.flatnonzero(at == k)
                cuts.append(float(u[mine[np.argmin(distance[mine])]]))
        if not cuts:
            out.append(piece)
            continue
        along = piece.line.local(piece.xyz)[0]
        bounds = [-np.inf, *sorted(cuts), np.inf]
        parts = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            inside = (along > a) & (along < b)
            if inside.sum() >= 6 and np.ptp(along[inside]) > 3.0:
                part = trace.piece(piece.xyz[inside], piece.weight[inside])
                if part is not None:
                    parts.append(part)
        if len(parts) != len(bounds) - 1 or not trace.bends(piece):
            out.append(piece)
            continue
        joined = parts[:1]
        for part in parts[1:]:
            both = trace.piece(np.vstack([joined[-1].xyz, part.xyz]),
                               np.concatenate([joined[-1].weight, part.weight]))
            if both is not None and not trace.bends(both):
                joined[-1] = both
            else:
                joined.append(part)
        out += joined
    return out


def ends_of(pieces):
    ends = []
    for k, piece in enumerate(pieces):
        places = piece.ends()
        for side in (0, 1):
            ends.append(End(k, side, places[side], piece.axis * (1 if side else -1)))
    return ends


def pair_ends(ends, reach=6.0, rise=1.5, turn=100.0):
    """The conductor that goes on beyond a support, when both ends agree."""
    if len(ends) < 2:
        return
    xy = np.array([end.xyz[:2] for end in ends])
    tree = cKDTree(xy)
    choice = {}
    for i, end in enumerate(ends):
        best = None
        for j in tree.query_ball_point(xy[i], reach):
            other = ends[j]
            straight = float(-(end.out @ other.out))          # 1: straight on
            if (other.owner == end.owner or abs(other.xyz[2] - end.xyz[2]) > rise
                    or straight < np.cos(np.radians(turn))):
                continue
            cost = float(np.linalg.norm(other.xyz - end.xyz)) + 1.5 * (1 - straight)
            if best is None or cost < best[0]:
                best = (cost, j)
        if best is not None:
            choice[i] = best[1]
    for i, j in choice.items():
        if choice.get(j) == i:
            ends[i].mate = j


def attach(ends, p, owner, ahead=6.0):
    """Ends that arrive at a pole: one of its points is close to the end, or
    just beyond it (the insulator is often not classified)."""
    held = owner >= 0
    if held.any():
        q, own = p[held], owner[held]
        tree = cKDTree(q)
        steps = np.linspace(-1.0, ahead, 15)
        for end in ends:
            path = end.xyz + np.column_stack([np.outer(steps, end.out), np.zeros(len(steps))])
            distance, index = tree.query(path, distance_upper_bound=REACH_POLE)
            ok = np.isfinite(distance)
            if ok.any():
                k = int(np.argmin(np.where(ok, distance + 0.3 * np.abs(steps), np.inf)))
                end.support, end.how = int(own[index[k]]), "pole"
    for end in ends:
        if end.support < 0 and end.mate >= 0 and ends[end.mate].how == "pole":
            end.support, end.how = ends[end.mate].support, "pole"


def attach_beside(ends, supports, along=3.5, below=5.0):
    """Ends held by an arm that was not classified: the pole stands beside
    the cable, not at its end. Taken only where the cable changes spans, or
    where the cable beside it is held by the same pole."""
    if not supports:
        return
    place = np.array([[s.x, s.y] for s in supports])
    tops = np.array([s.top for s in supports])
    tree = cKDTree(place)

    def candidates(end):
        near = tree.query_ball_point(end.xyz[:2], ACROSS_SUPPORT + along)
        out = []
        for k in near:
            d = place[k] - end.xyz[:2]
            ahead = float(d @ end.out)
            aside = float(np.hypot(*d) ** 2 - ahead ** 2) ** 0.5 if np.hypot(*d) > abs(ahead) else 0.0
            if abs(ahead) <= along and aside <= ACROSS_SUPPORT and tops[k] > end.xyz[2] - below:
                out.append((aside + abs(ahead), k))
        return sorted(out)

    for end in ends:
        if end.support < 0 and end.mate >= 0:
            found = candidates(end)
            if found:
                other = ends[end.mate]
                end.support, end.how = found[0][1], "pole"
                other.support, other.how = found[0][1], "pole"
    held = {}
    for end in ends:
        if end.support >= 0:
            held.setdefault(end.support, []).append(end)
    for end in ends:
        if end.support < 0:
            for _, k in candidates(end):
                if any(abs(float(other.out @ end.out)) > 0.99 for other in held.get(k, ())):
                    end.support, end.how = k, "pole"
                    break


def infer_supports(ends, supports, along=3.0):
    """Supports without pole points, from the conductors they hold."""
    index = [i for i, end in enumerate(ends) if end.support < 0 and end.mate > i
             and ends[end.mate].support < 0]
    if not index:
        return
    place = np.array([0.5 * (ends[i].xyz + ends[ends[i].mate].xyz) for i in index])
    axis = np.array([ends[i].out - ends[ends[i].mate].out for i in index])
    axis /= np.maximum(np.linalg.norm(axis, axis=1), 1e-9)[:, None]
    pairs = cKDTree(place[:, :2]).query_pairs(ACROSS_SUPPORT, output_type="ndarray")
    if len(pairs):
        d = place[pairs[:, 1], :2] - place[pairs[:, 0], :2]
        off = np.maximum(np.abs((d * axis[pairs[:, 0]]).sum(axis=1)),
                         np.abs((d * axis[pairs[:, 1]]).sum(axis=1)))
        pairs = pairs[off < along]
    label = trace.groups(len(index), pairs)
    for k in np.unique(label):
        members = np.flatnonzero(label == k)
        x, y, _ = place[members].mean(axis=0)
        radius = float(np.max(np.hypot(place[members, 0] - x, place[members, 1] - y)))
        supports.append(Support(float(x), float(y), float(place[members, 2].max()), float("nan"),
                                "conductors", 0, radius))
        for i in members:
            for end in (ends[index[i]], ends[ends[index[i]].mate]):
                end.support, end.how = len(supports) - 1, "conductors"


def spans_of(pieces, ends, angle=8.0):
    """Conductors between the same two supports make a span; open ones are
    grouped by their support and direction. Returns the spans, and the pieces
    whose two ends are at one support (jumpers)."""
    closed, rest, jumpers = {}, [], []
    for k in range(len(pieces)):
        a, b = ends[2 * k].support, ends[2 * k + 1].support
        if a >= 0 and b >= 0:
            if a == b:
                jumpers.append(k)
            else:
                closed.setdefault((min(a, b), max(a, b)), []).append(k)
        else:
            rest.append((k, max(a, b)))
    spans = [Span(key, members) for key, members in closed.items()]
    pairs = []
    for i, (k, s) in enumerate(rest):
        for j, (m, t) in enumerate(rest[:i]):
            p, q = pieces[k], pieces[m]
            if s != t or abs(p.axis @ q.axis) < np.cos(np.radians(angle)):
                continue
            u, v, _ = p.line.local(q.ends())
            shared = min(u.max(), p.curve.end) - max(u.min(), p.curve.start)
            if np.abs(v).min() > SPAN_ACROSS or shared < 0.4 * min(p.length, q.length):
                continue
            if s >= 0:
                away = [ends[2 * n + (1 if ends[2 * n].support >= 0 else 0)].out for n in (k, m)]
                if away[0] @ away[1] < 0:              # on two sides of the support
                    continue
            elif np.abs(v).min() > 4.0:
                continue
            pairs.append((i, j))
    label = trace.groups(len(rest), pairs)
    for g in np.unique(label) if rest else []:
        members = [rest[i] for i in np.flatnonzero(label == g)]
        spans.append(Span((members[0][1], -1), [k for k, _ in members]))
    return spans, jumpers


def tidy(spans, pieces, supports, joined=0.12):
    """In each span between two supports: join the parts of one conductor
    whatever the gap, and drop the fragments that lie on another conductor.
    Returns the indices of the pieces that were dropped or joined."""
    gone = set()
    for span in spans:
        if span.supports[1] < 0:
            continue
        a, b = (supports[k] for k in span.supports)
        length = float(np.hypot(a.x - b.x, a.y - b.y))
        members = sorted(span.members, key=lambda k: -pieces[k].length)
        kept = []
        for k in members:
            part = pieces[k]
            absorbed = False
            for m in kept:
                whole = pieces[m]
                if part.length >= 0.8 * length:
                    break
                u, off = whole.line.aside(part.some())
                apart = max(u.min() - whole.curve.end, whole.curve.start - u.max())
                if apart < -0.5 * part.length:
                    # Side by side: a fragment on a conductor, not a second one.
                    if np.median(off) < max(0.3, 3 * whole.curve.scatter) and part.length < 0.4 * length:
                        absorbed = True
                        break
                    continue
                if whole.length + part.length > 1.1 * length or not trace._one_parabola(whole, part, joined):
                    continue
                both = trace.piece(np.vstack([whole.xyz, part.xyz]),
                                   np.concatenate([whole.weight, part.weight]))
                if both is None:
                    continue
                limit = max(joined, 1.5 * max(whole.curve.scatter, part.curve.scatter))
                if (both.curve.scatter < limit and not trace.bends(both) and
                        max(np.median(both.line.aside(q.xyz)[1]) for q in (whole, part)) < limit):
                    pieces[m] = both
                    absorbed = True
                    break
            if absorbed:
                gone.add(k)
            else:
                kept.append(k)
        span.members = kept
    return gone


def reach_supports(spans, pieces, supports):
    """How far each conductor is drawn: to its supports, over at most EXTEND
    without points. Returns {piece: (first, last)} along its own axis."""
    drawn = {}
    for span in spans:
        for k in span.members:
            piece = pieces[k]
            low, high = piece.curve.start, piece.curve.end
            for s in span.supports:
                if s < 0:
                    continue
                at = float(piece.line.local(np.array([supports[s].x, supports[s].y, 0.0]))[0])
                if at < 0.5 * (low + high):
                    if low - at < EXTEND:
                        low = min(at, low)
                elif at - high < EXTEND:
                    high = max(at, high)
            drawn[k] = (low, high)
    return drawn


def without_ghosts(pieces, near=0.45, thin_share=0.2, shared=0.7):
    """Leave out the curves made of stray points around a real cable: beside
    a longer conductor along most of their length, with far fewer points per
    metre than it has."""
    if len(pieces) < 2:
        return pieces
    rate = np.array([piece.weight.sum() / max(piece.length, 1.0) for piece in pieces])
    middle = np.array([piece.ends().mean(axis=0)[:2] for piece in pieces])
    half = np.array([0.5 * piece.length for piece in pieces])
    keep = []
    for i, piece in enumerate(pieces):
        ghost = False
        path = piece.line.world(np.linspace(piece.curve.start, piece.curve.end, 15))
        close = np.flatnonzero((np.hypot(*(middle - middle[i]).T) < half + half[i])
                               & (rate * thin_share > rate[i]))
        for j in close:
            host = pieces[j]
            if j == i or host.length < 0.8 * piece.length:
                continue
            u, off = host.line.aside(path)
            beside = (u > host.curve.start - 1.0) & (u < host.curve.end + 1.0)
            if beside.mean() >= shared and np.median(off[beside]) < near:
                ghost = True
                break
        if not ghost:
            keep.append(piece)
    return keep


def _turn(at, a, b):
    """Degrees by which a line turns at ``at``, coming from a and going to b."""
    u, v = np.subtract(at, a), np.subtract(b, at)
    c = (u @ v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def spans_without_wire(spans, supports, pieces, turn=50.0, longer=1.6, straight=12.0):
    """Two supports where cables end that point at each other: the cables
    between them are not in the wire class. As far apart as a span is long,
    or farther when they lie on one straight line; poles without cables on
    the way divide it. Or a pole without any cable that stands where the next
    support of a line would be, and the ones after it. Such a span has no
    conductor; it is in the result, as not assessed. A branch that leaves a
    support is not its line going on, and a line can end at the support of
    another one. Returns the number of such spans."""
    at = {}
    for i, span in enumerate(spans):
        for s in span.supports:
            if s >= 0:
                at.setdefault(s, []).append(i)

    def far_end(i, s):
        a, b = spans[i].supports
        other = b if s == a else a
        if other >= 0:
            return np.array([supports[other].x, supports[other].y])
        ends = np.vstack([pieces[k].ends() for k in spans[i].members])[:, :2]
        return ends[np.argmax(np.hypot(ends[:, 0] - supports[s].x, ends[:, 1] - supports[s].y))]

    last = []                                   # (support, direction of the line there, length of its span)
    for s, members in at.items():
        here = np.array([supports[s].x, supports[s].y])
        for i in members:
            came = far_end(i, s)
            if any(j != i and _turn(here, came, far_end(j, s)) < 50.0 for j in members):
                continue
            d = here - came
            last.append((s, d / max(np.linalg.norm(d), 1e-9), float(np.linalg.norm(d))))
    alone = [s for s, q in enumerate(supports) if s not in at and q.source == "pole class"]
    place = np.array([[supports[s].x, supports[s].y] for s in alone]).reshape(-1, 2)
    options = []
    for x, (s, d, length) in enumerate(last):
        for y in range(x):
            t, e, other = last[y]
            way = np.array([supports[t].x - supports[s].x, supports[t].y - supports[s].y])
            far = float(np.linalg.norm(way))
            if s == t or far < 5.0 or far > 1500.0:
                continue
            way = way / far
            least = min(way @ d, -way @ e)
            usual = far <= longer * max(length, other) + 10.0
            if least >= math.cos(math.radians(turn if usual else straight)):
                between = _on_the_way(supports[s], way, far, supports, alone, place) if len(alone) else []
                # Far apart and nothing between: two lines that happen to be in line, or a long span.
                if usual or between or far <= 4.0 * max(length, other):
                    options.append((far, x, y, between))
    taken, count = set(), len(spans)
    for _far, x, y, between in sorted(options, key=lambda option: option[0]):
        if x not in taken and y not in taken:
            taken |= {x, y}
            chain = [last[x][0], *between, last[y][0]]
            spans.extend(Span((a, b)) for a, b in zip(chain[:-1], chain[1:]))
    # A pole alone: straight ahead, as far as the last span is long, and as
    # tall as the last support. (Lamps and signs are poles as well.)
    used = {s for span in spans[count:] for s in span.supports}
    for x, (s, d, length) in enumerate(last):
        first = s
        for _more in range(40):
            free = [n for n, p in enumerate(alone) if p not in used]
            if x in taken:
                break
            way = place[free].reshape(-1, 2) - [supports[s].x, supports[s].y]
            far = np.hypot(way[:, 0], way[:, 1])
            tall = np.array([_height(supports[alone[n]]) for n in free], dtype=float) >= 0.6 * _height(supports[first])
            ahead = np.flatnonzero((way @ d >= math.cos(math.radians(15.0)) * far) & (far > max(0.5 * length, 15.0))
                                   & (far < 1.5 * length) & tall)
            if not len(ahead):
                other = _line_ahead(s, d, length, supports, at, spans) if s == first else None
                if other is not None:
                    spans.append(Span((s, other)))
                break
            best = int(ahead[np.argmin(far[ahead])])
            found = alone[free[best]]
            spans.append(Span((s, found)))
            used.add(found)
            d, length, s = way[best] / far[best], float(far[best]), found
    return len(spans) - count


def _line_ahead(s, d, length, supports, at, spans):
    """The support of another line where a line that ends at ``s`` would
    begin: straight ahead, as far as its last span is long. None when there
    is no such support, or a span between the two already."""
    joined = {t for i in at[s] for t in spans[i].supports} | {
        t for span in spans if s in span.supports for t in span.supports}
    best = None
    for t in at:
        way = np.array([supports[t].x - supports[s].x, supports[t].y - supports[s].y])
        far = float(np.linalg.norm(way))
        if t in joined or not max(0.5 * length, 15.0) < far < 1.5 * length:
            continue
        if way @ d >= math.cos(math.radians(8.0)) * far and (best is None or far < best[0]):
            best = (far, t)
    return None if best is None else best[1]


def _on_the_way(first, way, far, supports, alone, place, aside=6.0):
    """Poles without cables between two supports, in their order."""
    d = place - [first.x, first.y]
    along, off = d @ way, np.abs(d[:, 1] * way[0] - d[:, 0] * way[1])
    index = np.flatnonzero((along > 10.0) & (along < far - 10.0) & (off < aside))
    index = [n for n in index if _height(supports[alone[n]]) >= 0.6 * _height(first)]
    return [alone[n] for n in sorted(index, key=lambda n: along[n])]


def _height(support):
    return support.top - support.base if not math.isnan(support.base) else 0.0


def name_lines(spans, supports, pieces):
    """Chains of spans make lines; supports are numbered along them (S1, S2...)
    and spans are named by their line and supports (L1 S3-S4)."""
    def far_end(span):
        """Plan place of the open end of an open span."""
        ends = np.vstack([pieces[k].ends() for k in span.members])[:, :2]
        first = supports[span.supports[0]] if span.supports[0] >= 0 else None
        if first is None:
            return ends[0]
        return ends[np.argmax(np.hypot(ends[:, 0] - first.x, ends[:, 1] - first.y))]

    at = {}
    for i, span in enumerate(spans):
        for s in span.supports:
            if s >= 0:
                at.setdefault(s, []).append(i)
    other = {}
    for i, span in enumerate(spans):
        a, b = span.supports
        for s in (a, b):
            if s < 0:
                continue
            t = b if s == a else a
            other[(i, s)] = (np.array([supports[t].x, supports[t].y]) if t >= 0 else far_end(span))
    follow = {}
    for s, members in at.items():
        here = np.array([supports[s].x, supports[s].y])
        options = []
        for x, i in enumerate(members):
            for j in members[:x]:
                turn = _turn(here, other[(i, s)], other[(j, s)])
                if turn < 100.0:
                    differ = abs(len(spans[i].members) - len(spans[j].members))
                    options.append((turn + 12.0 * differ, i, j))
        taken = set()
        for _, i, j in sorted(options):
            if i not in taken and j not in taken:
                taken |= {i, j}
                follow[(i, s)], follow[(j, s)] = j, i
    chains, seen = [], set()

    def walk(i, came):
        """Spans from span i away from support ``came``; and the supports passed."""
        chain, passed = [], []
        while i is not None and i not in seen:
            seen.add(i)
            chain.append(i)
            a, b = spans[i].supports
            onwards = b if a == came else a
            passed.append(onwards)
            came = onwards
            i = follow.get((i, onwards)) if onwards >= 0 else None
        return chain, passed

    starts = [(i, s) for i, span in enumerate(spans) for s in span.supports
              if s < 0 or (i, s) not in follow]
    starts += [(i, spans[i].supports[0]) for i in range(len(spans))]         # closed rings
    for i, s in starts:
        if i in seen:
            continue
        chain, passed = walk(i, s)
        chains.append((chain, [s] + passed))
    size = [sum(max((pieces[k].length for k in spans[i].members), default=0.0) for i in chain)
            for chain, _ in chains]
    number = 0
    for line, c in enumerate(sorted(range(len(chains)), key=lambda c: -size[c])):
        chain, passed = chains[c]
        for s in passed:
            if s >= 0 and not supports[s].name:
                number += 1
                supports[s].name = f"S{number}"
        for i, a, b in zip(chain, passed[:-1], passed[1:]):
            spans[i].line = line
            if a < 0 <= b:
                a, b = b, a
            spans[i].supports = (a, b)
            text = (supports[a].name if a >= 0 else "open", supports[b].name if b >= 0 else "open")
            spans[i].name = f"L{line + 1} {text[0]}-{text[1]}"
    # Two open spans can end up with one name (several cables leave one pole).
    count = {}
    for span in spans:
        count.setdefault(span.name, []).append(span)
    for name, same in count.items():
        if len(same) > 1:
            for n, span in enumerate(same):
                span.name = f"{name} ({n + 1})"
    return len(chains)


def build(pieces, pole_points):
    """Everything between the traced pieces and the named spans.

    Returns (pieces, supports, ends, spans, loose): ``loose`` are the pieces
    in no span, with the reason ("jumper", "short")."""
    supports, p, owner = poles(pole_points)
    pieces = split_at_poles(without_ghosts(pieces), p, owner)
    for _ in range(2):                         # once more after the parts were joined
        ends = ends_of(pieces)
        pair_ends(ends)
        attach(ends, p, owner)
        attach_beside(ends, supports)
        infer_supports(ends, supports)
        spans, jumpers = spans_of(pieces, ends)
        gone = tidy(spans, pieces, supports)
        if not gone:
            break
        pieces = [piece for k, piece in enumerate(pieces) if k not in gone]
        supports = [s for s in supports if s.source == "pole class"]
    else:
        ends = ends_of(pieces)
        pair_ends(ends)
        attach(ends, p, owner)
        attach_beside(ends, supports)
        infer_supports(ends, supports)
        spans, jumpers = spans_of(pieces, ends)
    loose = {k: "jumper" for k in jumpers}
    kept = []
    for span in spans:
        if span.supports == (-1, -1) and max(pieces[k].length for k in span.members) < SHORT_LOOSE:
            loose.update({k: "short" for k in span.members})
        else:
            kept.append(span)
    spans_without_wire(kept, supports, pieces)
    return pieces, supports, ends, kept, loose
