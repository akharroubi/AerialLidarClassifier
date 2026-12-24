"""The review of a "Power line clearance" result, without its interface.

A Review holds the state of a result folder (powerline_state.json) and the
points that go with it (powerline_points.npz), gives the points and curves
of a span in the frame of the span, and changes conductors: approve,
reject, fit again without some points or on some points only, move an
attachment, add with three places, join, divide. Every change can be
undone. ``save`` writes the state back; the tool measures again with it
(parameter REVIEW).

numpy only: it runs inside QGIS. Coordinates are metres from the origin of
the state, heights up. In the frame of a span, u runs from its first
support to the second, v is across (left positive) and z is the height.
"""
import copy
import json
import math
import os
from pathlib import Path

import numpy as np

from ..core.conductor import MIN_POINTS, Conductor, fit_conductor

STATE = "powerline_state.json"
POINTS = "powerline_points.npz"
HALF_WIDTH = 25.0               # of the strip of a span that is drawn
ON_CABLE = 0.5                  # wire points this close to clicked places are fitted
EXTEND = 15.0
UNDO_LEVELS = 60


# What the tool writes when a span seems to lack a conductor, when the
# ground under it was seen in part, and when its cables go on unseen.
MISSING = "may be missing"
GROUND = "the ground was not seen under"
MOST = "under most of"
GOES_ON = "stop inside the point cloud"
WITHIN = 2.5                    # a place of a curve this close to one of its points was seen
ASIDE = "powerline_corrections.unsaved.npz"


class ReviewError(Exception):
    """A change that cannot be made; the message says why."""


class Frame:
    """Coordinates along and across a span."""

    def __init__(self, first, last):
        d = np.asarray(last, dtype=float)[:2] - np.asarray(first, dtype=float)[:2]
        self.length = float(np.hypot(*d))
        self.origin = np.asarray(first, dtype=float)[:2]
        self.axis = d / self.length if self.length > 1e-9 else np.array([1.0, 0.0])

    def local(self, xyz):
        xyz = np.asarray(xyz, dtype=np.float64)
        d = xyz[..., :2] - self.origin
        return np.stack([d @ self.axis, d[..., 1] * self.axis[0] - d[..., 0] * self.axis[1],
                         xyz[..., 2]], axis=-1)

    def world(self, uvz):
        uvz = np.asarray(uvz, dtype=np.float64)
        x = self.origin[0] + uvz[..., 0] * self.axis[0] - uvz[..., 1] * self.axis[1]
        y = self.origin[1] + uvz[..., 0] * self.axis[1] + uvz[..., 1] * self.axis[0]
        return np.stack([x, y, uvz[..., 2]], axis=-1)


class Review:
    def __init__(self, folder):
        self.folder = Path(folder)
        try:
            self.state = json.loads((self.folder / STATE).read_text(encoding="utf-8"))
            with np.load(self.folder / POINTS, allow_pickle=False) as stored:
                self.wire = stored["wire"].astype(np.float64)
                self.owner = stored["wire_owner"].astype(np.int64).copy()
                self.near = stored["near"]
                self.near_code = stored["near_code"]
                self.pole = stored["pole"]
        except (OSError, ValueError, KeyError) as exc:
            raise ReviewError(f"The result in {self.folder} could not be opened ({exc}). Run the tool "
                              "again.") from exc
        self.undo_stack, self.redo_stack = [], []
        self.changed = False
        # Which points lie near which place along x: a span is cut out quickly.
        self._near_order = np.argsort(self.near[:, 0]) if len(self.near) else np.empty(0, np.int64)
        self._near_x = self.near[self._near_order, 0] if len(self.near) else np.empty(0)

    # -- looking ----------------------------------------------------------
    @property
    def spans(self):
        return self.state["spans"]

    @property
    def conductors(self):
        return self.state["conductors"]

    def members(self, span):
        """Conductors of a span; -1: those that belong to none."""
        return [k for k, c in enumerate(self.conductors) if c["span"] == span and not c.get("deleted")]

    def line(self, k) -> Conductor:
        return Conductor.from_record(self.conductors[k]["curve"])

    def frame(self, span, conductor=None):
        """The frame of a span (or of one conductor that has no span)."""
        if span >= 0:
            a, b = self.spans[span]["supports"]
            place = [np.array([self.state["supports"][s]["x"], self.state["supports"][s]["y"]])
                     if s >= 0 else None for s in (a, b)]
            if place[0] is not None and place[1] is not None:
                return Frame(*place)
            members = self.members(span)
            if members:
                k = max(members, key=lambda m: self.conductors[m]["drawn"][1] - self.conductors[m]["drawn"][0])
                ends = self._ends(k)
                if place[0] is not None:
                    d = [np.hypot(*(e[:2] - place[0])) for e in ends]
                    return Frame(place[0], ends[int(np.argmax(d))])
                return Frame(ends[0], ends[1])
        k = conductor if conductor is not None else next(iter(self.members(span)), None)
        if k is None:
            return Frame((0, 0), (1, 0))
        return Frame(*self._ends(k))

    def _ends(self, k):
        return self.line(k).world(np.array(self.conductors[k]["drawn"], dtype=float))

    def path(self, k, frame, count=161):
        """The curve of a conductor in a frame: (n, 3) and, for each vertex,
        whether the cable has points there."""
        line = self.line(k)
        u = np.linspace(*self.conductors[k]["drawn"], count)
        own = np.sort(line.local(self.wire[self.owner == k])[0])
        if len(own) == 0:
            return frame.local(line.world(u)), np.zeros(count, dtype=bool)
        after = np.minimum(np.searchsorted(own, u), len(own) - 1)
        near = np.minimum(np.abs(own[after] - u), np.abs(own[np.maximum(after - 1, 0)] - u))
        return frame.local(line.world(u)), near <= WITHIN

    @property
    def base(self):
        """What added to a height of the state gives its elevation, in metres."""
        return float(self.state["origin"][2]) * float(self.state["z_to_m"])

    def uncertainty(self, k, count=161):
        line = self.line(k)
        return line.curve.sigma_z(np.linspace(*self.conductors[k]["drawn"], count))

    def points_near(self, frame, beyond=5.0, half_width=HALF_WIDTH):
        """What lies around a span, in its frame: (points, class codes)."""
        if len(self.near) == 0:
            return np.empty((0, 3)), np.empty(0, np.uint8)
        corners = frame.world(np.array([[u, v, 0.0] for u in (-beyond, frame.length + beyond)
                                        for v in (-half_width, half_width)]))
        first = np.searchsorted(self._near_x, corners[:, 0].min())
        last = np.searchsorted(self._near_x, corners[:, 0].max(), "right")
        index = self._near_order[first:last]
        y = self.near[index, 1]
        index = index[(y >= corners[:, 1].min()) & (y <= corners[:, 1].max())]
        p = frame.local(self.near[index])
        inside = (p[:, 0] >= -beyond) & (p[:, 0] <= frame.length + beyond) & (np.abs(p[:, 1]) <= half_width)
        return p[inside], self.near_code[index[inside]]

    def wire_near(self, frame, beyond=5.0, half_width=HALF_WIDTH):
        """Wire points around a span, in its frame: (indices, points, owners)."""
        p = frame.local(self.wire)
        index = np.flatnonzero((p[:, 0] >= -beyond) & (p[:, 0] <= frame.length + beyond)
                               & (np.abs(p[:, 1]) <= half_width))
        return index, p[index], self.owner[index]

    def places_of(self, span):
        return [p for p in self.state.get("places") or [] if p["span"] == span]

    def order(self):
        """Spans, the ones that need a look first."""
        rank = {"to check": 0, "not assessed": 1, "partly measured": 2, "measured": 3}
        return sorted(range(len(self.spans)), key=lambda i: (rank.get(self.span_status(i), 4), i))

    def span_status(self, span):
        """The status of a span with the answers given so far."""
        status = self.spans[span]["status"]
        members = [self.conductors[k] for k in self.members(span)]
        if status == "not assessed":
            return status
        if any(c["status"] == "to check" for c in members) or self.questions(span):
            return "to check"
        reasons = self.spans[span].get("reasons") or []
        return "partly measured" if any(GOES_ON in reason for reason in reasons) else "measured"

    def questions(self, span) -> list:
        """What the tool asks about a span as a whole and nobody answered: a
        conductor may be missing, the ground was not seen everywhere."""
        record = self.spans[span]
        if record.get("approved"):
            return []
        return [reason for reason in record.get("reasons") or []
                if MISSING in reason or (GROUND in reason and MOST not in reason)]

    def spans_to_check(self):
        return [i for i in range(len(self.spans)) if self.questions(i)]

    def approve_span(self, span):
        """The span is accepted as it is."""
        self._remember("Approve the span")
        self.spans[span]["approved"] = True

    def left_to_check(self):
        return [k for k, c in enumerate(self.conductors) if c["status"] == "to check" and not c.get("deleted")]

    # -- changing ---------------------------------------------------------
    def _remember(self, text):
        self.undo_stack.append((text, copy.deepcopy(self.conductors), self.owner.copy(), self._approved()))
        del self.undo_stack[:-UNDO_LEVELS]
        self.redo_stack.clear()
        self.changed = True

    def _approved(self):
        return [bool(span.get("approved")) for span in self.spans]

    def _swap(self, take, give):
        if not take:
            return None
        text, conductors, owner, approved = take.pop()
        give.append((text, self.state["conductors"], self.owner, self._approved()))
        self.state["conductors"], self.owner = conductors, owner
        for span, value in zip(self.spans, approved):
            span["approved"] = value
        self.changed = True
        return text

    def undo(self):
        return self._swap(self.undo_stack, self.redo_stack)

    def redo(self):
        return self._swap(self.redo_stack, self.undo_stack)

    def set_status(self, k, status):
        if status not in ("approved", "rejected", "to check"):
            raise ReviewError(f"Unknown status: {status}")
        self._remember({"approved": "Approve", "rejected": "Reject"}.get(status, "Set to check"))
        self.conductors[k]["status"] = status

    def _put(self, k, line, fit, keep_drawn=False):
        """Give conductor ``k`` a new curve, drawn to the supports as before."""
        record = self.conductors[k]
        low, high = line.curve.start, line.curve.end
        if keep_drawn:
            ends = [float(line.local(end)[0]) for end in keep_drawn]
            low, high = min(ends), max(ends)
        elif record["span"] >= 0:
            for s in self.spans[record["span"]]["supports"]:
                if s < 0:
                    continue
                q = self.state["supports"][s]
                at = float(line.local(np.array([q["x"], q["y"], 0.0]))[0])
                if at < 0.5 * (low + high) and low - at < EXTEND:
                    low = min(low, at)
                elif at > 0.5 * (low + high) and at - high < EXTEND:
                    high = max(high, at)
        record.update({"curve": line.record(), "drawn": [low, high], "fit": fit, "status": "approved",
                       "reasons": [], "points": int(line.curve.points),
                       "scatter_z": line.curve.scatter_z, "scatter_v": line.curve.scatter_v,
                       "sag": line.sag(low, high), "swing": line.curve.swing,
                       "constant": line.curve.constant if math.isfinite(line.curve.constant) else None})

    def _claim(self, k, near=None):
        """The wire points on the curve of ``k`` that no other conductor has."""
        line = self.line(k)
        u, off = line.aside(self.wire)
        low, high = self.conductors[k]["drawn"]
        limit = max(4.0 * (line.curve.scatter if math.isfinite(line.curve.scatter) else 0.0), 0.15) if near is None else near
        on = (off < limit) & (u > low - 1.0) & (u < high + 1.0) & ((self.owner < 0) | (self.owner == k))
        self.owner[on] = k
        return np.flatnonzero(on)

    def fit_again(self, k, leave_out=(), only=None):
        """Fit conductor ``k`` on its points without ``leave_out``, or on
        ``only`` (indices of wire points)."""
        index = np.flatnonzero(self.owner == k) if only is None else np.asarray(only, dtype=np.int64)
        index = np.setdiff1d(index, np.asarray(leave_out, dtype=np.int64))
        if len(index) < MIN_POINTS:
            raise ReviewError(f"{len(index)} points are left: a conductor needs at least {MIN_POINTS}. Leave "
                              "fewer points out, or place it with 'Add conductor'.")
        line = fit_conductor(self.wire[index])
        if line is None or line.length < 1.0:
            raise ReviewError("These points do not make a conductor: they do not lie along one line. Choose "
                              "points spread along the cable.")
        # The conductor is measured as far as before: fitted on a part of its
        # points, it is still the whole cable.
        ends = self._ends(k)
        self._remember("Fit again")
        self.owner[self.owner == k] = -1
        self.owner[index] = k
        self._put(k, line, "on chosen points" if (len(leave_out) or only is not None) else "again",
                  keep_drawn=[ends[0], ends[1]])
        return line

    def least_sure(self, k) -> float:
        """The largest uncertainty of the height of a conductor (metres)."""
        sigma = self.uncertainty(k)
        return float(np.nanmax(sigma)) if np.isfinite(sigma).any() else 0.0

    def _fit_through(self, places, index):
        """A conductor through places given by hand (world coordinates),
        with the wire points ``index`` in between when there are enough."""
        places = np.asarray(places, dtype=np.float64)
        order = np.argsort((places[:, :2] - places[0, :2]) @ (places[-1, :2] - places[0, :2]))
        places = places[order]
        first, last = places[0], places[-1]
        if np.hypot(*(last - first)[:2]) < 2.0:
            raise ReviewError("The places are too close together: click them along the cable, near its two ends "
                              "and in between.")
        if len(index) >= 2 * MIN_POINTS:
            line = fit_conductor(self.wire[index], fixed=[first, last])
            if line is not None:
                return line, [first, last]
        if len(places) < 3:
            return None, None
        line = fit_conductor(np.empty((0, 3)), fixed=places)
        if line is None:
            raise ReviewError("No conductor passes through these places.")
        return line, [first, last]

    def move_end(self, k, side, place):
        """Move the attachment ``side`` (0: at the start of the drawn curve,
        1: at its end) to ``place`` (world); the conductor keeps its points
        and its other attachment."""
        ends = self._ends(k)
        other = ends[1 - side]
        index = np.flatnonzero(self.owner == k)
        places = [place, other] if side == 0 else [other, place]
        line, held = self._fit_through(places, index)
        if line is None:
            # Too few points to bend it: keep its lowest place as well.
            old = self.line(k)
            middle = old.world(np.array([0.5 * sum(self.conductors[k]["drawn"])]))[0]
            line, held = self._fit_through([places[0], middle, places[1]], [])
        self._remember("Move attachment")
        self._put(k, line, "attachment moved", keep_drawn=held)

    def add(self, span, places):
        """A conductor through three places (world), fitted to the wire points
        around it. Returns its number."""
        if len(places) != 3:
            raise ReviewError("Three places make a conductor: near its two ends and one in between.")
        line, held = self._fit_through(places, [])
        u, off = line.aside(self.wire)
        ends = sorted(float(line.local(end)[0]) for end in held)
        near = np.flatnonzero((off < ON_CABLE) & (u > ends[0] - 0.5) & (u < ends[1] + 0.5) & (self.owner < 0))
        fit = "drawn"
        if len(near) >= 3 * MIN_POINTS and np.ptp(u[near]) > 0.3 * (ends[1] - ends[0]):
            better = fit_conductor(self.wire[near])
            if better is not None and better.curve.scatter < 0.2:
                line, fit = better, "drawn and fitted"
        self._remember("Add conductor")
        if span >= 0:
            self.spans[span]["approved"] = True        # the reviewer looked for what was missing
        base = self.spans[span]["name"] if span >= 0 else "added"
        taken = {c["name"] for c in self.conductors}
        number = 1
        while f"{base} / {number}" in taken:
            number += 1
        self.conductors.append({
            "name": f"{base} / {number}", "span": span, "kind": "conductor", "drawn": [0.0, 0.0], "fit": fit,
            "status": "approved", "curve": line.record(), "reasons": [], "measured": True, "seen": 0.0,
            "gap": 0.0, "beyond": 0.0, "unsure": 0.0, "length": 0.0, "plan_length": 0.0})
        k = len(self.conductors) - 1
        self._put(k, line, fit, keep_drawn=held if fit == "drawn" else False)
        self._claim(k)
        return k

    def join(self, k, m):
        """One conductor from two; ``m`` disappears."""
        if k == m or self.conductors[k]["span"] != self.conductors[m]["span"]:
            raise ReviewError("Choose two different conductors of one span.")
        index = np.flatnonzero((self.owner == k) | (self.owner == m))
        line = fit_conductor(self.wire[index]) if len(index) >= MIN_POINTS else None
        if line is None:
            raise ReviewError("The points of the two conductors do not make one curve.")
        off = [float(np.median(line.aside(self.wire[self.owner == n])[1])) for n in (k, m) if (self.owner == n).any()]
        if max(off) > 0.3:
            raise ReviewError(f"One curve does not fit both conductors (half of the points of one are more than "
                              f"{max(off):.2f} m away from it). They are two cables.")
        self._remember("Join")
        self.owner[self.owner == m] = k
        self._put(k, line, "joined")
        self.conductors[m].update({"deleted": True, "status": "rejected", "measured": False})
        return k

    def divide(self, k, place):
        """Cut conductor ``k`` at the plan position of ``place`` (world)."""
        line = self.line(k)
        at = float(line.local(np.asarray(place, dtype=float))[0])
        index = np.flatnonzero(self.owner == k)
        u = line.local(self.wire[index])[0]
        parts = [index[u < at], index[u >= at]]
        lines = [fit_conductor(self.wire[part]) if len(part) >= MIN_POINTS else None for part in parts]
        if None in lines:
            raise ReviewError("There are too few points on one side of this place to make two conductors.")
        self._remember("Divide")
        record = copy.deepcopy(self.conductors[k])
        base, number, taken = record["name"].rsplit(" / ", 1)[0], 1, {c["name"] for c in self.conductors}
        while f"{base} / {number}" in taken:
            number += 1
        self.conductors.append(dict(record, name=f"{base} / {number}"))
        new = len(self.conductors) - 1
        for n, part, fitted in zip((k, new), parts, lines):
            self.owner[part] = n
            self._put(n, fitted, "divided")
            low, high = fitted.curve.start, fitted.curve.end
            cut = float(fitted.local(np.asarray(place, dtype=float))[0])
            drawn = self.conductors[n]["drawn"]
            self.conductors[n]["drawn"] = [max(drawn[0], cut) if cut < 0.5 * (low + high) else drawn[0],
                                           min(drawn[1], cut) if cut > 0.5 * (low + high) else drawn[1]]
        return new

    # -- keeping ----------------------------------------------------------
    def put_aside(self):
        """Keep unsaved corrections in a file of their own (QGIS is closing)."""
        content = {"conductors": self.conductors, "approved": self._approved()}
        target, temporary = self.folder / ASIDE, self.folder / (ASIDE + ".partial")
        with open(temporary, "wb") as handle:
            np.savez(handle, owner=self.owner, content=np.array(json.dumps(_plain(content))),
                     wire_points=np.array(len(self.wire)))
        os.replace(temporary, target)

    def aside(self):
        """When the corrections put aside were made (None: there are none)."""
        target = self.folder / ASIDE
        return target.stat().st_mtime if target.is_file() else None

    def take_aside(self):
        """Go on with the corrections put aside."""
        try:
            with np.load(self.folder / ASIDE, allow_pickle=False) as stored:
                content = json.loads(str(stored["content"]))
                owner = stored["owner"].astype(np.int64)
        except (OSError, ValueError, KeyError) as exc:
            raise ReviewError(f"The unsaved corrections could not be read ({exc}).") from exc
        if len(owner) != len(self.wire) or len(content["approved"]) != len(self.spans):
            raise ReviewError("The unsaved corrections belong to an earlier result and cannot be used.")
        self._remember("Unsaved corrections")
        self.state["conductors"], self.owner = content["conductors"], owner
        for span, value in zip(self.spans, content["approved"]):
            span["approved"] = value

    def drop_aside(self):
        try:
            (self.folder / ASIDE).unlink()
        except FileNotFoundError:
            pass

    def save(self) -> dict:
        """Write the corrections into the result folder (all or nothing).
        Returns {number of a conductor before: after} (deleted ones are gone)."""
        state = copy.deepcopy(self.state)
        keep = [k for k, c in enumerate(state["conductors"]) if not c.get("deleted")]
        number = {k: i for i, k in enumerate(keep)}
        state["conductors"] = [state["conductors"][k] for k in keep]
        # Places and trees of the last measure name conductors by number.
        for table in ("places", "trees"):
            state[table] = [dict(item, conductor=number[item["conductor"]]) for item in state.get(table) or []
                            if item["conductor"] in number]
        state["review_pending"] = bool(state.get("review_pending")) or self.changed
        owner = np.array([number.get(int(k), -1) for k in range(len(self.conductors))] + [-1], dtype=np.int64)[self.owner]
        temporary = self.folder / (STATE + ".partial")
        points = self.folder / (POINTS + ".partial")
        try:
            temporary.write_text(json.dumps(_plain(state), allow_nan=False), encoding="utf-8")
            with open(points, "wb") as handle:
                np.savez(handle, wire=self.wire.astype(np.float32), wire_owner=owner.astype(np.int32),
                         pole=self.pole, near=self.near, near_code=self.near_code)
            os.replace(points, self.folder / POINTS)
            os.replace(temporary, self.folder / STATE)
        except OSError as exc:
            for path in (temporary, points):
                try:
                    path.unlink()
                except OSError:
                    pass
            raise ReviewError(f"The corrections could not be saved in {self.folder} ({exc}).") from exc
        self.state, self.owner = state, owner
        self.undo_stack, self.redo_stack = [], []
        self.changed = False
        self.drop_aside()
        return number


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.generic, np.ndarray)):
        return _plain(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
