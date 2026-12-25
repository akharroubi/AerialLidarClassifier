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
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np

from ..core import powerline_rules as rules
from ..core.conductor import MIN_POINTS, Conductor, fit_conductor

STATE = "powerline_state.json"
POINTS = "powerline_points.npz"
HALF_WIDTH = 25.0               # of the strip of a span that is drawn
ON_CABLE = 0.5                  # wire points this close to clicked places are fitted
EXTEND = 15.0
UNDO_LEVELS = 60
STATE_VERSION = 1
HELD = 0.10                     # a curve through a place set by hand passes this close to it
BESIDE_CURVE = 1.0              # free points this far across from a curve are not of its cable
WITHIN = 2.5                    # a place of a curve this close to one of its points was seen
RECORD = "run.json"
KNOWN = ("wire", "wire_owner", "near", "near_code", "pole", "wire_surface")
ASIDE = "powerline_corrections.unsaved.npz"
ONE_CABLE = 0.3                 # two parts of a cable lie this close to one curve
FAR_PART = 150.0                # the other part of a cable is looked for this far beyond a gap


def digest(folder):
    """What tells one state of a result from another (None: there is none)."""
    try:
        return hashlib.sha256((Path(folder) / STATE).read_bytes()).hexdigest()
    except OSError:
        return None


def corrected(state) -> int:
    """How much of a state was decided by hand: conductors approved, rejected
    or fitted again, and spans whose questions were answered."""
    return sum(c.get("status") in ("approved", "rejected") or c.get("fit") != "automatic"
               for c in state.get("conductors") or []) + sum(bool(s.get("accepted")) for s in state.get("spans") or [])


def kept_folder(folder) -> Path:
    """A new folder inside a result, for corrections that must not be lost."""
    name, number = f"checked_{time.strftime('%Y-%m-%d_%H%M%S')}", 1
    kept = Path(folder) / name
    while kept.exists():
        number += 1
        kept = Path(folder) / f"{name}_{number}"
    kept.mkdir()
    return kept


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
        self.digest = digest(folder)
        try:
            self._record = (self.folder / RECORD).read_bytes()          # the settings of this result
        except OSError:
            self._record = None
        try:
            self.state = json.loads((self.folder / STATE).read_text(encoding="utf-8"))
            if int(self.state["version"]) > STATE_VERSION:
                raise ReviewError(f"The result in {self.folder} was made by a newer version of the plugin than this one. "
                                  "Update the plugin to open it.")
            with open(self.folder / POINTS, "rb") as handle, np.load(handle, allow_pickle=False) as stored:
                self.wire = stored["wire"].astype(np.float64)
                self.owner = stored["wire_owner"].astype(np.int32)
                self.near = stored["near"]
                self.near_code = stored["near_code"]
                self.pole = stored["pole"]
                self.surface = stored["wire_surface"] if "wire_surface" in stored.files else None
                # What the review does not use, but the next measure does (building points in the air, for example):
                # it goes back into the file as it was.
                self._kept = {name: stored[name] for name in stored.files if name not in KNOWN}
            self._check()
        except ReviewError:
            raise
        except Exception as exc:  # noqa: BLE001 - a damaged file can fail in many ways
            raise ReviewError(f"The result in {self.folder} could not be opened ({type(exc).__name__}: {exc}). Run the "
                              "tool again.") from exc
        self.undo_stack, self.redo_stack = [], []
        self.changed = False
        self.aside_taken = False
        self.set_apart = None                       # where a save put the unsaved corrections of an earlier time
        self.last = (None, None)                    # (conductor, span) of the last undo or redo
        self._first_owner = self.owner              # as the last measure left them
        self._first = list(self.state["conductors"])
        self._forget()
        # Which points lie near which place along x: a span is cut out quickly.
        self._near_order = np.argsort(self.near[:, 0]) if len(self.near) else np.empty(0, np.int64)
        self._near_x = self.near[self._near_order, 0] if len(self.near) else np.empty(0)

    def _check(self):
        """A state that can be shown; raises when a part of it is missing."""
        spans, supports = self.state["spans"], self.state["supports"]
        for name in ("origin", "xy_to_m", "z_to_m", "settings"):
            self.state[name]
        for span in spans:
            if any(s >= len(supports) for s in span["supports"]):
                raise ValueError("a span has no support")
        for record in self.state["conductors"]:
            Conductor.from_record(record["curve"])
            record["drawn"], record["status"], record["fit"], record["kind"]
            if record["span"] >= len(spans):
                raise ValueError("a conductor has no span")
        if len(self.owner) != len(self.wire) or len(self.near) != len(self.near_code):
            raise ValueError("the points are not those of this result")
        if len(self.owner) and int(self.owner.max()) >= len(self.state["conductors"]):
            raise ValueError("the points belong to other conductors")

    # What is worked out from the state, until something changes.
    def _forget(self, *spans):
        """``spans``: the ones whose conductors changed (none: all of them)."""
        self._judged = self._members = None
        self._points = {}
        if spans:
            for span in spans:
                self._cables.pop(span, None)
        else:
            self._cables, self._lines = {}, {}

    # -- looking ----------------------------------------------------------
    @property
    def spans(self):
        return self.state["spans"]

    @property
    def conductors(self):
        return self.state["conductors"]

    def members(self, span):
        """Conductors of a span; -1: those that belong to none."""
        if self._members is None:
            self._members = {}
            for k, c in enumerate(self.conductors):
                if not c.get("deleted"):
                    self._members.setdefault(c["span"], []).append(k)
        return list(self._members.get(span, ()))

    def line(self, k) -> Conductor:
        curve = self.conductors[k]["curve"]
        held = self._lines.get(k)
        if held is None or held[0] is not curve:
            held = self._lines[k] = (curve, Conductor.from_record(curve))
        return held[1]

    def points_of(self, k):
        """Numbers of the wire points of a conductor."""
        if k not in self._points:
            self._points[k] = np.flatnonzero(self.owner == k)
        return self._points[k]

    def free(self):
        """Wire points that no conductor has, or only a rejected one, or a
        short piece that nobody decided about."""
        free = np.array([c["status"] == "rejected" or bool(c.get("deleted")) or rules.is_piece(c)
                         for c in self.conductors] + [True])
        return free[self.owner]

    def crs(self) -> str:
        """The CRS of the result, as its run wrote it ("": unknown)."""
        try:
            record = json.loads((self.folder / RECORD).read_text(encoding="utf-8"))
            return str(record.get("crs_wkt") or record.get("crs") or "")
        except (OSError, ValueError, AttributeError):
            return ""

    def holds(self, place) -> bool:
        """Whether a close place still says what it said: its conductor was
        neither moved nor rejected since the last measure."""
        k = place["conductor"]
        return k < len(self._first) and self._same_as_first(k)

    def _same_as_first(self, k) -> bool:
        now, then = self.conductors[k], self._first[k]
        if then.get("corrected") or then.get("curve") is None:
            return False
        return (now["curve"] is then["curve"] or now["curve"] == then["curve"]) and now["drawn"] == then["drawn"] and (
            now["status"] != "rejected" and not now.get("deleted"))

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
        return self.line(k).ends_at(self.conductors[k]["drawn"])

    @staticmethod
    def _ends_of(record):
        return Conductor.from_record(record["curve"]).ends_at(record["drawn"])

    def path(self, k, frame, count=161):
        """The curve of a conductor in a frame: (n, 3) and, for each vertex,
        whether the cable has points there."""
        line = self.line(k)
        u = np.linspace(*self.conductors[k]["drawn"], count)
        own = np.sort(line.local(self.wire[self.points_of(k)])[0])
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
        rank = {rules.TO_CHECK: 0, rules.NOT_ASSESSED: 1, rules.PARTLY: 2, rules.MEASURED: 3}
        there = [i for i in range(len(self.spans)) if not self.is_gone(i)]
        return sorted(there, key=lambda i: (rank.get(self.span_status(i), 4), i))

    def is_gone(self, span) -> bool:
        """An open span whose cables were joined with those of another one."""
        return min(self.spans[span]["supports"]) < 0 and not self.members(span)

    def span_status(self, span):
        """The status of a span with the corrections made so far: the one the
        next measure gives, as far as it can be known without the cloud."""
        return self.judged()[span]["status"]

    def reasons(self, span) -> list:
        return self.judged()[span]["reasons"]

    def measured(self) -> list:
        """The conductors the next measure takes."""
        return [k for k, c in enumerate(self.conductors) if not c.get("deleted") and c["status"] != "rejected"
                and (c["kind"] == "conductor" or c["status"] == "approved")]

    def _wire_counts(self) -> list:
        """What rules.judge asks of the wire points of each span: as the last
        measure counted them, or as the next one will."""
        counts = [rules.wire_of(span) for span in self.spans]
        changed = {k for k in range(len(self.conductors)) if not self._is_first(k)}
        # (A span without a line goes at the next measure: its points are looked at for the others.)
        hold = {c["span"] for c in self.conductors if c["status"] != "rejected" and not c.get("deleted")}
        going = [i for i, span in enumerate(self.spans) if rules.no_line(span) and i not in hold]
        if not changed and not going:
            return counts
        # Only the spans near a change have other points than before; and
        # the ones near those can have some of theirs.
        boxes = self._span_boxes()
        places = [self._ends(k)[:, :2] for k in changed]
        places += [self._ends_of(self._first[k])[:, :2] for k in changed
                   if k < len(self._first) and self._first[k].get("curve") is not None]
        touched = np.zeros(len(boxes), dtype=bool)
        if places:
            touched |= _meet(boxes, np.array([(*place.min(0), *place.max(0)) for place in places]))
        if going:
            touched |= _meet(boxes, boxes[going])
        if not touched.any():
            return counts                           # a piece of wire away from every span
        around = set(np.flatnonzero(_meet(boxes, boxes[touched])).tolist())
        # (Those corrected before the last save were not measured since either.)
        changed = {k for k, c in enumerate(self.conductors) if not c.get("deleted") and (k in changed or c.get("corrected"))}
        # The next measure gives every point to the curve it lies on, not to
        # the conductor it was fitted for.
        owner = self.owner.copy()
        low, high = boxes[sorted(around)][:, :2].min(0), boxes[sorted(around)][:, 2:].max(0)
        there = [k for k, c in enumerate(self.conductors) if not c.get("deleted") and (
            c["span"] in around or (c["span"] < 0 and self._crosses(k, low, high)))]
        last = {k for k in there if self.conductors[k]["status"] == "rejected" or rules.is_piece(self.conductors[k])}
        for k in changed.intersection(there) | last:
            owner[self.points_of(k)] = -1
        # (One that was drawn by hand and rejected is only taken back.)
        there = [k for k in there if self.conductors[k]["status"] != "rejected" or rules.keeps_points(self.conductors[k])]
        last.intersection_update(there)
        for some in ([k for k in there if k not in last], sorted(last)):
            # To the nearest curve, where it is within reach; a rejected one and a short piece get what is left.
            index = np.flatnonzero((owner < 0) & (self.wire[:, :2] >= low).all(1) & (self.wire[:, :2] <= high).all(1))
            if not some or not len(index):
                continue
            distance, which = rules.nearest_curve(self.wire[index], [self.line(k) for k in some],
                                                  [self.conductors[k]["drawn"] for k in some])
            reach = np.array([rules.reach_of(self.line(k)) for k in some] + [0.0])
            on = distance < reach[which]
            owner[index[on]] = np.array(some)[which[on]]
        on_piece = np.array([bool(not c.get("deleted") and rules.is_piece(c)) for c in self.conductors] + [False])[owner]
        free = (owner < 0) | on_piece
        surface = self.surface[free] if self.surface is not None else np.zeros(int(free.sum()), dtype=bool)
        spans = np.array([c["span"] for c in self.conductors] + [-1], dtype=np.int64)[owner]
        on = np.bincount(spans[spans >= 0], minlength=len(self.spans))
        found, _apart = rules.left_over(self.state, self.line, self.wire[free], surface, on, around,
                                        np.where(on_piece, owner, -1)[free])
        for i in np.flatnonzero(touched).tolist():
            counts[i] = rules.counts_of(found[i], on[i])
        return counts

    def _span_boxes(self):
        """(low x, low y, high x, high y) of the corridor of every span."""
        supports, margin = self.state["supports"], 2.0 * rules.CORRIDOR + 4.0
        out = np.empty((len(self.spans), 4))
        for i, span in enumerate(self.spans):
            places = [(supports[s]["x"], supports[s]["y"]) for s in span["supports"] if s >= 0]
            for k in self.members(i):
                places += self._ends(k)[:, :2].tolist()
            places = np.array(places) if places else np.full((1, 2), np.nan)
            out[i] = *(places.min(0) - margin), *(places.max(0) + margin)
        return out

    def _is_first(self, k) -> bool:
        """Whether a conductor is as the last measure left it."""
        if k >= len(self._first):
            return False
        now, then = self.conductors[k], self._first[k]
        return now is then or (then.get("curve") is not None and all(
            now.get(name) == then.get(name) for name in ("curve", "drawn", "span"))
            and (now["status"] == "rejected") == (then["status"] == "rejected") and not now.get("deleted")
            and rules.is_piece(now) == rules.is_piece(then))

    def _crosses(self, k, low, high) -> bool:
        ends = self._ends(k)[:, :2]
        return bool((ends.max(0) >= low).all() and (ends.min(0) <= high).all())

    def _on_curve(self, k, points, near=None):
        """Which of some points lie on the drawn part of a conductor."""
        line = self.line(k)
        u, off = line.aside(points)
        low, high = self.conductors[k]["drawn"]
        limit = rules.reach_of(line) if near is None else near
        return (off < limit) & (u > low - 1.0) & (u < high + 1.0)

    def judged(self) -> list:
        """Status, reasons and questions of every span (see core/powerline_rules.py)."""
        if self._judged is None:
            wire = self._wire_counts()
            self._judged = rules.judge(self.state, self.line, self.measured(), lambda i: wire[i], self._cables)
        return self._judged

    def questions(self, span) -> list:
        """What the tool asks about a span as a whole and nobody answered: a
        conductor may be missing, or there may be no line at all."""
        return self.judged()[span]["open"]

    def spans_to_check(self):
        return [i for i in range(len(self.spans)) if self.questions(i)]

    def approve_span(self, span, gone=False):
        """The open questions about the span are answered: it is as it should
        be. A question that comes up later, or a worse one, is asked again.
        ``gone``: no line hangs there, and the span goes at the next measure."""
        answers = [{name: value for name, value in q.items() if name != "text"} for q in self.questions(span)]
        before = list(self.spans[span].get("accepted") or [])
        if gone:
            before = [answer for answer in before if answer.get("kind") != rules.EMPTY]
            answers = [answer for answer in answers if answer["kind"] != rules.EMPTY] + [{"kind": rules.EMPTY, "gone": True}]
        self._remember("Reject the span" if gone else "Approve the span", span=span)
        self.spans[span]["accepted"] = before + answers

    def is_empty(self, span) -> bool:
        """Whether a span has no conductor that is measured, and nobody said
        that there is no line."""
        return any(q["kind"] == rules.EMPTY for q in self.questions(span))

    def can_go(self, span) -> bool:
        """Whether the reviewer can say that no line hangs at a span: none of
        its conductors is measured, and nobody said so yet."""
        return (not self.is_gone(span) and not rules.no_line(self.spans[span])
                and not any(self.conductors[k]["status"] != "rejected" for k in self.members(span)))

    def left_to_check(self):
        """Conductors that need a look; pieces of wire in no span apart."""
        return [k for k in self.measured() if self.conductors[k]["status"] == "to check"]

    def loose_to_check(self):
        return [k for k in self.members(-1) if self.conductors[k]["status"] == "to check"]

    # -- changing ---------------------------------------------------------
    def _remember(self, text, k=None, span=None):
        """Before a change: what it needs to be undone, and where it is made.
        Nothing is copied here: a change replaces what it changes (_edit)."""
        if span is None:
            span = self.conductors[k]["span"] if k is not None else None
        self.undo_stack.append((text, (k, span), self.state["conductors"], self.owner, self._accepted(),
                                self.state.get("places"), self.state.get("trees"), self.state["spans"]))
        del self.undo_stack[:-UNDO_LEVELS]
        self.redo_stack.clear()
        self.state["conductors"] = list(self.state["conductors"])
        self.changed = True
        self._forget(*([span] if span is not None else []))

    def _edit(self, k) -> dict:
        """The record of conductor ``k``, to be changed."""
        self.conductors[k] = dict(self.conductors[k])
        return self.conductors[k]

    def _give(self, index, k):
        """Wire points to conductor ``k`` (-1: to none)."""
        self.owner = self.owner.copy()
        self.owner[index] = k
        self._points = {}

    def _accepted(self):
        return [list(span.get("accepted") or []) for span in self.spans]

    def _accept(self, answers):
        for span, value in zip(self.spans, answers):
            span["accepted"] = list(value)

    def _swap(self, take, give):
        if not take:
            return None
        text, where, conductors, owner, accepted, places, trees, spans = take.pop()
        give.append((text, where, self.state["conductors"], self.owner, self._accepted(), self.state.get("places"),
                     self.state.get("trees"), self.state["spans"]))
        self.state["conductors"], self.owner, self.state["spans"] = conductors, owner, spans
        self.state["places"], self.state["trees"] = places, trees
        self._accept(accepted)
        self.changed, self.last = True, where
        self._forget()
        return text

    def undo(self):
        return self._swap(self.undo_stack, self.redo_stack)

    def redo(self):
        return self._swap(self.redo_stack, self.undo_stack)

    def set_status(self, k, status):
        if status not in ("approved", "rejected", "to check"):
            raise ReviewError(f"Unknown status: {status}")
        self._remember({"approved": "Approve", "rejected": "Reject"}.get(status, "Set to check"), k)
        self._edit(k)["status"] = status
        self._settle(self.conductors[k]["span"])

    def _settle(self, span):
        """After a change, the ends of the other conductors of the span: one
        that went on where another stopped may be gone, or new."""
        self._forget(span)
        if span < 0:
            return
        measured = [k for k in self.measured() if self.conductors[k]["span"] == span]
        self._ends_in(span, measured)
        for k in self.members(span):
            record = self.conductors[k]
            if record["kind"] != "conductor" or record["status"] == "rejected":
                continue
            before = record.get("reasons") or []
            reasons = ([r for r in before if not r.startswith((rules.STOPS, rules.CROSSES, rules.LOOSER))]
                       + rules.short_of(k, self.state, self.line, measured)
                       + rules.among_others(k, self.state, self.line, measured))
            if reasons != before:
                # (One that is approved stays so, with its remarks.)
                self._edit(k).update({"reasons": reasons, "status": "approved" if record["status"] == "approved"
                                      else rules.TO_CHECK if reasons else "ok"})

    def _ends_in(self, span, measured):
        """Whether the cables of an open span go on beyond their ends: as the
        last measure found for an end that is where it was, and yes for one
        that was moved or cut (until the next measure looks)."""
        if min(self.spans[span]["supports"]) >= 0:
            for k in self.members(span):
                if self.conductors[k].get("goes_on"):
                    self._edit(k)["goes_on"] = False
            return
        before = []
        for k, c in enumerate(self._first):
            if c.get("curve") is not None and c.get("span") == span:
                for end in Conductor.from_record(c["curve"]).world(np.array(c["drawn"], dtype=float)):
                    before.append((end, bool(c.get("goes_on"))))
        own = [k for k in measured if self.conductors[k]["span"] == span]
        ends = rules.open_ends(self.state, own, self.line)
        for k in own:
            goes_on = False
            for m, _side, end in ends:
                if m != k:
                    continue
                same = [was for place, was in before if np.linalg.norm(place - end) <= rules.SHORT_OF_SUPPORT]
                goes_on = goes_on or not same or any(same)
            if goes_on != bool(self.conductors[k].get("goes_on")):
                self._edit(k)["goes_on"] = goes_on

    def _put(self, k, line, fit, ends=(), to_supports=False, status=None):
        """Give conductor ``k`` a new curve. ``ends``: places (world) it is
        drawn between; ``to_supports``: and on to the supports of its span
        when they are near. Its status follows from its points, as in the
        engine, unless one is given."""
        record = self._edit(k)
        low, high = line.curve.start, line.curve.end
        if len(ends):
            at = [float(line.local(np.asarray(end, dtype=float))[0]) for end in ends]
            low, high = min(at), max(at)
        if to_supports and record["span"] >= 0:
            for s in self.spans[record["span"]]["supports"]:
                if s < 0:
                    continue
                q = self.state["supports"][s]
                at = float(line.local(np.array([q["x"], q["y"], 0.0]))[0])
                if at < 0.5 * (low + high) and low - at < EXTEND:
                    low = min(low, at)
                elif at > 0.5 * (low + high) and at - high < EXTEND:
                    high = max(high, at)
        u = line.local(self.wire[self.points_of(k)])[0]
        seen, gap, beyond = rules.coverage_of(u, low, high)
        reasons, unsure = rules.quality_of(line.curve, low, high, seen, gap, beyond)
        if record["kind"] != "conductor":
            reasons = record.get("reasons") or []
        record.update({"curve": line.record(), "drawn": [low, high], "fit": fit,
                       "status": status or (rules.TO_CHECK if reasons else "ok"),
                       "reasons": reasons, "points": int(line.curve.points), "seen": seen, "gap": gap, "beyond": beyond,
                       "unsure": unsure, "goes_on": bool(record.get("goes_on")),
                       "scatter_z": line.curve.scatter_z, "scatter_v": line.curve.scatter_v,
                       "sag": line.sag(low, high), "swing": line.curve.swing,
                       "constant": line.curve.constant if math.isfinite(line.curve.constant) else None})
        self._forget(record["span"])

    def _claim(self, k, near=None):
        """The wire points on the curve of ``k`` that no other conductor has."""
        on = np.flatnonzero(self._on_curve(k, self.wire, near) & (self.free() | (self.owner == k)))
        self._give(on, k)
        return on

    def _drop_pieces(self):
        """Take the short pieces out of the list whose points a cable has now."""
        for k, record in enumerate(self.conductors):
            if rules.is_piece(record) and not record.get("deleted") and len(self.points_of(k)) < rules.PIECE_LEAST:
                self._give(self.points_of(k), -1)
                self._edit(k).update({"deleted": True, "status": "rejected", "measured": False})

    def fit_again(self, k, leave_out=(), only=None):
        """Fit conductor ``k`` on its points without ``leave_out``, or on
        ``only`` (indices of wire points)."""
        index = self.points_of(k) if only is None else np.asarray(only, dtype=np.int64)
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
        ends, before = self._ends(k), self.owner
        self._remember("Fit again", k)
        self._give(self.points_of(k), -1)
        self._give(index, k)
        fit = "on chosen points" if (len(leave_out) or only is not None) else "again"
        self._put(k, line, fit, ends)
        if only is not None:
            # The points on the curve are its points, whichever made the fit.
            self._claim(k)
            # A short piece of wire that only lies in the box keeps its points.
            pieces = np.array([rules.is_piece(c) for c in self.conductors] + [False])
            lent = index[pieces[before[index]] & (before[index] != k)]
            lent = lent[~self._on_curve(k, self.wire[lent])]
            if len(lent):
                self.owner = self.owner.copy()
                self.owner[lent] = before[lent]
                self._points = {}
            self._put(k, line, fit, self._ends(k))
        self._drop_pieces()
        self._settle(self.conductors[k]["span"])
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
            if line is not None and self._meets(line, [first, last]):
                return line, [first, last]
        if len(places) < 3:
            return None, None
        line = fit_conductor(np.empty((0, 3)), fixed=places)
        if line is None or not self._meets(line, places):
            raise ReviewError("No cable passes through these places: it hangs below the straight line between its two "
                              "ends, and the place in between lies above that line or far from the others.")
        return line, [first, last]

    @staticmethod
    def _meets(line, places) -> bool:
        """Whether the curve passes through places set by hand."""
        return all(float(np.linalg.norm(line.world(line.local(place)[0]) - place)) <= HELD for place in places)

    def move_end(self, k, side, place):
        """Move the attachment ``side`` (0: at the start of the drawn curve,
        1: at its end) to ``place`` (world); the conductor keeps its points
        and its other attachment."""
        ends = self._ends(k)
        other = ends[1 - side]
        index = self.points_of(k)
        places = [place, other] if side == 0 else [other, place]
        line, held = self._fit_through(places, index)
        if line is None:
            # Too few points to bend it: keep its lowest place as well.
            old = self.line(k)
            middle = old.world(np.array([0.5 * sum(self.conductors[k]["drawn"])]))[0]
            old_place = ends[side]
            share = 0.5                            # the middle moves with the attachment, half as far
            middle = middle + share * (np.asarray(place, dtype=float) - old_place)
            line, held = self._fit_through([places[0], middle, places[1]], [])
        self._remember("Move attachment", k)
        self._put(k, line, "attachment moved", held)
        self._settle(self.conductors[k]["span"])

    def add(self, span, places):
        """A conductor through three places (world), fitted to the wire points
        around it. Returns its number."""
        if len(places) != 3:
            raise ReviewError("Three places make a conductor: near its two ends and one in between.")
        line, held = self._fit_through(places, [])
        u, off = line.aside(self.wire)
        ends = sorted(float(line.local(end)[0]) for end in held)
        near = np.flatnonzero((off < ON_CABLE) & (u > ends[0] - 0.5) & (u < ends[1] + 0.5) & self.free())
        fit = "drawn"
        if len(near) >= 3 * MIN_POINTS and np.ptp(u[near]) > 0.3 * (ends[1] - ends[0]):
            better = fit_conductor(self.wire[near])
            if better is not None and better.curve.scatter < 0.2:
                line, fit = better, "drawn and fitted"
        self._remember("Add conductor", span=span)
        base = self.spans[span]["name"] if span >= 0 else "added"
        taken = {c["name"] for c in self.conductors}
        number = 1
        while f"{base} / {number}" in taken:
            number += 1
        self.conductors.append({
            "name": f"{base} / {number}", "span": span, "kind": "conductor", "drawn": [0.0, 0.0], "fit": fit, "by_hand": True,
            "status": "approved", "curve": line.record(), "reasons": [], "measured": True, "seen": 0.0,
            "gap": 0.0, "beyond": 0.0, "unsure": 0.0, "length": 0.0, "plan_length": 0.0})
        k = len(self.conductors) - 1
        self.undo_stack[-1] = (self.undo_stack[-1][0], (k, span), *self.undo_stack[-1][2:])
        self._forget(span)
        # Placed by hand: that is the approval.
        self._put(k, line, fit, held, to_supports=True, status="approved")
        self._claim(k)
        self._put(k, line, fit, self._ends(k), status="approved")
        self._drop_pieces()
        self._settle(span)
        return k

    def join(self, k, m):
        """One conductor from two; ``m`` disappears. They are parts of one
        cable: in one span, or in an open span each (a gap in the points can
        make two spans of one)."""
        if k == m:
            raise ReviewError("Choose two different conductors.")
        a, b = self.conductors[k]["span"], self.conductors[m]["span"]
        if a != b and min(a, b) >= 0 and min(self.spans[a]["supports"]) >= 0 and min(self.spans[b]["supports"]) >= 0:
            raise ReviewError("These two conductors hang between different supports: they are not one cable.")
        line, off = self._one_curve(k, m)
        if line is None:
            raise ReviewError("The points of the two conductors do not make one curve.")
        if off > ONE_CABLE:
            raise ReviewError("One curve does not fit both conductors: half of the points of one are more than "
                              f"{off:.2f} m away from it. They are two cables.")
        ends = np.vstack([self._ends(k), self._ends(m)])
        self._remember("Join", k)
        if a != b:
            self._forget()
            self._edit(k)["span"] = self._span_of(ends, a, b)
        self._give(self.points_of(m), k)
        if self.conductors[k]["span"] >= 0 or self.conductors[m]["kind"] == "conductor":
            # (Started from a loose piece: it is a part of the cable now.)
            self._edit(k)["kind"] = "conductor"
        self._put(k, line, "joined", ends)
        # (Short pieces in the gap are parts of the cable too.)
        self._claim(k)
        self._put(k, line, "joined", self._ends(k))
        self._drop_pieces()
        self._edit(m).update({"deleted": True, "status": "rejected", "measured": False})
        # What was close to the part that is gone is close to the whole one.
        for table in ("places", "trees"):
            self.state[table] = [dict(item, conductor=k) if item["conductor"] == m else item
                                 for item in self.state.get(table) or []]
        for span in {a, b, self.conductors[k]["span"]}:
            self._settle(span)
        return k

    def _one_curve(self, k, m):
        """The curve on the points of two conductors, and how far half of the
        points of the one it fits less are from it."""
        index = np.concatenate([self.points_of(k), self.points_of(m)])
        line = fit_conductor(self.wire[index]) if len(index) >= MIN_POINTS else None
        if line is None:
            return None, math.inf
        return line, max(float(np.median(line.aside(self.wire[self.points_of(n)])[1])) for n in (k, m)
                         if len(self.points_of(n)))

    def _closed(self, span) -> bool:
        return span >= 0 and min(self.spans[span]["supports"]) >= 0

    def _held_ends(self, k) -> set:
        """The ends of a conductor (0: its start) that are at a support of its span."""
        span, held = self.conductors[k]["span"], set()
        for s in self.spans[span]["supports"] if span >= 0 else ():
            if s >= 0:
                side, short = rules.side_of(self.line(k), *self.conductors[k]["drawn"], self.state["supports"][s])
                if short < EXTEND:
                    held.add(side)
        return held

    def may_continue(self, k) -> list:
        """Conductors of other spans that may be the other part of the same
        cable: in line with ``k``, beyond an end of it that no support holds,
        and on one curve with it."""
        span, line = self.conductors[k]["span"], self.line(k)
        low, high = self.conductors[k]["drawn"]
        held, closed, out = self._held_ends(k), self._closed(span), []
        if len(held) == 2:
            return []
        for m, record in enumerate(self.conductors):
            other = record["span"]
            if (m == k or record.get("deleted") or record["status"] == "rejected" or (other == span and span >= 0)
                    or (closed and self._closed(other))):
                continue
            ends = self._ends(m)
            u, across, _z = line.local(ends)
            for side, gap in ((0, low - float(u.max())), (1, float(u.min()) - high)):
                facing = int(np.argmax(u)) if side == 0 else int(np.argmin(u))
                if (side not in held and -2.0 <= gap <= FAR_PART and facing not in self._held_ends(m)
                        and float(np.abs(across).max()) <= 3.0 + 0.05 * max(gap, 0.0)):
                    out.append((float(np.abs(across).max()), gap, m))
        return [m for _across, _gap, m in sorted(out)[:12] if self._one_curve(k, m)[1] <= ONE_CABLE]

    def _span_of(self, ends, a, b):
        """The span of a cable made of a part in span ``a`` and one in ``b``:
        the one between the two supports its two ends are at, else the one of
        the two that has a support."""
        if min(a, b) < 0:
            return max(a, b)
        for i in (a, b):
            if min(self.spans[i]["supports"]) >= 0:
                return i
        apart = np.linalg.norm(ends[:, None, :2] - ends[None, :, :2], axis=2)
        first, last = np.unravel_index(int(np.argmax(apart)), apart.shape)
        own = {s for i in (a, b) for s in self.spans[i]["supports"] if s >= 0}

        def beside(end):
            """Supports an end may hang from: one of the two spans, else
            those near it that are closest to the line of the cable."""
            way = (ends[last] - ends[first])[:2] / apart[first, last]
            out = []
            for s, q in enumerate(self.state["supports"]):
                d = np.array([q["x"], q["y"]]) - end[:2]
                if float(np.hypot(*d)) < EXTEND:
                    out.append((s not in own, round(abs(float(d[1] * way[0] - d[0] * way[1])), 2), float(np.hypot(*d)), s))
            out.sort()
            return [s for other, aside, _far, s in out if other == out[0][0] and aside <= out[0][1] + 1.0]

        starts, stops = beside(ends[first]), beside(ends[last])
        # A span that is there already, with the supports that fit best.
        there = {frozenset(span["supports"]): i for i, span in reversed(list(enumerate(self.spans)))
                 if min(span["supports"]) >= 0}
        for p, q in sorted(((p, q) for p in range(len(starts)) for q in range(len(stops))), key=sum):
            if frozenset((starts[p], stops[q])) in there and starts[p] != stops[q]:
                return there[frozenset((starts[p], stops[q]))]
        near = [starts[0], stops[0]] if starts and stops and starts[0] != stops[0] else []
        if near:
            # No span between these two supports yet: this one is it.
            self.state["spans"] = list(self.spans)
            self.state["spans"][a] = dict(self.spans[a], supports=near[:2], name=(
                f"{self.spans[a]['line']} {self.state['supports'][near[0]]['name']}-"
                f"{self.state['supports'][near[1]]['name']}"))
            return a
        # The one that has a support comes before the one that has none.
        return max((a, b), key=lambda i: (max(self.spans[i]["supports"]) >= 0, i == a))

    def divide(self, k, place):
        """Cut conductor ``k`` at the plan position of ``place`` (world)."""
        line = self.line(k)
        at = float(line.local(np.asarray(place, dtype=float))[0])
        index = self.points_of(k)
        u = line.local(self.wire[index])[0]
        parts = [index[u < at], index[u >= at]]
        lines = [fit_conductor(self.wire[part]) if len(part) >= MIN_POINTS else None for part in parts]
        if None in lines:
            raise ReviewError("There are too few points on one side of this place to make two conductors.")
        # Both parts together are drawn as far as the whole one was.
        ends = self._ends(k)
        side = [float(line.local(end)[0]) for end in ends]
        ends = [ends[int(np.argmin(side))], ends[int(np.argmax(side))]]
        self._remember("Divide", k)
        record = copy.deepcopy(self.conductors[k])
        base, number, taken = record["name"].rsplit(" / ", 1)[0], 1, {c["name"] for c in self.conductors}
        while f"{base} / {number}" in taken:
            number += 1
        self.conductors.append(dict(record, name=f"{base} / {number}"))
        new = len(self.conductors) - 1
        cut = line.world(np.array([at]))[0]
        for n, part, fitted, end in zip((k, new), parts, lines, ends):
            self._give(part, n)
            self._put(n, fitted, "divided", [end, cut])
        self._settle(self.conductors[k]["span"])
        return new

    # -- keeping ----------------------------------------------------------
    def put_aside(self):
        """Keep unsaved corrections in a file of their own (QGIS is closing)."""
        content = {"conductors": self.conductors, "accepted": self._accepted(), "state": self.digest,
                   "spans": self.spans, "places": self.state.get("places") or [], "trees": self.state.get("trees") or []}
        target, temporary = self.folder / ASIDE, self.folder / (ASIDE + ".partial")
        self._keep_aside()
        with open(temporary, "wb") as handle:
            np.savez(handle, owner=self.owner, content=np.array(json.dumps(_plain(content))),
                     wire_points=np.array(len(self.wire)))
        os.replace(temporary, target)

    def aside(self):
        """When the corrections put aside were made (None: there are none)."""
        try:
            return (self.folder / ASIDE).stat().st_mtime
        except OSError:
            return None

    def _keep_aside(self):
        """Corrections put aside another time and not taken back are about to
        lose the state they belong to, or their file: they go into a folder of
        their own, with that state. Returns the folder (None: there were none)."""
        if self.aside_taken or not (self.folder / ASIDE).is_file():
            return None
        kept = kept_folder(self.folder)
        try:
            for name in (STATE, POINTS, RECORD):
                if (self.folder / name).is_file():
                    shutil.copy2(self.folder / name, kept / name)
            os.replace(self.folder / ASIDE, kept / ASIDE)
        except OSError:
            shutil.rmtree(kept, ignore_errors=True)
            raise
        return kept

    def take_aside(self):
        """Go on with the corrections put aside. They stay in their file until
        they are saved or given up."""
        try:
            with np.load(self.folder / ASIDE, allow_pickle=False) as stored:
                content = json.loads(str(stored["content"]))
                owner = stored["owner"].astype(np.int32)
        except Exception as exc:  # noqa: BLE001 - a damaged file can fail in many ways
            raise ReviewError(f"The unsaved corrections could not be read ({exc}).") from exc
        if (content.get("state") != self.digest or len(owner) != len(self.wire)
                or len(content["accepted"]) != len(self.spans)):
            raise ReviewError("The unsaved corrections in this folder belong to an earlier result: this one was "
                              f"measured again since. They were not used, and stay in {ASIDE}.")
        self._remember("Unsaved corrections")
        self.state["conductors"], self.owner = content["conductors"], owner
        for table in ("spans", "places", "trees"):
            if table in content:
                self.state[table] = content[table]
        self._accept(content["accepted"])
        self._forget()
        self.aside_taken = True

    def waiting(self) -> list:
        """Folders inside this result with corrections that were never saved."""
        try:
            return sorted(path.parent for path in self.folder.glob(f"checked_*/{ASIDE}"))
        except OSError:
            return []

    def drop_aside(self):
        try:
            (self.folder / ASIDE).unlink()
        except FileNotFoundError:
            pass

    def replaced(self) -> bool:
        """The result in the folder is not the one that was opened: the tool
        measured again, or somebody else saved corrections."""
        return digest(self.folder) != self.digest

    def save_apart(self):
        """Save the corrections with the result they belong to in a folder of
        their own (the result in the folder was replaced meanwhile). Returns
        the folder and what ``save`` returns."""
        try:
            kept = kept_folder(self.folder)
        except OSError as exc:
            raise ReviewError(f"The corrections could not be saved in {self.folder} ({exc}).") from exc
        home, self.folder, self.digest = self.folder, kept, None
        try:
            # (The one in the folder now is of the result that replaced it.)
            if self._record is not None:
                (kept / RECORD).write_bytes(self._record)
            number = self.save()
        except (OSError, ReviewError) as exc:
            self.folder = home
            shutil.rmtree(kept, ignore_errors=True)
            raise ReviewError(f"The corrections could not be saved in {home} ({exc}).") from exc
        return kept, number

    def save(self) -> dict:
        """Write the corrections into the result folder (all or nothing).
        Returns {number of a conductor before: after} (deleted ones are gone)."""
        if self.replaced():
            raise ReviewError("The result in this folder was replaced since it was opened. Nothing was overwritten.")
        state = copy.deepcopy(self.state)
        for span, counts in zip(state["spans"], self._wire_counts()):
            span.update(zip(rules.WIRE_COUNTS, counts))
        for k, c in enumerate(state["conductors"]):
            # Its distances are those from before the correction, also when
            # the result is opened again.
            if k >= len(self._first) or not self._same_as_first(k):
                c["corrected"] = True
        keep = [k for k, c in enumerate(state["conductors"]) if not c.get("deleted")]
        number = {k: i for i, k in enumerate(keep)}
        state["conductors"] = [state["conductors"][k] for k in keep]
        # Places and trees of the last measure name conductors by number.
        for table in ("places", "trees"):
            state[table] = [dict(item, conductor=number[item["conductor"]]) for item in state.get(table) or []
                            if item["conductor"] in number]
        state["review_pending"] = bool(state.get("review_pending")) or self.changed
        table = np.array([number.get(k, -1) for k in range(len(self.conductors))] + [-1], dtype=np.int32)
        owner = table[self.owner]
        temporary = self.folder / (STATE + ".partial")
        points = self.folder / (POINTS + ".partial")
        before = self.folder / (POINTS + ".before")
        stored = dict(self._kept, wire=self.wire.astype(np.float32), wire_owner=owner, pole=self.pole, near=self.near,
                      near_code=self.near_code)
        if self.surface is not None:
            stored["wire_surface"] = self.surface
        try:
            temporary.write_text(json.dumps(_plain(state), allow_nan=False), encoding="utf-8")
            with open(points, "wb") as handle:
                np.savez(handle, **stored)
            self.set_apart = self._keep_aside()
            if (self.folder / POINTS).is_file():
                os.replace(self.folder / POINTS, before)
            os.replace(points, self.folder / POINTS)
            os.replace(temporary, self.folder / STATE)
            _remove(before)
        except OSError as exc:
            # Both files or none: the points belong to the numbers of the state.
            if before.is_file():
                os.replace(before, self.folder / POINTS)
            for path in (temporary, points):
                _remove(path)
            raise ReviewError(f"The corrections could not be saved in {self.folder} ({exc}).") from exc
        self._first = [self._first[k] if k < len(self._first) else {"curve": None, "drawn": None} for k in keep]
        self.state, self.owner = state, owner
        self._first_owner = owner
        self.undo_stack, self.redo_stack = [], []
        self.changed = False
        self._forget()
        self.digest = digest(self.folder)
        if self.aside_taken:
            self.drop_aside()
            self.aside_taken = False
        return number


def _meet(boxes, others):
    """Which of ``boxes`` overlap one of ``others``."""
    out = np.zeros(len(boxes), dtype=bool)
    for low_x, low_y, high_x, high_y in others:
        out |= (boxes[:, 0] <= high_x) & (boxes[:, 2] >= low_x) & (boxes[:, 1] <= high_y) & (boxes[:, 3] >= low_y)
    return out


def _remove(path):
    try:
        path.unlink()
    except OSError:
        pass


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
