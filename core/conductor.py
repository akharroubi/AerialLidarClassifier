"""The curve of one overhead conductor between two attachments, and its fit.

numpy only: the engine of the "Power line clearance" tool uses it in the
tools environment, and the review panel inside QGIS.

A conductor has its own frame, in metres: ``u`` along the line in plan,
``v`` across it (positive to the left), ``z`` up. With d = u - ref:

    z(u) = h + g sinh(k d) / k + sqrt(1 + g^2) (cosh(k d) - 1) / k
    v(u) = a + b d + s (z(u) - h - g d)

The first line is the catenary whose height and slope at ``ref`` are h and
g and whose constant is c = 1 / k (the horizontal tension over the weight
per metre). Written around a point of the span and with k instead of c, it
stays well conditioned when only a part of the span was seen, and becomes
a straight line for k = 0. In the second line, s is the share of the sag
that goes sideways: a conductor pushed by the wind hangs in a plane that
leans, and is a curve in plan too.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# 1/m: a catenary constant of 15 m, a slack service cable.
MAX_CURVATURE = 1.0 / 15.0
MIN_CURVATURE = 1e-7
# Spans shorter than this show too little sag to tell a swing from noise.
SWING_LENGTH = 60.0
# Largest share of the sag that goes sideways (0.6: 31 degrees).
MAX_SWING = 0.6
# Neighbouring points of a scan are not independent measures of the cable:
# this length of cable counts as one in the uncertainty.
BLOCK = 1.0
MIN_POINTS = 6
PARAMETERS = ("a", "b", "s", "h", "g", "k")
UPPER = np.triu_indices(6)              # of the covariance, as it is stored


def _hyperbolic(d, k):
    """sinh(k d) / k, (cosh(k d) - 1) / k, and their derivatives by k."""
    d = np.asarray(d, dtype=np.float64)
    x = np.clip(k * d, -30.0, 30.0)
    small = np.abs(x) < 1e-3
    safe = k if abs(k) > MIN_CURVATURE else MIN_CURVATURE
    sinh, half = np.sinh(x), np.sinh(0.5 * x)
    first = np.where(small, d * (1.0 + x * x / 6.0), sinh / safe)
    second = np.where(small, 0.5 * x * d * (1.0 + x * x / 12.0), 2.0 * half * half / safe)
    first_k = np.where(small, x * d * d / 3.0, (d * np.cosh(x) - sinh / safe) / safe)
    second_k = np.where(small, 0.5 * d * d * (1.0 + x * x / 4.0),
                        (d * sinh - 2.0 * half * half / safe) / safe)
    return first, second, first_k, second_k


@dataclass
class Curve:
    """The curve in the frame of its span (see the module text)."""
    a: float
    b: float
    s: float
    h: float
    g: float
    k: float
    ref: float
    start: float = 0.0            # the points used run from here
    end: float = 0.0              # to here
    scatter_v: float = float("nan")   # of the points about the curve, sideways
    scatter_z: float = float("nan")   # and in height (standard deviations)
    points: int = 0
    cov: np.ndarray = field(default=None, repr=False)

    def replaced(self, **changes) -> "Curve":
        values = {name: getattr(self, name) for name in PARAMETERS + ("ref", "start", "end")}
        values.update(changes)
        return Curve(**values)

    @property
    def scatter(self) -> float:
        return math.hypot(self.scatter_v, self.scatter_z)

    @property
    def constant(self) -> float:
        """The catenary constant in metres (infinite for a straight cable)."""
        return 1.0 / self.k if self.k > 10 * MIN_CURVATURE else float("inf")

    @property
    def swing(self) -> float:
        """Degrees between the plane of the cable and the vertical."""
        return math.degrees(math.atan(self.s))

    @property
    def lowest(self) -> float:
        """Where the curve is lowest (it may be outside the span)."""
        if self.k <= 10 * MIN_CURVATURE:
            return -math.inf if self.g > 0 else math.inf
        return self.ref - math.asinh(self.g) / self.k

    def z(self, u):
        d = np.asarray(u, dtype=np.float64) - self.ref
        first, second, _, _ = _hyperbolic(d, self.k)
        return self.h + self.g * first + math.sqrt(1.0 + self.g ** 2) * second

    def v(self, u):
        d = np.asarray(u, dtype=np.float64) - self.ref
        return self.a + self.b * d + (self.s * (self.z(u) - self.h - self.g * d)
                                      if self.s else 0.0)

    def derivatives(self, u):
        """(dv, dz) by (a, b, s, h, g, k), each of shape (n, 6), and (v, z)."""
        d = np.asarray(u, dtype=np.float64) - self.ref
        first, second, first_k, second_k = _hyperbolic(d, self.k)
        root = math.sqrt(1.0 + self.g ** 2)
        rise = self.g * first + root * second
        z_g = first + self.g / root * second
        z_k = self.g * first_k + root * second_k
        one, none = np.ones_like(d), np.zeros_like(d)
        dz = np.stack([none, none, none, one, z_g, z_k], axis=-1)
        dv = np.stack([one, d, rise - self.g * d, none, self.s * (z_g - d), self.s * z_k],
                      axis=-1)
        return dv, dz, self.a + self.b * d + self.s * (rise - self.g * d), self.h + rise

    def sigma_z(self, u):
        """Standard deviation of the height of the curve at u (nan: unknown)."""
        if self.cov is None:
            return np.full(np.shape(u), np.nan)
        _, dz, _, _ = self.derivatives(u)
        return np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", dz, self.cov, dz), 0.0))


def _tukey(r):
    x = r / 4.685
    return np.where(np.abs(x) < 1.0, (1.0 - x * x) ** 2, 0.0)


def _spread(values, floor):
    return max(1.4826 * float(np.median(np.abs(values))), floor)


def _first_guess(u, v, z, weight, floor):
    ref = 0.5 * (float(u.min()) + float(u.max()))
    d = u - ref
    size = max(float(np.ptp(d)) / 2.0, 1.0)
    base = np.column_stack([np.ones_like(d), d / size, 0.5 * (d / size) ** 2])
    w = np.array(weight)
    for _ in range(8):
        root = np.sqrt(w)[:, None]
        pz = np.linalg.lstsq(base * root, z * root[:, 0], rcond=None)[0]
        pv = np.linalg.lstsq(base[:, :2] * root, v * root[:, 0], rcond=None)[0]
        rz, rv = z - base @ pz, v - base[:, :2] @ pv
        w = weight * _tukey(np.hypot(rz / _spread(rz, floor), rv / _spread(rv, floor)) / 1.4)
        if np.count_nonzero(w) < MIN_POINTS:
            return None
    slope = pz[1] / size
    k = pz[2] / size ** 2 / math.sqrt(1.0 + slope * slope)
    return Curve(float(pv[0]), float(pv[1] / size), 0.0, float(pz[0]), float(slope),
                 float(np.clip(k, 1e-6, MAX_CURVATURE)), ref)


def _solve(normal, right):
    scale = np.sqrt(np.maximum(np.diag(normal), 1e-30))
    return np.linalg.lstsq(normal / np.outer(scale, scale) + 1e-10 * np.eye(len(scale)), right / scale,
                           rcond=None)[0] / scale


def fit_curve(u, v, z, weight=None, swing=None, fixed=(), iterations=40, floor=0.01):
    """Robust fit of a Curve to the points (u, v, z), in metres; None when the
    points do not make one.

    ``weight``: per point (what a point of a thinned cloud stands for).
    ``swing``: look for a leaning plane (None: when the span is long enough).
    ``fixed``: (u, v, z) places the curve goes through (attachments placed by
    hand). Three of them make a curve without any point.
    """
    u, v, z = (np.asarray(values, dtype=np.float64) for values in (u, v, z))
    fixed = np.asarray(fixed, dtype=np.float64).reshape(-1, 3)
    if len(u) + 2 * len(fixed) < MIN_POINTS:
        return None
    alone = len(u) == 0
    if alone:
        u, v, z = fixed.T.copy()
        weight = None
    all_u = np.concatenate([u, fixed[:, 0]])
    if np.ptp(all_u) < 1.0:
        return None
    base = np.ones(len(u)) if weight is None else np.asarray(weight, dtype=np.float64)
    if swing is None:
        swing = np.ptp(all_u) >= SWING_LENGTH
    strong = float(np.sum(base)) + 1.0
    curve = _first_guess(all_u, np.concatenate([v, fixed[:, 1]]), np.concatenate([z, fixed[:, 2]]),
                         np.concatenate([base, np.full(len(fixed), strong)]), floor)
    if curve is None:
        return None
    use = np.array([True, True, bool(swing), True, True, True])
    names = [name for name, used in zip(PARAMETERS, use) if used]
    spread_v = spread_z = floor
    w = base
    for _ in range(iterations):
        dv, dz, cv, cz = curve.derivatives(u)
        rv, rz = v - cv, z - cz
        spread_v, spread_z = _spread(rv, floor), _spread(rz, floor)
        # 1.4: a point is as far as its two residuals together allow.
        w = base * _tukey(np.hypot(rv / spread_v, rz / spread_z) / 1.4)
        if np.count_nonzero(w) + 2 * len(fixed) < MIN_POINTS:
            return None
        dv, dz = dv[:, use], dz[:, use]
        wv, wz = w / spread_v ** 2, w / spread_z ** 2
        normal = (dv * wv[:, None]).T @ dv + (dz * wz[:, None]).T @ dz
        right = dv.T @ (wv * rv) + dz.T @ (wz * rz)
        if swing:
            # Without a visible sag nothing tells the swing: it then stays at 0.
            normal[2, 2] += 1.0 / 0.35 ** 2
            right[2] -= curve.s / 0.35 ** 2
        if len(fixed):
            fv, fz, cv, cz = curve.derivatives(fixed[:, 0])
            fv, fz = fv[:, use], fz[:, use]
            tight = 1e3 * (wv.sum() + wz.sum() + 1.0)
            normal += tight * (fv.T @ fv + fz.T @ fz)
            right += tight * (fv.T @ (fixed[:, 1] - cv) + fz.T @ (fixed[:, 2] - cz))
        step = _solve(normal, right)
        limits = {"k": (1e-6, MAX_CURVATURE), "s": (-MAX_SWING, MAX_SWING)}
        held = np.zeros(len(names), dtype=bool)
        for i, name in enumerate(names):
            if name in limits:
                now = getattr(curve, name)
                change = min(max(now + step[i], limits[name][0]), limits[name][1]) - now
                if abs(change - step[i]) > 1e-15:
                    held[i], step[i] = True, change
        if held.any():
            # At its limit a parameter stays there, and the others are solved
            # again: the curve still passes through the held places.
            free = ~held
            step[free] = _solve(normal[np.ix_(free, free)], right[free] - normal[np.ix_(free, held)] @ step[held])
        after = curve.replaced(**{name: getattr(curve, name) + float(change) for name, change in zip(names, step)})
        ends = np.linspace(all_u.min(), all_u.max(), 7)
        moved = np.max(np.abs(after.z(ends) - curve.z(ends)) + np.abs(after.v(ends) - curve.v(ends)))
        curve = after
        if not np.isfinite(moved):
            return None
        if moved < 1e-5:
            break
    dv, dz, cv, cz = curve.derivatives(u)
    rv, rz = v - cv, z - cz
    kept = np.hypot(rv / spread_v, rz / spread_z) / 1.4 < 4.685
    if kept.any():
        share = base[kept]
        curve.scatter_v = float(np.sqrt(np.average(rv[kept] ** 2, weights=share)))
        curve.scatter_z = float(np.sqrt(np.average(rz[kept] ** 2, weights=share)))
    curve.points = 0 if alone else int(np.count_nonzero(kept))
    curve.start, curve.end = ((float(u[kept].min()), float(u[kept].max())) if kept.any()
                              else (float(all_u.min()), float(all_u.max())))
    block = np.floor(u[kept] / BLOCK).astype(np.int64)
    _, inverse, count = np.unique(block, return_inverse=True, return_counts=True)
    one = 1.0 / count[inverse.ravel()]
    dv, dz = dv[kept][:, use], dz[kept][:, use]
    normal = ((dv * (one / spread_v ** 2)[:, None]).T @ dv
              + (dz * (one / spread_z ** 2)[:, None]).T @ dz)
    if swing:
        normal[2, 2] += 1.0 / 0.35 ** 2
    if len(fixed):
        fv, fz, _, _ = curve.derivatives(fixed[:, 0])
        fv, fz = fv[:, use], fz[:, use]
        normal += (fv.T @ fv + fz.T @ fz) / 0.05 ** 2     # a place set by hand: about 5 cm
    scale = np.sqrt(np.maximum(np.diag(normal), 1e-30))
    cov = np.linalg.pinv(normal / np.outer(scale, scale), rcond=1e-12) / np.outer(scale, scale)
    whole = np.zeros((6, 6))
    whole[np.ix_(use, use)] = cov
    curve.cov = whole
    return curve


@dataclass
class Conductor:
    """A Curve with its place: origin and direction of the span, in metres."""
    origin: tuple
    axis: tuple
    curve: Curve

    @property
    def normal(self):
        return (-self.axis[1], self.axis[0])

    @property
    def length(self) -> float:
        return self.curve.end - self.curve.start

    def local(self, xyz):
        """(u, v, z) of points given in plan coordinates and height."""
        xyz = np.asarray(xyz, dtype=np.float64)
        dx, dy = xyz[..., 0] - self.origin[0], xyz[..., 1] - self.origin[1]
        return (dx * self.axis[0] + dy * self.axis[1],
                dy * self.axis[0] - dx * self.axis[1], xyz[..., 2])

    def world(self, u, v=None, z=None):
        """Coordinates of places of the curve (or of any v, z of its frame)."""
        u = np.asarray(u, dtype=np.float64)
        v = self.curve.v(u) if v is None else np.asarray(v, dtype=np.float64)
        z = self.curve.z(u) if z is None else np.asarray(z, dtype=np.float64)
        normal = self.normal
        return np.stack([self.origin[0] + u * self.axis[0] + v * normal[0],
                         self.origin[1] + u * self.axis[1] + v * normal[1],
                         np.broadcast_to(z, u.shape)], axis=-1)

    def ends(self):
        return self.world(np.array([self.curve.start, self.curve.end]))

    def ends_at(self, drawn):
        """Coordinates of the two ends of its ``drawn`` part. Kept: a survey
        has thousands of conductors, and they are asked for again and again."""
        low, high = float(drawn[0]), float(drawn[1])
        held = getattr(self, "_held", None)
        if held is None or held[0] != (low, high):
            held = self._held = ((low, high), self.world(np.array([low, high])))
            held[1].setflags(write=False)
        return held[1]

    def aside(self, xyz):
        """(u, distance to the curve across the line) of points."""
        u, v, z = self.local(xyz)
        return u, np.hypot(v - self.curve.v(u), z - self.curve.z(u))

    def sag(self, first=None, last=None) -> float:
        """Largest height of the chord above the curve between two places."""
        first = self.curve.start if first is None else first
        last = self.curve.end if last is None else last
        u = np.linspace(first, last, 101)
        z = self.curve.z(u)
        return float(np.max(z[0] + (z[-1] - z[0]) * np.linspace(0, 1, 101) - z))

    # -- a record that makes the same conductor again ----------------------
    def record(self) -> dict:
        curve = self.curve
        out = {"origin": list(map(float, self.origin)), "axis": list(map(float, self.axis))}
        for name in PARAMETERS + ("ref", "start", "end", "scatter_v", "scatter_z"):
            value = float(getattr(curve, name))
            out[name] = value if math.isfinite(value) else None
        out["points"] = int(curve.points)
        if curve.cov is not None:
            out["cov"] = [float(x) for x in curve.cov[UPPER]]
        return out

    @classmethod
    def from_record(cls, record) -> "Conductor":
        def number(name):
            value = record.get(name)
            return float("nan") if value is None else float(value)

        curve = Curve(**{name: number(name) for name in
                         PARAMETERS + ("ref", "start", "end", "scatter_v", "scatter_z")},
                      points=int(record.get("points") or 0))
        if record.get("cov"):
            cov = np.zeros((6, 6))
            cov[UPPER] = record["cov"]
            curve.cov = cov + np.triu(cov, 1).T
        return cls(tuple(record["origin"]), tuple(record["axis"]), curve)


def fit_conductor(xyz, weight=None, axis=None, swing=None, fixed=()):
    """Fit a Conductor to points (n, 3) in metres; None when they do not make one.

    ``axis``: two plan points that give the direction (None: from the points).
    ``fixed``: (x, y, z) places the conductor goes through.
    """
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    fixed = np.asarray(fixed, dtype=np.float64).reshape(-1, 3)
    if len(xyz) + len(fixed) < 2:
        return None
    w = np.ones(len(xyz)) if weight is None else np.asarray(weight, dtype=np.float64)
    if axis is None:
        together = np.vstack([xyz, fixed])
        share = np.concatenate([w, np.full(len(fixed), max(float(w.sum()), 1.0))])
        origin = np.average(together[:, :2], axis=0, weights=share)
        d = together[:, :2] - origin
        _, vectors = np.linalg.eigh((d * share[:, None]).T @ d)
        direction = vectors[:, 1]
    else:
        first, last = (np.asarray(end, dtype=np.float64)[:2] for end in axis)
        origin, direction = first, last - first
        direction = direction / max(float(np.hypot(*direction)), 1e-9)
    frame = Conductor(tuple(map(float, origin)), tuple(map(float, direction)), None)
    u, v, z = frame.local(xyz)
    held = np.stack(frame.local(fixed), axis=-1) if len(fixed) else ()
    curve = fit_curve(u, v, z, w, swing=swing, fixed=held)
    if curve is None:
        return None
    frame.curve = curve
    return frame
