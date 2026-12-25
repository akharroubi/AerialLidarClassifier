"""Synthetic power lines with known conductors, and the score of a result.

Every scene is made from supports and cables: the truth is the exact
catenary of each cable, in metres.

As a program (tools environment: numpy, laspy) it writes the survey the
QGIS checks measure:

    python powerline_scene.py JOB.json

JOB.json: folder, name, and any of unit (metres per unit), keys (GeoTIFF
keys), wkt, tiles, down (heights stored as depths), classes (one class for
every point), origin ([X, Y]), gap ([from, to] without wire points).
"""
import json
import sys
from pathlib import Path

import numpy as np

WIRE, POLE, GROUND, VEGETATION, BUILDING = 14, 15, 2, 5, 6


def catenary(a, b, constant, n=400, swing=0.0):
    """Points of the catenary of ``constant`` from a to b, n of them, evenly in plan."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    length = float(np.hypot(d[0], d[1]))
    u = np.linspace(0.0, length, n)
    # The lowest point of a catenary through two places at different heights.
    m = np.arcsinh(d[2] / (2 * constant * np.sinh(length / (2 * constant))))
    low = length / 2 - constant * m
    z = a[2] + constant * (np.cosh((u - low) / constant) - np.cosh(low / constant))
    sag = a[2] + d[2] * u / length - z
    direction = d[:2] / length
    side = np.array([-direction[1], direction[0]])
    xy = a[:2] + np.outer(u, direction) + np.outer(np.tan(np.radians(swing)) * sag, side)
    return np.column_stack([xy, z])


class Scene:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.parts = {WIRE: [], POLE: [], GROUND: [], VEGETATION: [], BUILDING: []}
        self.cables = []                    # (support a, support b, truth polyline)
        self.supports = []

    def add(self, code, xyz):
        self.parts.setdefault(code, []).append(np.asarray(xyz, float).reshape(-1, 3))

    def points(self, code):
        parts = self.parts[code]
        return np.vstack(parts) if parts else np.empty((0, 3))

    def all(self):
        codes = [code for code in self.parts for part in self.parts[code] for _ in range(len(part))]
        return np.vstack([p for code in self.parts for p in self.parts[code]]), np.array(codes, np.uint8)

    def support(self, x, y, base=0.0, height=20.0, lattice=False, classified=True, per_m=25):
        self.supports.append((x, y, base, base + height))
        if classified:
            n = int(per_m * height)
            z = self.rng.uniform(base, base + height, n)
            wide = np.interp(z, [base, base + height], [2.5, 0.3]) if lattice else 0.15
            angle = self.rng.uniform(0, 2 * np.pi, n)
            self.add(POLE, np.column_stack([x + wide * np.cos(angle), y + wide * np.sin(angle), z]))
        return len(self.supports) - 1

    def cable(self, a, b, start, end, constant, per_m=12.0, noise=0.03, streak=0.0, swing=0.0,
              keep=None):
        """``start``, ``end``: attachments. ``streak``: half width, sideways, of what
        the scanner makes of the cable. ``keep(share)``: which parts are seen."""
        truth = catenary(start, end, constant, swing=swing)
        length = float(np.hypot(*(truth[-1] - truth[0])[:2]))
        n = int(per_m * length)
        t = np.sort(self.rng.uniform(0, 1, n))
        if keep is not None:
            t = t[keep(t)]
        s = np.linspace(0, 1, len(truth))
        p = np.column_stack([np.interp(t, s, truth[:, i]) for i in range(3)])
        d = (truth[-1] - truth[0])[:2] / length
        side = np.array([-d[1], d[0]])
        across = self.rng.normal(0, noise, len(t)) + self.rng.uniform(-streak, streak, len(t))
        p[:, :2] += np.outer(across, side)
        p[:, 2] += self.rng.normal(0, noise, len(t))
        self.add(WIRE, p)
        self.cables.append((a, b, truth))
        return truth

    def ground(self, low, high, spacing=1.0, height=lambda x, y: np.zeros_like(x)):
        x, y = np.meshgrid(np.arange(low[0], high[0], spacing), np.arange(low[1], high[1], spacing))
        x, y = x.ravel(), y.ravel()
        self.add(GROUND, np.column_stack([x, y, height(x, y)]))


def line_scene(offsets, xs, tops, constant, seed=0, base=None, lattice=False, classified=True,
               bends=None, tilt=0.0, **cable):
    """A line along x. ``offsets``: (across, below the top) of each cable."""
    scene = Scene(seed)
    ys = bends if bends is not None else [0.0] * len(xs)
    base = base or [0.0] * len(xs)
    ids = [scene.support(x, y, b, top, lattice, classified)
           for x, y, b, top in zip(xs, ys, base, tops)]
    p = np.column_stack([xs, ys]).astype(float)
    step = np.diff(p, axis=0)
    step /= np.linalg.norm(step, axis=1)[:, None]
    along = np.vstack([step[:1], step[:-1] + step[1:], step[-1:]])
    along /= np.linalg.norm(along, axis=1)[:, None]
    side = np.column_stack([-along[:, 1], along[:, 0]])
    for i in range(len(xs) - 1):
        for across, below in offsets:
            ends = [np.append(p[k] + across * side[k], base[k] + tops[k] - below) for k in (i, i + 1)]
            scene.cable(ids[i], ids[i + 1], ends[0], ends[1], constant, **cable)
    return scene


def scenes():
    """Name -> Scene: the cases a conductor finder fails on."""
    three = [(-4, 1), (0, 0), (4, 1)]
    out = {
        "three_phases": line_scene(three, [0, 320, 700, 990], [32, 36, 30, 34], 900.0),
        "steep": line_scene(three, [0, 250, 520], [30, 30, 30], 800.0, base=[0, 60, 95]),
        "twin_streaks": line_scene([(a + d, 6) for a in (-6, 0, 6) for d in (-.27, .27)] + [(0, 0)],
                                   [0, 280, 540], [40, 40, 40], 1000.0, streak=0.19, noise=0.015, per_m=25),
        "one_streak": line_scene(three, [0, 280, 540], [40, 40, 40], 1000.0, streak=0.2, noise=0.02, per_m=25),
        "stack": line_scene([(0, 0.3 + 0.32 * i) for i in range(5)], [0, 42, 85, 125], [9, 9, 9, 9], 180.0,
                            noise=0.055, per_m=40),
        "low_voltage": line_scene([(0, 0.2 + 0.28 * i) for i in range(4)], [0, 38, 80], [9, 9, 9], 150.0,
                                  noise=0.03, per_m=9),
        "wind": line_scene(three, [0, 350, 720], [40, 40, 40], 900.0, swing=9.0),
        "gap": line_scene(three, [0, 300, 600], [34, 34, 34], 900.0,
                          keep=lambda t: (t < 0.42) | (t > 0.54)),
        "sparse": line_scene(three, [0, 300, 600], [34, 34, 34], 900.0, per_m=1.6),
        "no_poles": line_scene(three, [0, 300, 640, 900], [34, 30, 36, 34], 700.0, classified=False),
        "corners": line_scene([(-1, 0.3), (0, 0), (1, 0.3)], [0, 80, 130, 128], [10, 10, 10, 10], 300.0,
                              bends=[0, 0, 60, 150]),
        "noisy": line_scene(three, [0, 300, 600], [34, 34, 34], 900.0, noise=0.08, per_m=20),
    }
    # Two lines that cross, one 14 m above the other.
    scene = line_scene(three, [0, 300, 600], [38, 38, 38], 900.0)
    low = [scene.support(300 + 150, y, 0, 12) for y in (-45, 45)]
    for x in (-1, 0, 1):
        scene.cable(*low, (450 + x, -45, 11.8), (450 + x, 45, 11.8), 400.0)
    out["crossing"] = scene
    # A branch leaves the second pole.
    scene = line_scene([(-1, 0.4), (0, 0), (1, 0.4)], [0, 75, 150, 225], [11, 11, 11, 11], 280.0)
    far = scene.support(78, 62, 0, 11)
    for x in (-1, 0, 1):
        scene.cable(1, far, (75 + x, 0.6, 10.0), (78 + x, 62, 10.6), 260.0)
    out["branch"] = scene
    # A tight cable over a middle pole, and trees that were classified as poles.
    scene = line_scene([(-1, 0.1), (0, 0), (1, 0.1)], [0, 45, 90, 180], [9, 9, 9, 9], 900.0, per_m=25)
    for x in (22, 130, 150):
        rng = np.random.default_rng(x)
        scene.add(POLE, np.column_stack([x + rng.normal(0, .15, 200), rng.normal(0, .15, 200), rng.uniform(2, 9, 200)]))
    out["false_poles"] = scene
    # What a classifier also calls wire: insulators, jumpers, stray points.
    scene = line_scene(three, [0, 320, 640], [34, 34, 34], 900.0)
    rng = np.random.default_rng(5)
    for x in (0, 320, 640):
        for y in (-4, 0, 4):
            z = rng.uniform(29, 33.5, 60)
            scene.add(WIRE, np.column_stack([x + rng.normal(0, .06, 60), y + rng.normal(0, .06, 60), z]))
    scene.add(WIRE, np.column_stack([rng.uniform(0, 640, 60), rng.uniform(-15, 15, 60), rng.uniform(3, 40, 60)]))
    out["other_wire_points"] = scene
    return out


def score(scene, lines, near=0.12):
    """Compare Conductors with the truth.

    found: share of the true length that a conductor follows within ``near``;
    right: share of the conductors' length that follows a true cable;
    whole: true cables followed over 90 % by one single conductor;
    height: RMS height error where followed.
    """
    truth = [t for _, _, t in scene.cables]
    samples = [np.column_stack([np.interp(np.linspace(0, 1, 200), np.linspace(0, 1, len(t)), t[:, i])
                                for i in range(3)]) for t in truth]
    followed = np.zeros((len(truth), 200), bool)
    errors = []
    whole = 0
    single = np.zeros((len(truth), max(len(lines), 1)))
    for i, s in enumerate(samples):
        for k, line in enumerate(lines):
            u, d = line.aside(s)
            on = (d < near) & (u > line.curve.start - 1.5) & (u < line.curve.end + 1.5)
            single[i, k] = on.mean()
            followed[i] |= on
            if on.any():
                errors.append(line.curve.z(u[on]) - s[on, 2])
        whole += single[i].max() > 0.9
    length = right = 0.0
    for line in lines:
        p = line.world(np.linspace(line.curve.start, line.curve.end, 60))
        close = np.zeros(60, bool)
        for t in truth:
            a, d = t[:-1], np.diff(t, axis=0)
            share = np.clip(((p[:, None] - a) * d).sum(2) / (d * d).sum(1), 0, 1)
            close |= np.linalg.norm(p[:, None] - (a + share[..., None] * d), axis=2).min(1) < near
        length += line.length
        right += line.length * close.mean()
    e = np.concatenate(errors) if errors else np.array([np.nan])
    return {"cables": len(truth), "conductors": len(lines), "found": float(followed.mean()),
            "right": float(right / length) if length else 0.0, "whole": int(whole),
            "height": float(np.sqrt(np.mean(e ** 2)))}


def survey(folder, name="scene", unit=1.0, keys=None, wkt=None, tiles=1, down=False, classes=None,
           origin=(500000.0, 4000000.0), gap=None, taken=None):
    """A line of two spans over trees, on disk: the scene and its files.

    2 m under the middle cable of the first span stands a crown, another is
    4 m beside an outer cable of the second; at (90, -17) a tree of 24 m can
    reach the line, at (60, -17) one of 12 m cannot. ``gap``: (from, to)
    along the line, where no cable has a point. ``taken``: "outer" gives the
    points of one outer cable the building class, "all" those of every cable."""
    scene = line_scene([(-3, 0.5), (0, 0), (3, 0.5)], [0, 180, 350], [16, 16, 16], 600.0, seed=8)
    scene.ground((-20, -50), (370, 50), 1.0)
    rng = scene.rng
    truth = scene.cables[1][2]
    place = truth[len(truth) // 2]
    crown = rng.normal(0, 1, (900, 3))
    crown /= np.linalg.norm(crown, axis=1)[:, None]
    scene.add(VEGETATION, place + [0, 0, -2.0 - 1.5] + 1.5 * crown)
    second = scene.cables[5][2][len(truth) // 2]
    scene.add(VEGETATION, second + [0, 4.0 + 1.0, 0] + 1.0 * crown)
    scene.add(VEGETATION, np.column_stack([rng.normal(90, .5, 300), rng.normal(-17, .5, 300), rng.uniform(5, 24, 300)]))
    scene.add(VEGETATION, np.column_stack([rng.normal(60, .5, 300), rng.normal(-17, .5, 300), rng.uniform(3, 12, 300)]))
    if gap:
        scene.parts[WIRE] = [p[(p[:, 0] < gap[0]) | (p[:, 0] > gap[1])] for p in scene.parts[WIRE]]
    if taken:
        wire = scene.points(WIRE)
        mine = (wire[:, 1] > 1.5) | (taken == "all")
        scene.parts[WIRE] = [wire[~mine]]
        scene.add(BUILDING, wire[mine])
    return scene, write(scene, folder, name, unit, keys, wkt, tiles, down, classes, origin)


def write(scene, folder, name="scene", unit=1.0, keys=None, wkt=None, tiles=1, down=False, classes=None,
          origin=(500000.0, 4000000.0), formats=None):
    """The scene as LAS files, cut into ``tiles`` along x; returns their paths."""
    import laspy
    xyz, code = scene.all()
    if classes is not None:
        code = np.full(len(code), classes, np.uint8)
    paths = []
    edges = np.linspace(xyz[:, 0].min() - 1, xyz[:, 0].max() + 1, tiles + 1)
    for i in range(tiles):
        own = (xyz[:, 0] >= edges[i]) & (xyz[:, 0] < edges[i + 1])
        point_format = formats[i] if formats else 3 if keys else 6
        header = laspy.LasHeader(point_format=point_format, version="1.4" if point_format >= 6 else "1.2")
        header.scales = [0.001] * 3
        header.offsets = [float(origin[0]), float(origin[1]), 0.0]
        if keys:
            import crs_fixtures
            header.vlrs.extend(crs_fixtures.geotiff_records(laspy, [tuple(key) for key in keys]))
        if wkt:
            header.vlrs.append(laspy.vlrs.known.WktCoordinateSystemVlr(wkt))
            header.global_encoding.wkt = True
        las = laspy.LasData(header)
        las.x = origin[0] + xyz[own, 0] / unit
        las.y = origin[1] + xyz[own, 1] / unit
        las.z = (-1 if down else 1) * (100.0 + xyz[own, 2]) / unit
        las.classification = code[own]
        las.intensity = np.arange(own.sum()) % 5000
        paths.append(Path(folder) / f"{name}_{i}.las")
        las.write(str(paths[-1]))
    return [str(p) for p in paths]


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    print(json.dumps(survey(**json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))[1]))
