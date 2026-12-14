"""Write the test scene of the profile checks (tests/qgis_profiles_checks.py).

Runs in the tools environment (numpy, laspy):

    python profile_scene.py JOB.json

The scene is a strip of ground 120 m long and 50 m wide on the plane
z = 50 + 0.02 x + 0.05 y (x along the strip, y across, in metres from the
origin of the scene), with a building 15 m by 15 m that has no ground
under it, and vegetation above the ground. Every height asked of the
profile tool is therefore known exactly, and so is the place where the
ground is missing.

JOB.json:
    files     [{"path", "west", "east"}]: the points with west <= x < east
              go into that file (tiles of one survey)
    origin    [X, Y] of the scene in the coordinates of the file
    unit      metres per unit of the file (0.3048...: the scene in feet)
    keys      GeoTIFF keys of the CRS ([[key, value], ...]); null: no CRS
    classes   null, or the class given to every point (a file without ground)
    shift     [dx, dy] added to the scene before it is cut into files
"""
import json
import sys
from pathlib import Path

import laspy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crs_fixtures  # noqa: E402

LENGTH, HALF_WIDTH = 120.0, 25.0
BUILDING = (58.0, 5.0, 73.0, 20.0)          # x0, y0, x1, y1


def surface(x, y):
    return 50.0 + 0.02 * np.asarray(x) + 0.05 * np.asarray(y)


def scene(seed=5):
    """(x, y, z, class) of the scene, in metres from its origin."""
    rng = np.random.default_rng(seed)
    spacing = 0.5
    xx, yy = np.meshgrid(np.arange(0.0, LENGTH + spacing / 2, spacing),
                         np.arange(-HALF_WIDTH, HALF_WIDTH + spacing / 2, spacing))
    x = np.round(xx.ravel() + rng.uniform(-0.15, 0.15, xx.size), 3)
    y = np.round(yy.ravel() + rng.uniform(-0.15, 0.15, yy.size), 3)
    inside = ((x > BUILDING[0]) & (x < BUILDING[2]) & (y > BUILDING[1]) & (y < BUILDING[3]))
    z = surface(x, y)
    classes = np.full(x.size, 2, dtype=np.uint8)
    # The roof of the building, in place of the ground under it.
    z[inside] = surface(x[inside], y[inside]) + 6.0
    classes[inside] = 6
    # Vegetation above the ground: must not pull the terrain line up.
    count = 4000
    vx = rng.uniform(0.0, LENGTH, count)
    vy = rng.uniform(-HALF_WIDTH, HALF_WIDTH, count)
    vz = surface(vx, vy) + rng.uniform(0.3, 8.0, count)
    return (np.concatenate((x, vx)), np.concatenate((y, vy)), np.concatenate((z, vz)),
            np.concatenate((classes, np.full(count, 5, dtype=np.uint8))))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    job = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    x, y, z, classes = scene()
    if job.get("classes") is not None:
        classes = np.full(x.size, int(job["classes"]), dtype=np.uint8)
    shift = job.get("shift") or [0.0, 0.0]
    unit = float(job.get("unit") or 1.0)
    origin = job.get("origin") or [0.0, 0.0]
    total = 0
    for entry in job["files"]:
        keep = (x >= float(entry["west"])) & (x < float(entry["east"]))
        header = laspy.LasHeader(point_format=3, version="1.2")
        header.scales = [0.001, 0.001, 0.001]
        header.offsets = [float(origin[0]), float(origin[1]), 0.0]
        if job.get("keys") is not None:
            header.vlrs.extend(crs_fixtures.geotiff_records(
                laspy, [tuple(key) for key in job["keys"]]))
        cloud = laspy.LasData(header)
        cloud.x = origin[0] + (x[keep] + shift[0]) / unit
        cloud.y = origin[1] + (y[keep] + shift[1]) / unit
        cloud.z = z[keep] / unit
        cloud.classification = classes[keep]
        cloud.write(str(entry["path"]))
        total += int(keep.sum())
    print(json.dumps({"points": total}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
