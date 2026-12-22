"""A real forest plot as a LAS file, for the checks of the Tree segmentation tool.

    python -B treeseg_scene.py JOB.json

Runs in the classifiers' environment (laspy, numpy). The plot is a folder
with ``coord.npy`` (and optionally ``instance.npy``, the reference trees),
named by JOB "plot" or by the environment variable ALC_TREESEG_PLOT. A
synthetic forest would not do: the model is checked on real trees.

JOB: {"write": path, "plot": folder, "feet": true for the same plot in US
survey feet, "point_format": 3 or 6, "extra": name of an extra field to add,
"tree_field": true to give the file a field named tree_id, "no_crs": true
for a file without CRS, "keep": share of the points kept (sparse data),
"depth": true for the same plot with Z as a depth (the vertical axis of its
CRS points down, EPSG:5715 "MSL depth", Z negated)}.
Prints one JSON line: the number of points and of reference trees.
"""
import json
import os
import sys
from pathlib import Path

import laspy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from woodleaf_scene import FEET_WKT, US_FOOT, UTM31_WKT  # noqa: E402

# UTM 31N with the vertical CRS "MSL depth" (EPSG:5715), whose axis points
# down: Z is a depth, heights are -Z.
DEPTH_WKT = (
    'COMPD_CS["WGS 84 / UTM zone 31N + MSL depth",' + UTM31_WKT + ','
    'VERT_CS["MSL depth",VERT_DATUM["Mean Sea Level",2005,AUTHORITY["EPSG","5100"]],'
    'UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Depth",DOWN],AUTHORITY["EPSG","5715"]]]')


def main():
    job = json.loads(open(sys.argv[1], encoding="utf-8").read())
    plot = Path(job.get("plot") or os.environ.get("ALC_TREESEG_PLOT", ""))
    if not (plot / "coord.npy").is_file():
        raise SystemExit(f"no coord.npy in {plot} (set ALC_TREESEG_PLOT)")
    xyz = np.load(plot / "coord.npy").astype(np.float64) + [500_100.0, 5_600_200.0, 80.0]
    reference = np.load(plot / "instance.npy").reshape(-1) if (plot / "instance.npy").is_file() \
        else np.zeros(len(xyz), dtype=np.int64)
    keep = float(job.get("keep", 1.0))
    if keep < 1.0:
        rng = np.random.default_rng(11)
        pick = np.sort(rng.choice(len(xyz), int(len(xyz) * keep), replace=False))
        xyz, reference = xyz[pick], reference[pick]
    feet = bool(job.get("feet"))
    if feet:
        xyz = xyz / US_FOOT
    depth = bool(job.get("depth"))
    if depth:
        xyz = xyz * [1.0, 1.0, -1.0]
    header = laspy.LasHeader(point_format=int(job.get("point_format", 3)), version="1.4")
    header.scales = [0.001, 0.001, 0.001]
    header.offsets = np.floor(xyz.min(0))
    if job.get("extra"):
        header.add_extra_dim(laspy.ExtraBytesParams(name=job["extra"], type="uint16"))
    if job.get("tree_field"):
        header.add_extra_dim(laspy.ExtraBytesParams(name="tree_id", type="uint16"))
    if not job.get("no_crs"):
        header.vlrs.append(laspy.vlrs.known.WktCoordinateSystemVlr(
            FEET_WKT if feet else DEPTH_WKT if depth else UTM31_WKT))
        header.global_encoding.wkt = True
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.classification = np.where(reference > 0, 5, 2).astype(np.uint8)
    las.intensity = (np.arange(len(xyz)) % 65000).astype(np.uint16)
    las.gps_time = np.arange(len(xyz), dtype=np.float64) * 1e-5
    if header.point_format.id < 6:
        las.scan_angle_rank = (np.arange(len(xyz)) % 41 - 20).astype(np.int8)
    if job.get("extra"):
        las[job["extra"]] = (np.arange(len(xyz)) % 60000).astype(np.uint16)
    if job.get("tree_field"):
        las["tree_id"] = np.full(len(xyz), 7, dtype=np.uint16)
    las.write(job["write"])
    print(json.dumps({"points": int(len(xyz)),
                      "reference_trees": int(len(np.unique(reference[reference > 0])))}))


if __name__ == "__main__":
    main()
