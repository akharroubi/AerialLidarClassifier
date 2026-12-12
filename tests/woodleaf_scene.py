"""A small synthetic forest for the checks of the Wood and leaf separation tool.

    python -B woodleaf_scene.py JOB.json

Runs in the classifiers' environment (laspy, numpy). JOB: {"write": path,
"keep": share of the points kept (1.0 dense, 0.01 sparse), "feet": true for
the same scene in US survey feet, "point_format": 3 or 6, "seed": int,
"extra": name of an extra field to add, "input_class_field": true to give
the file a field named input_class, "geotiff_epsg": an EPSG code to write the
file as LAS 1.2 with that code alone in GeoTIFF keys}. Prints one JSON line:
the number of points written.
"""
import json
import sys

import laspy
import numpy as np

US_FOOT = 1200 / 3937
UTM31_WKT = (
    'PROJCS["WGS 84 / UTM zone 31N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",'
    '6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
    'PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],'
    'PARAMETER["central_meridian",3],PARAMETER["scale_factor",0.9996],'
    'PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1],'
    'AUTHORITY["EPSG","32631"]]')
FEET_WKT = UTM31_WKT.replace('UNIT["metre",1]', 'UNIT["US survey foot",0.304800609601219]') \
    .replace('AUTHORITY["EPSG","32631"]', 'AUTHORITY["EPSG","0"]')


def scene(seed):
    rng = np.random.default_rng(seed)
    side = 24.0
    parts, classes = [], []
    n = int(side * side * 300)
    ground = np.column_stack([rng.uniform(0, side, n), rng.uniform(0, side, n),
                              rng.normal(0, 0.02, n)])
    parts.append(ground)
    classes.append(np.full(n, 2))
    for k in range(8):
        cx, cy = rng.uniform(3, side - 3, 2)
        radius, height = rng.uniform(0.12, 0.3), rng.uniform(9, 14)
        m = 30_000
        angle = rng.uniform(0, 2 * np.pi, m)
        z = rng.uniform(0, height, m)
        stem = np.column_stack([cx + radius * np.cos(angle), cy + radius * np.sin(angle), z])
        parts.append(stem)
        classes.append(np.full(m, 1))
        c = 20_000
        direction = rng.normal(size=(c, 3))
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        crown = np.column_stack([cx, cy, height * 0.8]) + direction * [2.5, 2.5, 2.0] \
            * rng.uniform(0.6, 1.0, (c, 1))
        parts.append(crown)
        classes.append(np.full(c, 5))
    xyz = np.vstack(parts) + [500_100.0, 5_600_200.0, 80.0]
    return xyz, np.concatenate(classes).astype(np.uint8)


def main():
    job = json.loads(open(sys.argv[1], encoding="utf-8").read())
    xyz, classes = scene(int(job.get("seed", 7)))
    keep = float(job.get("keep", 1.0))
    if keep < 1.0:
        rng = np.random.default_rng(11)
        pick = np.sort(rng.choice(len(xyz), int(len(xyz) * keep), replace=False))
        xyz, classes = xyz[pick], classes[pick]
    feet = bool(job.get("feet"))
    if feet:
        xyz = xyz / US_FOOT
    epsg = int(job.get("geotiff_epsg") or 0)
    header = laspy.LasHeader(point_format=int(job.get("point_format", 3)),
                             version="1.2" if epsg else "1.4")
    header.scales = [0.001, 0.001, 0.001]
    header.offsets = np.floor(xyz.min(0))
    if job.get("extra"):
        header.add_extra_dim(laspy.ExtraBytesParams(name=job["extra"], type="uint16"))
    if job.get("input_class_field"):
        header.add_extra_dim(laspy.ExtraBytesParams(name="input_class", type="uint8"))
    if epsg:
        # An older file whose CRS is an EPSG code alone, in GeoTIFF keys:
        # model type projected, raster type, the code, and no unit key.
        import struct
        keys = [(1024, 0, 1, 1), (1025, 0, 1, 1), (3072, 0, 1, epsg)]
        header.vlrs.append(laspy.VLR(
            user_id="LASF_Projection", record_id=34735, description="GeoTIFF GeoKeyDirectoryTag",
            record_data=struct.pack("<4H", 1, 1, 0, len(keys))
            + b"".join(struct.pack("<4H", *key) for key in keys)))
    else:
        header.vlrs.append(laspy.vlrs.known.WktCoordinateSystemVlr(
            FEET_WKT if feet else UTM31_WKT))
        header.global_encoding.wkt = True
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.classification = classes
    las.intensity = (np.arange(len(xyz)) % 65000).astype(np.uint16)
    las.gps_time = np.arange(len(xyz), dtype=np.float64) * 1e-5
    if header.point_format.id < 6:
        las.scan_angle_rank = (np.arange(len(xyz)) % 41 - 20).astype(np.int8)
    if job.get("extra"):
        las[job["extra"]] = (np.arange(len(xyz)) % 60000).astype(np.uint16)
    if job.get("input_class_field"):
        las["input_class"] = np.full(len(xyz), 9, dtype=np.uint8)
    las.write(job["write"])
    print(json.dumps({"points": int(len(xyz))}))


if __name__ == "__main__":
    main()
