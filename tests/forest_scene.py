"""A small synthetic forest for the checks of the Forest inventory tool.

    python forest_scene.py JOB.json          (in the classifiers' environment: numpy, laspy)

Two uses, both driven by a JSON job:

  {"write": "scene.las", ...}   writes the scene: rough ground and trees made of a trunk
                                 cylinder and a cone crown, as a terrestrial scanner sees them
  {"read": "result.laz"}        prints what a result holds (points, fields, tree numbers)

Options of "write" (all optional):
  trees        number of trees (default 4), on a square grid 9 m apart
  seed         random seed (default 0)
  unit_m       metres per unit of the file (1.0, or 1200/3937 for US survey feet): the same
               scene is written in that unit, so two files that differ only by it describe
               the same forest
  wkt          CRS written into the file as WKT (the file is then LAS 1.4, point format 6)
  epsg         CRS written as GeoTIFF keys (LAS 1.2, point format 3)
  geographic   true: longitude and latitude in degrees with EPSG:4326 keys (a file the tool
               must refuse)
  ground_class false: no point is in class 2 (the tool then computes the ground itself)
  tree_field   true: the file already has an extra field "treeID" (uint8, value 7)
  copc         true: the file has the info record of a COPC file
  copies       repeat the scene this many times side by side (a larger file for cancel checks)

The trees stand at known places with known trunk radii: the job answer lists them
("truth"), in metres relative to the scene origin.
"""
import json
import sys

import numpy as np

ORIGIN = np.array([500000.0, 5600000.0, 100.0])        # metres
SPACING = 9.0
BUILDING_X = 34.0           # west wall of the optional building, metres east of the first tree
BUILDING_HEIGHT = 6.0
BUILDING_LABEL = 9000


def make_forest(trees=4, seed=0):
    """(xyz in metres relative to the origin, tree index per point with 0 for the ground,
    truth: [{"x", "y", "height", "radius"}])."""
    rng = np.random.default_rng(seed)
    points, labels, truth = [], [], []
    side = int(np.ceil(np.sqrt(trees)))
    extent = side * SPACING
    count = int(extent * extent * 40)
    ground = np.c_[rng.uniform(-SPACING / 2, extent - SPACING / 2, count),
                   rng.uniform(-SPACING / 2, extent - SPACING / 2, count),
                   rng.normal(0, 0.02, count)]
    points.append(ground)
    labels.append(np.zeros(count, int))
    for tree in range(trees):
        cx, cy = (tree % side) * SPACING, (tree // side) * SPACING
        height = rng.uniform(14, 18)
        radius = rng.uniform(0.12, 0.2)
        crown_base = rng.uniform(4, 6)
        crown_radius = rng.uniform(2.0, 2.8)
        n_trunk = 24000
        angle = rng.uniform(0, 2 * np.pi, n_trunk)
        z = rng.uniform(0, height, n_trunk)
        trunk = np.c_[cx + radius * np.cos(angle), cy + radius * np.sin(angle), z]
        n_crown = 30000
        zc = crown_base + (height - crown_base) * (1 - np.sqrt(rng.uniform(0, 1, n_crown)))
        limit = crown_radius * (height - zc) / (height - crown_base)
        reach = limit * np.sqrt(rng.uniform(0.3, 1.0, n_crown))
        angle = rng.uniform(0, 2 * np.pi, n_crown)
        crown = np.c_[cx + reach * np.cos(angle), cy + reach * np.sin(angle), zc]
        both = np.vstack([trunk, crown])
        both[:n_trunk] += rng.normal(0, 0.003, (n_trunk, 3))
        both[n_trunk:] += rng.normal(0, 0.01, (n_crown, 3))
        points.append(both)
        labels.append(np.full(len(both), tree + 1))
        truth.append({"x": cx, "y": cy, "height": float(height), "radius": float(radius)})
    xyz = np.vstack(points)
    labels = np.concatenate(labels)
    order = rng.permutation(len(xyz))
    return xyz[order], labels[order], truth


def write(job) -> dict:
    import laspy

    xyz, labels, truth = make_forest(int(job.get("trees", 4)), int(job.get("seed", 0)))
    copies = int(job.get("copies", 1))
    if copies > 1:
        width = float(np.ptp(xyz[:, 0])) + SPACING
        xyz = np.vstack([xyz + [k * width, 0, 0] for k in range(copies)])
        labels = np.concatenate([np.where(labels > 0, labels + k * 1000, 0)
                                 for k in range(copies)])
    if job.get("building"):
        # A flat-roofed building 8 x 8 x 6 m and its ground, 20 m east of the trees.
        rng = np.random.default_rng(7)
        x0, y0, side, height = BUILDING_X, 0.0, 8.0, BUILDING_HEIGHT
        n = 40000
        around = np.c_[rng.uniform(x0 - 4, x0 + side + 4, n), rng.uniform(y0 - 4, y0 + side + 4, n),
                       rng.normal(0, 0.02, n)]
        inside = ((around[:, 0] > x0) & (around[:, 0] < x0 + side)
                  & (around[:, 1] > y0) & (around[:, 1] < y0 + side))
        around = around[~inside]
        roof = np.c_[rng.uniform(x0, x0 + side, n), rng.uniform(y0, y0 + side, n),
                     np.full(n, height) + rng.normal(0, 0.01, n)]
        t = rng.uniform(0, 4 * side, n)
        wall_x = np.select([t < side, t < 2 * side, t < 3 * side], [x0 + t, x0 + side,
                           x0 + 3 * side - t], x0)
        wall_y = np.select([t < side, t < 2 * side, t < 3 * side], [y0, y0 + t - side,
                           y0 + side], y0 + 4 * side - t)
        walls = np.c_[wall_x, wall_y, rng.uniform(0, height, n)]
        xyz = np.vstack([xyz, around, roof, walls])
        labels = np.concatenate([labels, np.zeros(len(around), int),
                                 np.full(len(roof) + len(walls), BUILDING_LABEL)])
    unit = float(job.get("unit_m", 1.0))
    if job.get("geographic"):
        coordinates = np.c_[5.0 + xyz[:, 0] / 70000.0, 50.0 + xyz[:, 1] / 111000.0,
                            ORIGIN[2] + xyz[:, 2]]
        scales = [1e-9, 1e-9, 0.001]
    else:
        coordinates = (xyz + ORIGIN) / unit
        scales = [0.001 / unit] * 3 if unit != 1.0 else [0.001] * 3
    wkt = job.get("wkt") or ""
    header = laspy.LasHeader(point_format=6 if wkt else 3, version="1.4" if wkt else "1.2")
    header.scales = scales
    header.offsets = np.floor(coordinates.min(axis=0))
    las = laspy.LasData(header)
    las.x, las.y, las.z = coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]
    las.intensity = (np.arange(len(xyz)) % 65536).astype(np.uint16)
    classes = np.where(labels == 0, 2, np.where(labels == BUILDING_LABEL, 6, 5)).astype(np.uint8)
    if job.get("ground_class") is False:
        classes[:] = 1
    las.classification = classes
    las.add_extra_dim(laspy.ExtraBytesParams(name="truth_tree", type=np.uint16))
    las.truth_tree = (labels % 65536).astype(np.uint16)
    if job.get("tree_field"):
        las.add_extra_dim(laspy.ExtraBytesParams(name="treeID", type=np.uint8))
        las.treeID = np.full(len(xyz), 7, dtype=np.uint8)
    epsg = 4326 if job.get("geographic") else job.get("epsg")
    if wkt:
        from laspy.vlrs.known import WktCoordinateSystemVlr
        las.header.vlrs.append(WktCoordinateSystemVlr(wkt))
        las.header.global_encoding.wkt = True
    elif epsg:
        from laspy.vlrs.known import GeoKeyDirectoryVlr, GeoKeyEntryStruct
        record = GeoKeyDirectoryVlr()
        record.geo_keys = []                # laspy starts the record with one empty key
        entries = ([(1024, 2), (1025, 1), (2048, int(epsg))] if job.get("geographic")
                   else [(1024, 1), (1025, 1), (3072, int(epsg))])
        for key, value in entries:
            entry = GeoKeyEntryStruct()
            entry.id, entry.tiff_tag_location, entry.count, entry.value_offset = key, 0, 1, value
            record.geo_keys.append(entry)
        record.geo_keys_header.number_of_keys = len(entries)
        las.header.vlrs.append(record)
    if job.get("copc"):
        las.header.vlrs.append(laspy.VLR(user_id="copc", record_id=1, record_data=bytes(160)))
    las.write(str(job["write"]))
    return {"points": int(len(xyz)), "truth": truth, "origin": [float(v) for v in ORIGIN],
            "ground_points": int((labels == 0).sum())}


def read(job) -> dict:
    import hashlib
    import laspy

    las = laspy.read(str(job["read"]))
    names = list(las.point_format.dimension_names)
    answer = {"points": int(len(las.points)), "fields": names,
              "fields_sha256": {name: hashlib.sha256(np.asarray(las[name]).tobytes())
                                .hexdigest() for name in names},
              "version": str(las.header.version), "point_format": int(las.point_format.id),
              "vlrs": [type(record).__name__ for record in las.header.vlrs],
              "geo_keys": [[int(key.id), int(key.value_offset)] for record in las.header.vlrs
                           if type(record).__name__ == "GeoKeyDirectoryVlr"
                           for key in record.geo_keys],
              "x_range": [float(las.x.min()), float(las.x.max())],
              "z_range": [float(las.z.min()), float(las.z.max())]}
    field = job.get("tree_field") or "treeID"
    if field in names:
        ids = np.asarray(las[field]).astype(np.int64)
        answer["tree_ids"] = int(len(np.unique(ids[ids > 0])))
        answer["points_in_trees"] = int((ids > 0).sum())
        answer["tree_field_type"] = str(np.asarray(las[field]).dtype)
        if "truth_tree" in names:
            truth = np.asarray(las.truth_tree).astype(np.int64)
            purity = []
            for tree in np.unique(truth[truth > 0]):
                found, counts = np.unique(ids[truth == tree], return_counts=True)
                purity.append([int(tree), int(found[np.argmax(counts)]),
                               round(float(counts.max() / counts.sum()), 4)])
            answer["purity"] = purity
            answer["ground_not_tree"] = round(float(np.mean(ids[truth == 0] == 0)), 4)
    if job.get("east_of") is not None and field in names:
        # The points east of a line: those outside a plot boundary in the checks.
        far = np.asarray(las.x) > float(job["east_of"])
        answer["far_points"] = int(far.sum())
        answer["far_tree_points"] = int((ids[far] > 0).sum())
        answer["far_tree_ids"] = int(len(np.unique(ids[far][ids[far] > 0])))
        answer["near_tree_ids"] = int(len(np.unique(ids[~far][ids[~far] > 0])))
        if "hag" in names:
            heights = np.asarray(las.hag)[far].astype(np.float64)
            answer["far_hag"] = [float(np.nanmin(heights)), float(np.nanmax(heights)),
                                 bool(np.isfinite(heights).all())]
        if "tree_score" in names:
            answer["far_score_max"] = float(np.asarray(las.tree_score)[far].max())
    for name in ("hag", "hag_1", "tree_score", "intensity", "truth_tree"):
        if name in names:
            values = np.asarray(las[name]).astype(np.float64)
            answer[name] = [float(values.min()), float(values.max()), float(values.sum())]
    if "treeID" in names and job.get("tree_field"):
        answer["first_treeID"] = [int(v) for v in np.unique(np.asarray(las.treeID))[:5]]
    return answer


def main() -> int:
    with open(sys.argv[1], encoding="utf-8") as handle:
        job = json.load(handle)
    print(json.dumps(write(job) if "write" in job else read(job)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
