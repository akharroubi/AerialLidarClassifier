"""LAS/LAZ input/output that keeps every input point and attribute."""
from __future__ import annotations

from typing import Dict

import numpy as np

OUTPUT_FIELDS = {"tree_id": np.uint32, "tree_score": np.float32, "semantic_pred": np.int16}


def read_xyz(path: str):
    import laspy

    las = laspy.read(path)
    xyz = np.vstack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)]).T
    return las, xyz


def write_with_fields(las, out_path: str, fields: Dict[str, np.ndarray]) -> None:
    """Add (or overwrite) extra dimensions on the input LasData and write it.
    All original points, attributes, VLRs and header scales/offsets are kept."""
    import laspy

    names = set(las.point_format.dimension_names)
    new = [laspy.ExtraBytesParams(name=k, type=OUTPUT_FIELDS.get(k, v.dtype))
           for k, v in fields.items() if k not in names]
    if new:
        las.add_extra_dims(new)
    n = len(las.points)
    for k, v in fields.items():
        if len(v) != n:
            raise ValueError(f"{k}: {len(v)} values for {n} points")
        las[k] = v.astype(OUTPUT_FIELDS.get(k, v.dtype))
    las.write(out_path)
