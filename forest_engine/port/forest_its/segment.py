"""Command line: python -m forest_its.segment IN.laz OUT.laz --weights dense|als
[--device cuda|cpu] [--work-grid METRES|auto|none]

Writes OUT with every input point and attribute plus:
  tree_id (uint32, 0 = not a tree), tree_score (float32), semantic_pred (int16:
  0 other, 1 tree, -1 no prediction).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m forest_its.segment", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--weights", choices=["dense", "als"], required=True,
                    help="dense = FOR-instanceV2 (TLS/MLS/ULS), als = ALS-XL-20-pts")
    ap.add_argument("--device", default=None, help="cuda, cuda:0, cpu (default: cuda if available)")
    ap.add_argument("--work-grid", default="auto",
                    help="cell size in metres for the working grid, 'auto' (default: "
                         "grid only above the auto threshold) or 'none'")
    ap.add_argument("--weights-dir", default=None, help="folder with the tensor-only weight files (*.pt, see weights/SHA256SUMS.json)")
    ap.add_argument("--info-json", default=None, help="write run information to this file")
    ap.add_argument("--fix-upstream-xyz-quirk", action="store_true",
                    help="use the correct superpoint xyz in the background-height filter "
                         "(differs from upstream; see PORT_NOTES.md)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    from . import lasio
    from .pipeline import segment_full

    wg = None if str(a.work_grid).lower() in ("none", "0", "off") else a.work_grid
    last = [0.0]

    def progress(stage, frac, msg):
        if a.quiet:
            return
        now = time.time()
        if now - last[0] > 2 or frac >= 1.0:
            last[0] = now
            print(f"[{frac * 100:5.1f}%] {stage}: {msg}", file=sys.stderr, flush=True)

    t0 = time.time()
    las, xyz = lasio.read_xyz(a.input)
    r = segment_full(xyz, weights=a.weights, device=a.device, progress=progress, work_grid=wg,
                     weights_dir=a.weights_dir, upstream_xyz_quirk=not a.fix_upstream_xyz_quirk)
    lasio.write_with_fields(las, a.output, {"tree_id": r["tree_id"], "tree_score": r["tree_score"],
                                            "semantic_pred": r["semantic_pred"]})
    info = r["info"]
    info["seconds_wall_with_io"] = time.time() - t0
    info["input"], info["output"] = a.input, a.output
    if not a.quiet:
        print(json.dumps(info, indent=1), file=sys.stderr)
    if a.info_json:
        with open(a.info_json, "w") as f:
            json.dump(info, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
