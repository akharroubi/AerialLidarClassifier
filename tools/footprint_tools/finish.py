"""Audit and worklist of one footprint delivery, in one process.

    python finish.py --delivery NAME.gpkg --points FILE.laz --final NAME_delivery.gpkg [--audit]
    python finish.py --delivery SET.gpkg --tile-set INDEX.json --final SET_delivery.gpkg [--audit]
                     [--previous EARLIER_delivery.gpkg]

--previous names the delivery this run replaces when the final delivery is written somewhere
else first (a set of tiles is finished in a work folder): the reviewer's status and notes of its
worklist are carried over to the new worklist, and its tasks that no longer exist are kept in
`review_queue_closed`. That file is only read. Without it, the worklist of an existing --final is
used the same way.

The two steps are the tools next to this file (coverage_audit.py,
review_queue.py), run one after the other: audit against the points, then
the worklist. Running them here instead of as two programs saves a start
of Python with geopandas, several seconds on every run. Each step still writes its
own file and replaces an existing one only when it succeeds; the files of
the intermediate steps are removed at the end, when the final delivery
exists.

Prints the output of the steps and, last, one line:
    FINISH {"audit_patches": true|false, "steps": [...]}
Exit code 0 when the final delivery is written; any failure of a step
ends the program with that step's message and a non-zero code.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # tools/: the footprints package
sys.path.insert(0, str(Path(__file__).parent))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delivery", required=True, help="the GeoPackage written by the extraction")
    ap.add_argument("--points", nargs="+", help="the LAS/LAZ files it was made from")
    ap.add_argument("--tile-set", help="instead of --points: the index of the tile set it was made from "
                                       "(tile_set.py); every tile counts only inside its own claim, so points "
                                       "that two overlapping tiles both hold are counted once")
    ap.add_argument("--scheme", default="asprs")
    ap.add_argument("--final", required=True, help="the delivery with the worklist")
    ap.add_argument("--audit", action="store_true", help="run the coverage audit")
    ap.add_argument("--previous", help="the delivery this run replaces, when --final is written elsewhere "
                                       "first: its review_queue and review_queue_closed give the reviewer's "
                                       "status and notes to carry over (read only)")
    a = ap.parse_args(argv)
    if bool(a.points) == bool(a.tile_set):
        ap.error("give either --points or --tile-set")
    if a.tile_set:
        tiles = json.loads(Path(a.tile_set).read_text(encoding="utf-8"))["tiles"]
        clouds = [(t["path"], [float(v) for v in t["claim"]]) for t in tiles]
    else:
        clouds = [(p, None) for p in a.points]

    delivery, final = Path(a.delivery), Path(a.final)
    stem = delivery.with_suffix("")
    current = delivery
    steps, leftovers, patches = [], [], False

    if a.audit:
        import coverage_audit
        from footprints.io_las import LasFileError
        audited = Path(f"{stem}_audited.gpkg")
        patch_file = Path(f"{stem}_coverage_patches.gpkg")
        try:
            coverage_audit.main_bundle(argparse.Namespace(
                bundle=str(current), points=[p for p, _ in clouds], clouds=clouds, scheme=a.scheme,
                out=str(patch_file), out_bundle=str(audited), min_cells=None, min_pts=None))
        except SystemExit as stop:
            if stop.code != 1:              # 1 = patches found: they are records of the audited copy
                raise
            patches = True
        except LasFileError as ex:          # a point cloud that is damaged or incomplete: no audit of it
            print(f"finish: the audit cannot read the point cloud. {ex}", file=sys.stderr)
            return 2
        current = audited
        leftovers += [audited, patch_file]
        steps.append("audit")

    import review_queue
    arguments = [str(current), str(final)]
    if a.previous and Path(a.previous).is_file():
        arguments += ["--carry-from", a.previous]
    code = review_queue.main(arguments)
    if code not in (None, 0):
        return int(code)
    steps.append("worklist")
    if not final.is_file():
        print(f"finish: {final} was not written", file=sys.stderr)
        return 1
    for leftover in leftovers:                # every one is contained in the final delivery
        try:
            leftover.unlink(missing_ok=True)
        except OSError as exc:
            print(f"finish: {leftover.name} could not be removed ({exc})")
    print("FINISH " + json.dumps({"audit_patches": patches, "steps": steps}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
