"""Print what the tools need to know about a LAS / LAZ file, as JSON.

    python las_info.py FILE [--classes]

Runs in the tools environment (laspy). One JSON object on standard
output:

    points        number of points declared by the header
    point_format  LAS point format id
    version       "1.2", "1.4"...
    bounds        [min x, min y, min z, max x, max y, max z]
    extra_dimensions  names of the extra fields of the points (LAS extra bytes)
    wkt           CRS as WKT when the file has a WKT record, else null
    epsg          EPSG code of the GeoTIFF keys (LAS 1.0 to 1.3), else null
    classes       with --classes: {class: number of points}, from a full
                  read of the file (exact, not sampled)

Exit code 0, or 1 with {"error": text}.
"""
import json
import sys


def _records(header):
    records = []
    for name in ("vlrs", "evlrs"):
        records.extend(list(getattr(header, name, None) or []))
    return records


def _whole_number(value):
    """int(value), or None when it is not a whole number."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def crs_of(header):
    """(wkt, epsg) written in the header; either may be None."""
    wkt = None
    epsg = None
    for record in _records(header):
        kind = type(record).__name__
        user = str(getattr(record, "user_id", "")).strip("\x00")
        if kind == "WktCoordinateSystemVlr" or (
                user == "LASF_Projection" and getattr(record, "record_id", None) == 2112):
            text = getattr(record, "string", None)
            if not text:
                raw = getattr(record, "record_data", None)
                text = bytes(raw).decode("utf-8", errors="ignore") if raw else None
            if text and text.strip("\x00 \n"):
                wkt = text.strip("\x00 \n")
        elif kind == "GeoKeyDirectoryVlr":
            keys = {}
            for entry in getattr(record, "geo_keys", None) or []:
                location = _whole_number(getattr(entry, "tiff_tag_location", None))
                key = _whole_number(getattr(entry, "id", None))
                value = _whole_number(getattr(entry, "value_offset", None))
                if location == 0 and key is not None and value is not None:
                    keys[key] = value
            for key in (3072, 2048):          # projected, then geographic
                code = keys.get(key)
                if code and code not in (0, 32767) and epsg is None:
                    epsg = code
    return wkt, epsg


def describe(path, with_classes=False, chunk_points=2_000_000):
    import laspy
    import numpy as np

    with laspy.open(str(path)) as reader:
        header = reader.header
        wkt, epsg = crs_of(header)
        keys = any(len(getattr(record, "geo_keys", None) or []) for record in _records(header))
        info = {
            "points": int(header.point_count),
            "point_format": int(header.point_format.id),
            "version": str(header.version),
            "bounds": [float(value) for value in list(header.mins) + list(header.maxs)],
            "extra_dimensions": [dimension.name
                                 for dimension in header.point_format.extra_dimensions],
            "wkt": wkt,
            "epsg": epsg,
            # Also GeoTIFF keys without an EPSG code: the file says something about its CRS.
            "crs_record": bool(wkt or epsg or keys),
        }
    if with_classes:
        # Point formats 6 and later store each field in its own layer of a
        # LAZ chunk: reading the classification alone is about twice as fast.
        options = {}
        selection = getattr(laspy, "DecompressionSelection", None)
        if selection is not None and info["point_format"] >= 6:
            options["decompression_selection"] = selection.base() | selection.CLASSIFICATION
        counts = np.zeros(256, dtype=np.int64)
        read = 0
        with laspy.open(str(path), **options) as reader:
            for points in reader.chunk_iterator(chunk_points):
                counts += np.bincount(np.asarray(points.classification), minlength=256)
                read += len(points)
        if read != info["points"]:
            raise ValueError(f"the header declares {info['points']:,} points but "
                             f"{read:,} were read: the file is truncated or damaged")
        info["classes"] = {str(code): int(number)
                           for code, number in enumerate(counts) if number}
    return info


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    with_classes = "--classes" in argv
    paths = [arg for arg in argv if arg != "--classes"]
    if len(paths) != 1:
        print(json.dumps({"error": "Usage: las_info.py FILE [--classes]"}))
        return 1
    try:
        info = describe(paths[0], with_classes)
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
