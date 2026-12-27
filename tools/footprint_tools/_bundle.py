"""Safe reading and writing of a post-processed footprint GeoPackage (review R3-05, R3-06, R4-03, R4-08).

A post-processor reads a delivered bundle and writes a new one. Its rules:
  * it never deletes or overwrites anything that existed before it succeeded: the new file is
    built in a fresh, randomly named directory next to the destination and moved into place
    only when complete (an earlier version removed a fixed `<name>.partial.gpkg`, which could
    be the input itself);
  * it never drops a layer: every layer it does not rewrite (`rejected_groups`,
    `split_candidates`, a reviewer's own layers, non-spatial tables) is copied through with its
    feature ids, field types and CRS, and the copy is compared with the source value by value;
  * it never mixes coordinate systems: every layer it combines must carry a CRS, the CRS must
    be projected with a unit of length (metres or feet), and all must be the same (`check_crs`).
    The tools measure in metres: `metre_factor` gives the length of the unit of a CRS, and a
    tool that measures brings the geometry to metres first (`scaled`).

A refusal is a `BundleError` with a message for the user; nothing is written when it is raised.
"""
from __future__ import annotations

import os
import shutil
import sys
import uuid
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import pyogrio
import pyproj

# the layers a footprint delivery is made of; everything else is somebody's annotation
ENGINE_LAYERS = ("roof_outline", "wall_footprint", "rejected_groups", "split_candidates")
QUEUE_LAYERS = ("review_queue", "review_queue_closed")
HINT_MAX = 254                       # longest text a Shapefile field holds


class BundleError(RuntimeError):
    """An input the tools refuse to process. The message names the files and the reason."""


def fail(e: BaseException):
    """End a command-line tool on a refusal: message on stderr, exit code 1, no traceback."""
    sys.exit(f"REFUSED: {e}")


def _same(a: Path, b: Path) -> bool:
    try:
        if a.resolve() == b.resolve():
            return True
        return a.exists() and b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


@contextmanager
def safe_bundle(dst: Path, inputs: list[Path]):
    """Yield a temporary path to write the new GeoPackage to; move it to `dst` on success.
    Refuses when `dst` is one of the inputs. Nothing that existed before is removed unless the
    whole run succeeded (then only `dst` is replaced)."""
    dst = Path(dst)
    for p in inputs:
        if _same(dst, Path(p)):
            sys.exit(f"the output must be a different file from the input ({p})")
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Not tempfile.mkdtemp: its folder is private, since Python 3.12.4 on Windows as well, and the
    # files moved out of it would stay private in a folder shared with colleagues.
    work = dst.parent / f".footprints_tmp_{uuid.uuid4().hex[:8]}"
    work.mkdir()
    tmp = work / dst.name
    try:
        yield tmp
        if os.path.lexists(f"{dst}-wal"):
            # SQLite keeps the edits of an open layer there (Windows refuses the replacement
            # by itself; Linux and macOS would make it, and the edits would be lost).
            sys.exit(f"REFUSED: {dst.name} is being edited in QGIS or another program: save the "
                     "edits, remove its layers from the project and run the tool again. The "
                     "file was not replaced")
        os.replace(tmp, dst)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def layer_names(path: Path) -> list[str]:
    return [str(r[0]) for r in pyogrio.list_layers(path)]


# ------------------------------------------------------------------ coordinate systems (review R4-03)
def as_crs(v) -> pyproj.CRS | None:
    return None if v is None else pyproj.CRS.from_user_input(v)


def crs_label(c) -> str:
    c = as_crs(c)
    if c is None:
        return "no CRS"
    e = c.to_epsg()
    return f"EPSG:{e} ({c.name})" if e else (c.name or "unnamed CRS")


def same_crs(a, b) -> bool:
    """Equal, or the same EPSG code (a CRS read from a file can differ in wording only)."""
    a, b = as_crs(a), as_crs(b)
    if a is None or b is None:
        return False
    if a == b:
        return True
    ea, eb = a.to_epsg(), b.to_epsg()
    return ea is not None and ea == eb


def metre_factor(c) -> float | None:
    """The length in metres of the unit of X and Y of a projected CRS (1 for metres, 0.3048...
    for feet); None when the coordinates are not lengths or the unit is not known."""
    import math
    c = as_crs(c)
    if c is None or not c.is_projected or len(c.axis_info) < 2:
        return None
    try:
        f0, f1 = (float(a.unit_conversion_factor) for a in c.axis_info[:2])
    except (TypeError, ValueError):
        return None
    return f0 if (math.isfinite(f0) and f0 > 0 and f0 == f1) else None


def not_metric(c) -> str | None:
    """Why areas and distances cannot be measured in this CRS (None = they can: its unit is a
    known length, metres or feet, which `metre_factor` brings to metres)."""
    c = as_crs(c)
    if not c.is_projected:
        return "not a projected CRS (its coordinates are angles)"
    if metre_factor(c) is None:
        units = [a.unit_name for a in c.axis_info[:2]]
        return f"its units are {' / '.join(units)}, not a known unit of length"
    return None


def scaled(g, factor: float):
    """A copy of a GeoDataFrame (or a geometry) with every coordinate multiplied by `factor`;
    the object itself when the factor is 1. The CRS label is kept: the caller converts to
    metres to measure and back before it writes."""
    import shapely
    if factor == 1.0 or g is None:
        return g
    if isinstance(g, gpd.GeoDataFrame):
        moved = shapely.transform(np.asarray(g.geometry.values, dtype=object), lambda c: c * factor)
        return g.set_geometry(gpd.GeoSeries(moved, index=g.index, crs=g.crs))
    return shapely.transform(g, lambda c: c * factor)


def check_crs(items: list[tuple[str, object]], metric: bool = True) -> pyproj.CRS:
    """`items` = (what, CRS) for everything a tool is about to combine. Every one must have a
    CRS, be projected with a unit of length (unless metric=False) and be the same CRS; else BundleError
    naming each of them. Returns the common CRS (the choice does not depend on the order)."""
    if not items:
        raise BundleError("nothing to check the CRS of")
    got = [(w, as_crs(c)) for w, c in items]
    none = [w for w, c in got if c is None]
    if none:
        raise BundleError("no CRS, so the coordinates cannot be combined with anything safely: "
                          + "; ".join(none) + ". Assign the true CRS of the data first.")
    if metric:
        bad = [f"{w}: {crs_label(c)}, {not_metric(c)}" for w, c in got if not_metric(c)]
        if bad:
            raise BundleError("a projected CRS in metres or in feet is required: " + "; ".join(bad))
    ref = min((c for _, c in got), key=lambda c: (c.to_epsg() is None, c.to_wkt()))
    if any(not same_crs(c, ref) for _, c in got):
        by: dict[str, list[str]] = {}
        for w, c in got:
            by.setdefault(crs_label(c), []).append(w)
        raise BundleError("different CRSs cannot be combined (nothing is reprojected or relabelled): "
                          + "; ".join(f"{lab}: {', '.join(ws)}" for lab, ws in by.items()))
    return ref


def layer_crs(path: Path, layer: str) -> pyproj.CRS | None:
    return as_crs(pyogrio.read_info(path, layer=layer)["crs"])


def bundle_crs_items(path: Path, layers: tuple[str, ...] = ENGINE_LAYERS + QUEUE_LAYERS) -> list[tuple[str, object]]:
    """(what, CRS) of the spatial layers of a bundle; layers of the file in one CRS are named together."""
    info = dict(pyogrio.list_layers(path))
    groups: list[tuple[list[str], object]] = []
    for lay in layers:
        if lay in info and info[lay] is not None:
            c = layer_crs(path, lay)
            for names, c0 in groups:
                if (c is None and c0 is None) or same_crs(c, c0):
                    names.append(lay)
                    break
            else:
                groups.append(([lay], c))
    return [(f"{path} [{', '.join(names)}]", c) for names, c in groups]


def check_bundle_crs(path: Path, layers: tuple[str, ...] = ENGINE_LAYERS + QUEUE_LAYERS) -> pyproj.CRS:
    """The layers of one bundle that the tools read together must agree (roof against wall, ...)."""
    for lay in ("roof_outline", "wall_footprint"):
        if lay not in layer_names(path):
            raise BundleError(f"{path} is not a footprint delivery: layer {lay} is missing")
    return check_crs(bundle_crs_items(path, layers))


# ------------------------------------------------------------------ layers copied through (review R4-08)
def _read_exact(path: Path, layer: str):
    """A layer as stored: frame (GeoDataFrame, or DataFrame for a table without geometry) with
    the feature id as a column, and its layer information. Integer and boolean fields holding
    nulls come back as numbers with gaps; they are restored to their field type."""
    info = pyogrio.read_info(path, layer=layer)
    df = pyogrio.read_dataframe(path, layer=layer, fid_as_index=True)
    fid = info.get("fid_column") or "fid"
    for f, dt in zip(info["fields"], info["dtypes"]):
        try:
            t = np.dtype(dt)
        except TypeError:
            continue
        if t.kind in ("i", "u") and df[f].dtype.kind == "f":
            # With an empty value in the column the reader gives floats, which cannot hold
            # every 64-bit whole number. The rows that have a value are read again on their
            # own: they come back as whole numbers, with their feature ids.
            quoted = '"' + str(f).replace('"', '""') + '"'
            _meta, fids, _geometry, columns = pyogrio.raw.read(
                path, layer=layer, columns=[f], read_geometry=False, return_fids=True,
                where=quoted + " IS NOT NULL")
            if columns[0].dtype.kind not in "iu":
                raise BundleError(f"{path} [{layer}]: field {f} is not stored as integers")
            exact = dict(zip((int(i) for i in fids), columns[0].tolist()))
            filled = {int(i) for i, empty in zip(df.index, df[f].isna()) if not empty}
            if set(exact) != filled:
                raise BundleError(f"{path} [{layer}]: field {f} could not be read exactly")
            dtype = ("UInt" if t.kind == "u" else "Int") + str(8 * t.itemsize)
            df[f] = pd.array([exact.get(int(i)) for i in df.index], dtype=dtype)
        elif t.kind == "b" and df[f].dtype != bool:
            df[f] = df[f].astype("boolean")
    if fid not in df.columns:
        df.insert(0, fid, np.asarray(df.index, dtype="int64"))
    return df.reset_index(drop=True), info, fid


def copy_layer(src: Path, tmp: Path, layer: str) -> int:
    """Copy one layer as it is: feature ids, field types, geometry type and name, CRS."""
    df, info, fid = _read_exact(src, layer)
    opt = {"FID": fid}
    kw = {}
    if isinstance(df, gpd.GeoDataFrame):
        if info.get("geometry_name"):
            opt["GEOMETRY_NAME"] = info["geometry_name"]
        if info.get("geometry_type"):
            kw["geometry_type"] = info["geometry_type"]
    with warnings.catch_warnings():                       # a layer without CRS is copied without one
        warnings.filterwarnings("ignore", message="'crs' was not provided")
        pyogrio.write_dataframe(df, tmp, layer=layer, driver="GPKG", layer_options=opt, **kw)
    return len(df)


def copy_other_layers(src: Path, tmp: Path, rewritten: tuple[str, ...]) -> dict[str, int]:
    """Copy every layer of `src` that the post-processor did not rewrite, spatial or not.
    Returns their sizes; the names are what `verify_bundle(..., copied=)` compares by content."""
    return {lay: copy_layer(src, tmp, lay) for lay in layer_names(src) if lay not in rewritten}


def _cells(s: pd.Series) -> list:
    """Values of a column for an exact comparison: nulls of any kind are None."""
    return [None if (v is None or v is pd.NA or v is pd.NaT or (isinstance(v, float) and np.isnan(v))) else v
            for v in s.astype(object)]


def layer_difference(a: Path, b: Path, layer: str) -> str | None:
    """First difference between the same layer of two files (None = identical content): feature
    count, feature ids, fields and their types, CRS, geometry (WKB) and every attribute value."""
    x, ix, fx = _read_exact(a, layer)
    y, iy, fy = _read_exact(b, layer)
    if len(x) != len(y):
        return f"{len(y)} features, {len(x)} expected"
    for key in ("fields", "dtypes"):
        if list(ix[key]) != list(iy[key]):
            return f"{key} differ: {list(iy[key])} against {list(ix[key])}"
    if (ix.get("geometry_type") or None) != (iy.get("geometry_type") or None):
        return f"geometry type {iy.get('geometry_type')} against {ix.get('geometry_type')}"
    sx, sy = isinstance(x, gpd.GeoDataFrame), isinstance(y, gpd.GeoDataFrame)
    if sx != sy:
        return "one is a spatial layer, the other a table"
    if sx:
        cx, cy = as_crs(ix["crs"]), as_crs(iy["crs"])
        if (cx is None) != (cy is None) or (cx is not None and not same_crs(cx, cy)):
            return f"CRS {crs_label(cy)} against {crs_label(cx)}"
        if list(x.geometry.to_wkb()) != list(y.geometry.to_wkb()):
            return "geometry differs"
    if list(x[fx]) != list(y[fy]):
        return "feature ids differ"
    for c in ix["fields"]:
        if _cells(x[c]) != _cells(y[c]):
            return f"values of field {c} differ"
    return None


def verify_bundle(src: Path, tmp: Path, expected: dict[str, int], copied=()) -> None:
    """Every layer of the input exists in the output, every written layer has the expected
    number of features, and every layer in `copied` has the same content as in the input."""
    have = set(layer_names(tmp))
    missing = [lay for lay in layer_names(src) if lay not in have]
    if missing:
        raise RuntimeError(f"layers lost in post-processing: {missing}")
    for lay, n in expected.items():
        m = int(pyogrio.read_info(tmp, layer=lay)["features"])
        if m != n:
            raise RuntimeError(f"layer {lay}: {m} features written, {n} expected")
    for lay in copied:
        d = layer_difference(src, tmp, lay)
        if d:
            raise RuntimeError(f"layer {lay} was not copied exactly: {d}")


# ------------------------------------------------------------------ hints
def fit_hint(head: str, clauses: list[str], lead: str = " ", more: str = " (more: see review_why)",
             none: str | None = None, limit: int = HINT_MAX) -> str:
    """`head` + `lead` + as many whole clauses (joined by "; ") as fit in `limit` characters.
    A hint is never cut inside a clause: when clauses are left out it ends with `more`; when not
    even the first one fits it is `head` + `none` (default: `more`)."""
    clauses = [c for c in clauses if c]
    for n in range(len(clauses), 0, -1):
        s = head + (lead if head else "") + "; ".join(clauses[:n]) + (more if n < len(clauses) else "")
        if len(s) <= limit:
            return s
    s = (head + ((more if none is None else none) if clauses else "")).strip()
    return s if len(s) <= limit else s[:limit + 1].rsplit(" ", 1)[0]     # between two words, never inside one
