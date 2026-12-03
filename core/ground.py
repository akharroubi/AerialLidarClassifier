"""Ground filter (SMRF, Pingel, Clarke and McBride 2013) and height above ground.

Numpy and scipy only. Some models take the height of each point above the
ground as an input: this module computes it, with the same code and the
same settings as when those models were trained, so the input a model sees
in the plugin is the one it learned from. The settings are in the card of
the model (``smrf``): cell 1 m, slope 0.15, window 18 m, threshold 0.5 m,
scalar 1.25.

Algorithm
  1. minimum-z raster at ``cell``; empty cells are filled from their nearest neighbour;
     cells more than ``low_outlier`` m below the local median are treated as empty;
  2. progressive morphological opening with square windows of radius 1..window/cell;
     a cell is an object when it drops by more than slope * radius * cell in one step;
  3. provisional DEM = inpainted minimum of the ground cells; a point is ground when
     |z - DEM| <= threshold + scalar * DEM slope at the point;
  4. final DEM = inpainted mean z of the ground points per cell; height = z - final DEM.

The filter is not local: in rare places (wide flat roofs, embankments, water)
what it calls ground depends on how much of the scene it sees, far beyond the
size of its window. A file processed in tiles therefore gets ONE ground,
computed on the whole file, and every tile reads its heights from it:
``smrf`` on the whole array when the file is in memory, ``GroundBuilder`` fed
in parts (two rounds over the points) when it is not.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager

import numpy as np
from scipy import ndimage

DEFAULTS = dict(cell=1.0, slope=0.15, window=18.0, threshold=0.5, scalar=1.25, low_outlier=5.0)
_CHUNK = 20_000_000

# The raster covers the bounding box of the cloud, empty parts included, so
# its cost follows the area of the box, not the number of points (see
# core.memory.GROUND_BYTES_PER_CELL). Its steps are single numpy calls that
# can take minutes on a large box: ``watch`` lets the caller cancel between
# them and follow their progress. It changes nothing in the computation.
_WATCH = threading.local()


@contextmanager
def watch(cancel_callback=None, progress_callback=None):
    """Within the block, the ground computations of this thread (``smrf``,
    ``GroundBuilder.close_lowest`` and ``finish``) call ``cancel_callback()``
    between their steps and raise InterruptedError when it returns True, and
    report the share done (0 to 1) of each computation to
    ``progress_callback``."""
    previous = getattr(_WATCH, "value", None)
    _WATCH.value = (cancel_callback, progress_callback)
    try:
        yield
    finally:
        _WATCH.value = previous


def _step(fraction: float, scale=(0.0, 1.0)) -> None:
    """Between two steps: stop when cancelled, report ``fraction`` of the
    computation (placed within ``scale``)."""
    cancel, progress = getattr(_WATCH, "value", None) or (None, None)
    if cancel is not None and cancel():
        raise InterruptedError("Ground computation cancelled.")
    if progress is not None:
        progress(min(1.0, max(0.0, scale[0] + (scale[1] - scale[0]) * float(fraction))))


def _fill_nearest(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if valid.all():
        return values.copy()
    if not valid.any():
        raise ValueError("No valid raster cell to fill from")
    index = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return values[index[0], index[1]]


def _inpaint(values: np.ndarray, valid: np.ndarray, iterations: int = 25,
             scale=None) -> np.ndarray:
    """Nearest fill, then relax the filled cells towards their neighbours' mean.
    ``scale``: the share of the computation this step covers (see _step)."""
    filled = _fill_nearest(values, valid)
    for done in range(iterations):
        if scale is not None:
            _step(done / iterations, scale)
        smooth = ndimage.uniform_filter(filled, size=3, mode="nearest")
        filled = np.where(valid, filled, smooth)
    return filled


def _raster_min(ix, iy, z, shape):
    raster = np.full(shape[0] * shape[1], np.inf, dtype=np.float64)
    np.minimum.at(raster, iy.astype(np.int64) * shape[1] + ix, z.astype(np.float64))
    return raster.reshape(shape)


def _raster_mean(ix, iy, z, shape):
    flat = iy.astype(np.int64) * shape[1] + ix
    sums = np.bincount(flat, weights=z.astype(np.float64), minlength=shape[0] * shape[1])
    counts = np.bincount(flat, minlength=shape[0] * shape[1])
    valid = counts > 0
    mean = np.divide(sums, counts, out=np.zeros_like(sums), where=valid)
    return mean.reshape(shape), valid.reshape(shape)


def _slope(dem: np.ndarray, cell: float) -> np.ndarray:
    """Slope of the DEM (rise over run) in each cell.

    A raster with a single row or column (a strip of points narrower than
    one cell, or a cloud that fits in one cell) has no slope across that
    dimension: the filter treats the raster edges as repeated (``nearest``
    in every step), so one row stands for any number of identical rows,
    whose gradient across is zero. ``numpy.gradient`` needs two cells along
    an axis and is only called for the axes that have them; with two or more
    rows and columns the result is the one ``numpy.gradient(dem, cell)``
    gives.
    """
    rows, columns = dem.shape
    gy = np.gradient(dem, cell, axis=0) if rows > 1 else np.zeros_like(dem)
    gx = np.gradient(dem, cell, axis=1) if columns > 1 else np.zeros_like(dem)
    return np.hypot(gx, gy)


class GroundModel:
    """A DEM on a regular grid plus bilinear sampling of height above ground."""

    def __init__(self, dem: np.ndarray, origin, cell: float):
        self.dem = np.asarray(dem, dtype=np.float64)
        self.origin = np.asarray(origin, dtype=np.float64).reshape(2)
        self.cell = float(cell)
        self.slope = _slope(self.dem, self.cell)

    def _fractional(self, xy):
        xy = np.asarray(xy, dtype=np.float64)
        fx = (xy[:, 0] - self.origin[0]) / self.cell - 0.5
        fy = (xy[:, 1] - self.origin[1]) / self.cell - 0.5
        return fy, fx

    def sample(self, raster, xy):
        fy, fx = self._fractional(xy)
        return ndimage.map_coordinates(raster, [fy, fx], order=1, mode="nearest")

    def hag(self, xyz) -> np.ndarray:
        xyz = np.asarray(xyz)
        out = np.empty(len(xyz), dtype=np.float32)
        for start in range(0, len(xyz), _CHUNK):
            block = xyz[start:start + _CHUNK]
            out[start:start + _CHUNK] = block[:, 2] - self.sample(self.dem, block[:, :2])
        return out


class GroundRule:
    """SMRF's ground test (step 3) for any point of the cloud: |z - provisional DEM| <= threshold + scalar *
    DEM slope. ``smrf`` applies it to its own input; a writer applies it to every point of the file."""

    def __init__(self, provisional: GroundModel, threshold: float, scalar: float):
        self.model = provisional
        self.threshold = float(threshold)
        self.scalar = float(scalar)

    def is_ground(self, xyz) -> np.ndarray:
        xyz = np.asarray(xyz)
        out = np.empty(len(xyz), dtype=bool)
        for start in range(0, len(xyz), _CHUNK):
            block = xyz[start:start + _CHUNK]
            dz = block[:, 2] - self.model.sample(self.model.dem, block[:, :2])
            limit = self.threshold + self.scalar * self.model.sample(self.model.slope, block[:, :2])
            out[start:start + _CHUNK] = np.abs(dz) <= limit
        return out


def smrf(xyz, cell=DEFAULTS["cell"], slope=DEFAULTS["slope"], window=DEFAULTS["window"],
         threshold=DEFAULTS["threshold"], scalar=DEFAULTS["scalar"], low_outlier=DEFAULTS["low_outlier"],
         return_rule: bool = False):
    """Return (is_ground bool[N], hag float32[N], GroundModel) for an Nx3 cloud in metres; with
    ``return_rule`` also the :class:`GroundRule` that gives the same ground test for any other point."""
    xyz = np.asarray(xyz)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
        raise ValueError("xyz must be a nonempty Nx3 array")
    if cell <= 0 or slope <= 0 or window < cell or threshold <= 0 or scalar < 0:
        raise ValueError("Invalid SMRF parameters")
    origin = np.floor(xyz[:, :2].min(axis=0).astype(np.float64))
    ix = np.floor((xyz[:, 0].astype(np.float64) - origin[0]) / cell).astype(np.int64)
    iy = np.floor((xyz[:, 1].astype(np.float64) - origin[1]) / cell).astype(np.int64)
    shape = (int(iy.max()) + 1, int(ix.max()) + 1)
    if shape[0] * shape[1] > 400_000_000:
        raise ValueError("Raster too large; tile the cloud before running SMRF")
    _step(0.0)
    zmin = _raster_min(ix, iy, xyz[:, 2], shape)
    rule = _ground_rule(zmin, origin, cell, slope, window, threshold, scalar, low_outlier,
                        scale=(0.02, 0.75))
    is_ground = rule.is_ground(xyz)
    _step(0.8)
    mean, valid = _raster_mean(ix[is_ground], iy[is_ground], xyz[is_ground, 2], shape)
    final = GroundModel(_inpaint(mean, valid, scale=(0.8, 0.97)), origin, cell)
    _step(0.97)
    hag = final.hag(xyz)
    _step(1.0)
    if return_rule:
        return is_ground, hag, final, rule
    return is_ground, hag, final


def _ground_rule(zmin, origin, cell, slope, window, threshold, scalar, low_outlier,
                 scale=(0.0, 1.0)) -> GroundRule:
    """Steps 1 (after the minimum raster) to 3: the ground test of a scene from its minimum-z raster.
    ``scale``: the share of the computation these steps cover (see _step)."""
    def at(fraction):
        return scale[0] + (scale[1] - scale[0]) * fraction

    shape = zmin.shape
    empty = ~np.isfinite(zmin)
    surface = _fill_nearest(np.where(empty, 0.0, zmin), ~empty)
    _step(0.08, scale)
    if low_outlier:
        median = ndimage.median_filter(surface, size=5, mode="nearest")
        low = surface < median - float(low_outlier)
        if low.any():
            empty |= low
            surface = _fill_nearest(np.where(empty, 0.0, zmin), ~empty)
    _step(0.2, scale)
    last = surface
    objects = np.zeros(shape, dtype=bool)
    radii = int(np.ceil(window / cell))
    for radius in range(1, radii + 1):
        opened = ndimage.grey_opening(last, size=(2 * radius + 1, 2 * radius + 1), mode="nearest")
        objects |= (last - opened) > slope * radius * cell
        last = opened
        _step(0.2 + 0.6 * radius / radii, scale)
    ground_cells = ~objects & ~empty
    if not ground_cells.any():
        raise ValueError("SMRF found no ground cell")
    provisional = GroundModel(_inpaint(np.where(ground_cells, zmin, 0.0), ground_cells,
                                       scale=(at(0.8), at(0.97))), origin, cell)
    _step(1.0, scale)
    return GroundRule(provisional, threshold, scalar)


class GroundBuilder:
    """The ground of a whole file, fed in parts: the same steps as ``smrf``.

    ``lows`` and ``highs`` are the true bounds of the file in metres. The
    points are given in the file's own coordinates (metres); they are moved
    to ``origin`` (the floor of ``lows``) as float32, exactly as the model
    backend does, so the result is the ground ``smrf`` computes on the whole
    cloud (the mean heights are summed in another order: differences are of
    the order of float64 rounding).

    Two rounds over every point: ``add_lowest`` for each part, then
    ``close_lowest()``; ``add_ground`` for each part, then ``finish()``,
    which returns the :class:`GroundModel`.
    """

    def __init__(self, lows, highs, cell=DEFAULTS["cell"], slope=DEFAULTS["slope"], window=DEFAULTS["window"],
                 threshold=DEFAULTS["threshold"], scalar=DEFAULTS["scalar"], low_outlier=DEFAULTS["low_outlier"]):
        if cell <= 0 or slope <= 0 or window < cell or threshold <= 0 or scalar < 0:
            raise ValueError("Invalid SMRF parameters")
        lows = np.asarray(lows, dtype=np.float64).reshape(3)
        highs = np.asarray(highs, dtype=np.float64).reshape(3)
        if not (np.isfinite(lows).all() and np.isfinite(highs).all()) or (highs < lows).any():
            raise ValueError("The bounds of the cloud are not usable")
        self.origin = np.floor(lows)
        self._parameters = (float(cell), float(slope), float(window), float(threshold), float(scalar), low_outlier)
        self.cell = float(cell)
        top = (highs - self.origin).astype(np.float32).astype(np.float64)
        self.shape = (int(np.floor(top[1] / cell)) + 1, int(np.floor(top[0] / cell)) + 1)
        if self.shape[0] * self.shape[1] > 400_000_000:
            raise ValueError("Raster too large; tile the cloud before running SMRF")
        self._lowest = np.full(self.shape[0] * self.shape[1], np.inf, dtype=np.float64)
        self._rule = None
        self._sums = None
        self._counts = None
        self._finished = False

    def _local(self, xyz):
        """float32 metres from the origin, with the raster cell of each point."""
        local = (np.asarray(xyz, dtype=np.float64) - self.origin).astype(np.float32)
        ix = np.floor(local[:, 0].astype(np.float64) / self.cell).astype(np.int64)
        iy = np.floor(local[:, 1].astype(np.float64) / self.cell).astype(np.int64)
        np.clip(ix, 0, self.shape[1] - 1, out=ix)
        np.clip(iy, 0, self.shape[0] - 1, out=iy)
        return local, iy * self.shape[1] + ix

    def add_lowest(self, xyz) -> None:
        if not len(xyz):
            return
        local, flat = self._local(xyz)
        np.minimum.at(self._lowest, flat, local[:, 2].astype(np.float64))

    def close_lowest(self) -> None:
        cell, slope, window, threshold, scalar, low_outlier = self._parameters
        if not np.isfinite(self._lowest).any():
            raise ValueError("No point was given to the ground filter")
        _step(0.0)
        self._rule = _ground_rule(self._lowest.reshape(self.shape), np.zeros(2), cell, slope, window,
                                  threshold, scalar, low_outlier)
        self._lowest = None
        self._sums = np.zeros(self.shape[0] * self.shape[1], dtype=np.float64)
        self._counts = np.zeros(self.shape[0] * self.shape[1], dtype=np.int64)

    def add_ground(self, xyz) -> None:
        if self._finished:
            raise RuntimeError("finish() was already called: a GroundBuilder gives one ground")
        if self._rule is None:
            raise RuntimeError("close_lowest() first")
        if not len(xyz):
            return
        local, flat = self._local(xyz)
        ground = self._rule.is_ground(local)
        if ground.any():
            size = len(self._sums)
            self._sums += np.bincount(flat[ground], weights=local[ground, 2].astype(np.float64), minlength=size)
            self._counts += np.bincount(flat[ground], minlength=size)

    def finish(self) -> GroundModel:
        """The ground model. A builder gives one: its rasters (the provisional
        ground, the sums and counts per cell) are released here, before the
        final raster is computed, so they do not stay in memory through the
        rest of the run. A second call, or ``add_ground`` after it, raises."""
        if self._finished:
            raise RuntimeError("finish() was already called: a GroundBuilder gives one ground")
        if self._sums is None:
            raise RuntimeError("close_lowest() first")
        _step(0.0)
        sums, counts = self._sums, self._counts
        self._rule = self._sums = self._counts = None
        self._finished = True
        valid = counts > 0
        # In place: cells without a ground point hold a sum of 0 and stay 0.
        mean = np.divide(sums, counts, out=sums, where=valid)
        mean[~valid] = 0.0
        del sums, counts
        dem = _inpaint(mean.reshape(self.shape), valid.reshape(self.shape), scale=(0.05, 0.95))
        del mean, valid
        _step(0.95)
        model = GroundModel(dem, np.zeros(2), self.cell)
        _step(1.0)
        return model


def height_above_ground(xyz, **params) -> np.ndarray:
    """HAG only (float32, metres), with the default SMRF parameters unless overridden."""
    return smrf(xyz, **{**DEFAULTS, **params})[1]
