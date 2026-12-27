"""LAS / LAZ file utilities for the plugin."""

import os
from pathlib import Path
from typing import List, Tuple

from .logger import log_warning


def strip_copc_vlrs(las_or_header) -> None:
    """Drop COPC-specific VLR / EVLR records in place.

    Works on either a ``laspy.LasData`` object or directly on a
    ``laspy.LasHeader``. We have to mutate the existing ``VLRList`` in
    place (``clear()`` + ``extend()``) rather than replace it with a
    plain list - the writer later calls ``evlrs.write_to(...)``, which
    is a method on ``laspy.vlrs.vlrlist.VLRList`` and absent on
    ``list``.
    """
    def _is_copc(v) -> bool:
        return hasattr(v, "user_id") and v.user_id.lower() == "copc"

    def _filter_in_place(container) -> None:
        if container is None:
            return
        kept = [v for v in container if not _is_copc(v)]
        try:
            container.clear()
        except AttributeError:
            return
        container.extend(kept)

    if hasattr(las_or_header, "vlrs"):
        _filter_in_place(las_or_header.vlrs)
    if hasattr(las_or_header, "evlrs"):
        _filter_in_place(las_or_header.evlrs)


def list_las_files(path):
    """The LAS / LAZ file ``path``, or those of the folder ``path``, whatever
    the case of the ending (``TILE.LAZ`` is found on Linux and macOS too).

    Folder scans skip the plugin's own COPC viewing copies
    (``*.qgis-view.copc.laz``, see utils/pointcloud_view.py): they are
    reordered duplicates of classified outputs, not inputs.
    """
    p = Path(path)
    if p.is_file() and p.suffix.lower() in ('.las', '.laz'):
        return [p]
    if p.is_dir():
        try:
            entries = list(p.iterdir())
        except OSError as exc:
            log_warning(f"The folder {p} could not be read: {exc}")
            return []
        return sorted(f for f in entries
                      if f.suffix.lower() in ('.las', '.laz')
                      and not f.name.lower().endswith('.qgis-view.copc.laz'))
    return []


def split_display_copies(files):
    """``(inputs, copies)`` of ``files``, taken together.

    QGIS writes ``tile.copc.laz`` beside a ``tile.laz`` or ``tile.las`` it has
    shown. Such a copy holds the same points: it is left out when its original
    is among ``files``. A ``.copc.laz`` without an original, or given by
    itself, is an input like any other."""
    def without_ending(path, ending):
        return str(path.parent), os.path.normcase(path.name[:-len(ending)])

    files = [Path(f) for f in files]
    originals = {without_ending(f, f.suffix) for f in files
                 if f.suffix.lower() in ('.las', '.laz') and not f.name.lower().endswith('.copc.laz')}
    inputs, copies = [], []
    for f in files:
        copy = (f.name.lower().endswith('.copc.laz')
                and without_ending(f, '.copc.laz') in originals)
        (copies if copy else inputs).append(f)
    return inputs, copies


def find_las_files(path):
    """The LAS / LAZ files to classify in ``path`` (a file or a folder): those
    of list_las_files without the display copies QGIS made of them."""
    return split_display_copies(list_las_files(path))[0]


def get_las_info(filepath: Path) -> Tuple[int, float]:
    """Get point count and file size from LAS/LAZ header without loading all points.

    Returns ``(0, file_size_mb)`` if the file cannot be opened (corrupt
    header, locked by another process, etc.) so the GUI keeps working
    even on a bad file. The underlying error is logged so users can
    diagnose why a file shows zero points.
    """
    try:
        import laspy
        with laspy.open(str(filepath)) as f:
            point_count = f.header.point_count
        file_size = filepath.stat().st_size / (1024 * 1024)
        return point_count, file_size
    except Exception as exc:
        try:
            file_size = filepath.stat().st_size / (1024 * 1024)
        except OSError:
            file_size = 0.0
        log_warning(
            f"Could not read LAS/LAZ header from {filepath.name}: {exc}"
        )
        return 0, file_size


def get_folder_info(folder_path: Path) -> Tuple[List[Path], int, float]:
    """Get tile list, total point count and size for a folder of LAS/LAZ files."""
    tiles = find_las_files(folder_path)
    total_points = 0
    total_size = 0.0
    for tile in tiles:
        pts, size = get_las_info(tile)
        total_points += pts
        total_size += size
    return tiles, total_points, total_size
