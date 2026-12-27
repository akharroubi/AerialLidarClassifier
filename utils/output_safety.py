"""Shared, fail-closed LAS output validation and atomic publication."""

from contextlib import contextmanager
import hashlib
import logging
import os
from pathlib import Path
import stat
import time
import uuid

import numpy as np

_LOG = logging.getLogger(__name__)


def paths_alias(left, right):
    left, right = Path(left), Path(right)
    if os.path.normcase(str(left.resolve())) == os.path.normcase(str(right.resolve())):
        return True
    try:
        return os.path.samefile(left, right)
    except FileNotFoundError:
        return False


def _identities(path):
    """What paths_alias compares, once per path: its real path, and for a file
    that exists its device and file number (a hard link, another name of the
    same drive or share). A file system that gives no file number has 0."""
    path = Path(path)
    found = [os.path.normcase(str(path.resolve()))]
    try:
        info = os.stat(str(path))
    except OSError:
        return found
    if info.st_ino:
        found.append((info.st_dev, info.st_ino))
    return found


def _same_output_message(inputs, outputs, first, second):
    """Two files of the list (``first`` and ``second``: their places) whose
    results have one name; the two are named so that the user can act."""
    output = outputs[second]
    if len(inputs) != len(outputs):
        return f"Two inputs have the same output: {output}. Use separate output folders."
    one, other = Path(inputs[first]), Path(inputs[second])
    if one.name != other.name:
        one, other = one.name, other.name
    return (f"Two inputs have the same output: {one} and {other} would both be written to {output}. "
            "Remove one of them from the list, or classify them in separate runs with another "
            "output folder or suffix.")


def validate_output_paths(inputs, outputs, cancel_callback=None):
    """Check the entire batch, including symlinks and existing hard links.

    Every path is resolved on the disk once and looked up: comparing each file
    with each other one took more than ten minutes for 300 tiles."""
    inputs, outputs = list(inputs), list(outputs)

    def identities(path):
        if cancel_callback is not None and cancel_callback():
            raise InterruptedError("Cancelled while the list of files was checked.")
        return _identities(path)

    sources = {identity for source in inputs for identity in identities(source)}
    seen = {}
    for place, output in enumerate(outputs):
        found = identities(output)
        if any(identity in sources for identity in found):
            raise ValueError(f"Output would overwrite an input: {output}. Choose another folder or suffix.")
        for identity in found:
            if identity in seen:
                raise ValueError(_same_output_message(inputs, outputs, seen[identity], place))
        seen.update((identity, place) for identity in found)


class OutputFolderError(PermissionError):
    """The output folder does not take a file. The text says which folder and
    what to do."""


def _folder_refused(folder, error):
    reason = getattr(error, "strerror", None) or str(error) or type(error).__name__
    return OutputFolderError(
        f"The output folder {folder} cannot be written ({reason}). Choose another output folder.")


def require_writable_folder(folder, subfolder=False):
    """Make ``folder`` when it is missing, and check that a file (or, with
    ``subfolder``, a folder) can be made and removed in it: before anything is
    computed, so that a folder that can only be read is said at once. Raises
    OutputFolderError."""
    folder = Path(folder)
    probe = folder / f".alc_write_test_{uuid.uuid4().hex[:12]}"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if subfolder:
            probe.mkdir()
        else:
            with open(str(probe), "xb"):
                pass
    except OSError as error:
        raise _folder_refused(folder, error) from error
    for attempt in range(10):
        try:
            if subfolder:
                probe.rmdir()
            else:
                probe.unlink()
            return
        except FileNotFoundError:
            return
        except OSError as error:
            # A virus scanner may hold a new file for a moment.
            if attempt == 9:
                raise _folder_refused(folder, error) from error
            time.sleep(0.2)


def _new_partial_file(destination):
    """An empty file of its own next to ``destination``.

    Not tempfile.mkstemp: in a folder of Windows where no file can be made it
    tries two thousand million names, without an end and without looking at
    Cancel. On Linux and macOS it makes a file that only its owner can read,
    and the result would keep that; a file made here gets the permissions of
    every other new file of the user."""
    for _attempt in range(100):
        temporary = destination.with_name(
            f".{destination.stem}.partial-{uuid.uuid4().hex[:8]}{destination.suffix}")
        try:
            with open(str(temporary), "xb"):
                return temporary
        except FileExistsError as error:
            taken = error
        except OSError as error:
            raise _folder_refused(destination.parent, error) from error
    raise _folder_refused(destination.parent, taken)


def new_folder(parent, prefix) -> Path:
    """A new empty folder in ``parent``, with the rights of ``parent``.

    Not tempfile.mkdtemp: since Python 3.12.4 its folder is private on Windows
    as well, and a result that is moved out of it keeps the rights it was made
    with, so that colleagues could not open it in a shared folder. (And in a
    folder of Windows that takes no new one it tries two thousand million
    names.)"""
    for _attempt in range(100):
        folder = Path(parent) / f"{prefix}{uuid.uuid4().hex[:8]}"
        try:
            folder.mkdir()
            return folder
        except FileExistsError as error:
            taken = error
    raise taken


def _keep_permissions(temporary, destination, system=os.name):
    """On Linux and macOS a result that replaces a file keeps the permissions
    of that file (a file the group could read stays readable). On Windows the
    permissions come from the folder."""
    if system == "nt":
        return
    try:
        os.chmod(str(temporary), stat.S_IMODE(os.stat(str(destination)).st_mode))
    except FileNotFoundError:
        return
    except OSError:
        # A drive that keeps no permissions: the result is written all the same.
        _LOG.debug("The permissions of %s were not kept", destination, exc_info=True)


@contextmanager
def atomic_output_path(destination, before_publish=None):
    """Publish only a successfully closed output, on the same filesystem.

    ``before_publish`` (optional) runs after the output is complete and
    before it replaces ``destination``; it raises to keep the previous file
    (a cancelled run, an input that changed during the run)."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _new_partial_file(destination)
    try:
        yield temporary
        if before_publish is not None:
            before_publish()
        _keep_permissions(temporary, destination)
        os.replace(str(temporary), str(destination))
    finally:
        temporary.unlink(missing_ok=True)


def publish_together(pairs) -> None:
    """Replace several result files together: ``pairs`` of (complete file
    written next to its destination, destination). The files already at the
    destinations are first moved aside; if one of them, or one new file,
    cannot be moved (open in another program), every file is put back as it
    was and the OSError is raised. Only once every new file is in place are
    the previous ones deleted."""
    import uuid
    pairs = [(Path(staged), Path(destination)) for staged, destination in pairs]
    tag = uuid.uuid4().hex[:8]
    aside, placed = [], []
    try:
        for _staged, destination in pairs:
            if destination.exists():
                previous = destination.with_name(f".{destination.name}.previous-{tag}")
                os.replace(str(destination), str(previous))
                aside.append((previous, destination))
        for staged, destination in pairs:
            os.replace(str(staged), str(destination))
            placed.append((staged, destination))
    except OSError:
        for staged, destination in reversed(placed):
            try:
                os.replace(str(destination), str(staged))
            except OSError:
                _LOG.warning("A new file could not be moved back: %s", destination)
        for previous, destination in reversed(aside):
            try:
                os.replace(str(previous), str(destination))
            except OSError:
                _LOG.error("The previous file %s could not be put back: it is in %s",
                           destination, previous)
        raise
    for previous, _destination in aside:
        try:
            previous.unlink()
        except OSError:
            _LOG.warning("The previous file %s could not be deleted", previous)


def output_record_length(point_format, field_name, class_mapping) -> int:
    """Length of the new point records the output needs, 0 when the labels
    are written into the existing records (for the memory plan: old and new
    records then exist together). New records come from a LAS 1.4 format
    upgrade (an ASPRS code above 31 on point formats 0 to 5) or a new extra
    field; 8 and 4 bytes cover the growth of the record."""
    field = (field_name or "classification").strip() or "classification"
    size = int(point_format.size)
    if field.lower() == "classification":
        codes = [int(info.asprs_code) for info in class_mapping.values()]
        if codes and max(codes) > 31 and int(point_format.id) < 6:
            return size + 8
        return 0
    if field not in point_format.dimension_names:
        return size + 4
    return 0


# Sampled content digest of file_signature: the first and last MiB and 62
# evenly spaced blocks of 64 KiB, about 6 MiB in all; a smaller file is
# read whole. Measured on a 2 GB file on a local disk: 0.016 s from the
# system cache, 0.06 s with the cache bypassed (a full SHA-256 of the same
# file: 4.6 s and 17.5 s).
_SAMPLE_EDGE = 1 << 20
_SAMPLE_BLOCKS = 62
_SAMPLE_BLOCK = 64 << 10
_SAMPLE_WHOLE = 2 * _SAMPLE_EDGE + _SAMPLE_BLOCKS * _SAMPLE_BLOCK


def _sample_ranges(size):
    if size <= _SAMPLE_WHOLE:
        return [(0, size)]
    span = size - 2 * _SAMPLE_EDGE - _SAMPLE_BLOCK
    ranges = [(0, _SAMPLE_EDGE)]
    ranges += [(_SAMPLE_EDGE + span * (i + 1) // (_SAMPLE_BLOCKS + 1), _SAMPLE_BLOCK)
               for i in range(_SAMPLE_BLOCKS)]
    ranges.append((size - _SAMPLE_EDGE, _SAMPLE_EDGE))
    return ranges


def _sampled_digest(path, size):
    digest = hashlib.blake2b(digest_size=16)
    with open(str(path), "rb", buffering=0) as stream:
        for start, length in _sample_ranges(size):
            stream.seek(start)
            data = bytearray()
            while len(data) < length:
                chunk = stream.read(length - len(data))
                if not chunk:
                    break
                data += chunk
            digest.update(len(data).to_bytes(8, "little"))
            digest.update(data)
    return digest.hexdigest()


def file_signature(path):
    """State of a file, to detect a change during a run.

    The tuple holds the size, the modification time, ``st_ctime_ns`` (the
    metadata change time on Linux and macOS, the creation time on Windows),
    the file and volume numbers (0 where the platform or a network drive
    does not give them) and a digest of sampled content (see _sample_ranges).
    The times alone miss a rewrite of the same size within one tick of the
    file system clock; the digest catches a rewrite of the sampled bytes.
    The file and volume numbers are kept in the tuple for the record but
    never compared (see _signatures_match). A rewrite of the same size
    that only touches bytes outside the samples, within one clock tick, is
    still missed: this is a guard against another program writing the
    input, not a full content check."""
    stat = os.stat(str(path))
    size = int(stat.st_size)
    return (size, int(stat.st_mtime_ns), int(getattr(stat, "st_ctime_ns", 0) or 0),
            int(getattr(stat, "st_ino", 0) or 0), int(getattr(stat, "st_dev", 0) or 0),
            _sampled_digest(path, size))


# Indexes of the file and volume numbers in a file_signature tuple. They are
# never compared: the Linux FAT and exFAT drivers give a file a new number
# each time the kernel drops it from its cache and reads it again, some
# network drives and FUSE mounts do the same, and Python gives 0 when it
# cannot open the file for its full information. An unchanged file would
# then be refused after hours of work. A file replaced by another one is
# still caught by its size, times or sampled content; a byte-identical copy
# with the same times carries the same points, so its labels stay valid.
_UNCOMPARED = (3, 4)


def _signatures_match(current, signature):
    """Equal size, modification time, change time and sampled digest."""
    signature = tuple(signature)
    for index, (now, before) in enumerate(zip(current, signature)):
        if index in _UNCOMPARED:
            continue
        if now != before:
            return False
    return True


def require_unchanged(path, signature):
    """Raise if ``path`` no longer has ``signature`` (see file_signature):
    the labels computed from it would be attached to other points."""
    try:
        current = file_signature(path)
    except OSError as exc:
        raise RuntimeError(f"The input file {Path(path).name} is no longer readable ({exc}); "
                           "no output published.") from exc
    if not _signatures_match(current, signature):
        raise RuntimeError(
            f"The input file {Path(path).name} changed during the run (its size, times "
            "or sampled content differ), so the computed labels may not match its "
            "points; no output published. Run again once the file is no longer being written.")


# laspy writes the user id of a record on 15 characters and its description
# on 31 (16 and 32 bytes, the last one a null).
USER_ID_CHARS, DESCRIPTION_CHARS = 15, 31


def _plain_ascii(text, limit=None) -> str:
    raw = text if isinstance(text, (bytes, bytearray)) else str(text).encode("utf-8", "replace")
    return "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in bytes(raw).decode("latin-1"))[:limit]


def _is_ascii(text) -> bool:
    raw = text if isinstance(text, (bytes, bytearray)) else str(text).encode("utf-8", "replace")
    return all(byte < 128 for byte in bytes(raw))


def make_writable(header, records_in_ascii=False, texts_in_ascii=False) -> list:
    """Change in ``header``, read from an input, what laspy reads and cannot
    write: its writer stops there, after all the work of a run. Returns what
    changed, as sentences for the log.

    A LAS 1.0 file becomes LAS 1.2 (laspy writes no 1.0; the points and their
    fields are the same). The user id of a record and the description of an
    extended one must be ASCII. The other texts keep their bytes in a file
    opened with open_writer; ``records_in_ascii`` (the descriptions of all
    records) and ``texts_in_ascii`` (the two texts of the header) are for a
    writer that is opened in another way."""
    notes, changed = [], []
    version = getattr(header, "version", None)
    if version is not None and (version.major, version.minor) == (1, 0):
        header.version = type(version)(1, 2)
        notes.append("The input is a LAS 1.0 file, a version that cannot be written: the result is LAS "
                     "1.2, with the same points and fields.")
    for kind in ("vlrs", "evlrs"):
        for record in getattr(header, kind, None) or []:
            if hasattr(record, "_user_id"):
                user_id = record._user_id
                writable = _plain_ascii(user_id, USER_ID_CHARS)
                if writable != user_id:
                    record._user_id = writable
                    changed.append(f"'{user_id}' (record {getattr(record, 'record_id', '?')}) "
                                   f"written as '{writable}'")
            if hasattr(record, "_description") and (records_in_ascii or kind == "evlrs"):
                description = record._description
                writable = _plain_ascii(description, DESCRIPTION_CHARS)
                if writable != description:
                    record._description = writable
                    shown = (description.decode("latin-1") if isinstance(description, (bytes, bytearray))
                             else str(description))
                    changed.append(f"description '{shown}' of record "
                                   f"'{getattr(record, 'user_id', '')}' "
                                   f"{getattr(record, 'record_id', '?')} written as '{writable}'")
    if texts_in_ascii:
        for name in ("system_identifier", "generating_software"):
            text = getattr(header, name, "")
            if not _is_ascii(text):
                setattr(header, name, _plain_ascii(text))
                changed.append(f"the text '{bytes(text).decode('latin-1') if isinstance(text, (bytes, bytearray)) else text}' "
                               f"of the header written as '{getattr(header, name)}'")
    if changed:
        notes.append(f"{len(changed)} name(s) or description(s) of metadata records of the input can only be "
                     "written shorter or in plain ASCII by the LAS library: " + "; ".join(changed[:3])
                     + (f" (and {len(changed) - 3} more)" if len(changed) > 3 else "")
                     + ". Check these records if another program relies on them.")
    return notes


def open_writer(path, header, laspy_module, **options):
    """A laspy writer of ``path``. A text of the header that is not ASCII (an
    accent in the name of a program, a company or a place) is written with the
    bytes it has in the input; laspy stops at it otherwise."""
    from inspect import signature
    if "encoding_errors" in signature(laspy_module.open).parameters:
        options.setdefault("encoding_errors", "ignore")
    return laspy_module.open(str(path), mode="w", header=header, **options)


def write_las(las, path, laspy_module, **options) -> None:
    """Write ``las`` as LasData.write does, with open_writer."""
    with open_writer(path, las.header, laspy_module, **options) as writer:
        writer.write_points(las.points)
        if las.header.version.minor >= 4 and las.evlrs is not None:
            writer.write_evlrs(las.evlrs)


def validate_label_field(point_format, name, laspy_module):
    """Allow classification or an unscaled scalar integer extra dimension."""
    name = (name or "classification").strip() or "classification"
    if name.lower() == "classification":
        return "classification"
    if "\x00" in name or len(name.encode("utf-8")) > 32:
        raise ValueError("The classification field name must fit in 32 UTF-8 bytes and contain no NUL.")
    standard = {dim.lower() for i in range(11)
                for dim in laspy_module.PointFormat(i).standard_dimension_names}
    if name.lower() in standard or name.lower() in {"x", "y", "z"}:
        raise ValueError(f"'{name}' is a protected LAS dimension. Choose a new extra field name.")
    for dim in point_format.extra_dimensions:
        if dim.name.lower() != name.lower():
            continue
        if dim.name != name:
            raise ValueError(f"Field '{dim.name}' already exists with different capitalization.")
        if (dim.num_elements != 1 or dim.dtype.kind not in "iu"
                or dim.scales is not None or dim.offsets is not None):
            raise ValueError(f"Existing field '{name}' must be an unscaled scalar integer classification field.")
    return name


def checked_predictions(predictions, count):
    predictions = np.asarray(predictions)
    if predictions.shape != (count,) or predictions.dtype.kind not in "iu":
        raise ValueError(f"Model must return one integer label per point ({count:,} expected).")
    return predictions


def label_values(predictions, mapping, raw_ids=False):
    """Reject incomplete predictions instead of publishing implicit zeros."""
    missing = ~np.isin(predictions, list(mapping))
    if missing.any():
        ids = np.unique(predictions[missing]).tolist()
        raise ValueError(f"Model returned unmapped IDs {ids} for {int(missing.sum()):,} points; no output published.")
    if raw_ids:
        values = predictions
    else:
        values = np.zeros(len(predictions), dtype=np.int32)
        for key, info in mapping.items():
            values[predictions == key] = int(info.asprs_code)
    if values.size and (values.min() < 0 or values.max() > 255):
        raise ValueError("Classification labels must be in the range 0–255.")
    return values.astype(np.uint8)


def assign_labels(record, name, values):
    if name != "classification":
        dtype = record.point_format.dimension_by_name(name).dtype
        limits = np.iinfo(dtype)
        if values.size and (values.min() < limits.min or values.max() > limits.max):
            raise ValueError(f"Labels do not fit existing field '{name}' ({dtype}).")
    record[name] = values


def add_extra_dim_preserving_raw(las, params):
    """laspy's generic dimension copy round-trips scaled extras through floats."""
    original = las.points.array
    las.add_extra_dim(params)
    for name in original.dtype.names:
        las.points.array[name] = original[name]


def extra_dim_description(text):
    """Fit the LAS Extra Bytes description's 32-byte UTF-8 storage."""
    return str(text).encode("utf-8")[:32].decode("utf-8", errors="ignore")


class TruncatedFileError(ValueError):
    """A LAS / LAZ file holds fewer point records than its header declares.
    The message names the file (when known) and gives both counts; it is
    written for the user, so the callers show it as it is."""


_TRUNCATED_ADVICE = ("the file is truncated or damaged (cut during a copy or a download?). "
                     "Nothing was written; get a complete copy of the file and run again.")


def truncated_message(name, declared, read):
    """The message of a file cut short: its name, both counts, what to do."""
    what = f"{name}: its" if name else "Its"
    return (f"{what} header declares {int(declared):,} points but {int(read):,} were read: "
            f"{_TRUNCATED_ADVICE}")


def validate_metadata_layout(path, after_points="raise"):
    """Check raw LAS/LAZ metadata bounds before a reader can accept short payloads.

    Reads only the public header and VLR/EVLR headers, not point records or
    metadata payloads. Extra header bytes and padding are allowed. This checks
    completeness of the declared layout, not the meaning of arbitrary metadata.

    A header, or a record before the points, that does not fit raises
    TruncatedFileError. So does a record after the points (EVLR) unless
    ``after_points`` is "report": the points are complete then, and the
    reasons are returned (a list, empty when the layout is complete) for the
    caller to say.
    """
    path = Path(path)
    reported = []

    def damaged(reason):
        raise TruncatedFileError(f"{path.name}: {reason}; {_TRUNCATED_ADVICE}")

    def damaged_after_points(reason):
        if after_points != "report":
            damaged(reason)
        reported.append(reason)

    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        header = stream.read(227)
        if len(header) < 227 or header[:4] != b"LASF":
            damaged("the LAS header is incomplete or invalid")
        major, minor = header[24], header[25]
        if major != 1 or minor > 5:
            raise ValueError(f"LAS version {major}.{minor} is not supported by this reader.")
        required = 393 if minor == 5 else (375 if minor == 4 else (235 if minor == 3 else 227))
        if required > len(header):
            header += stream.read(required - len(header))
        header_size = int.from_bytes(header[94:96], "little")
        point_offset = int.from_bytes(header[96:100], "little")
        if len(header) < required or not required <= header_size <= point_offset <= size:
            damaged("the declared header or point-data offset extends outside the file")
        vlr_count = int.from_bytes(header[100:104], "little")
        position = header_size
        if vlr_count > (point_offset - position) // 54:
            damaged("the declared VLR headers do not fit before the point data")
        for _ in range(vlr_count):
            stream.seek(position)
            record = stream.read(54)
            if len(record) != 54:
                damaged("a VLR header is incomplete")
            position += 54 + int.from_bytes(record[20:22], "little")
            if position > point_offset:
                damaged("a VLR payload extends beyond the declared metadata area")
        if minor >= 4:
            evlr_offset = int.from_bytes(header[235:243], "little")
            evlr_count = int.from_bytes(header[243:247], "little")
            if evlr_count:
                if not point_offset <= evlr_offset <= size:
                    damaged_after_points("the EVLR offset extends outside the file")
                    return reported
                position = evlr_offset
                if evlr_count > (size - position) // 60:
                    damaged_after_points("the declared EVLR headers do not fit in the file")
                    return reported
                for _ in range(evlr_count):
                    stream.seek(position)
                    record = stream.read(60)
                    if len(record) != 60:
                        damaged_after_points("an EVLR header is incomplete")
                        return reported
                    position += 60 + int.from_bytes(record[20:28], "little")
                    if position > size:
                        damaged_after_points("an EVLR payload is incomplete")
                        return reported
    return reported


def read_complete(reader, name=None):
    """Every point of an open laspy reader; TruncatedFileError, naming
    ``name`` (the file's base name) with both counts, when the file holds
    fewer points than its header declares. A file cut inside a point or a
    compressed block gives an error of the reader: worded the same way."""
    validate_waveform_storage(reader.header)
    declared = int(reader.header.point_count)
    try:
        result = reader.read()
    except (MemoryError, OSError):
        raise
    except Exception as exc:
        what = f"{name}: its" if name else "Its"
        raise TruncatedFileError(f"{what} points could not be read ({exc}): {_TRUNCATED_ADVICE}") from exc
    if len(result.points) != declared:
        raise TruncatedFileError(truncated_message(name, declared, len(result.points)))
    return result


def validate_waveform_storage(header):
    """Packet payload relocation is not implemented; never publish dangling offsets."""
    encoding = header.global_encoding
    if (getattr(header, "start_of_waveform_data_packet_record", 0)
            or getattr(encoding, "waveform_data_packets_internal", False)
            or getattr(encoding, "waveform_data_packets_external", False)):
        raise ValueError("Waveform packet payloads are not supported by this writer. Export a point-only LAS/LAZ copy before classification; the source is unchanged.")


def upgraded_point_format(old_id):
    return {0: 6, 1: 6, 2: 7, 3: 7, 4: 9, 5: 10}.get(old_id, old_id)


def convert_points_preserving_fields(points, point_format, scales, offsets, laspy_module,
                                     preserve_legacy_angle=True):
    """Convert packed layouts, retaining raw extra bytes and legacy scan angles."""
    converted = laspy_module.PackedPointRecord.from_point_record(points, point_format)
    result = laspy_module.ScaleAwarePointRecord(converted.array, point_format, scales, offsets)
    for dim in points.point_format.extra_dimensions:
        result.array[dim.name] = points.array[dim.name]
    if points.point_format.id < 6 <= point_format.id:
        old_angle = np.asarray(points.scan_angle_rank)
        result.scan_angle = np.rint(old_angle.astype(np.float64) / 0.006).astype(np.int16)
        if preserve_legacy_angle:
            result.array["scan_angle_rank"] = old_angle
    return result


# ---------------------------------------------------------------------------
# CRS of an output promoted to LAS 1.4 point formats 6 to 10
# ---------------------------------------------------------------------------
# LAS 1.4 requires the CRS of point formats 6 to 10 as an OGC WKT record
# (LASF_Projection 2112) with the WKT bit of the global encoding set. PDAL,
# and so QGIS, reads only that record in these formats: a promoted file that
# kept the GeoTIFF records of its legacy source (34735, 34736, 34737) opens
# without a CRS there, while laspy still finds it. The promotion therefore
# rewrites the CRS as WKT. A CRS that cannot be rewritten faithfully never
# stops a run: the output then keeps the CRS records of its source as they
# are (what versions 1.2 to 1.3.5 wrote), and the user is warned visibly
# before the classification starts (promotion_crs_warning).

PROJECTION_USER_ID = "LASF_Projection"
GEOTIFF_RECORD_IDS = (34735, 34736, 34737)
WKT_RECORD_ID = 2112
_VLR_PAYLOAD_LIMIT = 65535
# GeoTIFF keys: model type, geographic and projected CRS codes, and the
# vertical CRS, citation, datum and unit.
_KEY_MODEL_TYPE, _KEY_GEOGRAPHIC, _KEY_PROJECTED = 1024, 2048, 3072
_KEY_VERTICAL, _KEY_VERTICAL_CITATION = 4096, 4097
_KEY_VERTICAL_DATUM, _KEY_VERTICAL_UNITS = 4098, 4099
_KEY_UNDEFINED = (None, 0, 32767)


class CrsConversionError(ValueError):
    """The CRS a LAS header declares cannot be written as a WKT record."""


def crs_not_rewritten_message(name, reason) -> str:
    """The warning shown to the user (dock notices, Processing warnings)."""
    return (
        f"{name}: the CRS of this file could not be rewritten in the form LAS 1.4 requires "
        f"({reason}). If the classified file needs LAS 1.4 (a class code above 31), it keeps "
        "the CRS records of the input and QGIS may open it without a CRS. Assign the CRS to "
        "the layer in QGIS (Layer properties, or Set CRS), or export the file again with a "
        "standard CRS before classifying. The classification results are not affected.")


def promotion_possible(point_format, field_name, class_mapping) -> bool:
    """True when the labels of this run can force the LAS 1.4 upgrade: the
    standard classification field of point formats 0 to 5 with a class
    code above 31 in the mapping. The writers upgrade only when such a code
    is actually assigned."""
    field = (field_name or "classification").strip() or "classification"
    if field.lower() != "classification" or int(point_format.id) >= 6:
        return False
    codes = [int(info.asprs_code) for info in class_mapping.values()]
    return bool(codes) and max(codes) > 31


def _projection_records(header) -> dict:
    """``{record id: payload}`` of the LASF_Projection records of a header
    (the first of each id; VLRs before EVLRs)."""
    records = {}
    for name in ("vlrs", "evlrs"):
        for record in (getattr(header, name, None) or []):
            if str(getattr(record, "user_id", "")).strip("\x00 ") != PROJECTION_USER_ID:
                continue
            record_id = int(record.record_id)
            if record_id not in records:
                records[record_id] = bytes(record.record_data_bytes())
    return records


def _geokey_entries(directory) -> list:
    """``(key, location, count, value)`` of each key of a GeoKeyDirectory
    payload (four unsigned shorts per entry after a header of four)."""
    import struct
    available = len(directory) // 8 - 1
    if available < 0:
        return []
    declared = struct.unpack_from("<4H", directory, 0)[3]
    return [struct.unpack_from("<4H", directory, 8 * (index + 1))
            for index in range(min(available, declared))]


def _short_geokeys(entries) -> dict:
    """``{key: value}`` of the keys whose value is stored in the directory."""
    return {key: value for key, location, _count, value in entries if location == 0}


def _geotiff_with_keys(directory, doubles, ascii_params) -> bytes:
    """A TIFF image of one pixel whose GeoKey tags are the three GeoTIFF
    records of a LAS header (their payloads are those of the TIFF tags
    34735, 34736 and 34737), for GDAL's GeoTIFF reader."""
    import struct
    entries = _geokey_entries(directory)
    head = struct.unpack_from("<4H", directory, 0)
    directory = struct.pack("<4H", head[0], head[1], head[2], len(entries)) + b"".join(
        struct.pack("<4H", *entry) for entry in entries)
    short, long, ascii_type, double = 3, 4, 2, 12
    one = struct.pack("<H", 1)
    tags = [(256, short, one), (257, short, one), (258, short, struct.pack("<H", 8)),
            (259, short, one), (262, short, one), (273, long, None), (277, short, one),
            (278, short, one), (279, long, struct.pack("<I", 1)), (34735, short, directory)]
    if doubles:
        tags.append((34736, double, doubles[:len(doubles) // 8 * 8]))
    if ascii_params:
        tags.append((34737, ascii_type,
                     ascii_params if ascii_params.endswith(b"\x00") else ascii_params + b"\x00"))
    width = {ascii_type: 1, short: 2, long: 4, double: 8}
    data_start = 8 + 2 + 12 * len(tags) + 4
    data = bytearray(b"\x00")  # the pixel, at data_start
    ifd = bytearray(struct.pack("<H", len(tags)))
    for tag, kind, value in tags:
        if value is None:
            value = struct.pack("<I", data_start)
        if len(value) <= 4:
            field = value.ljust(4, b"\x00")
        else:
            if len(data) % 2:
                data += b"\x00"
            field = struct.pack("<I", data_start + len(data))
            data += value
        ifd += struct.pack("<HHI", tag, kind, len(value) // width[kind]) + field
    ifd += struct.pack("<I", 0)
    return b"II" + struct.pack("<HI", 42, 8) + bytes(ifd) + bytes(data)


def _wkt_from_geotiff_gdal(directory, doubles, ascii_params, local_unit=None):
    """WKT of the CRS the GeoTIFF records declare, read by GDAL's GeoTIFF
    driver (the reader PDAL, and so QGIS, uses for these keys), with its
    vertical part. Returns ``(wkt, traits)`` where ``traits`` holds what GDAL
    made of the keys ("projected", "local", "geographic", "geocentric",
    "compound"); ``(None, frozenset())`` when GDAL reads no CRS from them.
    ImportError when the GDAL Python module is missing.

    GDAL gives a local coordinate system (keys that say "projected" without
    a definition) in metres whatever the unit key says: ``local_unit``
    (name, metres per unit) is the unit the keys state, set on it here.
    """
    import uuid
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from osgeo import gdal, osr

    option = "GTIFF_REPORT_COMPD_CS"
    name = f"/vsimem/alc_crs_{uuid.uuid4().hex}.tif"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        previous = gdal.GetThreadLocalConfigOption(option)
        gdal.PushErrorHandler("CPLQuietErrorHandler")
        try:
            gdal.SetThreadLocalConfigOption(option, "YES")
            gdal.FileFromMemBuffer(name, _geotiff_with_keys(directory, doubles, ascii_params))
            try:
                dataset = gdal.OpenEx(name, allowed_drivers=["GTiff"])
                srs = dataset.GetSpatialRef() if dataset is not None else None
                srs = srs.Clone() if srs is not None else None
                dataset = None
            except RuntimeError:
                srs = None
            if srs is None:
                return None, frozenset()
            traits = frozenset(trait for trait, found in (
                ("projected", srs.IsProjected()), ("local", srs.IsLocal()),
                ("geographic", srs.IsGeographic()), ("geocentric", srs.IsGeocentric()),
                ("compound", srs.IsCompound())) if found)
            if "local" in traits and "compound" not in traits and local_unit is not None:
                try:
                    if abs(srs.GetLinearUnits() - local_unit[1]) > 1e-9:
                        srs.SetLinearUnits(local_unit[0], local_unit[1])
                except RuntimeError as exc:
                    raise CrsConversionError(
                        f"GDAL cannot give its local coordinate system the unit of its "
                        f"GeoTIFF keys ({exc})") from None
            for wkt_format in ("WKT1_GDAL", "WKT2_2019"):
                try:
                    text = srs.ExportToWkt([f"FORMAT={wkt_format}"])
                    back = osr.SpatialReference()
                    back.SetAxisMappingStrategy(srs.GetAxisMappingStrategy())
                    if text and back.ImportFromWkt(text) == 0 and back.IsSame(srs):
                        return text, traits
                except RuntimeError:
                    continue
            raise CrsConversionError(
                "GDAL reads the CRS of its GeoTIFF keys but cannot write it as WKT "
                "without changing it")
        finally:
            gdal.SetThreadLocalConfigOption(option, previous)
            try:
                gdal.Unlink(name)
            except RuntimeError:
                _LOG.debug("In-memory GeoTIFF already gone", exc_info=True)
            gdal.PopErrorHandler()


def _wkt_from_epsg_codes_qgis(keys, vertical_unit=None, heights_without_code=False):
    """The same through QGIS, for an installation whose Python has no GDAL
    module: only for keys that name the projected CRS, and the vertical CRS
    if any, by EPSG codes. ``vertical_unit`` (name, metres per unit): the
    unit of a vertical unit key given without a vertical CRS;
    ``heights_without_code``: the keys describe the heights by a datum or a
    citation, which only GDAL reads. Returns ``(wkt, traits)``. ImportError
    outside QGIS."""
    from qgis.core import QgsCoordinateReferenceSystem
    try:
        from qgis.core import Qgis
        variant = Qgis.CrsWktVariant.Wkt1Gdal
    except (ImportError, AttributeError):
        variant = QgsCoordinateReferenceSystem.WKT1_GDAL
    without_gdal = "which needs the GDAL Python module of QGIS, and that module is not available"

    def known(code, what):
        crs = QgsCoordinateReferenceSystem(f"EPSG:{code}")
        text = crs.toWkt(variant) if crs.isValid() else ""
        if not text:
            raise CrsConversionError(
                f"QGIS does not know the {what} CRS EPSG:{code} of its GeoTIFF keys")
        return crs, text

    projected = keys.get(_KEY_PROJECTED)
    if (keys.get(_KEY_MODEL_TYPE) != 1 or projected in _KEY_UNDEFINED
            or not 1024 <= projected <= 32766):
        raise CrsConversionError(
            f"its GeoTIFF keys do not name a projected CRS by an EPSG code, {without_gdal}")
    crs, text = known(projected, "projected")
    if crs.isGeographic():
        raise CrsConversionError(f"EPSG:{projected} of its GeoTIFF keys is not a projected CRS")
    vertical = keys.get(_KEY_VERTICAL)
    if vertical not in _KEY_UNDEFINED:
        height, height_text = known(vertical, "vertical")
        height_name = height.description()
    elif heights_without_code:
        raise CrsConversionError(
            f"its GeoTIFF keys describe the heights without an EPSG code, {without_gdal}")
    elif vertical_unit is not None:
        height_name = "unknown"
        height_text = (f'VERT_CS["unknown",VERT_DATUM["unknown",2005],'
                       f'UNIT["{vertical_unit[0]}",{vertical_unit[1]!r}],AXIS["Up",UP]]')
    else:
        return text, frozenset(["projected"])
    name = f"{crs.description()} + {height_name}".replace('"', "'")
    text = f'COMPD_CS["{name}",{text},{height_text}]'
    if not QgsCoordinateReferenceSystem.fromWkt(text).isValid():
        raise CrsConversionError(
            "QGIS cannot combine the projected and vertical CRS of its GeoTIFF keys")
    return text, frozenset(["projected", "compound"])


def _las_units():
    """utils/las_units.py, also when this module was loaded by path."""
    try:
        from . import las_units
        return las_units
    except ImportError:
        import importlib.util
        import sys
        name = "_alc_las_units"
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).with_name("las_units.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module


def _wkt_from_geotiff(directory, doubles, ascii_params):
    """WKT that replaces the GeoTIFF records of a legacy header; None when
    the keys declare no CRS. CrsConversionError when they declare one that
    cannot be written faithfully.

    The result is the CRS GDAL reads from the keys, vertical part included,
    which is the CRS QGIS shows for the legacy file itself. It is refused
    when it is not what the keys declare: another kind of CRS than their
    model type, a projected CRS code that is not known, heights described
    by the keys and missing from the result, or other linear units than the
    ones the plugin reads from the keys (and used for the model).
    """
    entries = _geokey_entries(directory)
    if not entries:
        return None             # an empty or cut directory declares nothing
    keys = _short_geokeys(entries)
    present = {key for key, _location, _count, _value in entries}
    vertical_unit_key = keys.get(_KEY_VERTICAL_UNITS) not in _KEY_UNDEFINED
    heights = (vertical_unit_key or _KEY_VERTICAL_CITATION in present
               or keys.get(_KEY_VERTICAL) not in _KEY_UNDEFINED
               or keys.get(_KEY_VERTICAL_DATUM) not in _KEY_UNDEFINED)
    units = _las_units()
    try:
        expected = units.units_from_geokeys(keys)
    except ValueError:
        expected = None
    if expected is not None and expected.angular:
        expected = None

    def unit(factor):
        # a length: the sign of a vertical axis pointing down is not part of the unit
        return units.unit_label(factor), abs(float(factor))

    try:
        text, traits = _wkt_from_geotiff_gdal(
            directory, doubles, ascii_params,
            local_unit=unit(expected.xy_to_m) if expected is not None else None)
    except ImportError:
        try:
            text, traits = _wkt_from_epsg_codes_qgis(
                keys,
                vertical_unit=(unit(expected.z_to_m)
                               if expected is not None and vertical_unit_key else None),
                heights_without_code=(_KEY_VERTICAL_CITATION in present
                                      or keys.get(_KEY_VERTICAL_DATUM) not in _KEY_UNDEFINED
                                      or (vertical_unit_key and expected is None)))
        except ImportError:
            raise CrsConversionError(
                "converting its GeoTIFF keys to WKT needs the GDAL Python module of QGIS, "
                "which is not available") from None
    model_type = keys.get(_KEY_MODEL_TYPE)
    projected = keys.get(_KEY_PROJECTED)
    if text is None:
        declares = (model_type in (1, 2, 3)
                    or any(keys.get(key) not in _KEY_UNDEFINED
                           for key in (_KEY_GEOGRAPHIC, _KEY_PROJECTED, _KEY_VERTICAL)))
        if declares:
            raise CrsConversionError("GDAL reads no CRS from its GeoTIFF keys")
        return None
    wanted = {1: ("projected", "local"), 2: ("geographic",), 3: ("geocentric",)}.get(model_type)
    if wanted is not None and not traits.intersection(wanted):
        raise CrsConversionError(
            "GDAL reads another kind of CRS from its GeoTIFF keys than the one they declare")
    if "local" in traits and projected not in _KEY_UNDEFINED:
        raise CrsConversionError(
            f"the projected CRS code {projected} of its GeoTIFF keys is not a known EPSG code")
    if heights and "compound" not in traits:
        raise CrsConversionError(
            "its GeoTIFF keys describe the heights (vertical CRS or unit), and that part "
            "could not be read")
    if len(text.encode("utf-8")) + 1 > _VLR_PAYLOAD_LIMIT:
        raise CrsConversionError("its CRS written as WKT does not fit in a LAS record")
    if expected is not None:
        written = units.units_from_wkt(text)
        if (written is None or written.angular
                or abs(written.xy_to_m - expected.xy_to_m) > 1e-9
                or abs(written.z_to_m - expected.z_to_m) > 1e-9):
            raise CrsConversionError(
                "the units of its GeoTIFF keys "
                f"(XY {units.unit_label(expected.xy_to_m)}, Z {units.unit_label(expected.z_to_m)}) "
                "are not those of the CRS read from the same keys")
    return text


def promoted_crs_wkt(header):
    """The CRS of a legacy header (point formats 0 to 5) as the WKT its
    promoted output must carry; None when the header declares no CRS.
    CrsConversionError when it declares one that cannot be written as WKT.

    The record that counts is the one the header's WKT bit names: the
    GeoTIFF records when it is clear (always, before LAS 1.4), the WKT
    record when it is set; the other one is used when that one is missing.
    """
    records = _projection_records(header)
    wkt_first = bool(getattr(header.global_encoding, "wkt", False))
    given = _GIVEN_WKT.get(_records_key(records, wkt_first))
    if given is not None:
        return given or None
    return _promoted_from_records(records, wkt_first)


# The WKT of legacy CRS records converted by a caller that has QGIS (or
# GDAL), for a worker process that has neither: {key of the records: wkt,
# "" when they declare no CRS}. See projection_payloads.
_GIVEN_WKT = {}


def _records_key(records, wkt_first) -> str:
    import hashlib
    digest = hashlib.sha256(b"wkt-first" if wkt_first else b"geotiff-first")
    for record_id in sorted(records):
        payload = bytes(records[record_id])
        digest.update(int(record_id).to_bytes(4, "little"))
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
    return digest.hexdigest()


def projection_payloads(header) -> dict:
    """The CRS records of ``header`` as JSON can carry them, for a caller
    that converts them (promoted_wkt_of_payloads) on behalf of this process."""
    import base64
    return {"wkt_first": bool(getattr(header.global_encoding, "wkt", False)),
            "records": {str(record_id): base64.b64encode(payload).decode("ascii")
                        for record_id, payload in _projection_records(header).items()}}


def _payload_records(payloads) -> dict:
    import base64
    return {int(record_id): base64.b64decode(text)
            for record_id, text in (payloads.get("records") or {}).items()}


def promoted_wkt_of_payloads(payloads) -> dict:
    """In the process that has QGIS: {"key", "wkt"} (the WKT the promoted
    output carries, "" for no CRS) or {"key", "error"} (why it cannot be
    written as WKT), for use_promoted_wkt in the worker."""
    records = _payload_records(payloads)
    wkt_first = bool(payloads.get("wkt_first"))
    key = _records_key(records, wkt_first)
    try:
        return {"key": key, "wkt": _promoted_from_records(records, wkt_first) or ""}
    except CrsConversionError as exc:
        return {"key": key, "error": str(exc)}


def use_promoted_wkt(answer) -> str:
    """In the worker: use the WKT converted by the caller (see
    promoted_wkt_of_payloads). Returns the caller's reason when it could not
    convert them, else ""."""
    if not answer or not answer.get("key"):
        return ""
    if "wkt" in answer:
        _GIVEN_WKT[str(answer["key"])] = str(answer["wkt"] or "")
        return ""
    return str(answer.get("error") or "")


def _promoted_from_records(records, wkt_first):
    wkt = records.get(WKT_RECORD_ID, b"").decode("utf-8", errors="replace").strip("\x00 \t\r\n")
    directory = records.get(GEOTIFF_RECORD_IDS[0], b"")
    if wkt and (wkt_first or not directory):
        return wkt
    if directory:
        try:
            converted = _wkt_from_geotiff(directory, records.get(GEOTIFF_RECORD_IDS[1], b""),
                                          records.get(GEOTIFF_RECORD_IDS[2], b""))
        except CrsConversionError:
            raise
        except Exception as exc:
            # Whatever a CRS library does with unusual keys is a conversion
            # that failed, never a run that fails.
            _LOG.debug("GeoTIFF CRS conversion failed", exc_info=True)
            raise CrsConversionError(
                f"the conversion of its GeoTIFF keys failed ({type(exc).__name__}: {exc})"
            ) from None
        if converted is not None:
            return converted
    return wkt or None


def promotion_crs_warning(header, field_name, class_mapping, name) -> str:
    """Before any inference: the warning for the user when this run can
    promote the file ``name`` to LAS 1.4 point formats 6 to 10 and its CRS
    cannot be rewritten as WKT (see crs_not_rewritten_message), else "".
    Nothing is refused: the run goes on and the output keeps the CRS records
    of the input."""
    if not promotion_possible(header.point_format, field_name, class_mapping):
        return ""
    try:
        promoted_crs_wkt(header)
    except CrsConversionError as exc:
        return crs_not_rewritten_message(name, exc)
    return ""


def promotion_crs_note(source_header, output_header) -> str:
    """A line for the log when the promotion rewrote the CRS, else ""."""
    before, after = _projection_records(source_header), _projection_records(output_header)
    if (GEOTIFF_RECORD_IDS[0] in before and GEOTIFF_RECORD_IDS[0] not in after
            and WKT_RECORD_ID in after):
        return ("The CRS of the input is stored as GeoTIFF keys. The output is LAS 1.4 with point "
                f"format {int(output_header.point_format.id)} (needed for class codes above 31) "
                "and carries the same CRS as WKT, as LAS 1.4 requires.")
    return ""


def _use_wkt_crs(header, wkt, laspy_module) -> None:
    """Give ``header`` (point formats 6 to 10) its CRS as LAS 1.4 requires:
    one WKT record instead of the GeoTIFF records, and the WKT bit set. A
    header without any CRS record only gets the bit. A header whose GeoTIFF
    records declare no CRS keeps them, and its bit, as they are. Other
    records are never touched."""
    geotiff = any(record_id in _projection_records(header) for record_id in GEOTIFF_RECORD_IDS)
    if not wkt:
        if not geotiff:
            header.global_encoding.wkt = True
        return
    replaced = GEOTIFF_RECORD_IDS + (WKT_RECORD_ID,)
    for name in ("vlrs", "evlrs"):
        container = getattr(header, name, None)
        if not container:
            continue
        kept = [record for record in container
                if str(getattr(record, "user_id", "")).strip("\x00 ") != PROJECTION_USER_ID
                or int(record.record_id) not in replaced]
        if len(kept) != len(container):
            # In place: laspy's VLRList has the methods the writer calls.
            container.clear()
            container.extend(kept)
    header.vlrs.append(laspy_module.vlrs.known.WktCoordinateSystemVlr(wkt))
    header.global_encoding.wkt = True


def upgrade_header_preserving_fields(header, laspy_module, preserve_legacy_angle=True):
    """The header of ``header`` promoted to LAS 1.4 and the point format
    that holds class codes up to 255, with its CRS as WKT (see
    promoted_crs_wkt). When the CRS of a legacy header cannot be rewritten
    as WKT, its CRS records and WKT bit are left exactly as the source has
    them (the callers warn the user before the run, see
    promotion_crs_warning)."""
    from copy import deepcopy
    legacy = header.point_format.id < 6
    rewrite = False
    if legacy:
        try:
            wkt = promoted_crs_wkt(header)
            rewrite = True
        except CrsConversionError:
            _LOG.debug("CRS records kept as in the source", exc_info=True)
    temporary = deepcopy(header)
    temporary.point_count = 0
    upgraded = laspy_module.convert(laspy_module.LasData(temporary),
                                    point_format_id=upgraded_point_format(header.point_format.id),
                                    file_version="1.4").header
    if rewrite:
        _use_wkt_crs(upgraded, wkt, laspy_module)
    if header.point_format.id < 6 and preserve_legacy_angle:
        upgraded.add_extra_dim(laspy_module.ExtraBytesParams(
            name="scan_angle_rank", type="int8", description="Original legacy scan angle"))
    return upgraded


def add_label_metadata(header, spec, field):
    import json
    import laspy
    data = {"model": spec.public_id or spec.id, "weights_sha256": spec.weights_sha256,
            "field": field, "encoding": "ASPRS" if field == "classification" else "raw_model_ids",
            "classes": {str(k): {"name": v.name, "asprs": v.asprs_code}
                        for k, v in spec.class_mapping.items()}}
    # Re-classifying a file replaces the record of the same field instead
    # of stacking stale ones; records of other fields stay.
    for index in range(len(header.vlrs) - 1, -1, -1):
        vlr = header.vlrs[index]
        if getattr(vlr, "user_id", "") != "AerialLiDAR" or vlr.record_id != 1:
            continue
        try:
            previous = json.loads(bytes(vlr.record_data).decode("utf-8"))
        except Exception:
            previous = {}
        if previous.get("field", field) == field:
            del header.vlrs[index]
    header.vlrs.append(laspy.VLR(user_id="AerialLiDAR", record_id=1,
                               description="Classification provenance",
                               record_data=json.dumps(data, ensure_ascii=True).encode("utf-8")))
