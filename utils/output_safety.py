"""Shared, fail-closed LAS output validation and atomic publication."""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np


def paths_alias(left, right):
    left, right = Path(left), Path(right)
    if os.path.normcase(str(left.resolve())) == os.path.normcase(str(right.resolve())):
        return True
    try:
        return os.path.samefile(left, right)
    except FileNotFoundError:
        return False


def validate_output_paths(inputs, outputs):
    """Check the entire batch, including symlinks and existing hard links."""
    inputs, outputs = list(inputs), list(outputs)
    for i, output in enumerate(outputs):
        for source in inputs:
            if paths_alias(source, output):
                raise ValueError(f"Output would overwrite an input: {output}. Choose another folder or suffix.")
        for previous in outputs[:i]:
            if paths_alias(previous, output):
                raise ValueError(f"Two inputs have the same output: {output}. Use separate output folders.")


@contextmanager
def atomic_output_path(destination, before_publish=None):
    """Publish only a successfully closed output, on the same filesystem.

    ``before_publish`` (optional) runs after the output is complete and
    before it replaces ``destination``; it raises to keep the previous file
    (a cancelled run, an input that changed during the run)."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{destination.stem}.partial-",
                                suffix=destination.suffix, dir=str(destination.parent))
    os.close(fd)
    temporary = Path(name)
    try:
        yield temporary
        if before_publish is not None:
            before_publish()
        os.replace(str(temporary), str(destination))
    finally:
        temporary.unlink(missing_ok=True)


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


def read_complete(reader):
    validate_waveform_storage(reader.header)
    declared = int(reader.header.point_count)
    result = reader.read()
    if len(result.points) != declared:
        raise ValueError(f"Truncated LAS/LAZ: header declares {declared:,} points, read {len(result.points):,}.")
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


def upgrade_header_preserving_fields(header, laspy_module, preserve_legacy_angle=True):
    from copy import deepcopy
    temporary = deepcopy(header)
    temporary.point_count = 0
    upgraded = laspy_module.convert(laspy_module.LasData(temporary),
                                    point_format_id=upgraded_point_format(header.point_format.id),
                                    file_version="1.4").header
    if header.point_format.id < 6 and preserve_legacy_angle:
        upgraded.add_extra_dim(laspy_module.ExtraBytesParams(
            name="scan_angle_rank", type="int8", description="Original legacy scan angle"))
    return upgraded


def add_label_metadata(header, spec, field):
    import json
    import laspy
    data = {"model": spec.id, "weights_sha256": spec.weights_sha256,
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
