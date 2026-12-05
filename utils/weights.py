"""Pinned model integrity for discovery and every deserialization path.

Two checks, with different jobs:

``verified_weights`` is the guard of every load: it hashes the file each
time, on the very stream the model is then read from. Nothing is cached.

``is_verified`` answers "is this file the released one?" for the status
line and for the decision to download. Hashing 170 MB at every refresh of
the panel would be slow, so a verdict is remembered for a file whose size
and modification time have not changed. That memory must never turn a
changed file into a verified one:

- a file rewritten with the same size inside one tick of the clock keeps
  the same modification time, so a verdict is remembered only for a file
  that has not been written for ``_SETTLE_NS`` (longer than the coarsest
  file-system timestamp, the 2 s of FAT). Until then every call hashes;
- the file is described before and after the hashing: if it changed
  meanwhile, nothing is remembered;
- when the load guard finds a mismatch, the remembered verdict of that
  file is dropped, so the next check hashes again and the weights can be
  downloaded anew.
"""

from contextlib import contextmanager
import hashlib
from pathlib import Path
import time

_validation_cache = {}
_SETTLE_NS = 3_000_000_000


def digest_stream(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _identity(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def forget(path):
    """Drop every remembered verdict of ``path``."""
    try:
        resolved = str(Path(path).resolve())
    except OSError:
        resolved = str(path)
    for key in [key for key in _validation_cache if key[0] == resolved]:
        _validation_cache.pop(key, None)


def is_verified(path, expected):
    path = Path(path)
    if not expected:
        return False
    try:
        before = path.stat()
        key = (str(path.resolve()), expected.lower())
        identity = _identity(before)
        previous = _validation_cache.get(key)
        if previous and previous[0] == identity:
            return previous[1]
        with path.open("rb") as stream:
            valid = digest_stream(stream) == expected.lower()
        # A modification time in the future (clock set back) never settles.
        settled = time.time_ns() - before.st_mtime_ns > _SETTLE_NS
        if settled and _identity(path.stat()) == identity:
            _validation_cache[key] = (identity, valid)
        else:
            _validation_cache.pop(key, None)
        return valid
    except OSError:
        return False


class WeightsUnreadable(OSError):
    """The weights file of a model cannot be opened. Its text names the
    model and the reason of the system, not the file (the name of the file
    is internal)."""


@contextmanager
def verified_weights(path, model_id):
    from ..core.registry import get_model
    spec = get_model(model_id)
    expected = spec.weights_sha256
    try:
        stream = open(path, "rb")
    except FileNotFoundError:
        forget(path)
        raise WeightsUnreadable(
            f"The weights file of the {spec.short_name} is no longer in the models folder "
            "of the plugin (it was there when the run was prepared). Run again: the "
            "plugin downloads it again.") from None
    except OSError as error:
        forget(path)
        from .neutral import os_reason
        raise WeightsUnreadable(
            f"The weights file of the {spec.short_name} could not be opened "
            f"({os_reason(error)}). Check that no other program holds it and that the "
            "models folder of the plugin (AerialLidarClassifier/models in the QGIS "
            "profile folder) can be read, then run again.") from None
    with stream:
        if not expected or digest_stream(stream) != expected.lower():
            forget(path)
            raise ValueError("Model SHA-256 mismatch. Download or import the released weights again.")
        stream.seek(0)
        yield stream
