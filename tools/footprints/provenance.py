"""Run provenance: code, parameter and environment fingerprints (review E04)."""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

from . import __version__


def code_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def params_hash(P) -> str:
    return hashlib.sha256(json.dumps(asdict(P), sort_keys=True, default=str).encode()).hexdigest()


def file_hash(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def provenance(P) -> dict:
    import numpy
    import shapely
    return dict(footprints_version=__version__, code_sha256=code_hash(), params_sha256=params_hash(P),
                python=sys.version.split()[0], platform=platform.platform(),
                numpy=numpy.__version__, shapely=shapely.__version__)
