"""Build the forest engine package from forest_engine/ (developer tool).

    python build_forest_engine.py [output.zip]

The package is what the Forest inventory tool downloads at its first run:
the forest tools of the engine version (forest_engine/README.md), their
licence texts, the engine's list of its model files, the notices and the
list of changes. Dates are fixed and the files are stored
as they are (no line-ending change: they must stay byte-identical to the
copies recorded in forest_engine/MANIFEST.json) without compression, so the
same source gives the same archive on every computer.

Prints the size and SHA-256 of the archive and the digest of its file tree:
the three values pinned in core/forest_config.py.
"""
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "forest_engine"
FIXED_TIME = (2026, 12, 8, 0, 0, 0)
EXTRA = ("NOTICE.md", "MANIFEST.json",
         # licence texts the handed-over files name without holding them
         "licenses/LICENSE-Apache-2.0-matrix-nms", "licenses/LICENSE-MIT-sparse-unet")


def engine_version() -> str:
    text = (ROOT / "core" / "forest_config.py").read_text(encoding="utf-8")
    found = re.search(r'^ENGINE_VERSION = "([^"]+)"', text, re.MULTILINE)
    if found is None:
        raise SystemExit("core/forest_config.py has no ENGINE_VERSION")
    return found.group(1)


def package_files() -> list:
    """(name in the archive, path) of every file of the package, sorted."""
    manifest = json.loads((SOURCE / "MANIFEST.json").read_text(encoding="utf-8"))
    # what changed in this engine version, next to the notices
    names = sorted(manifest["files"]) + list(EXTRA) + [f"CHANGES_{engine_version()}.md"]
    files = []
    for name in sorted(names):
        path = SOURCE / name
        if not path.is_file():
            raise SystemExit(f"Missing file of the forest engine: {name}")
        files.append((name, path))
    return files


def tree_digest(entries) -> str:
    """SHA-256 over "<path> <sha256>" lines of (path, bytes) pairs sorted by
    path: the same rule as utils/forest_engine.tree_digest."""
    lines = [f"{name} {hashlib.sha256(data).hexdigest()}\n" for name, data in sorted(entries)]
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def build(destination: Path) -> dict:
    files = package_files()
    destination.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    # Stored, not compressed: the bytes of a compressed archive depend on the
    # zlib of the Python that builds it, and this one is pinned by its hash.
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_STORED) as archive:
        for name, path in files:
            data = path.read_bytes()
            info = zipfile.ZipInfo(name, date_time=FIXED_TIME)
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
            entries.append((name, data))
    data = destination.read_bytes()
    return {"file": destination.name, "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "tree_sha256": tree_digest(entries),
            "files": len(files)}


if __name__ == "__main__":
    target = (Path(sys.argv[1]) if len(sys.argv) > 1
              else ROOT / "dist" / f"forest_engine_v{engine_version()}.zip")
    print(json.dumps(build(target), indent=1))
