"""Identity of the published release that an upgrade check starts from.

    python tests/published_baseline.py PATH_TO_ZIP [--extract FOLDER]

Existing users upgrade from the ZIP that plugins.qgis.org served, not from
a git tag. For 1.3.5 the two differ: three files of the published ZIP are
not those of the tag v1.3.5 (gui/main_panel.py, README.md and
CHANGELOG.md; the panel differs in the GPU availability decision and in
the display of the log). An upgrade check that installs the tag can
therefore miss what users see.

The baseline is identified here by the SHA-256 and the number of entries
of the published ZIP. ``verified_zip`` checks a local copy before an
upgrade check uses it, and ``extract`` unpacks a verified copy; nothing is
downloaded by this module. The published file is at

    https://plugins.qgis.org/plugins/Aerial_LiDAR_Classifier/version/1.3.5/download/

Keep that ZIP and the ZIP of the new release together with the release
records: both are needed to repeat an upgrade check later.

ALC_PUBLISHED_BASELINE_ZIP names the local copy for run_release_checks.py
(option --published-baseline) and for upgrade checks.
"""
import argparse
import hashlib
import os
import sys
import zipfile
from pathlib import Path

PACKAGE = "Aerial_LiDAR_Classifier"
BASELINE_VERSION = "1.3.5"
PUBLISHED = {
    "1.3.5": {
        "sha256": "14a857570444b5d8d5a16719ba9cd73a2eca758c8915d24fcd9e96673fb6996e",  # pragma: allowlist secret
        "entries": 121,
        # Files of the published ZIP that are not those of the git tag v1.3.5.
        "differs_from_tag": ("gui/main_panel.py", "README.md", "CHANGELOG.md"),
    },
}
ENVIRONMENT_VARIABLE = "ALC_PUBLISHED_BASELINE_ZIP"


class BaselineError(Exception):
    """The file is not the published ZIP of that version. The message says why."""


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_zip(path, version=BASELINE_VERSION):
    """``path`` as a Path once it is proven to be the ZIP published for
    ``version`` (SHA-256, entry count, package folder, version in its
    metadata). Raises BaselineError otherwise."""
    identity = PUBLISHED.get(version)
    if identity is None:
        raise BaselineError(f"no published identity is recorded for version {version}")
    path = Path(path)
    if not path.is_file():
        raise BaselineError(f"the baseline ZIP was not found: {path.name}")
    found = sha256_of(path)
    if found != identity["sha256"]:
        raise BaselineError(
            f"{path.name} is not the ZIP published for {version}: its SHA-256 is {found}, "
            f"the published one is {identity['sha256']}. A ZIP built from the git tag "
            f"v{version} is a different file (it differs in "
            f"{', '.join(identity['differs_from_tag'])}).")
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            metadata = archive.read(f"{PACKAGE}/metadata.txt").decode("utf-8")
    except (zipfile.BadZipFile, KeyError, OSError) as exc:
        raise BaselineError(f"{path.name} cannot be read as the plugin ZIP: {exc}") from exc
    if len(names) != identity["entries"]:
        raise BaselineError(f"{path.name} holds {len(names)} entries, the published ZIP "
                            f"holds {identity['entries']}")
    if {name.split("/")[0] for name in names} != {PACKAGE}:
        raise BaselineError(f"{path.name} does not hold the single folder {PACKAGE}")
    if f"version={version}" not in [line.strip() for line in metadata.splitlines()]:
        raise BaselineError(f"the metadata of {path.name} does not say version={version}")
    return path


def baseline_zip(version=BASELINE_VERSION):
    """The verified local copy named by ALC_PUBLISHED_BASELINE_ZIP."""
    value = os.environ.get(ENVIRONMENT_VARIABLE, "")
    if not value:
        raise BaselineError(
            f"set {ENVIRONMENT_VARIABLE} to a local copy of the ZIP published for {version} "
            "(see the address at the top of tests/published_baseline.py)")
    return verified_zip(value, version)


def extract(path, destination, version=BASELINE_VERSION):
    """Unpack the verified baseline ZIP into ``destination`` (a plugins
    folder of a test profile) and return the plugin folder."""
    path = verified_zip(path, version)
    destination = Path(destination)
    target = destination / PACKAGE
    if target.exists():
        raise BaselineError(f"{target} already exists: the baseline is unpacked into an "
                            "empty plugins folder")
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not (root / name).resolve().is_relative_to(root):
                raise BaselineError(f"{path.name} holds a path outside the folder: {name}")
        archive.extractall(destination)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("zip", nargs="?", default=os.environ.get(ENVIRONMENT_VARIABLE, ""))
    parser.add_argument("--version", default=BASELINE_VERSION)
    parser.add_argument("--extract", metavar="FOLDER",
                        help="unpack the verified ZIP into this plugins folder")
    args = parser.parse_args(argv)
    try:
        if not args.zip:
            baseline_zip(args.version)
        path = verified_zip(args.zip, args.version)
        identity = PUBLISHED[args.version]
        print(f"PASS published baseline {args.version}: {path.name}, SHA-256 "
              f"{identity['sha256']}, {identity['entries']} entries")
        if args.extract:
            print(f"unpacked into {extract(path, args.extract, args.version)}")
    except BaselineError as exc:
        print(f"FAIL published baseline {args.version}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
