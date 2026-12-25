"""A folder that can be read and not written, made for real (a network share
that a user may only read looks like this to the plugin)."""
import contextlib
import os
import subprocess  # nosec B404 - test helper, not shipped in the plugin ZIP
from pathlib import Path

EVERYONE = "*S-1-1-0"


def _icacls(folder, *arguments):
    tool = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32" / "icacls.exe"
    subprocess.run([str(tool), str(folder), *arguments], check=True,  # nosec B603
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@contextlib.contextmanager
def read_only_folder(folder):
    """No file and no folder can be made in ``folder`` inside the block. On
    Windows os.access still calls such a folder writable."""
    if os.name == "nt":
        _icacls(folder, "/deny", f"{EVERYONE}:(WD,AD)")
        try:
            yield Path(folder)
        finally:
            _icacls(folder, "/remove:d", EVERYONE)
        return
    before = os.stat(folder).st_mode
    os.chmod(folder, 0o555)
    try:
        yield Path(folder)
    finally:
        os.chmod(folder, before)
