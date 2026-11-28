"""No model, data or program file may be tracked by git.

The model weights are published (or kept private) outside this repository,
and the members' models must never enter it: anything committed here becomes
public with the next push. This test reads the list of tracked files and
fails on a weights or data file, a program, or any file larger than 5 MB.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = (".pth", ".pt", ".ckpt", ".onnx", ".safetensors", ".bin", ".npy", ".npz", ".las",
             ".laz", ".exe", ".dll", ".so", ".dylib", ".pyd", ".whl", ".zip", ".7z", ".tar",
             ".gz")
MAX_BYTES = 5 * 1000 * 1000


def tracked_files():
    git = shutil.which("git")
    if git is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    done = subprocess.run([git, "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True)
    return [name for name in done.stdout.decode("utf-8").split("\0") if name]


def test_no_model_data_or_program_file_is_tracked():
    names = tracked_files()
    assert len(names) > 50
    bad = [name for name in names if name.lower().endswith(FORBIDDEN)]
    assert bad == [], f"tracked files that must not be in the repository: {bad}"


def test_no_large_file_is_tracked():
    large = [(name, (ROOT / name).stat().st_size) for name in tracked_files()
             if (ROOT / name).is_file() and (ROOT / name).stat().st_size > MAX_BYTES]
    assert large == [], f"tracked files over 5 MB: {large}"
