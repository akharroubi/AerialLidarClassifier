"""Load the SCATR-ITS network weights — tensor-only files, pinned by SHA-256.

Since 1.5 the runtime never unpickles the original mmengine checkpoints (a pickle
can run code). The four released upstream .pth files were converted once, offline,
by ``scripts/convert_weights.py`` into plain ``{name: torch.Tensor}`` files whose
sparse-conv kernels are already in spconv 2.x layout (the permutation the 1.4
loader applied at every load). The runtime loader here:

* only accepts the known file names (``KNOWN_WEIGHTS``) and checks the SHA-256 of
  the bytes BEFORE anything is deserialised;
* deserialises with ``torch.load(..., weights_only=True)`` (no arbitrary globals);
* rejects anything that is not a flat dict of ``str -> torch.Tensor``.

A missing, renamed, modified or foreign file raises ``WeightsError`` (missing:
``WeightsNotFound``, also a ``FileNotFoundError``) with the reason in the message.
"""
from __future__ import annotations

import hashlib
import io
import os
from typing import Dict, Optional

import torch

# file name -> SHA-256 of the converted tensor-only file (weights/SHA256SUMS.json)
KNOWN_WEIGHTS: Dict[str, str] = {
    "spgen_FIV2_las.pt": "fdb54d3f2a643ffa5be680a0a61b30113f7aa705e129f2ab9d205fb63767fde8",
    "model_FIV2_las.pt": "29eae3c53e7bcacdad96dad90ed9855b0621d9467549a9cf4b0f48ab9af44869",
    "spgen_ALS-XL-20-pts.pt": "d688e74fd84844803d2226c51a5671467e5294128ce6e964566cb6e56f81b1fc",
    "model_ALS-XL-20-pts.pt": "9e88332040f468f729b4fddb29d44b9b74711e508aaf02a3d020603603b17298",
}


class WeightsError(RuntimeError):
    """A weights file is unknown, modified or not a tensor-only file."""


class WeightsNotFound(WeightsError, FileNotFoundError):
    """A required weights file does not exist."""


def _tensor_only(obj, where: str) -> Dict[str, torch.Tensor]:
    if not isinstance(obj, dict):
        raise WeightsError(f"{where}: not a tensor-only weights file (top level is {type(obj).__name__})")
    for k, v in obj.items():
        if not isinstance(k, str) or type(v) is not torch.Tensor:
            raise WeightsError(f"{where}: not a tensor-only weights file "
                               f"(entry {k!r} is {type(v).__name__})")
    return dict(obj)


def read_tensor_file(path: str, expected_sha256: Optional[str]) -> Dict[str, torch.Tensor]:
    """Read a flat {str: Tensor} file. With ``expected_sha256`` the bytes are hashed
    and compared first; nothing is deserialised on a mismatch. Without it the file is
    still only read with ``weights_only=True`` and the tensor-only check."""
    if not os.path.isfile(path):
        raise WeightsNotFound(f"weights file not found: {path}")
    with open(path, "rb") as f:
        data = f.read()
    if expected_sha256 is not None:
        got = hashlib.sha256(data).hexdigest()
        if got != expected_sha256:
            raise WeightsError(f"{path}: SHA-256 {got} does not match the shipped file "
                               f"({expected_sha256}); refusing to load a modified or foreign file")
    try:
        obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception as e:  # UnpicklingError for any non-tensor global, legacy pickle, ...
        lines = [ln.strip() for ln in str(e).splitlines() if "Unsupported" in ln]
        why = lines[0].split(" was not an allowed")[0] if lines else type(e).__name__
        raise WeightsError(f"{path}: not a tensor-only weights file, refused without running "
                           f"it ({why})") from None
    return _tensor_only(obj, path)


def load_state_dict(path: str) -> Dict[str, torch.Tensor]:
    """Load one of the shipped weight files (name must be in KNOWN_WEIGHTS, hash must match)."""
    name = os.path.basename(path)
    folder = os.path.dirname(os.path.abspath(path))
    if name not in KNOWN_WEIGHTS:
        raise WeightsError(f"unknown weights file {name!r}; forest_its loads only "
                           f"{sorted(KNOWN_WEIGHTS)}")
    if not os.path.isfile(path):
        hint = ""
        old = os.path.splitext(path)[0] + ".pth"
        if os.path.isfile(old):
            hint = (f" ({os.path.basename(old)} is an original mmengine checkpoint, which is no "
                    "longer loaded; use the converted tensor-only files shipped in weights/ or "
                    "create them with scripts/convert_weights.py)")
        raise WeightsNotFound(f"weights file not found: {path}{hint}. Set weights_dir, "
                              f"$FOREST_ITS_WEIGHTS or --weights-dir to the folder holding "
                              f"{sorted(KNOWN_WEIGHTS)} (searched in {folder})")
    return read_tensor_file(path, KNOWN_WEIGHTS[name])


def load_into(net: torch.nn.Module, path: str) -> None:
    """Strict load of a shipped weights file: raises on any missing / unexpected key or
    shape mismatch. Kernels are stored in spconv 2.x layout; no permutation here."""
    sd = load_state_dict(path)
    res = net.load_state_dict(sd, strict=True)
    if res.missing_keys or res.unexpected_keys:  # strict=True already raises; keep explicit
        raise RuntimeError(f"missing={res.missing_keys} unexpected={res.unexpected_keys}")
