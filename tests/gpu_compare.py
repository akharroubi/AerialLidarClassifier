"""Comparisons used by the real GPU release checks (qgis_*_gpu.py).

Kept in a module of their own so that the rules are tested without a GPU
(test_gpu_compare.py). Each function prints one result line that the
release runner reads, and ends the check (SystemExit with the reason) when
its rule is not met:

    DIRECT <what>: 0 of N points differ
    REFERENCE <what>: D of N points differ (P agreement, at least M required)

Two different promises, never mixed:

  - the plugin's output equals a direct inference of the same model on the
    same coordinates in the same process: exact, zero differing points;
  - the output agrees with reference labels produced elsewhere (another
    process, another precision of the coordinates or of the weights): a
    percentage with its own stated minimum, because CUDA kernels are not
    bit-reproducible across processes.

ALC_REQUIRE_REFERENCES=1 (set by run_release_checks.py --expect-reference)
turns every "SKIPPED" for missing weights, clouds or reference labels into
a failure, and makes the optional reference of the Power lines check
mandatory.
"""
import os
from pathlib import Path

import numpy as np


def references_required():
    return os.environ.get("ALC_REQUIRE_REFERENCES", "").strip().lower() in ("1", "true", "yes")


def skip_or_fail(reason):
    """End a check whose data is not on this computer: "SKIPPED" with exit
    status 0, or a failure when the references are required."""
    if references_required():
        raise SystemExit(f"REQUIRED DATA MISSING (ALC_REQUIRE_REFERENCES is set): {reason}")
    print(f"SKIPPED: {reason}", flush=True)
    raise SystemExit(0)


def given_file(value, variable):
    """The path given in ``variable`` (``value``), or None when it is not
    set. A path that is set and does not exist is a failure, never a skip:
    the caller asked for that comparison."""
    if not value:
        return None
    path = Path(value)
    if not path.is_file():
        raise SystemExit(f"{variable} is set to a file that does not exist: {path.name}")
    return path


def _labels(what, got, expected):
    got, expected = np.asarray(got), np.asarray(expected)
    if got.ndim != 1 or expected.ndim != 1 or got.shape != expected.shape:
        raise SystemExit(f"{what}: label arrays of different shapes cannot be compared "
                         f"({got.shape} and {expected.shape})")
    if got.size == 0:
        raise SystemExit(f"{what}: no point to compare")
    return got, expected


def exact_match(what, got, expected):
    """Zero differing points, or the check ends. Prints the DIRECT line."""
    got, expected = _labels(what, got, expected)
    different = int(np.count_nonzero(got != expected))
    print(f"DIRECT {what}: {different} of {got.size} points differ", flush=True)
    if different:
        raise SystemExit(f"{what}: {different} of {got.size} labels differ; they must be "
                         "identical")
    return different


def reference_agreement(what, got, expected, minimum):
    """Share of equal labels, at least ``minimum`` (0 to 1), or the check
    ends. Prints the REFERENCE line and returns the share."""
    got, expected = _labels(what, got, expected)
    different = int(np.count_nonzero(got != expected))
    agreement = 1.0 - different / got.size
    print(f"REFERENCE {what}: {different} of {got.size} points differ "
          f"({agreement:.4%} agreement, at least {minimum:.2%} required)", flush=True)
    if agreement < minimum:
        raise SystemExit(f"{what}: agreement with the reference labels is {agreement:.4%}, "
                         f"below the required {minimum:.2%}")
    return agreement


def same_points(what, xyz, reference_xyz, tolerance):
    """The two (N, 3) coordinate arrays hold the same points in the same
    order (within ``tolerance``, the storage step of the coordinates), or
    the check ends: labels compared by position would mean nothing."""
    xyz, reference_xyz = np.asarray(xyz, dtype=np.float64), np.asarray(reference_xyz,
                                                                       dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape != reference_xyz.shape:
        raise SystemExit(f"{what}: the point arrays have different shapes "
                         f"({xyz.shape} and {reference_xyz.shape})")
    if xyz.shape[0] == 0:
        raise SystemExit(f"{what}: no point to compare")
    apart = np.abs(xyz - reference_xyz).max(axis=1)
    moved = int(np.count_nonzero(~(apart <= tolerance)))
    if moved:
        first = int(np.argmax(~(apart <= tolerance)))
        raise SystemExit(f"{what}: {moved} of {len(xyz)} points are not at the same place in "
                         f"both files (first at index {first}, {apart[first]:.6g} apart): not "
                         "the same points in the same order")
    return float(apart.max())
