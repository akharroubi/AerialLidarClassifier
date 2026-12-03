"""Rules of the comparisons of the GPU release checks, without a GPU.

The checks themselves (qgis_mls_gpu.py, qgis_rail_gpu.py, qgis_power_gpu.py)
need a GPU, the weights and reference data; what they assert is in
gpu_compare.py and is tested here on small arrays: "identical to direct
inference" means zero differing points, the agreement with reference
labels is a separate percentage with its own minimum, shapes and the order
of the points are checked before labels are compared, and a reference that
is asked for and missing is a failure.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
import gpu_compare  # noqa: E402

GPU_SCRIPTS = ("qgis_mls_gpu.py", "qgis_rail_gpu.py", "qgis_power_gpu.py")


def test_one_differing_label_is_not_identical(capsys):
    # 26 differences in 267,004 points passed the former 99.99 % bound.
    labels = np.ones(267_004, dtype=np.uint8)
    assert gpu_compare.exact_match("direct", labels, labels.copy()) == 0
    assert "DIRECT direct: 0 of 267004 points differ" in capsys.readouterr().out
    for count in (1, 26):
        other = labels.copy()
        other[:count] = 2
        assert 1 - count / labels.size >= 0.9999          # the former rule accepted it
        with pytest.raises(SystemExit) as stopped:
            gpu_compare.exact_match("direct", labels, other)
        assert f"{count} of 267004 labels differ" in str(stopped.value)
        assert f"DIRECT direct: {count} of 267004 points differ" in capsys.readouterr().out


def test_reference_agreement_is_reported_with_its_own_minimum(capsys):
    labels = np.zeros(10_000, dtype=np.uint8)
    reference = labels.copy()
    reference[:5] = 1
    assert gpu_compare.reference_agreement("reference", labels, reference, 0.999) == 0.9995
    line = capsys.readouterr().out.strip()
    assert line == ("REFERENCE reference: 5 of 10000 points differ "
                    "(99.9500% agreement, at least 99.90% required)")
    reference[:11] = 1
    with pytest.raises(SystemExit) as stopped:
        gpu_compare.reference_agreement("reference", labels, reference, 0.999)
    assert "99.8900%" in str(stopped.value) and "99.90%" in str(stopped.value)


def test_shapes_are_checked_before_labels_are_compared():
    labels = np.zeros(6, dtype=np.uint8)
    for other in (np.zeros(1, dtype=np.uint8),        # would broadcast
                  np.zeros(5, dtype=np.uint8),
                  np.zeros((6, 1), dtype=np.uint8),   # would broadcast to 6 x 6
                  np.zeros((2, 3), dtype=np.uint8)):
        for compare in (lambda a, b: gpu_compare.exact_match("x", a, b),
                        lambda a, b: gpu_compare.reference_agreement("x", a, b, 0.5)):
            with pytest.raises(SystemExit) as stopped:
                compare(labels, other)
            assert "different shapes" in str(stopped.value)
    with pytest.raises(SystemExit):
        gpu_compare.exact_match("x", np.zeros(0), np.zeros(0))


def test_points_must_be_the_same_in_the_same_order():
    rng = np.random.default_rng(7)
    xyz = rng.uniform(0, 100, (500, 3))
    rounded = np.round(xyz, 5)                         # LAS storage step of 10 micrometres
    assert gpu_compare.same_points("cloud", rounded, xyz, 1e-5) <= 5.1e-6
    with pytest.raises(SystemExit) as stopped:
        gpu_compare.same_points("cloud", xyz[::-1], xyz, 1e-5)
    assert "not the same points in the same order" in str(stopped.value)
    moved = xyz.copy()
    moved[123, 2] += 0.01
    with pytest.raises(SystemExit) as stopped:
        gpu_compare.same_points("cloud", moved, xyz, 1e-5)
    assert "1 of 500 points" in str(stopped.value) and "index 123" in str(stopped.value)
    with pytest.raises(SystemExit) as stopped:
        gpu_compare.same_points("cloud", xyz[:499], xyz, 1e-5)
    assert "different shapes" in str(stopped.value)
    with pytest.raises(SystemExit):
        gpu_compare.same_points("cloud", np.full((500, 3), np.nan), xyz, 1e-5)


def test_a_reference_that_is_given_and_missing_is_a_failure(tmp_path):
    assert gpu_compare.given_file("", "ALC_POWER_REFERENCE") is None
    present = tmp_path / "reference.las"
    present.write_bytes(b"x")
    assert gpu_compare.given_file(str(present), "ALC_POWER_REFERENCE") == present
    with pytest.raises(SystemExit) as stopped:
        gpu_compare.given_file(str(tmp_path / "absent.las"), "ALC_POWER_REFERENCE")
    assert stopped.value.code not in (0, None)
    assert "ALC_POWER_REFERENCE" in str(stopped.value) and "does not exist" in str(stopped.value)


def test_missing_data_is_a_skip_unless_the_references_are_required(monkeypatch, capsys):
    monkeypatch.delenv("ALC_REQUIRE_REFERENCES", raising=False)
    assert not gpu_compare.references_required()
    with pytest.raises(SystemExit) as stopped:
        gpu_compare.skip_or_fail("the weights are not here")
    assert stopped.value.code == 0
    assert capsys.readouterr().out.startswith("SKIPPED: the weights are not here")
    monkeypatch.setenv("ALC_REQUIRE_REFERENCES", "1")
    assert gpu_compare.references_required()
    with pytest.raises(SystemExit) as stopped:
        gpu_compare.skip_or_fail("the weights are not here")
    assert stopped.value.code not in (0, None)
    assert "REQUIRED DATA MISSING" in str(stopped.value)
    assert "SKIPPED" not in capsys.readouterr().out


@pytest.mark.parametrize("script", GPU_SCRIPTS)
def test_gpu_checks_assert_exact_equality_with_direct_inference(script):
    source = (TESTS / script).read_text(encoding="utf-8")
    assert "0.9999" not in source, "a tolerance on the comparison with direct inference"
    assert not re.search(r"direct_agreement\s*<", source)
    assert len(re.findall(r"gpu_compare\.exact_match\(", source)) == 1
    assert len(re.findall(r"gpu_compare\.reference_agreement\(", source)) == 1
    assert "gpu_compare.same_points(" in source
    assert "REFERENCE_MINIMUM" in source
    # The exact comparison comes first; the reference percentage is separate.
    assert source.index("gpu_compare.exact_match(") < source.index(
        "gpu_compare.reference_agreement(")
    compile(source, script, "exec")


def test_checks_with_optional_data_can_be_required():
    rail = (TESTS / "qgis_rail_gpu.py").read_text(encoding="utf-8")
    power = (TESTS / "qgis_power_gpu.py").read_text(encoding="utf-8")
    for source in (rail, power):
        assert "gpu_compare.skip_or_fail(" in source
        assert 'print("SKIPPED' not in source
    assert power.count("gpu_compare.given_file(") == 3
    assert "gpu_compare.references_required()" in power
    assert "Path(REFERENCE).is_file()" not in power
