"""The judge of the release run (tests/run_release_checks.assess): runs it
must not accept. No QGIS, no GPU: the judge reads logs."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_release_checks as runner  # noqa: E402

OK_FOREST = f"Ran {runner.MIN_EXECUTED['qgis_forest_checks.py']} tests in 1.0s\n\nOK\n"


def _gpu(name, direct, reference, total):
    return (f"DIRECT task output and direct inference: {direct} of {total[0]} points differ\n"
            f"REFERENCE task output and the reference labels: {reference} of {total[1]} points "
            "differ (99.9% agreement)\nPASS real QGIS/CUDA classification\n")


@pytest.mark.parametrize("kind, name, text, status", [
    # A failure the launcher hid behind exit status 0.
    ("unittest", "qgis_forest_checks.py",
     OK_FOREST.replace("OK", "FAILED (errors=1)"), "FAIL"),
    ("unittest", "qgis_forest_checks.py", OK_FOREST.replace("OK", ""), "FAIL"),
    ("pytest", "pytest", "1 failed, 500 passed in 1.0s\n", "FAIL"),
    ("pytest", "pytest", "500 passed, 1 error in 1.0s\n", "FAIL"),
    # A crash the interpreter reported after the tests said OK.
    ("unittest", "qgis_forest_checks.py",
     OK_FOREST + "Windows fatal exception: access violation\n", "FAIL"),
    ("pytest", "pytest", "500 passed in 1.0s\nFatal Python error: Aborted\n", "FAIL"),
    ("gpu", "qgis_mls_gpu.py", _gpu("qgis_mls_gpu.py", 0, 615, (80031, 80031))
     + "Windows fatal exception: access violation\n", "FAIL"),
    # A suite that ran fewer tests than it has.
    ("unittest", "qgis_forest_checks.py",
     OK_FOREST.replace(str(runner.MIN_EXECUTED["qgis_forest_checks.py"]),
                       str(runner.MIN_EXECUTED["qgis_forest_checks.py"] - 1)), "FAIL"),
    # What must still pass or stay a skip.
    ("unittest", "qgis_forest_checks.py", OK_FOREST, "PASS"),
    ("unittest", "new_checks.py", "Ran 2 tests in 0.1s\n\nOK\nFAILED to connect (said by a test)\n",
     "PASS"),
    ("unittest", "new_checks.py", "Ran 2 tests in 0.1s\n\nOK (skipped=1)\n", "SKIP"),
])
def test_the_judge_reads_the_whole_log(kind, name, text, status):
    assert runner.assess(kind, name, 0, text).status == status


def test_a_non_zero_exit_status_fails_whatever_the_log_says():
    assert runner.assess("unittest", "new_checks.py", 1,
                         "Ran 2 tests in 0.1s\n\nOK\n").status == "FAIL"


@pytest.mark.parametrize("name", sorted(runner.REFERENCE_COUNTS))
def test_the_gpu_reference_figures_of_a_release_are_exact(name):
    differ, total = runner.REFERENCE_COUNTS[name]
    exact = _gpu(name, 0, differ, (total, total))
    assert runner.assess("gpu", name, 0, exact, expect_reference=True).status == "PASS"
    for text in (_gpu(name, 0, differ + 1, (total, total)),          # one more label differs
                 _gpu(name, 0, differ, (total, total + 1)),          # another file
                 _gpu(name, 0, differ, (total + 1, total))):         # direct run on another file
        assert runner.assess("gpu", name, 0, text, expect_reference=True).status == "FAIL"
    # In development, without --expect-reference, the check's own tolerance decides.
    assert runner.assess("gpu", name, 0, _gpu(name, 0, differ + 1, (total, total))).status == "PASS"
