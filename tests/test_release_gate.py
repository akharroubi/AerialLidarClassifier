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


# What "wevtutil qe Application /f:xml" prints for one application error.
_EVENT = ("<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'><System>"
          "<Provider Name='Application Error'/><EventID Qualifiers='0'>1000</EventID>"
          "<TimeCreated SystemTime='{when}'/></System><EventData>{data}</EventData></Event>")


def _record(when, program, module, named=False):
    values = [program, "3.12.0.0", "6a000000", module, "6.0.0.0", "6a000001", "c0000005",
              "0000000000159dba", "cd44", "01dc0000", "C:\\q\\bin\\" + program,
              "C:\\q\\bin\\" + module, "id", "", ""]
    data = "".join((f"<Data Name='f{i}'>{v}</Data>" if named else f"<Data>{v}</Data>") if v
                   else "<Data/>" for i, v in enumerate(values))
    return _EVENT.format(when=when, data=data)


def test_a_crash_windows_recorded_is_read_whatever_the_form_of_the_record():
    xml = ("<Events>" + _record("2026-01-31T10:20:31.1234567Z", "python.exe", "QtCore.pyd")
           + _record("2026-01-31T10:25:00.0000000Z", "qgis-bin.exe", "qgis_core.dll", named=True)
           + _record("2026-01-31T10:26:00.0000000Z", "SomethingElse.exe", "other.dll")
           + "</Events>")
    found = runner.crash_events(xml)
    assert [(program, module) for _when, program, module, _path in found] == [
        ("python.exe", "QtCore.pyd"), ("qgis-bin.exe", "qgis_core.dll")]
    assert found[0][3] == "C:\\q\\bin\\python.exe"
    assert found[1][0] - found[0][0] == pytest.approx(269.0)


def test_a_recorded_crash_fails_the_run_and_names_its_suite():
    start = runner._epoch("2026-01-31T10:20:00Z")
    windows = [("QGIS 4 first", start, start + 30), ("QGIS 4 second", start + 30, start + 400)]
    # Recorded one second after the first suite ended: its process crashed while it ended.
    found = runner.crash_events(_record("2026-01-31T10:20:31.5Z", "python.exe", "QtCore.pyd"))
    outcome = runner.crash_outcome(found, windows)
    assert outcome.status == "FAIL"
    assert "python.exe in QtCore.pyd at the end of QGIS 4 first" in outcome.summary
    middle = runner.crash_events(_record("2026-01-31T10:23:00Z", "roofer.exe", "ucrtbase.dll"))
    assert "during QGIS 4 second" in runner.crash_outcome(middle, windows).summary
    assert runner.verdict([runner.Outcome("PASS", "ok"), outcome])[0] == 1


def test_no_recorded_crash_passes_and_an_unreadable_log_does_not():
    assert runner.crash_outcome([], []).status == "PASS"
    assert runner.crash_outcome("wevtutil ended with status 5", []).status == "FAIL"
