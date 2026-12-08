"""The release gates decide whether a release is publishable: their own rules.

  - run_release_checks.py: a suite that ran no test, ran fewer tests than
    listed for it, or skipped a test is not passed, and the run then exits
    with a non-zero status; the GPU checks cannot skip their references in
    a release run; no path of one computer in the defaults;
  - validate_upload_zip.py and build_zip.py: a scanner that is not
    installed, does not start, or did not read the files is a failure;
  - published_baseline.py: the previous release is identified by the
    SHA-256 of its published ZIP;
  - the smoke tests of the models are skipped with a real pytest skip when
    their weights or the GPU are missing, never counted as passed.

Stand-in programs play the scanners and the suites: nothing here needs a
GPU, QGIS, Bandit, Flake8 or detect-secrets.
"""
import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
sys.path.insert(0, str(TESTS))

import published_baseline  # noqa: E402
import run_release_checks as runner  # noqa: E402
import validate_upload_zip as validator  # noqa: E402

# The build script is at the root of the plugin: loaded by its path, so that
# the plugin's folders (core, utils, tools...) do not become top-level names.
_spec = importlib.util.spec_from_file_location("alc_build_zip", ROOT / "build_zip.py")
build_zip = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_zip)

UNITTEST_OK = ("test_a (__main__.C.test_a) ... ok\n\n" + "-" * 70
               + "\nRan {n} tests in 1.2s\n\nOK{extra}\n")


# ---------------------------------------------------------------- runner rules

def test_a_suite_that_ran_no_test_is_not_passed():
    # Python 3.12 and later: "NO TESTS RAN", exit status 5.
    text = "-" * 70 + "\nRan 0 tests in 0.000s\n\nNO TESTS RAN\n"
    outcome = runner.assess("unittest", "qgis_tools_checks.py", 5, text)
    assert outcome.status == "FAIL" and "NO TEST RAN" in outcome.summary
    # Older Pythons print OK with exit status 0 for an empty selection.
    text = "-" * 70 + "\nRan 0 tests in 0.000s\n\nOK\n"
    outcome = runner.assess("unittest", "some_new_checks.py", 0, text)
    assert outcome.status == "FAIL" and "NO TEST RAN" in outcome.summary
    outcome = runner.assess("pytest", "pytest", 5, "no tests ran in 0.01s\n")
    assert outcome.status == "FAIL" and "NO TEST RAN" in outcome.summary
    # No result line at all (the script stopped before its tests).
    outcome = runner.assess("unittest", "some_new_checks.py", 0, "loaded\n")
    assert outcome.status == "FAIL" and "no test result" in outcome.summary


def test_a_unittest_skip_is_counted_and_not_passed():
    one = ("test_1 (__main__.C.test_1) ... skipped 'missing runtime fixture'\n\n" + "-" * 70
           + "\nRan 1 test in 0.000s\n\nOK (skipped=1)\n")
    outcome = runner.assess("unittest", "some_new_checks.py", 0, one)
    assert outcome.status == "FAIL"                      # its only test did not run
    assert (outcome.executed, outcome.skipped) == (0, 1)
    several = ("test_1 (__main__.C.test_1) ... skipped 'no NVIDIA GPU on this computer'\n"
               + UNITTEST_OK.format(n=5, extra=" (skipped=1)"))
    outcome = runner.assess("unittest", "some_new_checks.py", 0, several)
    assert outcome.status == "SKIP"
    assert (outcome.executed, outcome.skipped) == (4, 1)
    assert "no NVIDIA GPU" in outcome.summary and "not passed" in outcome.summary
    assert outcome.counts == "4 run, 1 skipped"
    # A skip decided for a whole class is not counted in "Ran".
    whole = "-" * 70 + "\nRan 0 tests in 0.000s\n\nOK (skipped=1)\n"
    assert runner.assess("unittest", "some_new_checks.py", 0, whole).status == "FAIL"


def test_a_suite_must_execute_the_number_of_tests_listed_for_it():
    name = "qgis_licence_checks.py"
    minimum = runner.MIN_EXECUTED[name]
    full = runner.assess("unittest", name, 0, UNITTEST_OK.format(n=minimum, extra=""))
    assert full.status == "PASS" and full.executed == minimum
    short = runner.assess("unittest", name, 0, UNITTEST_OK.format(n=minimum - 1, extra=""))
    assert short.status == "FAIL" and f"at least {minimum} expected" in short.summary
    # Skips do not count as executed in a release run.
    text = UNITTEST_OK.format(n=minimum, extra=" (skipped=2)")
    assert runner.assess("unittest", name, 0, text).status == "FAIL"
    # In development the suite is whole, and shown as having skips.
    assert runner.assess("unittest", name, 0, text, allow_skips=True).status == "SKIP"
    # Every mandatory suite has a number, at least 1.
    for script in runner.QGIS_SCRIPTS + ("pytest", "tools tests"):
        assert runner.MIN_EXECUTED.get(script, 0) >= 1, script
    failed = runner.assess("unittest", name, 1, UNITTEST_OK.format(n=minimum, extra="").replace(
        "\nOK", "\nFAILED (failures=1)"))
    assert failed.status == "FAIL" and "FAILED (failures=1)" in failed.summary


def test_what_a_suite_prints_after_its_result_is_not_its_result():
    # What the tests print themselves is written after unittest's summary in the logs.
    text = (UNITTEST_OK.format(n=5, extra=" (skipped=2)")
            + "OK the download was cancelled\nFAILED to reach the server (expected)\n")
    outcome = runner.assess("unittest", "some_new_checks.py", 0, text)
    assert (outcome.status, outcome.executed, outcome.skipped) == ("SKIP", 3, 2)
    text = UNITTEST_OK.format(n=5, extra="") + "note (skipped=4) printed by a test\n"
    outcome = runner.assess("unittest", "some_new_checks.py", 0, text)
    assert (outcome.status, outcome.executed, outcome.skipped) == ("PASS", 5, 0)


def _pytest_log(passed, skip_lines):
    skipped = len(skip_lines)
    summary = f"{passed} passed" + (f", {skipped} skipped" if skipped else "")
    return ("=== short test summary info ===\n" + "".join(line + "\n" for line in skip_lines)
            + f"{summary}, 2 warnings, 34 subtests passed in 59.02s\n")


def test_pytest_skips_are_not_passed_unless_another_suite_runs_them():
    minimum = runner.MIN_EXECUTED["pytest"]
    elsewhere = [
        "SKIPPED [1] tests\\test_footprints_synthetic.py:15: could not import 'geopandas'",
        "SKIPPED [1] tests\\test_polygon_classify.py:17: could not import 'shapely'",
        "SKIPPED [1] tests\\test_footprints_mosaic.py:25: needs the tools environment",
    ]
    outcome = runner.assess("pytest", "pytest", 0, _pytest_log(minimum, elsewhere))
    assert outcome.status == "PASS"
    assert (outcome.executed, outcome.skipped) == (minimum, 3)
    assert "executed by another suite" in outcome.summary
    # The same three files are what "tools tests" runs, where nothing may skip.
    assert set(runner.ALLOWED_SKIPS["pytest"]) == set(runner.TOOLS_TESTS)
    assert "test_footprints_synthetic.py" in runner.TOOLS_TESTS
    assert "tools tests" not in runner.ALLOWED_SKIPS
    weights = ["SKIPPED [1] tests\\test_classifier_core_smoke.py:93: the SegFormer 3D weights "
               "are not on this computer (ALC_MODEL_PATH)"]
    outcome = runner.assess("pytest", "pytest", 0, _pytest_log(minimum, elsewhere + weights))
    assert outcome.status == "SKIP" and "test_classifier_core_smoke.py" in outcome.summary
    # A skip without its reason line is not covered by the list either.
    text = _pytest_log(minimum, elsewhere).replace("3 skipped", "4 skipped")
    assert runner.assess("pytest", "pytest", 0, text).status == "SKIP"
    outcome = runner.assess("pytest", "tools tests", 0, _pytest_log(
        runner.MIN_EXECUTED["tools tests"], elsewhere[:1]))
    assert outcome.status == "SKIP"
    short = runner.assess("pytest", "pytest", 0, _pytest_log(minimum - 1, elsewhere))
    assert short.status == "FAIL"
    failed = runner.assess("pytest", "pytest", 1,
                           f"1 failed, {minimum} passed, 3 skipped in 60.00s\n")
    assert failed.status == "FAIL" and "1 failed" in failed.summary
    # The runner asks pytest for the reasons of the skips.
    assert "-rs" in runner._pytest_arguments([TESTS])


def test_a_skipped_gpu_check_is_not_passed():
    skipped = runner.assess("gpu", "qgis_rail_gpu.py", 0, "SKIPPED: set ALC_RAIL_WEIGHTS\n")
    assert skipped.status == "SKIP"
    passed = runner.assess("gpu", "qgis_rail_gpu.py", 0, "PASS memory {}\nPASS real QGIS/CUDA\n")
    assert passed.status == "PASS"
    # Exit status 0 without the final line: the check did not finish.
    assert runner.assess("gpu", "qgis_rail_gpu.py", 0, "PASS memory {}\n").status == "FAIL"
    assert runner.assess("gpu", "qgis_rail_gpu.py", 1, "PASS real QGIS/CUDA\n").status == "FAIL"


def test_expect_reference_requires_both_comparisons_in_the_gpu_logs():
    direct = "DIRECT task output and direct inference: 0 of 608390 points differ\n"
    reference = ("REFERENCE task output and the reference labels: 14 of 608390 points differ "
                 "(99.9977% agreement, at least 99.90% required)\n")
    final = "PASS real QGIS/CUDA Power lines classification\n"
    name = "qgis_power_gpu.py"
    assert runner.assess("gpu", name, 0, direct + final).status == "PASS"
    without = runner.assess("gpu", name, 0, direct + final, expect_reference=True)
    assert without.status == "FAIL" and "reference comparison did not run" in without.summary
    assert runner.assess("gpu", name, 0, reference + final, expect_reference=True).status == "FAIL"
    differs = direct.replace("0 of", "3 of")
    assert runner.assess("gpu", name, 0, differs + reference + final,
                         expect_reference=True).status == "FAIL"
    both = runner.assess("gpu", name, 0, direct + reference + final, expect_reference=True)
    assert both.status == "PASS"
    assert "0 of 608390 points differ" in both.summary and "99.9977%" in both.summary
    # The option reaches the checks themselves as ALC_REQUIRE_REFERENCES.
    source = (TESTS / "run_release_checks.py").read_text(encoding="utf-8")
    assert '{"ALC_REQUIRE_REFERENCES": "1"} if args.expect_reference' in source


def test_exit_status_is_non_zero_when_anything_was_skipped():
    passed = runner.Outcome("PASS", "")
    skipped = runner.Outcome("SKIP", "")
    failed = runner.Outcome("FAIL", "")
    assert runner.verdict([passed, passed]) == (0, "ALL PASSED")
    status, line = runner.verdict([passed, skipped])
    assert status == 1 and "NOT PASSED" in line and "1 check(s) with skipped" in line
    status, line = runner.verdict([passed, skipped], allow_skips=True)
    assert status == 0 and "--allow-skips" in line and "not a release run" in line
    assert runner.verdict([passed, failed], allow_skips=True)[0] == 1
    assert runner.verdict([])[0] == 1


def test_missing_environments_and_launchers_are_failures(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ALC_PUBLISHED_BASELINE_ZIP", raising=False)
    absent = str(tmp_path / "absent" / "python.exe")
    status = runner.main(["--venv", absent, "--tools", absent, "--qgis3", "", "--qgis4", absent,
                          "--skip-gpu", "--logs", str(tmp_path / "logs")])
    output = capsys.readouterr().out
    assert status == 1
    assert sum(line.startswith("FAIL  ") for line in output.splitlines()) == 4
    assert "set ALC_QGIS3_PYTHON" in output and "set ALC_QGIS4_PYTHON" in output
    assert "ALC_VENV_PYTHON" in output and "ALC_TOOLS_PYTHON" in output
    assert "NOT PASSED: 4 check(s) failed" in output


def test_the_self_test_reports_every_stand_in_as_not_passed(tmp_path, capsys):
    assert runner.self_test(tmp_path) == 0
    output = capsys.readouterr().out
    assert "SELF-TEST PASSED" in output and "WRONG" not in output
    assert output.count("as expected") == 6


def test_launchers_come_from_variables_or_the_standard_install_folder(tmp_path, monkeypatch):
    for variable in ("ALC_QGIS3_PYTHON", "ALC_QGIS4_PYTHON", "ALC_VENV_PYTHON",
                     "ALC_TOOLS_PYTHON"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.setenv("ProgramW6432", str(tmp_path))
    assert runner._qgis_launcher(3) == "" and runner._qgis_launcher(4) == ""
    assert runner._defaults()["qgis4"] == ""
    for folder, name in (("QGIS 3.40.2", "python-qgis-ltr.bat"),
                         ("QGIS 3.44.10", "python-qgis-ltr.bat"),
                         ("QGIS 3.9.1", "python-qgis.bat"), ("QGIS 4.2.2", "python-qgis.bat")):
        (tmp_path / folder / "bin").mkdir(parents=True)
        (tmp_path / folder / "bin" / name).write_text("", encoding="utf-8")
    newest = tmp_path / "QGIS 3.44.10" / "bin" / "python-qgis-ltr.bat"
    assert runner._qgis_launcher(3) == str(newest)
    assert runner._qgis_launcher(4) == str(tmp_path / "QGIS 4.2.2" / "bin" / "python-qgis.bat")
    monkeypatch.setenv("ALC_QGIS4_PYTHON", "D:/elsewhere/python-qgis.bat")
    assert runner._defaults()["qgis4"] == "D:/elsewhere/python-qgis.bat"


def test_no_path_of_one_computer_in_the_gate_files():
    names = ["run_release_checks.py", "validate_upload_zip.py", "published_baseline.py",
             "gpu_compare.py", "qgis_mls_gpu.py", "qgis_rail_gpu.py", "qgis_power_gpu.py",
             "qgis_setup_env_checks.py", "qgis_gpu_readiness_checks.py", "test_gpu_compare.py"]
    account = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+\w|/home/\w+/|/Users/\w+/")
    for path in [TESTS / name for name in names] + [ROOT / "build_zip.py"]:
        found = account.findall(path.read_text(encoding="utf-8"))
        assert found == [], f"{path.name} names a folder of one computer: {found}"


def test_every_qgis_check_script_is_run():
    scripts = runner.qgis_scripts()
    assert scripts[:len(runner.QGIS_SCRIPTS)] == list(runner.QGIS_SCRIPTS)
    assert len(scripts) == len(set(scripts))
    on_disk = {path.name for path in TESTS.glob("qgis_*_checks.py")}
    assert on_disk <= set(scripts)
    for script in runner.QGIS_SCRIPTS + runner.GPU_SCRIPTS + runner.TOOLS_TESTS:
        assert (TESTS / script).is_file(), script


# ---------------------------------------------------------------- scanners

def _package(tmp_path, files=("a.py", "sub/b.py")):
    root = tmp_path / "Aerial_LiDAR_Classifier"
    for name in files:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("VALUE = 1\n", encoding="utf-8")
    (root / "notes.md").write_text("text\n", encoding="utf-8")
    return root


def _stand_in(code):
    """A command that plays a scanner: ``python -c code`` (the scanner's own
    arguments follow and are ignored, or read by the code)."""
    return [sys.executable, "-c", code]


def _bandit_report(names, results=(), nosec=0):
    metrics = {"_totals": {"nosec": nosec}}
    metrics.update({name: {"nosec": nosec} for name in names})
    return json.dumps({"errors": [], "metrics": metrics, "results": list(results)})


def test_bandit_that_did_not_start_is_a_failure(tmp_path):
    root = _package(tmp_path)
    # Not installed: exit status 1 and nothing on stdout.
    ok, detail = validator.bandit_check(root, python=[sys.executable, "-S"])
    assert not ok and "SCANNER DID NOT RUN" in detail and "not installed" in detail
    ok, detail = validator.bandit_check(root, python=_stand_in("import sys; sys.exit(1)"))
    assert not ok and "SCANNER DID NOT RUN" in detail and "no report" in detail
    ok, detail = validator.bandit_check(root, python=_stand_in("print('{}')"))
    assert not ok and "SCANNER DID NOT RUN" in detail
    ok, detail = validator.bandit_check(root, python=_stand_in("import sys; sys.exit(2)"))
    assert not ok and "status 2" in detail
    ok, detail = validator.bandit_check(root, python=[str(tmp_path / "no_such_python")])
    assert not ok and "could not be started" in detail


def test_bandit_must_have_scanned_every_python_file(tmp_path):
    root = _package(tmp_path)
    both = ["Aerial_LiDAR_Classifier/a.py", "Aerial_LiDAR_Classifier/sub/b.py"]
    ok, detail = validator.bandit_check(
        root, python=_stand_in(f"print({_bandit_report(both[:1])!r})"))
    assert not ok and "SCAN INCOMPLETE" in detail
    assert "1 files scanned for 2 Python files" in detail
    ok, detail = validator.bandit_check(root, python=_stand_in(f"print({_bandit_report(both)!r})"))
    assert ok, detail
    assert "2 files scanned for 2 Python files in the ZIP, 0 findings" in detail
    finding = [{"test_id": "B105", "filename": both[0], "line_number": 1}]
    report = _bandit_report(both, results=finding)
    ok, detail = validator.bandit_check(
        root, python=_stand_in(f"import sys; print({report!r}); sys.exit(1)"))
    assert not ok and "1 findings" in detail and "DID NOT RUN" not in detail
    ok, detail = validator.bandit_check(
        root, python=_stand_in(f"print({_bandit_report(both, nosec=1)!r})"))
    assert not ok and "2 nosec" in detail
    # A scan of another folder with the same number of files is not this scan.
    other = ["elsewhere/a.py", "elsewhere/sub/b.py"]
    ok, detail = validator.bandit_check(root, python=_stand_in(f"print({_bandit_report(other)!r})"))
    assert not ok and "SCAN INCOMPLETE" in detail


def test_flake8_must_run_and_count_every_python_file(tmp_path):
    root = _package(tmp_path)
    ok, detail = validator.flake8_check(root, python=[sys.executable, "-S"])
    assert not ok and "SCANNER DID NOT RUN" in detail and "not installed" in detail
    ok, detail = validator.flake8_check(root, python=_stand_in("pass"))
    assert not ok and "SCANNER DID NOT RUN" in detail
    counted = "print('0.1        seconds elapsed'); print('{}          total files processed')"
    ok, detail = validator.flake8_check(root, python=_stand_in(counted.format(1)))
    assert not ok and "SCAN INCOMPLETE" in detail
    ok, detail = validator.flake8_check(root, python=_stand_in(counted.format(2)))
    assert ok and "2 files processed for 2 Python files" in detail
    error = ("print('Aerial_LiDAR_Classifier/a.py:1:13: E999 SyntaxError: invalid syntax'); "
             + counted.format(2) + "; import sys; sys.exit(1)")
    ok, detail = validator.flake8_check(root, python=_stand_in(error))
    assert not ok and "1 findings" in detail and "E999" in detail


def test_detect_secrets_must_run_and_read_the_folder(tmp_path):
    root = _package(tmp_path)
    ok, detail = validator.detect_secrets_check(root, python=[sys.executable, "-S"])
    assert not ok and "SCANNER DID NOT RUN" in detail and "not installed" in detail
    assert not (root / validator.CANARY_NAME).exists()
    # It ran, on nothing: an empty result is not a clean scan of the ZIP.
    empty = json.dumps({"results": {}, "plugins_used": [{"name": "PrivateKeyDetector"}]})
    ok, detail = validator.detect_secrets_check(root, python=_stand_in(f"print({empty!r})"))
    assert not ok and "SCAN INCOMPLETE" in detail and "marker file" in detail
    ok, detail = validator.detect_secrets_check(root, python=_stand_in("import sys; sys.exit(2)"))
    assert not ok and "SCANNER DID NOT RUN" in detail
    reads = ("import json, os, sys\n"
             "root = sys.argv[-1]\n"
             "found = {}\n"
             "for folder, _dirs, files in os.walk(root):\n"
             "    for name in files:\n"
             "        text = open(os.path.join(folder, name), encoding='utf-8').read()\n"
             "        if 'PRIVATE KEY' in text or 'hunter2' in text:\n"
             "            found[os.path.join(folder, name)] = [{'type': 'Secret'}]\n"
             "print(json.dumps({'results': found, 'plugins_used': [{'name': 'x'}]}))\n")
    ok, detail = validator.detect_secrets_check(root, python=_stand_in(reads))
    assert ok and "marker file found" in detail and "0 files flagged" in detail
    (root / "sub" / "settings.txt").write_text("password = hunter2\n", encoding="utf-8")
    ok, detail = validator.detect_secrets_check(root, python=_stand_in(reads))
    assert not ok and "1 files flagged" in detail and "settings.txt" in detail
    assert not (root / validator.CANARY_NAME).exists()


def test_the_validator_has_no_skip_for_a_scanner():
    source = (TESTS / "validate_upload_zip.py").read_text(encoding="utf-8")
    assert 'print("SKIP' not in source and "print('SKIP" not in source
    assert 'json.loads(scan.stdout or "{}")' not in source
    for name in ("bandit_check", "flake8_check", "detect_secrets_check"):
        assert f"*{name}(root)" in source, name


class _Done:
    def __init__(self, returncode, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def test_the_build_stops_when_a_scanner_did_not_scan_the_packed_files(monkeypatch):
    import subprocess
    files = build_zip.collect()
    python_files = [path for path in files if path.suffix == ".py"]
    assert len(python_files) > 50

    def answer(done):
        monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: done)

    # Bandit did not start: status 1, nothing written (not "no finding").
    answer(_Done(1))
    with pytest.raises(SystemExit) as stopped:
        build_zip.check_bandit(files)
    assert "did not complete a full source scan" in str(stopped.value)
    answer(_Done(1, stderr="python: No module named bandit"))
    with pytest.raises(SystemExit) as stopped:
        build_zip.check_bandit(files)
    assert "Bandit is required" in str(stopped.value)
    # A report without one of the packed files.
    answer(_Done(0, _bandit_report([str(path) for path in python_files[1:]])))
    with pytest.raises(SystemExit) as stopped:
        build_zip.check_bandit(files)
    assert "did not scan every Python file" in str(stopped.value)
    assert str(python_files[0].relative_to(build_zip.ROOT)) in str(stopped.value)
    answer(_Done(0, _bandit_report([str(path) for path in python_files])))
    build_zip.check_bandit(files)
    # Flake8: no count of files, then a count that is not the packed files.
    answer(_Done(0, ""))
    with pytest.raises(SystemExit) as stopped:
        build_zip.check_flake8_blockers(files)
    assert "failed to run" in str(stopped.value)
    answer(_Done(0, f"{len(python_files) - 1}        total files processed\n"))
    with pytest.raises(SystemExit) as stopped:
        build_zip.check_flake8_blockers(files)
    assert f"for {len(python_files)} Python" in str(stopped.value)
    answer(_Done(0, f"{len(python_files)}        total files processed\n"))
    build_zip.check_flake8_blockers(files)


# ---------------------------------------------------------------- published baseline

def test_the_published_1_3_5_zip_is_the_baseline_identity():
    identity = published_baseline.PUBLISHED["1.3.5"]
    assert identity["sha256"] == ("14a857570444b5d8d5a16719ba9cd73a"  # pragma: allowlist secret
                                  "2eca758c8915d24fcd9e96673fb6996e")  # pragma: allowlist secret
    assert identity["entries"] == 121
    assert set(identity["differs_from_tag"]) == {"gui/main_panel.py", "README.md", "CHANGELOG.md"}
    assert published_baseline.BASELINE_VERSION == "1.3.5"


def _plugin_zip(path, version="1.3.5", extra=b""):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("Aerial_LiDAR_Classifier/metadata.txt",
                         f"[general]\nname=LiDAR AI Classifier\nversion={version}\n")
        archive.writestr("Aerial_LiDAR_Classifier/__init__.py", b"VALUE = 1\n" + extra)
    return path


def test_a_local_copy_is_verified_before_an_upgrade_check_uses_it(tmp_path, monkeypatch):
    built_from_tag = _plugin_zip(tmp_path / "from_tag.zip")
    with pytest.raises(published_baseline.BaselineError) as refused:
        published_baseline.verified_zip(built_from_tag)
    assert "is not the ZIP published for 1.3.5" in str(refused.value)
    assert "gui/main_panel.py" in str(refused.value)
    with pytest.raises(published_baseline.BaselineError) as refused:
        published_baseline.verified_zip(tmp_path / "absent.zip")
    assert "not found" in str(refused.value)
    with pytest.raises(published_baseline.BaselineError):
        published_baseline.extract(built_from_tag, tmp_path / "plugins")
    assert not (tmp_path / "plugins").exists()
    monkeypatch.delenv(published_baseline.ENVIRONMENT_VARIABLE, raising=False)
    with pytest.raises(published_baseline.BaselineError) as refused:
        published_baseline.baseline_zip()
    assert published_baseline.ENVIRONMENT_VARIABLE in str(refused.value)
    assert published_baseline.main([str(built_from_tag)]) == 1

    # With the identity of a stand-in ZIP: the same checks accept the exact
    # file and refuse a copy that differs by one byte or by its content.
    published = _plugin_zip(tmp_path / "published.zip")
    identity = {"sha256": published_baseline.sha256_of(published), "entries": 2,
                "differs_from_tag": ("gui/main_panel.py",)}
    monkeypatch.setitem(published_baseline.PUBLISHED, "1.3.5", identity)
    assert published_baseline.verified_zip(published) == published
    monkeypatch.setenv(published_baseline.ENVIRONMENT_VARIABLE, str(published))
    assert published_baseline.baseline_zip() == published
    with pytest.raises(published_baseline.BaselineError):
        published_baseline.verified_zip(_plugin_zip(tmp_path / "changed.zip", extra=b"# edit\n"))
    monkeypatch.setitem(identity, "entries", 3)
    with pytest.raises(published_baseline.BaselineError) as refused:
        published_baseline.verified_zip(published)
    assert "2 entries" in str(refused.value)
    monkeypatch.setitem(identity, "entries", 2)
    folder = published_baseline.extract(published, tmp_path / "profile" / "plugins")
    assert (folder / "metadata.txt").is_file() and folder.name == "Aerial_LiDAR_Classifier"
    with pytest.raises(published_baseline.BaselineError):
        published_baseline.extract(published, tmp_path / "profile" / "plugins")   # not empty
    other = _plugin_zip(tmp_path / "other_version.zip", version="1.3.4")
    monkeypatch.setitem(identity, "sha256", published_baseline.sha256_of(other))
    with pytest.raises(published_baseline.BaselineError) as refused:
        published_baseline.verified_zip(other)
    assert "version=1.3.5" in str(refused.value)


def test_the_runner_reports_its_own_stand_ins_through_the_command_line(tmp_path):
    import subprocess
    done = subprocess.run([sys.executable, str(TESTS / "run_release_checks.py"), "--self-test",
                           "--logs", str(tmp_path)], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "SELF-TEST PASSED" in done.stdout


def test_the_runner_verifies_the_baseline_it_is_given(tmp_path, capsys):
    absent = str(tmp_path / "absent" / "python.exe")
    wrong = _plugin_zip(tmp_path / "from_tag.zip")
    status = runner.main(["--venv", absent, "--tools", absent, "--qgis3", "", "--qgis4", "",
                          "--skip-gpu", "--logs", str(tmp_path / "logs"),
                          "--published-baseline", str(wrong)])
    output = capsys.readouterr().out
    assert status == 1
    assert "FAIL  published baseline 1.3.5" in output
    assert "is not the ZIP published for 1.3.5" in output


# ---------------------------------------------------------------- real skips

def test_smoke_tests_without_their_weights_are_real_skips(monkeypatch):
    for variable in ("ALC_MLS_WEIGHTS", "ALC_RAIL_WEIGHTS", "ALC_RAIL_VALIDATION"):
        monkeypatch.delenv(variable, raising=False)
    import test_classifier_core_smoke as core_smoke
    import test_litept_backend as airborne
    import test_litept_mls_backend as mobile
    import test_litept_rail_backend as railway
    monkeypatch.setattr(core_smoke, "_find_weights", lambda: None)
    monkeypatch.setattr(airborne, "_ready", lambda: (False, "weights not found"))
    monkeypatch.setattr(mobile, "_released_weights", lambda: None)
    monkeypatch.setattr(railway, "_released_weights", lambda: None)
    for function in (core_smoke.test_flat_cloud_gets_real_predictions_on_cpu,
                     core_smoke.test_cuda_and_cpu_agree_when_cuda_is_available,
                     airborne.test_backend_predicts_synthetic_cloud,
                     airborne.test_compile_spconv_kernels_runs_the_inference_path,
                     airborne.test_a_gtx10_capability_runs_the_kernels_of_its_generation,
                     airborne.test_a_gpu_older_than_every_compiled_capability_gets_a_clear_refusal,
                     mobile.test_mls_real_cuda_model,
                     mobile.test_mls_matches_reference_predictions,
                     railway.test_rail_real_cuda_model,
                     railway.test_rail_matches_reference_predictions):
        with pytest.raises(pytest.skip.Exception):
            function()


def test_no_test_prints_a_skip_and_returns():
    printed = re.compile(r"print\([^\n]*\bSKIP[^\n]*\)\s*\n\s*return\b")
    for path in sorted(TESTS.glob("test_*.py")):
        if path.name == Path(__file__).name:
            continue
        found = printed.findall(path.read_text(encoding="utf-8"))
        assert found == [], f"{path.name} prints a skip and returns (counted as passed): {found}"
