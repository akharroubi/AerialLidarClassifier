"""Run every automated release check and print one summary table.

    python tests/run_release_checks.py [--skip-gpu] [--expect-reference]
                                       [--allow-skips] [--qgis3 BAT] [--qgis4 BAT]

1. pytest suite (unit + backend tests, real CUDA inference when available)
   with the plugin's own environment (torch, spconv, laspy).
2. The unit tests of the tools with the Python of the tools environment,
   and the file lock checks (two real processes, no QGIS).
3. The QGIS integration scripts (qgis_*_checks.py) under QGIS 3 and QGIS 4,
   with real Qt, Processing, LAS/LAZ readers and Untwine: those listed in
   QGIS_SCRIPTS, then any other tests/qgis_*_checks.py file, so that a new
   script is never left out of a release run.
4. Unless --skip-gpu: the real GPU end-to-end checks (qgis_mls_gpu.py,
   qgis_rail_gpu.py, qgis_power_gpu.py) under each QGIS.

5. On Windows, the application errors that Windows recorded during the run
   for Python, QGIS or a program of the tools: a process that crashed while
   it ended, after its tests said OK and with exit status 0, leaves no other
   trace. Any such record fails the run. Run nothing else with QGIS or the
   plugin's Python at the same time: their crashes count too.

What counts as passed. A suite is PASS only when its process ended with
status 0, it executed at least the number of tests listed for it in
MIN_EXECUTED (and at least one), and none of its tests was skipped. A
suite that ran no test at all ("NO TESTS RAN", a name filter that matches
nothing) is FAIL. A suite with a skipped test, or a GPU check that printed
SKIPPED, is SKIP: not passed, and the runner then exits with status 1.
The skips listed in ALLOWED_SKIPS are the only exception (tests that run
in another suite of this same run). --allow-skips is for development on a
computer without the GPU, the weights or the reference data: skips are
then shown but do not fail the run. The table shows the executed and
skipped counts of every suite.

--expect-reference is for the release run: the GPU checks get
ALC_REQUIRE_REFERENCES=1 (they then fail instead of skipping when the
weights, the cloud or the reference labels are missing), and each must
print its "REFERENCE" result line and its "DIRECT" line with 0 differing
points.

--published-baseline ZIP (or ALC_PUBLISHED_BASELINE_ZIP) verifies a local
copy of the ZIP that plugins.qgis.org served for the previous release
(tests/published_baseline.py: SHA-256 and entry count) before an upgrade
check uses it. Existing users upgrade from that ZIP, which is not the tree
of the git tag.

The checks of the Forest inventory tool (qgis_forest_checks.py) install the
forest engine from the folder named by ALC_FOREST_ASSETS: the package
written by build_forest_engine.py and the two files of the tree model.
Without it they are skipped, which is not passed.

The checks of the Wood and leaf separation tool (qgis_woodleaf_checks.py)
install the wood and leaf model from the folder named by ALC_WOODLEAF_ASSETS,
which holds its weights file (core/woodleaf_config.py names it). Without it
the checks that run the model are skipped, which is not passed.

The checks of the Tree segmentation tool (qgis_treeseg_checks.py) install
the tree model from the folder named by ALC_TREESEG_ASSETS (its weights
file, core/treeseg_config.py names it) and run it on the real forest plot
of the folder named by ALC_TREESEG_PLOT (coord.npy and instance.npy).
Without them the checks that run the model are skipped, which is not
passed.

Paths: the options, or the environment variables ALC_VENV_PYTHON,
ALC_TOOLS_PYTHON, ALC_QGIS3_PYTHON and ALC_QGIS4_PYTHON. Without them the
plugin's environments are looked up in the per-user folder of the plugin
and the QGIS launchers in the standard install folder ("QGIS 3.x" and
"QGIS 4.x" under Program Files, newest first). A QGIS whose launcher is
not found is reported as FAIL with the variable to set, never as passed.
Exit status is non-zero if anything failed or was skipped.

    python tests/run_release_checks.py --self-test

checks the rules above on three small stand-in suites (no test, one skip,
a scanner that is not installed) and exits 0 when each is reported as not
passed.
"""
import argparse
import os
import re
import subprocess  # nosec B404 - developer tool, not shipped in the plugin ZIP
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

TESTS = Path(__file__).resolve().parent
QGIS_SCRIPTS = ("qgis_release_checks.py", "qgis_mls_checks.py", "qgis_rail_checks.py",
                "qgis_gpu_readiness_checks.py", "qgis_pointcloud_view_checks.py",
                "qgis_numpy_host_checks.py", "qgis_review_fix_checks.py",
                "qgis_setup_env_checks.py", "qgis_dock_state_checks.py",
                "qgis_dock_lifecycle_checks.py", "qgis_ground_checks.py",
                "qgis_download_resume_checks.py",
                # 1.3.5 tools (writes its own test scene)
                "qgis_tools_checks.py",
                # Building footprints on a set of tiles (1.4.0)
                "qgis_footprints_mosaic_checks.py",
                "qgis_tool_panel_message_checks.py",
                # licence of the members' models, against a stand-in service on this computer
                "qgis_licence_checks.py",
                # the licence file shared by two real processes
                "qgis_licence_process_checks.py",
                # the GPU allocator choice taken when a run is created
                "qgis_allocator_snapshot_checks.py",
                # licence requests stopped when QGIS quits; panels under the QGIS themes; messages that wrap
                "qgis_licence_cancel_checks.py",
                "qgis_theme_contrast_checks.py",
                "qgis_message_wrap_checks.py",
                # CRS of a file promoted to LAS 1.4
                "qgis_promotion_crs_checks.py",
                # Building footprints: reruns, cut files, units
                "qgis_footprints_rerun_checks.py",
                "qgis_footprints_units_checks.py")
GPU_SCRIPTS = ("qgis_mls_gpu.py", "qgis_rail_gpu.py", "qgis_power_gpu.py", "qgis_batch_gpu.py")
# Unit tests of the tools, which need the packages of the tools' environment
# (shapely, geopandas, numba): run with its Python, pytest taken from the
# plugin's environment (appended last, so the tools' own packages win).
TOOLS_TESTS = ("test_polygon_classify.py", "test_footprints_mosaic.py",
               "test_footprints_synthetic.py", "test_tools_safety.py",
               "test_profile_sections.py", "test_powerline.py", "test_powerline_review.py",
               "test_awkward_headers.py")

# Fewest tests each suite must have executed (run and not skipped) to count
# as passed: the numbers of release 1.8.1. Tests are added, not removed, so a
# lower number means that part of the suite did not run (a module that was
# not collected, a filter, a class-level skip). Raise a number when its suite
# grows; a suite that is not listed must still execute at least one test.
MIN_EXECUTED = {
    "pytest": 614,
    "tools tests": 487,
    "qgis_release_checks.py": 27,
    "qgis_mls_checks.py": 15,
    "qgis_rail_checks.py": 21,
    "qgis_gpu_readiness_checks.py": 26,
    "qgis_pointcloud_view_checks.py": 11,
    "qgis_numpy_host_checks.py": 17,
    "qgis_review_fix_checks.py": 23,
    "qgis_setup_env_checks.py": 57,
    "qgis_dock_state_checks.py": 29,
    "qgis_dock_lifecycle_checks.py": 35,
    "qgis_ground_checks.py": 10,
    "qgis_download_resume_checks.py": 13,
    "qgis_tools_checks.py": 48,
    "qgis_footprints_mosaic_checks.py": 13,
    "qgis_tool_panel_message_checks.py": 18,
    "qgis_licence_checks.py": 74,
    "qgis_licence_process_checks.py": 7,
    "qgis_allocator_snapshot_checks.py": 9,
    "qgis_licence_cancel_checks.py": 15,
    "qgis_theme_contrast_checks.py": 4,
    "qgis_message_wrap_checks.py": 11,
    "file lock checks": 7,
    "qgis_promotion_crs_checks.py": 12,
    "qgis_footprints_rerun_checks.py": 14,
    "qgis_footprints_units_checks.py": 8,
    "qgis_forest_checks.py": 43,
    "qgis_woodleaf_checks.py": 16,
    "qgis_profiles_checks.py": 29,
    "qgis_treeseg_checks.py": 25,
    "qgis_powerline_checks.py": 86,
}

# The figures of the GPU checks with --expect-reference: (points that
# differ from the reference, points), the same in 1.4.0, 1.4.1, 1.4.2 and
# 1.5.0. Their own tolerance is for development; a release run wants these.
REFERENCE_COUNTS = {
    "qgis_mls_gpu.py": (615, 80031),
    "qgis_rail_gpu.py": (6, 267004),
    "qgis_power_gpu.py": (14, 608390),
    "qgis_batch_gpu.py": (615, 80031),          # (1.8.0: the sample of qgis_mls_gpu.py)
}

# Skips that do not make a suite "not passed": text found in the line that
# reports the skip. Only tests that another suite of the same run executes.
ALLOWED_SKIPS = {
    # The tools' unit tests need the tools environment: skipped by the
    # plugin environment's pytest, executed by "tools tests" (no skip allowed there).
    "pytest": TOOLS_TESTS,
}

PLUGIN_FOLDER = Path.home() / ".qgis_aerial_lidar_classifier"


def qgis_scripts():
    """QGIS_SCRIPTS, then every other qgis_*_checks.py of the tests folder."""
    listed = list(QGIS_SCRIPTS)
    return listed + sorted(path.name for path in TESTS.glob("qgis_*_checks.py")
                           if path.name not in listed)


def _environment_python(prefix):
    """Python of the newest ``venv_py3.X`` / ``tools_py3.X`` in the plugin's folder."""
    scripts = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    found = sorted(PLUGIN_FOLDER.glob(prefix + "_py3.*"),
                   key=lambda path: [int(part) for part in re.findall(r"\d+", path.name)])
    for folder in reversed(found):
        if (folder / scripts).is_file():
            return str(folder / scripts)
    return str(PLUGIN_FOLDER / (prefix + "_py3.12") / scripts)


def _qgis_launcher(major):
    """The python-qgis launcher of the newest QGIS ``major`` in the standard
    Windows install folder; "" when none is found (set the variable then)."""
    found = []
    for root in {os.environ.get("ProgramFiles", ""), os.environ.get("ProgramW6432", "")}:
        if not root:
            continue
        for folder in Path(root).glob(f"QGIS {major}.*"):
            for name in ("python-qgis-ltr.bat", "python-qgis.bat"):
                if (folder / "bin" / name).is_file():
                    version = [int(part) for part in re.findall(r"\d+", folder.name)]
                    found.append((version, str(folder / "bin" / name)))
                    break
    return max(found)[1] if found else ""


def _defaults():
    return {
        "venv": os.environ.get("ALC_VENV_PYTHON") or _environment_python("venv"),
        "tools": os.environ.get("ALC_TOOLS_PYTHON") or _environment_python("tools"),
        "qgis3": os.environ.get("ALC_QGIS3_PYTHON") or _qgis_launcher(3),
        "qgis4": os.environ.get("ALC_QGIS4_PYTHON") or _qgis_launcher(4),
    }


class Outcome:
    """Result of one suite: PASS, FAIL or SKIP (not passed), with its counts."""

    def __init__(self, status, summary, executed=None, skipped=0):
        self.status = status
        self.summary = summary
        self.executed = executed
        self.skipped = skipped

    @property
    def counts(self):
        if self.executed is None:
            return ""
        return f"{self.executed} run, {self.skipped} skipped"


def _unittest_counts(text):
    """(ran, skipped, lines that report a skip) of a unittest log; ran is
    None when the log has no "Ran N tests" line."""
    ran = list(re.finditer(r"^Ran (\d+) tests? in .*$", text, re.MULTILINE))
    if not ran:
        return None, 0, []
    # The result line is the first line with text after "Ran N tests" (what
    # the tests printed themselves may follow it in the log).
    after = [line for line in text[ran[-1].end():].splitlines() if line.strip()]
    declared = re.search(r"skipped=(\d+)", after[0]) if after else None
    lines = [line.strip() for line in text.splitlines() if re.search(r"\.\.\. skipped\b", line)]
    skipped = max(int(declared.group(1)) if declared else 0, len(lines))
    return int(ran[-1].group(1)), skipped, lines


def _pytest_counts(text):
    """(passed, skipped, lines that report a skip) of a pytest -rs log;
    passed is None when the log has no result line."""
    summary = ""
    for line in reversed(text.splitlines()):
        if re.search(r"\b\d+ (passed|failed|skipped|error|errors)\b", line) \
                or "no tests ran" in line:
            summary = line
            break
    if not summary:
        return None, 0, []

    def count(word):
        match = re.search(r"(\d+) " + word + r"\b", summary)
        return int(match.group(1)) if match else 0

    lines = [line.strip() for line in text.splitlines() if line.startswith("SKIPPED [")]
    return count("passed"), count("skipped"), lines


def _unlisted_skips(name, skipped, lines):
    """How many of the ``skipped`` tests are not covered by ALLOWED_SKIPS."""
    allowed = ALLOWED_SKIPS.get(name, ())
    covered = 0
    for line in lines:
        if any(text in line for text in allowed):
            number = re.match(r"SKIPPED \[(\d+)\]", line)
            covered += int(number.group(1)) if number else 1
    return max(skipped - covered, 0)


def assess(kind, name, code, text, allow_skips=False, expect_reference=False):
    """Decide PASS / FAIL / SKIP for the log ``text`` of one suite.

    ``kind`` is "pytest", "unittest" or "gpu"; ``name`` is the key of the
    suite in MIN_EXECUTED and ALLOWED_SKIPS; ``code`` its exit status.
    """
    # A crash the interpreter reported (faulthandler), even after the tests
    # said OK and even when the launcher returned 0: the process did not end
    # cleanly, and that is not a pass.
    fatal = re.search(r"^(?:Windows fatal exception|Fatal Python error):.*$", text, re.MULTILINE)
    if fatal:
        return Outcome("FAIL", f"the process crashed (exit status {code}): "
                               f"{fatal.group(0).strip()[:120]}")
    if kind == "gpu":
        result = next((line.strip() for line in reversed(text.splitlines())
                       if line.startswith(("PASS real", "SKIPPED"))), "")
        if code != 0:
            last = next((line.strip() for line in reversed(text.splitlines()) if line.strip()), "")
            return Outcome("FAIL", f"exit status {code}: {last[:160]}")
        if result.startswith("SKIPPED"):
            return Outcome("SKIP", result)
        if not result:
            return Outcome("FAIL", "exit status 0 without a PASS line: the check did not finish")
        if expect_reference:
            direct = re.search(r"^DIRECT .*?: (\d+) of (\d+) points differ", text, re.MULTILINE)
            reference = re.search(r"^REFERENCE .*$", text, re.MULTILINE)
            if direct is None or int(direct.group(1)) != 0 or int(direct.group(2)) == 0:
                return Outcome("FAIL", "no DIRECT line with 0 differing points "
                                       "(--expect-reference)")
            if reference is None:
                return Outcome("FAIL", "the reference comparison did not run "
                                       "(--expect-reference)")
            # The release fixtures give these figures to the point: another
            # figure means the classifier changed, whatever the tolerance.
            expected = REFERENCE_COUNTS.get(name)
            found = re.search(r": (\d+) of (\d+) points differ", reference.group(0))
            if expected is not None and (
                    found is None or (int(found.group(1)), int(found.group(2))) != expected
                    or int(direct.group(2)) != expected[1]):
                return Outcome("FAIL", f"the reference figures changed: {reference.group(0)[:100]}"
                                       f" (expected {expected[0]} of {expected[1]})")
            return Outcome("PASS", f"{direct.group(0).strip()}; {reference.group(0).strip()}")
        return Outcome("PASS", result)

    if kind == "pytest":
        executed, skipped, lines = _pytest_counts(text)
        ran = None if executed is None else executed + skipped
    else:
        ran, skipped, lines = _unittest_counts(text)
        # A skip decided for a whole class is counted as skipped, not as run.
        executed = None if ran is None else max(ran - skipped, 0)
    last = next((line.strip() for line in reversed(text.splitlines()) if line.strip()), "")
    if executed is None:
        return Outcome("FAIL", f"exit status {code}, no test result in the output: {last[:140]}")
    if executed == 0:
        return Outcome("FAIL", f"NO TEST RAN (exit status {code}, {skipped} skipped): "
                               f"{last[:120]}", executed, skipped)
    if code != 0:
        failed = next((line.strip() for line in reversed(text.splitlines())
                       if line.startswith("FAILED") or " failed" in line or " error" in line), "")
        return Outcome("FAIL", failed or f"exit status {code}", executed, skipped)
    # Exit status 0 is not enough: a launcher can lose the status of the
    # process it started. The test framework must also say it passed.
    if kind == "pytest":
        summary = next((line for line in reversed(text.splitlines())
                        if re.search(r"\b\d+ (passed|failed|skipped|errors?)\b", line)), "")
        if re.search(r"\b[1-9]\d* (failed|errors?)\b", summary):
            return Outcome("FAIL", f"exit status 0 but {summary.strip()}", executed, skipped)
    else:
        ran = list(re.finditer(r"^Ran \d+ tests? in .*$", text, re.MULTILINE))
        after = [line.strip() for line in text[ran[-1].end():].splitlines() if line.strip()]
        if not after or not re.fullmatch(r"OK(?: \(.*\))?", after[0]):
            return Outcome("FAIL", "exit status 0 but no OK after the test result: "
                                   f"{(after[0] if after else '')[:100]}", executed, skipped)
    minimum = MIN_EXECUTED.get(name, 1)
    unlisted = _unlisted_skips(name, skipped, lines)
    # In development (--allow-skips) a skipped test still shows that its part
    # of the suite was collected; in a release run only executed tests count.
    counted = executed + (unlisted if allow_skips else 0)
    if counted < minimum:
        return Outcome("FAIL", f"only {executed} tests executed, at least {minimum} expected "
                               f"for this suite ({skipped} skipped)", executed, skipped)
    if unlisted:
        reasons = "; ".join(line for line in lines
                            if not any(t in line for t in ALLOWED_SKIPS.get(name, ())))[:200]
        return Outcome("SKIP", f"{unlisted} test(s) skipped, not passed: {reasons}",
                       executed, skipped)
    note = f", {skipped} skipped here and executed by another suite" if skipped else ""
    return Outcome("PASS", f"{executed} tests executed (at least {minimum} expected){note}",
                   executed, skipped)


def verdict(outcomes, allow_skips=False):
    """(exit status, closing line) for the outcomes of a run: anything
    failed, or anything skipped without --allow-skips, is status 1."""
    failed = sum(outcome.status == "FAIL" for outcome in outcomes)
    skipped = sum(outcome.status == "SKIP" for outcome in outcomes)
    if not outcomes:
        return 1, "NOT PASSED: no check ran"
    if failed or (skipped and not allow_skips):
        return 1, (f"NOT PASSED: {failed} check(s) failed, {skipped} check(s) with skipped "
                   "tests or that did not run (SKIP)")
    if allow_skips:
        return 0, (f"NOTHING FAILED, {skipped} CHECK(S) WITH SKIPS ACCEPTED (--allow-skips): "
                   "not a release run.")
    return 0, "ALL PASSED"


def run(label, kind, name, command, log_dir, options=None, extra_env=None):
    """Run one suite, write its log and return (Outcome, elapsed text, log path)."""
    options = options or {}
    log = Path(log_dir) / (label.replace(" ", "_").replace("/", "_") + ".log")
    start = time.monotonic()
    with log.open("w", encoding="utf-8", errors="replace") as stream:
        if command[0].lower().endswith(".bat"):
            # OSGeo4W launchers are batch files: run them through cmd.exe.
            command = ["cmd", "/c", *command]
        # The suites must not see a licence of this computer's own QGIS (a members'
        # classifier would then be unlocked): they get a licence file that does not exist.
        env = dict(os.environ)
        env.setdefault("ALC_LICENCE_STATE", str(Path(log_dir) / "no_licence" / "licence.json"))
        # A crash of the process (also after the tests said OK, also with
        # exit code 0) is written into the log, where assess() sees it.
        env["PYTHONFAULTHANDLER"] = "1"
        env.update(extra_env or {})
        try:
            code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,  # nosec B603
                                  cwd=str(TESTS.parent), check=False, env=env).returncode
        except OSError as exc:
            stream.write(f"could not be started: {exc}\n")
            code = 127
    text = log.read_text(encoding="utf-8", errors="replace")
    outcome = assess(kind, name, code, text, allow_skips=options.get("allow_skips", False),
                     expect_reference=options.get("expect_reference", False))
    elapsed = f"{time.monotonic() - start:6.1f}s"
    # Said at once, not only in the table at the end: a failure is known
    # while the following suites still run.
    print(f"{outcome.status}  {label:45} {elapsed:>8}  {outcome.summary}", flush=True)
    return outcome, elapsed, log


# Programs a release run starts: a crash of one of them is a failed run.
CRASH_PROGRAMS = re.compile(r"^(?:python[\w.]*|qgis[\w.-]*|roofer|untwine|pdal)\.exe$",
                            re.IGNORECASE)


def _epoch(stamp):
    """Seconds since 1970 of an event time ("2026-01-31T10:20:30.1234567Z")."""
    return datetime.strptime(stamp[:19], "%Y-%m-%dT%H:%M:%S").replace(
        tzinfo=timezone.utc).timestamp()


def crash_events(xml):
    """[(time, program, module, path)] of the application errors in the XML
    that "wevtutil qe Application /f:xml" prints, for the programs of
    CRASH_PROGRAMS. The time is in seconds since 1970."""
    events = []
    for block in re.findall(r"<Event[ >].*?</Event>", xml, re.DOTALL):
        when = re.search(r"TimeCreated SystemTime=['\"]([^'\"]+)['\"]", block)
        data = [value.strip() for value in
                re.findall(r"<Data[^>]*?(?:/>|>(.*?)</Data>)", block, re.DOTALL)]
        if when is None or len(data) < 4 or not CRASH_PROGRAMS.match(data[0]):
            continue
        events.append((_epoch(when.group(1)), data[0], data[3],
                       data[10] if len(data) > 10 else ""))
    return events


def recorded_crashes(since):
    """The application errors Windows recorded since ``since`` (seconds since
    1970), as crash_events gives them; a text when the event log cannot be
    read; None on another system."""
    if os.name != "nt":
        return None
    stamp = datetime.fromtimestamp(since, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    query = ("*[System[Provider[@Name='Application Error'] and (EventID=1000) and "
             f"TimeCreated[@SystemTime>='{stamp}']]]")
    tool = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "wevtutil.exe"
    try:
        command = [str(tool), "qe", "Application", f"/q:{query}", "/f:xml", "/e:Events"]
        done = subprocess.run(command, capture_output=True, timeout=120,  # nosec B603
                              check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"{type(exc).__name__}: {exc}"
    if done.returncode != 0:
        said = (done.stderr or done.stdout).decode("utf-8", "replace").strip()
        return f"wevtutil ended with status {done.returncode}: {said[:160]}"
    return crash_events(done.stdout.decode("utf-8", "replace"))


def crash_outcome(found, windows):
    """Outcome of the check of the Windows event log. ``found`` is what
    recorded_crashes returned, ``windows`` the [(label, start, end)] of the
    suites of the run (seconds since 1970)."""
    if isinstance(found, str):
        return Outcome("FAIL", f"the Windows event log could not be read: {found}")
    if not found:
        return Outcome("PASS", "Windows recorded no crash of Python, QGIS or a tool program "
                               "during the run")
    said = []
    for when, program, module, _path in found:
        # Windows writes the record a moment after the process ended.
        ended = [(when - end, label) for label, _start, end in windows if 0 <= when - end <= 5]
        during = [label for label, start, end in windows if start <= when <= end]
        where = (f"at the end of {min(ended)[1]}" if ended
                 else f"during {during[-1]}" if during else "outside the suites")
        clock = time.strftime("%H:%M:%S", time.localtime(when))
        said.append(f"{clock} {program} in {module} {where}")
    return Outcome("FAIL", f"{len(found)} crash(es) recorded by Windows: " + "; ".join(said[:8])
                   + ("; ..." if len(said) > 8 else ""))


def _pytest_arguments(files):
    # -rs lists every skipped test with its reason: the rule on skips reads them.
    return [*[str(path) for path in files], "-q", "-rs", "--rootdir", str(TESTS),
            "--confcutdir", str(TESTS), "-p", "no:cacheprovider"]


def self_test(log_dir):
    """The rules on stand-in suites: each must be reported as not passed."""
    sys.path.insert(0, str(TESTS))
    import validate_upload_zip as validator

    none_ran = ("import unittest\n"
                "class Checks(unittest.TestCase):\n"
                "    def test_one(self):\n"
                "        pass\n"
                "unittest.main(argv=['suite', '-k', 'a_filter_that_matches_nothing'], "
                "verbosity=2)\n")
    one_skip = ("import unittest\n"
                "class Checks(unittest.TestCase):\n"
                "    def test_one(self):\n"
                "        self.skipTest('missing runtime fixture')\n"
                "    def test_two(self):\n"
                "        pass\n"
                "unittest.main(verbosity=2)\n")
    gpu_skip = "print('SKIPPED: the weights are not on this computer')\n"
    expected = []
    for label, kind, code in (("self-test no test ran", "unittest", none_ran),
                              ("self-test one skipped test", "unittest", one_skip),
                              ("self-test skipped GPU check", "gpu", gpu_skip)):
        outcome, _elapsed, _log = run(label, kind, label, [sys.executable, "-c", code], log_dir)
        expected.append((label, outcome.status, outcome.status in ("FAIL", "SKIP")))
    # A scanner that is not installed: Python started without its site-packages.
    scratch = Path(log_dir) / "self_test_package"
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    for label, function in (("Bandit", validator.bandit_check), ("Flake8", validator.flake8_check),
                            ("detect-secrets", validator.detect_secrets_check)):
        ok, detail = function(scratch, python=[sys.executable, "-S"])
        print(f"{'PASS' if ok else 'FAIL'}  self-test {label} not installed: {detail}")
        expected.append((f"self-test {label} not installed", "PASS" if ok else "FAIL",
                         not ok and "DID NOT RUN" in detail))
    wrong = [label for label, _status, as_expected in expected if not as_expected]
    print()
    for label, status, as_expected in expected:
        print(f"{label:45} reported {status:5} {'as expected' if as_expected else 'WRONG'}")
    print("SELF-TEST PASSED: every stand-in was reported as not passed" if not wrong
          else f"SELF-TEST FAILED: reported as passed: {wrong}")
    return 1 if wrong else 0


def main(argv=None):
    defaults = _defaults()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--venv", default=defaults["venv"],
                        help="Python of the plugin's environment (ALC_VENV_PYTHON)")
    parser.add_argument("--qgis3", default=defaults["qgis3"],
                        help="python-qgis launcher of QGIS 3 (ALC_QGIS3_PYTHON)")
    parser.add_argument("--qgis4", default=defaults["qgis4"],
                        help="python-qgis launcher of QGIS 4 (ALC_QGIS4_PYTHON)")
    parser.add_argument("--tools", default=defaults["tools"],
                        help="Python of the tools environment (ALC_TOOLS_PYTHON)")
    parser.add_argument("--skip-gpu", action="store_true",
                        help="leave out the real CUDA end-to-end QGIS runs (not a release run)")
    parser.add_argument("--expect-reference", action="store_true",
                        help="release run: the GPU checks must compare with their reference "
                             "labels and with direct inference; missing data fails")
    parser.add_argument("--allow-skips", action="store_true",
                        help="development: skipped tests and skipped GPU checks are shown "
                             "but do not fail the run")
    parser.add_argument("--published-baseline", metavar="ZIP",
                        default=os.environ.get("ALC_PUBLISHED_BASELINE_ZIP", ""),
                        help="local copy of the previous release's published ZIP, verified "
                             "by its SHA-256 (ALC_PUBLISHED_BASELINE_ZIP)")
    parser.add_argument("--logs", default=str(TESTS.parent.parent / "test_logs"))
    parser.add_argument("--fail-fast", action="store_true",
                        help="stop at the first suite that is not passed")
    parser.add_argument("--self-test", action="store_true",
                        help="check the rules of this runner on stand-in suites and exit")
    args = parser.parse_args(argv)
    log_dir = Path(args.logs)
    log_dir.mkdir(parents=True, exist_ok=True)
    if args.self_test:
        return self_test(log_dir)
    options = {"allow_skips": args.allow_skips, "expect_reference": args.expect_reference}

    rows = []
    windows = []
    run_started = time.time()

    def add(label, kind, name, command, extra_env=None):
        started = time.time()
        outcome, elapsed, _log = run(label, kind, name, command, log_dir, options, extra_env)
        windows.append((label, started, time.time()))
        rows.append((label, outcome, elapsed))
        return outcome.status == "PASS" or (outcome.status == "SKIP" and args.allow_skips)

    def missing(label, reason):
        print(f"FAIL  {label:45} {'':>8}  {reason}", flush=True)
        rows.append((label, Outcome("FAIL", reason), ""))
        return False

    stopped = False
    if args.published_baseline:
        sys.path.insert(0, str(TESTS))
        import published_baseline
        label = f"published baseline {published_baseline.BASELINE_VERSION}"
        try:
            path = published_baseline.verified_zip(args.published_baseline)
            identity = published_baseline.PUBLISHED[published_baseline.BASELINE_VERSION]
            summary = (f"{path.name}: SHA-256 {identity['sha256']}, "
                       f"{identity['entries']} entries")
            print(f"PASS  {label:45} {'':>8}  {summary}", flush=True)
            rows.append((label, Outcome("PASS", summary), ""))
        except published_baseline.BaselineError as exc:
            missing(label, str(exc))
    elif args.expect_reference:
        # A release run checks the upgrade from what users have: the
        # published ZIP of the previous release, identified by its SHA-256.
        missing("published baseline", "required for a release run (--expect-reference): "
                "give --published-baseline or ALC_PUBLISHED_BASELINE_ZIP")
    if Path(args.venv).is_file():
        passed = add("pytest", "pytest", "pytest",
                     [args.venv, "-m", "pytest", *_pytest_arguments([TESTS])])
    else:
        passed = missing("pytest", f"plugin venv Python not found: {args.venv} "
                                   "(set ALC_VENV_PYTHON or --venv)")
    stopped = args.fail_fast and not passed
    if not stopped:
        if Path(args.tools).is_file() and Path(args.venv).is_file():
            site = Path(args.venv).resolve().parent.parent / "Lib" / "site-packages"
            code = ("import sys; sys.path.append(sys.argv[1]); import pytest; "
                    "sys.exit(pytest.main(sys.argv[2:]))")
            passed = add("tools tests", "pytest", "tools tests", [
                args.tools, "-c", code, str(site),
                *_pytest_arguments([TESTS / name for name in TOOLS_TESTS])])
        else:
            passed = missing("tools tests", f"tools Python or plugin venv not found: {args.tools} "
                                            "(set ALC_TOOLS_PYTHON or --tools)")
        stopped = args.fail_fast and not passed
    if not stopped and Path(args.venv).is_file():
        # The lock of the licence file and of a download between real
        # processes, without QGIS (the same file runs on Linux and macOS).
        passed = add("file lock checks", "unittest", "file lock checks",
                     [args.venv, str(TESTS / "file_lock_checks.py")])
        stopped = args.fail_fast and not passed
    gpu_env = {"ALC_REQUIRE_REFERENCES": "1"} if args.expect_reference else {}
    for name, launcher, variable in (("QGIS 3", args.qgis3, "ALC_QGIS3_PYTHON"),
                                     ("QGIS 4", args.qgis4, "ALC_QGIS4_PYTHON")):
        if stopped:
            break
        if not launcher or not Path(launcher).is_file():
            where = launcher or "no install in the standard folder"
            missing(name, f"launcher not found ({where}): set {variable} to the python-qgis "
                          f"launcher of {name}")
            stopped = args.fail_fast
            continue
        scripts = [(script, "unittest") for script in qgis_scripts()]
        if not args.skip_gpu:
            scripts += [(script, "gpu") for script in GPU_SCRIPTS]
        for script, kind in scripts:
            label = f"{name} {script[:-3]}"
            passed = add(label, kind, script, [launcher, str(TESTS / script)],
                         gpu_env if kind == "gpu" else None)
            if args.fail_fast and not passed:
                stopped = True
                break

    if os.name == "nt" and windows:
        # A process that crashed while it ended (after OK, exit status 0)
        # leaves no trace but the record Windows writes a moment later.
        time.sleep(6)
        label = "process crashes (Windows event log)"
        outcome = crash_outcome(recorded_crashes(run_started), windows)
        print(f"{outcome.status}  {label:45} {'':>8}  {outcome.summary}", flush=True)
        rows.append((label, outcome, ""))

    print(f"\n{'check':45} {'result':6} {'time':>8}  {'tests':22} summary")
    for label, outcome, elapsed in rows:
        print(f"{label:45} {outcome.status:6} {elapsed:>8}  {outcome.counts:22} {outcome.summary}")
    print(f"\nLogs: {log_dir}")
    if stopped:
        print("STOPPED at the first suite that is not passed (--fail-fast): "
              "the remaining suites did not run.")
    if args.skip_gpu:
        print("The GPU checks were left out (--skip-gpu): not a release run.")
    if not args.published_baseline:
        print("The published baseline of the previous release was not verified "
              "(--published-baseline or ALC_PUBLISHED_BASELINE_ZIP): verify it before an "
              "upgrade check.")
    status, closing = verdict([outcome for _label, outcome, _elapsed in rows], args.allow_skips)
    print(closing)
    return status


if __name__ == "__main__":
    sys.exit(main())
