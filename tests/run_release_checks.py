"""Run every automated release check and print one summary table.

    python tests/run_release_checks.py [--skip-gpu] [--qgis3 BAT] [--qgis4 BAT]

1. pytest suite (unit + backend tests, real CUDA inference when available)
   with the plugin's own environment (torch, spconv, laspy).
2. The QGIS integration scripts (qgis_*_checks.py) under QGIS 3 and QGIS 4,
   with real Qt, Processing, LAS/LAZ readers and Untwine.
3. Optionally the real GPU end-to-end checks (qgis_mls_gpu.py,
   qgis_rail_gpu.py) under each QGIS.

Defaults match the maintainer's Windows test machine; override the paths
with the options or the ALC_QGIS3_PYTHON / ALC_QGIS4_PYTHON / ALC_VENV_PYTHON
environment variables. A QGIS whose launcher is missing is reported as
"not found", never as passed. Exit status is non-zero if anything failed.
"""
import argparse
import os
import subprocess  # nosec B404 - developer tool, not shipped in the plugin ZIP
import sys
import time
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
                "qgis_licence_checks.py")
GPU_SCRIPTS = ("qgis_mls_gpu.py", "qgis_rail_gpu.py", "qgis_power_gpu.py")
DEFAULTS = {
    "venv": os.environ.get("ALC_VENV_PYTHON", str(
        Path.home() / ".qgis_aerial_lidar_classifier/venv_py3.12/Scripts/python.exe")),
    "qgis3": os.environ.get("ALC_QGIS3_PYTHON",
                            r"C:\Program Files\QGIS 3.44.10\bin\python-qgis-ltr.bat"),
    "qgis4": os.environ.get("ALC_QGIS4_PYTHON",
                            r"C:\Users\user\qgis4_test\app\bin\python-qgis.bat"),
    "tools": os.environ.get("ALC_TOOLS_PYTHON", str(
        Path.home() / ".qgis_aerial_lidar_classifier/tools_py3.12/Scripts/python.exe")),
}
# Unit tests of the tools, which need the packages of the tools' environment
# (shapely, geopandas): run with its Python, pytest taken from the plugin's
# environment (appended last, so the tools' own packages win).
TOOLS_TESTS = ("test_polygon_classify.py", "test_footprints_mosaic.py")


def run(label, command, log_dir):
    log = log_dir / (label.replace(" ", "_").replace("/", "_") + ".log")
    start = time.monotonic()
    with log.open("w", encoding="utf-8", errors="replace") as stream:
        if command[0].lower().endswith(".bat"):
            # OSGeo4W launchers are batch files: run them through cmd.exe.
            command = ["cmd", "/c", *command]
        # The suites must not see a licence of this computer's own QGIS (a members'
        # classifier would then be unlocked): they get a licence file that does not exist.
        env = dict(os.environ)
        env.setdefault("ALC_LICENCE_STATE", str(log_dir / "no_licence" / "licence.json"))
        code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,  # nosec B603
                              cwd=str(TESTS.parent), check=False, env=env).returncode
    text = log.read_text(encoding="utf-8", errors="replace")
    summary = next((line for line in reversed(text.splitlines())
                    if line.startswith(("Ran ", "OK", "FAILED")) or " passed" in line
                    or "PASS real" in line), "")
    if code == 0 and "Ran " in text:
        summary = next(line for line in text.splitlines() if line.startswith("Ran ")) + ", OK"
    skipped = next((line for line in text.splitlines() if line.startswith("SKIPPED")), "")
    if code == 0 and skipped and "PASS real" not in text:
        # A check that did not run is not a pass: it is shown as such.
        summary = skipped
    elapsed = f"{time.monotonic() - start:6.1f}s"
    # Said at once, not only in the table at the end: a failure is known
    # while the following suites still run.
    print(f"{verdict(code, summary)}  {label:45} {elapsed:>8}  {summary.strip()}", flush=True)
    return code, elapsed, summary.strip(), log


def verdict(code, summary):
    """PASS, FAIL, or SKIP for a check that said it did not run."""
    if code != 0:
        return "FAIL"
    return "SKIP" if summary.strip().startswith("SKIPPED") else "PASS"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--venv", default=DEFAULTS["venv"])
    parser.add_argument("--qgis3", default=DEFAULTS["qgis3"])
    parser.add_argument("--qgis4", default=DEFAULTS["qgis4"])
    parser.add_argument("--tools", default=DEFAULTS["tools"])
    parser.add_argument("--skip-gpu", action="store_true",
                        help="skip the real CUDA end-to-end QGIS run")
    parser.add_argument("--logs", default=str(TESTS.parent.parent / "test_logs"))
    parser.add_argument("--fail-fast", action="store_true",
                        help="stop at the first suite that fails")
    args = parser.parse_args()
    log_dir = Path(args.logs)
    log_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    if Path(args.venv).is_file():
        rows.append(("pytest", *run("pytest", [args.venv, "-m", "pytest", str(TESTS), "-q",
                                                "--rootdir", str(TESTS), "--confcutdir", str(TESTS),
                                                "-p", "no:cacheprovider"], log_dir)))
    else:
        rows.append(("pytest", 1, "", f"plugin venv Python not found: {args.venv}", None))
    stopped = args.fail_fast and rows[-1][1] != 0
    if not stopped:
        if Path(args.tools).is_file() and Path(args.venv).is_file():
            site = Path(args.venv).resolve().parent.parent / "Lib" / "site-packages"
            code = ("import sys; sys.path.append(sys.argv[1]); import pytest; "
                    "sys.exit(pytest.main(sys.argv[2:]))")
            rows.append(("tools tests", *run("tools tests", [
                args.tools, "-c", code, str(site),
                *[str(TESTS / name) for name in TOOLS_TESTS],
                "-q", "--rootdir", str(TESTS), "--confcutdir", str(TESTS),
                "-p", "no:cacheprovider"], log_dir)))
        else:
            rows.append(("tools tests", 1, "",
                         f"tools Python or plugin venv not found: {args.tools}", None))
        stopped = args.fail_fast and rows[-1][1] != 0
    for name, launcher in (("QGIS 3", args.qgis3), ("QGIS 4", args.qgis4)):
        if stopped:
            break
        if not Path(launcher).is_file():
            rows.append((name, 1, "", f"launcher not found: {launcher}", None))
            continue
        scripts = list(QGIS_SCRIPTS) + ([] if args.skip_gpu else list(GPU_SCRIPTS))
        for script in scripts:
            label = f"{name} {script[:-3]}"
            rows.append((label, *run(label, [launcher, str(TESTS / script)], log_dir)))
            if args.fail_fast and rows[-1][1] != 0:
                stopped = True
                break

    failed = skipped = 0
    print(f"\n{'check':45} {'result':6} {'time':>8}  summary")
    for label, code, elapsed, summary, _log in rows:
        failed += code != 0
        skipped += verdict(code, summary) == "SKIP"
        print(f"{label:45} {verdict(code, summary):6} {elapsed:>8}  {summary}")
    print(f"\nLogs: {log_dir}")
    if stopped:
        print("STOPPED at the first failure (--fail-fast): the remaining suites did not run.")
    if skipped and not failed:
        print(f"PASSED, BUT {skipped} CHECK(S) DID NOT RUN (SKIP): not a full verification.")
    else:
        print("ALL PASSED" if not failed else f"{failed} CHECK(S) FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
