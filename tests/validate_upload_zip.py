"""Check a built plugin ZIP the way plugins.qgis.org reads it, before an upload.

    python tests/validate_upload_zip.py dist/lidar_ai_classifier_v<version>.zip PREVIOUS_VERSION

Developer tool, not part of the plugin ZIP. The rules are those the site
blocks an upload on (its security-scanning rules page, read 2026-11-27):
any critical Bandit finding, detect-secrets findings, the Flake8 codes
E901, E902, E999, F821, F823 and F831, files with a suspicious extension,
and a metadata.txt that its configparser cannot read. Project policy is
stricter: no Bandit finding at all.

The three scanners (Bandit, Flake8, detect-secrets) are required: each
must start, end normally and show that it read the files of the archive.
Bandit and Flake8 report the files they scanned, compared with the Python
files of the ZIP; detect-secrets reports no such number, so it must find a
marker file added to the extracted copy (never to the ZIP). A scanner that
is not installed, does not start or scanned something else makes the
validation fail with a line that says so: it is never a skip.

Prints one line per check and exits 1 if any fails.
"""
import ast
import configparser
import json
import re
import subprocess  # nosec B404 - developer tool, not shipped in the plugin ZIP
import sys
import tempfile
import zipfile
from pathlib import Path

PACKAGE = "Aerial_LiDAR_Classifier"
REQUIRED = ("name", "qgisMinimumVersion", "description", "about", "version", "author", "email",
            "repository", "tracker")
BINARY = (".pyc", ".pyo", ".exe", ".dll", ".so", ".dylib", ".pyd", ".sh", ".bat", ".cmd", ".pth",
          ".pt", ".ckpt", ".onnx", ".npy", ".npz", ".las", ".laz", ".whl", ".zip")
FLAKE8_CODES = "E9,F821,F823,F831"
# File added to the extracted copy for detect-secrets: a scan that does
# not report it did not read this folder. Its text is put together here so
# that this file itself holds nothing a scanner flags.
CANARY_NAME = "alc_scanner_canary.txt"
CANARY_TEXT = "-----BEGIN " + "RSA PRIVATE KEY-----\n"
failures = []


def check(label, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + label + (f": {detail}" if detail else ""))
    if not ok:
        failures.append(label)


def version_tuple(text):
    return tuple(int(part) for part in re.findall(r"\d+", text))


def _run(command, cwd=None):
    """Run a scanner. Returns (exit status, stdout, stderr, why it did not
    start); the last one is empty when the program ran."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=False,  # nosec B603
                              cwd=cwd)
    except OSError as exc:
        return None, "", "", f"could not be started ({exc})"
    return done.returncode, done.stdout or "", done.stderr or "", ""


def _not_installed(stderr, module):
    return f"No module named {module}" in stderr or f"No module named '{module}'" in stderr


def _same_files(listed, root, expected):
    """True when the files a scanner lists are the Python files ``expected``
    of ``root`` (paths as the scanner printed them, relative or absolute)."""
    def key(name):
        path = Path(name)
        if not path.is_absolute():
            path = Path(root).parent / path
        return str(path.resolve()).lower()
    wanted = sorted(str(path.resolve()).lower() for path in expected)
    return sorted(key(name) for name in listed) == wanted


def bandit_check(root, python=None):
    """(ok, detail) of the Bandit scan of ``root``: it ran, it scanned every
    Python file of the folder, and it has no finding, no error, no nosec
    and no configuration file."""
    python = list(python or [sys.executable])
    root = Path(root)
    expected = sorted(root.rglob("*.py"))
    code, out, err, problem = _run([*python, "-m", "bandit", "-q", "-f", "json", "-r", root.name],
                                   cwd=str(root.parent))
    if problem:
        return False, f"SCANNER DID NOT RUN: Bandit {problem}"
    if _not_installed(err, "bandit"):
        return False, ("SCANNER DID NOT RUN: Bandit is not installed for this Python "
                       "(python -m pip install bandit)")
    if code not in (0, 1):
        return False, f"SCANNER DID NOT RUN: Bandit ended with status {code}: {err.strip()[-300:]}"
    try:
        report = json.loads(out)
    except ValueError:
        report = None
    if not isinstance(report, dict) or "results" not in report or "metrics" not in report:
        return False, (f"SCANNER DID NOT RUN: Bandit (status {code}) wrote no report: "
                       f"{(err or out).strip()[-300:]}")
    scanned = [name for name in report["metrics"] if name != "_totals"]
    results = report.get("results") or []
    errors = report.get("errors") or []
    nosec = sum(metric.get("nosec", 0) for name, metric in report["metrics"].items()
                if name != "_totals" and isinstance(metric, dict))
    detail = (f"{len(scanned)} files scanned for {len(expected)} Python files in the ZIP, "
              f"{len(results)} findings, {nosec} nosec, {len(errors)} errors")
    if not expected or not _same_files(scanned, root, expected):
        return False, "SCAN INCOMPLETE: " + detail
    ok = not results and not errors and nosec == 0 and not (root / ".bandit").exists()
    return ok, detail


def flake8_check(root, python=None):
    """(ok, detail) of the Flake8 scan of ``root`` for the syntax-class
    codes: it ran, it processed every Python file, it reported nothing."""
    python = list(python or [sys.executable])
    root = Path(root)
    expected = sorted(root.rglob("*.py"))
    code, out, err, problem = _run([*python, "-m", "flake8", "--isolated", "--benchmark",
                                    f"--select={FLAKE8_CODES}", root.name], cwd=str(root.parent))
    if problem:
        return False, f"SCANNER DID NOT RUN: Flake8 {problem}"
    if _not_installed(err, "flake8"):
        return False, ("SCANNER DID NOT RUN: Flake8 is not installed for this Python "
                       "(python -m pip install flake8)")
    counted = re.search(r"^\s*(\d+)\s+total files processed", out, re.MULTILINE)
    if code not in (0, 1) or counted is None:
        return False, (f"SCANNER DID NOT RUN: Flake8 ended with status {code} and no count of "
                       f"files: {(err or out).strip()[-300:]}")
    findings = [line for line in out.splitlines() if re.match(r".+:\d+:\d+: [A-Z]\d+ ", line)]
    detail = (f"{counted.group(1)} files processed for {len(expected)} Python files in the ZIP, "
              f"{len(findings)} findings")
    if not expected or int(counted.group(1)) != len(expected):
        return False, "SCAN INCOMPLETE: " + detail
    if findings:
        detail += ": " + "; ".join(findings)[:300]
    return code == 0 and not findings, detail


def detect_secrets_check(root, python=None):
    """(ok, detail) of the detect-secrets scan of ``root``: it ran, it read
    the folder (it reports the marker file added for it) and it flagged
    nothing else."""
    python = list(python or [sys.executable])
    root = Path(root)
    canary = root / CANARY_NAME
    canary.write_text(CANARY_TEXT, encoding="utf-8")
    try:
        code, out, err, problem = _run([*python, "-m", "detect_secrets", "scan", "--all-files",
                                        root.name], cwd=str(root.parent))
    finally:
        canary.unlink()
    if problem:
        return False, f"SCANNER DID NOT RUN: detect-secrets {problem}"
    if _not_installed(err, "detect_secrets"):
        return False, ("SCANNER DID NOT RUN: detect-secrets is not installed for this Python "
                       "(python -m pip install detect-secrets)")
    try:
        report = json.loads(out)
    except ValueError:
        report = None
    if code != 0 or not isinstance(report, dict) or not isinstance(report.get("results"), dict) \
            or not report.get("plugins_used"):
        return False, (f"SCANNER DID NOT RUN: detect-secrets ended with status {code} and no "
                       f"report: {(err or out).strip()[-300:]}")
    flagged = {name.replace("\\", "/"): hits for name, hits in report["results"].items()}
    marker = [name for name in flagged if name.endswith("/" + CANARY_NAME) or name == CANARY_NAME]
    if not marker:
        return False, ("SCAN INCOMPLETE: detect-secrets did not report the marker file added to "
                       "the extracted copy, so it did not read that folder")
    found = {name: len(hits) for name, hits in flagged.items() if name not in marker}
    files = sum(1 for path in root.rglob("*") if path.is_file())
    detail = (f"{len(report['plugins_used'])} detectors over the {files} files of the ZIP "
              f"(marker file found), {len(found)} files flagged")
    if found:
        detail += ": " + str(found)[:300]
    return not found, detail


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2:
        print(__doc__)
        return 2
    del failures[:]
    path, previous = Path(argv[0]), argv[1]
    archive = zipfile.ZipFile(path)
    names = archive.namelist()
    check("size under 25 MB", path.stat().st_size < 25_000_000,
          f"{path.stat().st_size / 1024:.0f} KB")
    check("archive is intact", archive.testzip() is None)
    tops = {name.split("/")[0] for name in names}
    check("one top-level folder with the published package name", tops == {PACKAGE},
          str(sorted(tops)))
    check("__init__.py and metadata.txt at the package root",
          f"{PACKAGE}/__init__.py" in names and f"{PACKAGE}/metadata.txt" in names)
    init = archive.read(f"{PACKAGE}/__init__.py").decode("utf-8")
    check("__init__.py defines classFactory",
          any(isinstance(node, ast.FunctionDef) and node.name == "classFactory"
              for node in ast.parse(init).body))
    bad = [n for n in names
           if "__pycache__" in n or "__MACOSX" in n or Path(n).suffix.lower() in BINARY]
    check("no binaries, caches or archives", not bad, str(bad[:5]))
    hidden = [n for n in names if any(part.startswith(".") for part in n.split("/"))]
    check("no hidden files or folders", not hidden, str(hidden[:5]))
    check("LICENSE present", f"{PACKAGE}/LICENSE" in names)
    nonascii = [n for n in names if not n.isascii()]
    check("ASCII file names", not nonascii, str(nonascii[:3]))

    # metadata.txt exactly as the site parses it: configparser with its default interpolation
    text = archive.read(f"{PACKAGE}/metadata.txt").decode("utf-8")
    parser = configparser.ConfigParser()
    try:
        parser.read_string(text)
        general = {key: parser["general"][key] for key in parser["general"]}
        parsed = True
    except (configparser.Error, KeyError) as exc:
        general, parsed = {}, False
        print("     ", exc)
    check("metadata.txt parses with configparser (no stray percent sign)", parsed)
    lower = {key.lower(): value for key, value in general.items()}
    missing = [key for key in REQUIRED if not lower.get(key.lower(), "").strip()]
    check("required metadata fields are filled", not missing, str(missing))
    version = lower.get("version", "")
    check("version is newer than the published one",
          version_tuple(version) > version_tuple(previous), f"{previous} -> {version}")
    check("icon named in the metadata is in the archive",
          f"{PACKAGE}/{lower.get('icon', '')}" in names, lower.get("icon", ""))
    check("QGIS version range",
          lower.get("qgisminimumversion") == "3.34" and lower.get("qgismaximumversion") == "4.99",
          f"{lower.get('qgisminimumversion')} to {lower.get('qgismaximumversion')}")
    check("not experimental, not deprecated",
          lower.get("experimental", "").lower() == "false"
          and lower.get("deprecated", "").lower() == "false")
    check("changelog starts with this version",
          lower.get("changelog", "").strip().startswith(version))
    check("description under 255 characters", len(lower.get("description", "")) < 255,
          f"{len(lower.get('description', ''))} characters")

    with tempfile.TemporaryDirectory() as folder:
        archive.extractall(folder)
        root = Path(folder) / PACKAGE
        python_files = [name for name in names if name.endswith(".py")]
        on_disk = sorted(root.rglob("*.py"))
        check("the extracted copy holds the Python files of the ZIP",
              len(on_disk) == len(python_files) > 0, f"{len(on_disk)} of {len(python_files)}")
        check("Bandit ran on every Python file: no finding, no config file, no nosec",
              *bandit_check(root))
        check("Flake8 ran on every Python file: no syntax-class error", *flake8_check(root))
        hexes = []
        for file in root.rglob("*"):
            if not file.is_file() or file.suffix.lower() in (".png", ".jpg", ".ico"):
                continue
            for number, line in enumerate(file.read_bytes().splitlines(), 1):
                if re.search(rb"[0-9a-fA-F]{32,}", line) \
                        and b"pragma: allowlist secret" not in line:
                    hexes.append(f"{file.relative_to(root)}:{number}")
        check("secrets scan: no long hex string without an allow-list mark", not hexes,
              str(hexes[:5]))
        check("detect-secrets ran on the files of the ZIP: nothing flagged",
              *detect_secrets_check(root))
        compiled = True
        for file in root.rglob("*.py"):
            try:
                compile(file.read_text(encoding="utf-8"), str(file), "exec")
            except SyntaxError as exc:
                compiled = False
                print("     ", file.relative_to(root), exc)
        check("every Python file compiles", compiled)
        crlf = [str(f.relative_to(root)) for f in root.rglob("*") if f.is_file()
                and f.suffix in (".py", ".txt", ".md", ".json", ".svg")
                and b"\r\n" in f.read_bytes()]
        check("text files use LF line ends", not crlf, str(crlf[:3]))

    print()
    print("READY FOR UPLOAD" if not failures else f"NOT READY: {len(failures)} check(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
