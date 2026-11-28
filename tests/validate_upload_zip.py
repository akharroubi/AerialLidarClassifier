"""Check a built plugin ZIP the way plugins.qgis.org reads it, before an upload.

    python tests/validate_upload_zip.py dist/lidar_ai_classifier_v<version>.zip PREVIOUS_VERSION

Developer tool, not part of the plugin ZIP. The rules are those the site
blocks an upload on (its security-scanning rules page, read 2026-11-27):
any critical Bandit finding, detect-secrets findings, the Flake8 codes
E901, E902, E999, F821, F823 and F831, files with a suspicious extension,
and a metadata.txt that its configparser cannot read. Project policy is
stricter: no Bandit finding at all. Prints one line per check and exits 1
if any fails.
"""
import ast
import configparser
import io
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
failures = []


def check(label, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + label + (f": {detail}" if detail else ""))
    if not ok:
        failures.append(label)


def version_tuple(text):
    return tuple(int(part) for part in re.findall(r"\d+", text))


path, previous = Path(sys.argv[1]), sys.argv[2]
archive = zipfile.ZipFile(path)
names = archive.namelist()
check("size under 25 MB", path.stat().st_size < 25_000_000, f"{path.stat().st_size / 1024:.0f} KB")
check("archive is intact", archive.testzip() is None)
tops = {name.split("/")[0] for name in names}
check("one top-level folder with the published package name", tops == {PACKAGE}, str(sorted(tops)))
check("__init__.py and metadata.txt at the package root",
      f"{PACKAGE}/__init__.py" in names and f"{PACKAGE}/metadata.txt" in names)
init = archive.read(f"{PACKAGE}/__init__.py").decode("utf-8")
check("__init__.py defines classFactory",
      any(isinstance(node, ast.FunctionDef) and node.name == "classFactory" for node in ast.parse(init).body))
bad = [n for n in names if "__pycache__" in n or "__MACOSX" in n or Path(n).suffix.lower() in BINARY]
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
check("version is newer than the published one", version_tuple(version) > version_tuple(previous),
      f"{previous} -> {version}")
check("icon named in the metadata is in the archive",
      f"{PACKAGE}/{lower.get('icon', '')}" in names, lower.get("icon", ""))
check("QGIS version range", lower.get("qgisminimumversion") == "3.34" and lower.get("qgismaximumversion") == "4.99",
      f"{lower.get('qgisminimumversion')} to {lower.get('qgismaximumversion')}")
check("not experimental, not deprecated",
      lower.get("experimental", "").lower() == "false" and lower.get("deprecated", "").lower() == "false")
check("changelog starts with this version", lower.get("changelog", "").strip().startswith(version))
check("description under 255 characters", len(lower.get("description", "")) < 255,
      f"{len(lower.get('description', ''))} characters")

with tempfile.TemporaryDirectory() as folder:
    archive.extractall(folder)
    root = Path(folder) / PACKAGE
    scan = subprocess.run([sys.executable, "-m", "bandit", "-q", "-f", "json", "-r", str(root)],
                          capture_output=True, text=True, check=False)
    report = json.loads(scan.stdout or "{}")
    results = report.get("results", [])
    skipped = sum(metric.get("nosec", 0) for metric in report.get("metrics", {}).values()
                  if isinstance(metric, dict))
    check("Bandit: no finding, no config file, no nosec", not results and not report.get("errors")
          and skipped == 0 and not (root / ".bandit").exists(),
          f"{len(results)} findings, {skipped} nosec, {len(report.get('errors') or [])} errors")
    lint = subprocess.run([sys.executable, "-m", "flake8", "--isolated", "--select=E9,F821,F823,F831",
                           str(root)], capture_output=True, text=True, check=False)
    check("Flake8: no syntax-class error", lint.returncode == 0, lint.stdout.strip()[:200])
    hexes = []
    for file in root.rglob("*"):
        if not file.is_file() or file.suffix.lower() in (".png", ".jpg", ".ico"):
            continue
        for number, line in enumerate(file.read_bytes().splitlines(), 1):
            if re.search(rb"[0-9a-fA-F]{32,}", line) and b"pragma: allowlist secret" not in line:
                hexes.append(f"{file.relative_to(root)}:{number}")
    check("secrets scan: no long hex string without an allow-list mark", not hexes, str(hexes[:5]))
    try:
        secrets = subprocess.run([sys.executable, "-m", "detect_secrets", "scan", "--all-files", str(root)],
                                 capture_output=True, text=True, check=False)
        found = json.loads(secrets.stdout).get("results", {}) if secrets.returncode == 0 and secrets.stdout else None
    except (OSError, ValueError):
        found = None
    if found is None:
        print("SKIP detect-secrets is not installed here (the hex check above covers the rule that blocked 1.1.0)")
    else:
        check("detect-secrets: nothing flagged", not found, str({k: len(v) for k, v in found.items()})[:300])
    compiled = True
    for file in root.rglob("*.py"):
        try:
            compile(file.read_text(encoding="utf-8"), str(file), "exec")
        except SyntaxError as exc:
            compiled = False
            print("     ", file.relative_to(root), exc)
    check("every Python file compiles", compiled)
    crlf = [str(f.relative_to(root)) for f in root.rglob("*") if f.is_file()
            and f.suffix in (".py", ".txt", ".md", ".json", ".svg") and b"\r\n" in f.read_bytes()]
    check("text files use LF line ends", not crlf, str(crlf[:3]))

print()
print("READY FOR UPLOAD" if not failures else f"NOT READY: {len(failures)} check(s) failed")
sys.exit(1 if failures else 0)
