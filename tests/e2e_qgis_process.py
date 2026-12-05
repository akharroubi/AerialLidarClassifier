"""Release acceptance test of the built ZIP in fresh QGIS 3 and 4 profiles.

    python tests/e2e_qgis_process.py --model rail --zip dist/lidar_ai_classifier_v1.3.0.zip \
        --input <reference LAS> --work <scratch parent> [--public] [--qgis3 BAT] [--qgis4 BAT]

--model is mls (Mobile mapping) or rail (Railway). Since 1.3.4 the Railway
classifier is locked (access through the author's Cohort): for --model rail the
test checks that both runtimes refuse the run, name the access page, request no
weights and write no output. Both runtimes are required. Each run gets a new private directory below --work; existing files
and profiles are never removed. The test serves the released weights on
localhost (or, with --public, lets the plugin download them from the URL in
the ZIP's registry), checks the real first-use download and its SHA-256, then
runs on CUDA with default codes in memory on QGIS 3, through the 1.0-1.2
algorithm aeriallidar:classify_lidar and its MODEL index, and custom codes in
streaming mode on QGIS 4, through aeriallidar:classify_point_cloud and
CLASSIFIER. It verifies file integrity and cross-runtime class IDs. No
reference-label field is required.

The plugin environment comes from AERIAL_LIDAR_CLASSIFIER_CACHE_DIR (an
existing install). Reports and logs remain in the printed work directory.
Any missing prerequisite, integrity failure or missing run returns exit 1.

The qgis_process launchers: --qgis3 and --qgis4, or the environment variables
ALC_QGIS3_PROCESS and ALC_QGIS4_PROCESS. Without them the launcher is looked
up next to the Python launcher named by ALC_QGIS3_PYTHON / ALC_QGIS4_PYTHON,
then in the newest "QGIS 3.x" / "QGIS 4.x" folder under Program Files.

The CRS of each output is checked with the readers that matter: the pdal
program next to the QGIS launcher (the reader QGIS uses) must find in the
output the CRS it finds in the input, and laspy (with pyproj, when this
Python has it) too. An output promoted to LAS 1.4 point formats 6 to 10 must
carry its CRS as one WKT record with the WKT bit set and no GeoTIFF record;
every other record of the input must be there byte for byte.
"""
import argparse
import ast
import functools
import hashlib
import http.server
import json
import os
import subprocess  # nosec B404 - developer tool, not shipped in the plugin ZIP
import sys
import tempfile
import threading
import time
import zipfile
from pathlib import Path, PurePosixPath

import laspy
import numpy as np

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parent
NAME = "Aerial_LiDAR_Classifier"
_MLS_CODES = {1: 2, 2: 3, 3: 5, 4: 6, 5: 64, 6: 65, 7: 66, 8: 14, 9: 1}
_RAIL_CODES = {1: 2, 2: 10, 3: 15, 4: 14, 5: 5, 6: 64, 7: 1}
TARGETS = {
    "mls": {"id": "litept_l_mls_5cm", "public_id": "mobile-mapping", "registry": "LITEPT_L_MLS",
            "weights": "litept_l_mls_5cm_fp16.pth", "model_index": 2, "classifier_index": 1,
            "default": _MLS_CODES, "custom": {**_MLS_CODES, 5: 200, 6: 201, 7: 255}},
    "rail": {"id": "litept_l_rail_5cm", "public_id": "railway", "registry": "LITEPT_L_RAIL",
             "weights": "litept_l_rail_5cm_fp16.pth", "model_index": 3, "classifier_index": 2,
             "default": _RAIL_CODES, "custom": {**_RAIL_CODES, 2: 200, 6: 17, 7: 255},
             # The plugin refuses the railway model without a licence key and names
             # the page of its licence.
             "locked": True, "access_url": "https://buy.polar.sh/polar_cl_"},
}
TARGET = TARGETS["mls"]
WEIGHTS = TARGET["weights"]
DEFAULT_CODES = TARGET["default"]
CUSTOM_CODES = TARGET["custom"]
MIN_AGREEMENT = 0.9995


def select_target(name):
    global TARGET, WEIGHTS, DEFAULT_CODES, CUSTOM_CODES
    TARGET = TARGETS[name]
    WEIGHTS, DEFAULT_CODES, CUSTOM_CODES = TARGET["weights"], TARGET["default"], TARGET["custom"]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def release_weights(zip_path):
    """(SHA-256, first download URL) of the selected model in the ZIP's registry."""
    with zipfile.ZipFile(zip_path) as archive:
        source = archive.read(f"{NAME}/core/registry.py").decode("utf-8")
    tree = ast.parse(source)
    base = next(ast.literal_eval(node.value) for node in ast.walk(tree)
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "_GITHUB_RELEASES" for t in node.targets))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        if any(isinstance(target, ast.Name) and target.id == TARGET["registry"]
               for target in node.targets):
            fields = {item.arg: item.value for item in node.value.keywords}
            if ast.literal_eval(fields["weights_filename"]) != WEIGHTS:
                raise ValueError("The ZIP specifies a different weights file")
            value = ast.literal_eval(fields["weights_sha256"])
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("Invalid SHA-256 in the ZIP")
            if not fields["weights_urls"].elts:
                return value, ""          # a members' model: no public address
            first = fields["weights_urls"].elts[0]
            url = "".join(base if isinstance(part, ast.FormattedValue) else part.value
                          for part in first.values) if isinstance(first, ast.JoinedStr) else first.value
            return value, url
    raise ValueError(f"{TARGET['registry']} not found in the ZIP registry")


def serve(folder):
    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):  # noqa: N802 - HTTP handler API
            self.server.weight_requests.append(self.path)
            super().do_GET()

    handler = functools.partial(Handler, directory=str(folder))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.weight_requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def make_profile(root, zip_path, ini_name, weights_url):
    # Refuse reuse. Only a newly created private run directory is writable.
    root.mkdir(parents=False, exist_ok=False)
    plugins = root / "profiles" / "default" / "python" / "plugins"
    plugins.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if (not parts or parts[0] != NAME or ".." in parts
                    or "\\" in member.filename or ":" in member.filename):
                raise ValueError(f"Unsafe plugin ZIP entry: {member.filename}")
        archive.extractall(plugins)
    ini = root / "profiles" / "default" / "QGIS" / ini_name
    ini.parent.mkdir(parents=True)
    ini.write_text(
        "[PythonPlugins]\n"
        f"{NAME}=true\n\n"
        + (f"[AerialLidarClassifier]\nmodel_url\\{TARGET['id']}={weights_url}\n" if weights_url else ""),
        encoding="utf-8")


def run_qgis_process(launcher, profile, cache, algorithm, args, log):
    env = dict(os.environ, QGIS_CUSTOM_CONFIG_PATH=str(profile),
               AERIAL_LIDAR_CLASSIFIER_CACHE_DIR=str(cache))
    command = ["cmd", "/c", str(launcher), "--json", "run",
               algorithm, "--", *args]
    start = time.monotonic()
    with open(log, "w", encoding="utf-8", errors="replace") as stream:
        code = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT,  # nosec B603
                              check=False, timeout=1800).returncode
    return code, time.monotonic() - start


PROJECTION = "LASF_Projection"
GEOTIFF_RECORDS = (34735, 34736, 34737)
WKT_RECORD = 2112


def is_crs_record(record):
    return record.user_id == PROJECTION and record.record_id in GEOTIFF_RECORDS + (WKT_RECORD,)


def record_signature(records, crs=False):
    # laspy may reorder the Extra Bytes VLR during a format upgrade. Compare
    # every record's raw payload and metadata, retaining duplicate counts.
    # ``crs``: the CRS records only (GeoTIFF keys and WKT); else all the others.
    return sorted((record.user_id, record.record_id, record.description,
                   bytes(record.record_data_bytes()))
                  for record in (records or [])
                  if record.user_id != "AerialLiDAR" and is_crs_record(record) == crs)


def pdal_srs(pdal, path):
    """What the pdal program reads as the CRS of a file: (PROJJSON of the
    CRS or {}, warnings)."""
    result = subprocess.run([str(pdal), "info", "--metadata", str(path)], capture_output=True,  # nosec B603
                            encoding="utf-8", errors="replace", check=False, timeout=600)
    if result.returncode:
        raise ValueError(f"pdal info failed on {path}: {result.stderr.strip()}")
    srs = json.loads(result.stdout)["metadata"].get("srs", {})
    return (srs.get("json") or {}) if srs.get("wkt") else {}, result.stderr.strip()


def crs_problems(source, output, upgrade, source_path, out_path, pdal=None):
    """Format-aware comparison of the CRS of the input and of the output."""
    problems = []
    records = {name: [r for attr in ("vlrs", "evlrs") for r in (getattr(las.header, attr) or [])
                      if is_crs_record(r)]
               for name, las in (("source", source), ("output", output))}
    declared = bool(records["source"])
    ids = [record.record_id for record in records["output"]]
    verified = False
    if not upgrade:
        # Same LAS version and point format: the CRS records are not touched.
        if record_signature(records["source"], crs=True) != record_signature(records["output"], crs=True):
            problems.append("CRS records changed although the point format did not")
        elif source.header.global_encoding.wkt != output.header.global_encoding.wkt:
            problems.append("WKT bit changed although the point format did not")
        else:
            verified = True         # the same records and bit: the same CRS for any reader
    else:
        # LAS 1.4 point formats 6 to 10: WKT only (LAS 1.4 R15, 2.2 and 3.1).
        if not output.header.global_encoding.wkt:
            problems.append("WKT bit not set in a point format 6 to 10 output")
        if any(record_id in GEOTIFF_RECORDS for record_id in ids):
            problems.append("GeoTIFF CRS records left in a point format 6 to 10 output")
        if declared and ids.count(WKT_RECORD) != 1:
            problems.append("the CRS of the source is not written as one WKT record")
        if not declared and ids:
            problems.append("CRS records appeared in the output")
    if pdal is not None:
        (before, _), (after, warnings) = pdal_srs(pdal, source_path), pdal_srs(pdal, out_path)
        verified = True
        if before and not after:
            problems.append("PDAL finds the CRS of the source and none in the output")
        elif before != after:
            problems.append("PDAL reads another CRS from the output than from the source")
        if "WKT flag" in warnings:
            problems.append("PDAL warns about the WKT flag of the output")
    try:
        import pyproj  # noqa: F401
    except ImportError:
        pyproj = None
    if pyproj is not None:
        verified = True
        before = source.header.parse_crs(prefer_wkt=bool(source.header.global_encoding.wkt))
        after = output.header.parse_crs()
        if (before is None) != (after is None):
            problems.append("laspy finds a CRS in only one of source and output")
        elif before is not None:
            def horizontal(crs):
                return crs.sub_crs_list[0] if crs.is_compound else crs
            left, right = horizontal(before), horizontal(after)
            if left != right and (left.to_epsg() is None or left.to_epsg() != right.to_epsg()):
                problems.append("laspy reads another horizontal CRS from the output")
            # laspy reads only the horizontal CRS of GeoTIFF keys: the vertical
            # CRS code of the keys must be the one of the output.
            vertical = [int(key.value_offset) for record in records["source"]
                        if record.record_id == GEOTIFF_RECORDS[0]
                        for key in getattr(record, "geo_keys", []) if int(key.id) == 4096]
            if vertical and vertical[0] not in (0, 32767):
                parts = after.sub_crs_list if after.is_compound else []
                if len(parts) != 2 or parts[1].to_epsg() != vertical[0]:
                    problems.append("the vertical CRS of the source is not in the output")
    if declared and not verified:
        problems.append("the CRS could not be verified: no pdal program next to the QGIS "
                        "launcher and no pyproj in this Python")
    return problems


def check(source_path, out_path, codes, pdal=None):
    source, output = laspy.read(source_path), laspy.read(out_path)
    problems = []
    if len(output.points) != len(source.points):
        problems.append(f"{len(output.points)} points written for {len(source.points)}")
    for attr in ("scales", "offsets", "mins", "maxs"):
        if not np.array_equal(getattr(source.header, attr), getattr(output.header, attr)):
            problems.append(f"header {attr} changed")
    # Both writers upgrade only when a code actually written exceeds 31 (a
    # class the model did not predict on this file does not count).
    written_codes = np.asarray(output.classification)
    upgrade = bool(source.point_format.id < 6 and written_codes.size and int(written_codes.max()) > 31)
    problems += crs_problems(source, output, upgrade, source_path, out_path, pdal)
    # Every record that is not a CRS record stays byte for byte.
    for attr in ("vlrs", "evlrs"):
        if record_signature(getattr(source.header, attr)) != record_signature(getattr(output.header, attr)):
            problems.append(f"non-plugin {attr.upper()} changed")
    source_extras = list(source.point_format.extra_dimension_names)
    output_extras = list(output.point_format.extra_dimension_names)
    if output_extras != source_extras:
        problems.append(f"extra dimensions changed: {source_extras} -> {output_extras}")
    expected_format = ({0: 6, 1: 6, 2: 7, 3: 7, 4: 9, 5: 10}[source.point_format.id]
                       if upgrade else source.point_format.id)
    expected_version = "1.4" if upgrade else str(source.header.version)
    if output.point_format.id != expected_format or str(output.header.version) != expected_version:
        problems.append("unexpected LAS version or point-format conversion")
    output_names = set(output.point_format.dimension_names)
    for name in source.point_format.dimension_names:
        if name == "classification":
            continue
        if name == "scan_angle_rank" and upgrade:
            if "scan_angle" not in output_names:
                problems.append("converted scan angle missing")
            else:
                original = np.asarray(source[name], dtype=np.float64)
                converted = np.asarray(output.scan_angle, dtype=np.float64) * 0.006
                if not np.all(np.abs(original - converted) <= 0.003000001):
                    problems.append("legacy scan angle changed by more than 0.003 degrees")
            continue
        if name not in output_names:
            problems.append(f"attribute {name} missing")
            continue
        if name in source_extras:
            left, right = source.points.array[name], output.points.array[name]
            same = left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()
        else:
            left, right = np.asarray(source[name]), np.asarray(output[name])
            same = left.shape == right.shape and left.tobytes() == right.tobytes()
        if not same:
            problems.append(f"attribute {name} changed")
    labels = np.asarray(output.classification).copy()
    present = set(np.unique(labels).tolist())
    if not present <= set(codes.values()):
        problems.append(f"unexpected codes {sorted(present - set(codes.values()))}")
    records = [json.loads(bytes(record.record_data_bytes())) for record in output.header.vlrs
               if record.user_id == "AerialLiDAR" and record.record_id == 1]
    mappings = [record for record in records if record.get("field") == "classification"]
    if len(mappings) != 1 or mappings[0].get("model") != TARGET["public_id"]:
        problems.append("classification provenance VLR missing or ambiguous")
    else:
        written = {int(k): value["asprs"] for k, value in mappings[0]["classes"].items()}
        if written != codes:
            problems.append(f"VLR mapping {written} != {codes}")
    return problems, labels


def class_ids(labels, codes):
    lookup = np.full(256, -1, dtype=np.int16)
    for class_id, code in codes.items():
        lookup[code] = class_id
    result = lookup[labels]
    if np.any(result < 0):
        raise ValueError("Cannot compare output containing unmapped codes")
    return result


def default_qgis_process(major):
    """The qgis_process launcher of QGIS ``major``: ALC_QGIS<major>_PROCESS,
    else next to the Python launcher named by ALC_QGIS<major>_PYTHON, else in
    the newest "QGIS <major>.x" folder under Program Files; "" when none."""
    named = os.environ.get(f"ALC_QGIS{major}_PROCESS")
    if named:
        return named
    folders = []
    python = os.environ.get(f"ALC_QGIS{major}_PYTHON")
    if python:
        folders.append(Path(python).parent)

    def version(folder):
        return [int(part) for part in folder.name.split()[-1].split(".") if part.isdigit()]

    for root in sorted({os.environ.get("ProgramFiles", ""), os.environ.get("ProgramW6432", "")}):
        if root:
            folders += [folder / "bin" for folder in
                        sorted(Path(root).glob(f"QGIS {major}.*"), key=version, reverse=True)]
    for folder in folders:
        for name in ("qgis_process-qgis-ltr.bat", "qgis_process-qgis.bat"):
            if (folder / name).is_file():
                return str(folder / name)
    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(TARGETS), default="mls")
    parser.add_argument("--public", action="store_true",
                        help="download the weights from the published URL in the ZIP")
    parser.add_argument("--zip", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--weights-dir", default=str(PLUGIN.parent / "model_release"))
    parser.add_argument("--cache", default=os.environ.get("AERIAL_LIDAR_CLASSIFIER_CACHE_DIR",
                                                          str(Path.home() / ".qgis_aerial_lidar_classifier")))
    parser.add_argument("--qgis3", default=default_qgis_process(3),
                        help="qgis_process launcher of QGIS 3 (ALC_QGIS3_PROCESS)")
    parser.add_argument("--qgis4", default=default_qgis_process(4),
                        help="qgis_process launcher of QGIS 4 (ALC_QGIS4_PROCESS)")
    args = parser.parse_args()
    select_target(args.model)
    work_parent = Path(args.work).resolve()
    work_parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="qgis_e2e_", dir=work_parent)).resolve()
    if work.parent != work_parent:
        raise RuntimeError("Private work directory escaped the requested parent")
    report_path = work / "e2e_report.json"
    report = {"work_dir": str(work), "report": str(report_path), "input": str(Path(args.input).resolve()),
              "zip": str(Path(args.zip).resolve()), "model": TARGET["id"], "public": args.public,
              "passed": False}
    print(f"Work directory: {work}", flush=True)
    server, source_hash = None, None
    labels = {}
    failed = False
    try:
        named = {"qgis3": args.qgis3, "qgis4": args.qgis4}
        missing = [f"{label} ({value or 'not found'})" for label, value in named.items()
                   if not value or not Path(value).is_file()]
        if missing:
            raise ValueError("Both QGIS launchers are required; missing: " + "; ".join(missing)
                             + ". Give --qgis3 / --qgis4 or set ALC_QGIS3_PROCESS / ALC_QGIS4_PROCESS.")
        launchers = {label: Path(value).resolve() for label, value in named.items()}
        source_path = Path(args.input).resolve(strict=True)
        zip_path = Path(args.zip).resolve(strict=True)
        expected_hash, public_url = release_weights(zip_path)
        report["registry_url"] = public_url
        if not args.public:
            weights_dir = Path(args.weights_dir).resolve(strict=True)
            if sha256(weights_dir / WEIGHTS) != expected_hash:
                raise ValueError("Release weights do not match the built ZIP's SHA-256")
        source_hash = sha256(source_path)
        report.update(input_sha256=source_hash, zip_sha256=sha256(zip_path), weights_sha256=expected_hash)
        with laspy.open(source_path) as reader:
            if not reader.header.point_count:
                raise ValueError("A non-empty reference LAS is required")
            # A single streaming tile preserves the same inference context.
            span = float(np.max(reader.header.maxs[:2] - reader.header.mins[:2]))
            if not np.isfinite(span):
                raise ValueError("Reference LAS has non-finite bounds")
        tile_size = max(1.0, span * 2.0 + 1.0)
        if args.public:
            url = ""
        else:
            server = serve(weights_dir)
            url = f"http://127.0.0.1:{server.server_address[1]}/{WEIGHTS}"
        runs = (
            ("qgis3", "QGIS3.ini", DEFAULT_CODES, "aeriallidar:classify_lidar",
             [f"MODEL={TARGET['model_index']}", "TILE_ENABLED=false"]),
            ("qgis4", "QGIS4.ini", CUSTOM_CODES, "aeriallidar:classify_point_cloud",
             [f"CLASSIFIER={TARGET['classifier_index']}", "TILE_ENABLED=true", "TILE_STREAMING=true",
              f"TILE_SIZE_M={tile_size}", "TILE_BUFFER_M=0"]),
        )
        for label, ini, codes, algorithm, extra in runs:
            profile, out_dir = work / f"profile_{label}", work / f"out_{label}"
            entry = {"launcher": str(launchers[label]), "log": str(work / f"{label}.log")}
            try:
                make_profile(profile, zip_path, ini, url)
                params = [f"INPUT={source_path}", f"OUTPUT_FOLDER={out_dir}", "DEVICE=1",
                          "LOAD_AS_LAYER=false", "UNITS=0", *extra]
                if codes != DEFAULT_CODES:
                    params.append("OUTPUT_CODES_JSON=" + json.dumps({str(k): v for k, v in codes.items()},
                                                                      separators=(",", ":")))
                requests_before = len(server.weight_requests) if server else 0
                entry["algorithm"] = algorithm
                code, seconds = run_qgis_process(launchers[label], profile, Path(args.cache).resolve(), algorithm,
                                                 params, work / f"{label}.log")
                entry.update(exit_code=code, seconds=round(seconds, 1))
                if TARGET.get("locked"):
                    # The refusal is the expected result: non-zero exit, the
                    # access page in the message, no weights request, no output.
                    log_text = Path(entry["log"]).read_text(encoding="utf-8", errors="replace")
                    if not code:
                        raise ValueError("qgis_process ran a locked classifier (exit status 0)")
                    if TARGET["access_url"] not in log_text:
                        raise ValueError(f"The refusal does not name the access page; see {entry['log']}")
                    if server is not None and server.weight_requests[requests_before:]:
                        raise ValueError("The weights of a locked model were requested")
                    if out_dir.exists() and list(out_dir.glob("*_classified.la*")):
                        raise ValueError("A locked classifier wrote an output file")
                    entry.update(refused=True, weights_requested=False)
                    labels[label] = None
                else:
                    if code:
                        raise ValueError(f"qgis_process exited with status {code}; see {entry['log']}")
                    cached = (profile / "profiles" / "default" / "AerialLidarClassifier" / "models"
                              / TARGET["id"] / WEIGHTS)
                    downloaded = args.public or f"/{WEIGHTS}" in server.weight_requests[requests_before:]
                    entry["weights_source"] = public_url if args.public else "localhost"
                    if not downloaded or not cached.is_file() or sha256(cached) != expected_hash:
                        raise ValueError("Fresh-profile download or cached SHA-256 verification failed")
                    entry["cached_weights_sha256"] = expected_hash
                    outputs = sorted(out_dir.glob("*_classified.la*")) if out_dir.exists() else []
                    if len(outputs) != 1:
                        raise ValueError(f"Expected one classified output, found {len(outputs)}")
                    # The pdal program of the same QGIS: the reader its layers use.
                    pdal = launchers[label].parent / "pdal.exe"
                    entry["crs_reader"] = str(pdal) if pdal.is_file() else "laspy with pyproj only"
                    problems, labels[label] = check(source_path, outputs[0], codes,
                                                    pdal if pdal.is_file() else None)
                    entry.update(output=str(outputs[0]), points=len(labels[label]), problems=problems)
                    if problems:
                        failed = True
                    if sha256(source_path) != source_hash:
                        raise ValueError("The source input file was modified")
            except Exception as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
                failed = True
            report[label] = entry
            print(label, json.dumps(entry), flush=True)
        if set(labels) != {"qgis3", "qgis4"}:
            raise ValueError("Both QGIS versions must produce validated outputs")
        if TARGET.get("locked"):
            report["refused_in_both_runtimes"] = True
        else:
            ids3, ids4 = class_ids(labels["qgis3"], DEFAULT_CODES), class_ids(labels["qgis4"], CUSTOM_CODES)
            if ids3.shape != ids4.shape:
                raise ValueError("Cross-runtime output lengths differ")
            agreement = float(np.mean(ids3 == ids4))
            report.update(qgis3_vs_qgis4_label_agreement=agreement, minimum_agreement=MIN_AGREEMENT)
            if agreement < MIN_AGREEMENT:
                raise ValueError(f"Cross-runtime class agreement {agreement:.6f} is below {MIN_AGREEMENT}")
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        failed = True
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if source_hash is not None:
            try:
                report["input_sha256_after"] = sha256(Path(args.input).resolve())
                if report["input_sha256_after"] != source_hash:
                    report["source_changed"] = True
                    failed = True
            except OSError as exc:
                report["source_check_error"] = str(exc)
                failed = True
    report["passed"] = not failed
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Report: {report_path}", flush=True)
    print("E2E FAILED" if failed else "E2E PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
