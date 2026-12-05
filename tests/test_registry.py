"""Consistency checks for core/registry.py (no QGIS, no torch needed)."""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _load import load_plugin_module  # noqa: E402

registry = load_plugin_module("core.registry")


def test_every_model_has_its_bundled_config():
    for spec in registry.MODELS:
        assert spec.config_path.is_file(), f"{spec.id}: {spec.config_path} missing"


def test_hashes_and_urls_look_right():
    for spec in registry.MODELS:
        assert re.fullmatch(r"[0-9a-f]{64}", spec.weights_sha256), spec.id
        # Every model downloads on first use: nothing is bundled in the ZIP.
        if spec.licensed and not spec.weights_urls:
            # A members' model that was never public: the licence service is its only source.
            assert spec.weights_filename.endswith("_fp16.pth")
        else:
            assert spec.weights_urls and all(u.startswith("https://") for u in spec.weights_urls)
            assert spec.weights_filename == spec.weights_urls[0].rsplit("/", 1)[-1]
        assert 0 < spec.weights_size_mb < 400


def test_class_mappings_are_asprs_codes():
    for spec in registry.MODELS:
        ids = sorted(spec.class_mapping)
        assert ids == list(range(1, len(ids) + 1)), f"{spec.id}: ids must be 1..n"
        for info in spec.class_mapping.values():
            assert 0 <= info.asprs_code <= 255
            assert info.model_id in spec.class_mapping


def test_ids_and_families_are_unique_and_known():
    ids = [spec.id for spec in registry.MODELS]
    assert len(set(ids)) == len(ids)
    assert {spec.family for spec in registry.MODELS} <= {"litept", "segformer3d"}
    assert registry.get_model(registry.DEFAULT_MODEL_ID).family == "litept"


def test_default_model_per_device():
    assert registry.default_model_for_device("cuda").id == registry.DEFAULT_MODEL_ID
    assert registry.default_model_for_device("cpu").id == registry.FALLBACK_MODEL_ID
    assert registry.default_model_for_device("mps").id == registry.FALLBACK_MODEL_ID
    assert not registry.get_model(registry.DEFAULT_MODEL_ID).supports_device("cpu")
    assert registry.get_model(registry.FALLBACK_MODEL_ID).supports_device("cpu")


def test_litept_card_matches_spec():
    import json
    spec = registry.get_model("litept_l_dales_10cm")
    card = json.loads(spec.config_path.read_text(encoding="utf-8"))
    # The bundled card carries no hash (the plugin repository's secret
    # scanner flags hex strings); the registry is the source of truth.
    assert "weights_sha256" not in card
    assert card["weights_file"] == spec.weights_filename
    assert card["num_classes"] == len(spec.class_mapping)
    assert [c.lower() for c in card["class_names"]] == [
        info.name.lower().replace(" ", "_") for info in spec.class_mapping.values()
    ]


def test_mobile_mapping_card_and_enum_compatibility():
    import json
    assert [s.id for s in registry.MODELS[:2]] == [
        "litept_l_dales_10cm", "segformer3d_urbanfiltering"]
    spec = registry.LITEPT_L_MLS
    assert registry.MODELS[2] is spec
    assert spec.display_name == "Mobile mapping model"
    assert "Airborne" in registry.LITEPT_L_DALES.display_name
    card = json.loads(spec.config_path.read_text(encoding="utf-8"))
    assert card["num_classes"] == len(spec.class_mapping) == 9
    assert card["grid_size"] == .05
    assert card["weights_file"] == spec.weights_filename
    assert round(card["weights_bytes"] / 1e6, 1) == spec.weights_size_mb
    assert spec.weights_urls == (
        "https://github.com/akharroubi/AerialLidarClassifier/releases/download/v1.2/"
        + spec.weights_filename,)
    # Default output codes: ASPRS where a code exists, user-definable 64+ otherwise.
    assert {i: c.asprs_code for i, c in spec.class_mapping.items()} == {
        1: 2, 2: 3, 3: 5, 4: 6, 5: 64, 6: 65, 7: 66, 8: 14, 9: 1}
    # No model name carries an em dash (user-facing labels).
    assert all("—" not in s.display_name for s in registry.MODELS)
    assert card["class_names"] == [
        c.name.lower().replace(" ", "_") for c in spec.class_mapping.values()]



def test_railway_card_codes_and_enum_compatibility():
    import json
    spec = registry.LITEPT_L_RAIL
    # Append-only: the 1.1 / 1.2 MODEL indexes 0-2 keep their models.
    assert [s.id for s in registry.MODELS] == [
        "litept_l_dales_10cm", "segformer3d_urbanfiltering", "litept_l_mls_5cm", "litept_l_rail_5cm",
        "litept_l_power_20cm"]
    card = json.loads(spec.config_path.read_text(encoding="utf-8"))
    assert card["id"] == spec.id
    assert card["num_classes"] == len(spec.class_mapping) == 7
    assert card["grid_size"] == .05
    assert card["weights_file"] == spec.weights_filename
    assert round(card["weights_bytes"] / 1e6, 1) == spec.weights_size_mb
    assert "weights_sha256" not in card
    # A members' model: no public address, it comes through the licence service.
    assert spec.weights_urls == () and spec.licensed
    assert card["class_names"] == [c.name.lower() for c in spec.class_mapping.values()]
    # ASPRS where a class exists (Ground 2, Rail 10, Wire 14, Tower 15, High
    # vegetation 5, Unclassified 1); fences take the first user-definable code.
    assert {i: c.asprs_code for i, c in spec.class_mapping.items()} == {
        1: 2, 2: 10, 3: 15, 4: 14, 5: 5, 6: 64, 7: 1}
    assert spec.editable_codes and registry.LITEPT_L_MLS.editable_codes
    assert not registry.LITEPT_L_DALES.editable_codes
    assert not registry.SEGFORMER3D_URBANFILTERING.editable_codes
    assert spec.supported_devices == ("cuda",)
    assert spec.extra_packages == ("spconv", "scipy")
    assert "licence of the members' models" in spec.licence
    assert "commercial use included" in spec.licence
    assert "licence of the members' models" in registry.LITEPT_L_POWER.licence
    assert "CC BY-NC 4.0" in registry.LITEPT_L_MLS.licence


def test_power_lines_card_codes_and_source():
    import json
    spec = registry.LITEPT_L_POWER
    assert registry.MODELS[4] is spec                      # appended: the older indexes keep their models
    card = json.loads(spec.config_path.read_text(encoding="utf-8"))
    assert card["id"] == spec.id == "litept_l_power_20cm"
    assert card["num_classes"] == len(spec.class_mapping) == 6
    assert card["grid_size"] == .2
    assert card["weights_file"] == spec.weights_filename
    assert round(card["weights_bytes"] / 1e6, 1) == spec.weights_size_mb
    assert "weights_sha256" not in card
    assert card["class_names"] == [c.name.lower() for c in spec.class_mapping.values()]
    # The second input of this model is the height above ground, from the ground filter.
    assert card["smrf"] == {"cell": 1.0, "slope": 0.15, "window": 18.0, "threshold": 0.5,
                            "scalar": 1.25, "low_outlier": 5.0}
    assert card["height_range"] == [-5.0, 150.0]
    # ASPRS codes: Ground 2, High vegetation 5, Building 6, Wire 14, Tower 15, Unclassified 1.
    assert {i: c.asprs_code for i, c in spec.class_mapping.items()} == {1: 2, 2: 5, 3: 6, 4: 14, 5: 15, 6: 1}
    assert spec.editable_codes and spec.licensed
    # Never public: no address in the plugin, the licence service is its only source.
    assert spec.weights_urls == ()
    assert spec.supported_devices == ("cuda",)
    assert spec.extra_packages == ("spconv", "scipy")
    # The known limit of the model is said where the user reads about it.
    assert "60 m" in spec.description and "wire" in spec.description


def test_user_defined_default_codes_start_at_64_without_gaps():
    for spec in registry.MODELS:
        user = sorted({c.asprs_code for c in spec.class_mapping.values() if c.asprs_code >= 64})
        assert user == list(range(64, 64 + len(user))), (spec.id, user)


def test_classifiers_cover_every_model_once():
    assert [c.id for c in registry.CLASSIFIERS] == ["airborne", "mobile_mapping", "railway", "power_lines"]
    assert registry.DEFAULT_CLASSIFIER_ID == "airborne"
    engines = [spec.id for c in registry.CLASSIFIERS for spec in c.engines]
    assert sorted(engines) == sorted(spec.id for spec in registry.MODELS)
    assert registry.AIRBORNE.primary is registry.LITEPT_L_DALES
    for spec in registry.MODELS:
        classifier = registry.classifier_for_model(spec.id)
        assert spec in classifier.engines
    assert registry.get_classifier("railway") is registry.RAILWAY
    assert registry.get_classifier("power_lines") is registry.POWER_LINES


def test_locked_classifiers_point_to_the_course_and_keep_their_models():
    # Railway and Power lines are members' classifiers: without a licence on
    # this computer they are locked. The free classifiers are untouched.
    assert not registry.AIRBORNE.locked and not registry.MOBILE_MAPPING.locked
    assert registry.RAILWAY.locked and registry.POWER_LINES.locked
    # The railway model stays declared (legacy MODEL index 3, saved codes keep
    # their meaning); like Power lines it has no public weights address.
    assert registry.RAILWAY.engines == (registry.LITEPT_L_RAIL,)
    assert registry.RAILWAY.primary is registry.LITEPT_L_RAIL
    assert registry.MODELS[3] is registry.LITEPT_L_RAIL
    assert registry.LITEPT_L_RAIL.weights_urls == () and registry.LITEPT_L_RAIL.licensed
    assert registry.LITEPT_L_POWER.weights_urls == () and registry.LITEPT_L_POWER.licensed
    assert registry.POWER_LINES.engines == (registry.LITEPT_L_POWER,)
    assert registry.POWER_LINES.primary is registry.LITEPT_L_POWER
    licence_config = load_plugin_module("core.licence_config")
    for classifier in (registry.RAILWAY, registry.POWER_LINES):
        # Each has the page of its own licence: a plain HTTPS address.
        assert classifier.access_url == licence_config.PURCHASE_URLS[classifier.id]
        assert classifier.access_url.startswith("https://") and "?" not in classifier.access_url
        assert "licence key" in classifier.access and "one year" in classifier.access
        for text in (classifier.access, classifier.access_line, classifier.access_button):
            assert "Cohort" not in text and "Maven" not in text and "subscription" not in text
        assert (" 1. Buy a licence: " + classifier.access_url + " 2. Enter your key") in classifier.access_message()
        assert classifier.access_button == "Buy a licence"
        assert licence_config.KEY_BUTTON == "Enter your key"
        assert classifier.access_line == "A licence key unlocks this model for one year."
    assert registry.RAILWAY.access_url != registry.POWER_LINES.access_url
    assert licence_config.RELAY_URL.startswith("https://")
    # No resolution is shown for any model.
    assert all(" cm" not in spec.display_name + spec.description for spec in registry.MODELS)
    # No name of an architecture or of an upstream work in what a user reads of a
    # model or a classifier (they are credited in core/credits.py).
    words = ("litept", "segformer", "treeaibox", "urbanfiltering", "transformer", "voxel")
    for spec in registry.MODELS:
        shown = " ".join((spec.display_name, spec.short_name, spec.description, spec.licence,
                          spec.attribution, spec.public_id, spec.engine_name,
                          spec.class_summary)).lower()
        assert not [word for word in words if word in shown], shown
        card = spec.config_path.read_text(encoding="utf-8")
        if spec.family == "litept":
            import json as _json
            assert _json.loads(card)["display_name"] == spec.short_name
    for classifier in registry.CLASSIFIERS:
        shown = " ".join((classifier.display_name, classifier.description,
                          classifier.access, classifier.access_line)).lower()
        assert not [word for word in words if word in shown], shown
    # Written in output files since 1.4.1: a file format, pinned here.
    assert [spec.public_id for spec in registry.MODELS] == [
        "airborne-gpu", "airborne-std", "mobile-mapping", "railway", "power-lines"]
    # The two Airborne engines are named; a classifier with one model has no engine name.
    assert [spec.engine_name for spec in registry.MODELS] == [
        "NVIDIA GPU engine", "standard engine", "", "", ""]
    # An Extra Bytes description holds 32 bytes: the Airborne names fit whole.
    # Only they can write one: a model with editable codes writes the classification field.
    for spec in registry.MODELS:
        assert spec.editable_codes or len(
            f"AI classification ({spec.public_id})".encode("utf-8")) <= 32, spec.public_id
    assert all(" cm" not in classifier.description for classifier in registry.CLASSIFIERS)
    assert registry.model_locked(registry.LITEPT_L_RAIL.id)
    assert registry.model_locked(registry.LITEPT_L_POWER.id)
    for spec in (registry.LITEPT_L_DALES, registry.SEGFORMER3D_URBANFILTERING, registry.LITEPT_L_MLS):
        assert not registry.model_locked(spec.id)
    assert not registry.model_locked("unknown") and not registry.model_locked(None)
    assert [c.list_label for c in registry.CLASSIFIERS] == [
        "Airborne classifier", "Mobile mapping classifier",
        "Railway classifier (members only)", "Power lines classifier (members only)"]
    assert registry.select_engine(registry.POWER_LINES, "cuda",
                                  lambda spec, device: True) is registry.LITEPT_L_POWER
    for bad in (None, "", "unknown"):
        for lookup in (registry.get_classifier, registry.classifier_for_model):
            try:
                lookup(bad)
            except KeyError:
                pass
            else:
                raise AssertionError(f"{lookup.__name__}({bad!r}) did not raise")


def test_select_engine_prefers_litept_and_falls_back_only_for_airborne():
    def runs(ready):
        return lambda spec, device: spec.supports_device(device) and (spec.family != "litept" or ready)

    airborne, mls, rail, _power_lines = registry.CLASSIFIERS
    assert registry.select_engine(airborne, "cuda", runs(True)) is registry.LITEPT_L_DALES
    for device, ready in (("cuda", False), ("cpu", True), ("mps", True), ("cpu", False)):
        assert registry.select_engine(airborne, device, runs(ready)) is registry.SEGFORMER3D_URBANFILTERING
    # No airborne model ever replaces the mobile mapping or railway model:
    # the primary engine comes back so its gate can explain what is missing.
    for classifier, spec in ((mls, registry.LITEPT_L_MLS), (rail, registry.LITEPT_L_RAIL)):
        for device, ready in (("cuda", True), ("cuda", False), ("cpu", True), ("mps", False)):
            assert registry.select_engine(classifier, device, runs(ready)) is spec

if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL  {name}: {exc}")
    raise SystemExit(1 if failures else 0)
