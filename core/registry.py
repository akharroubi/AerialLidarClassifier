"""The models the plugin can run, declared once.

Every entry says where its weights come from (URLs, SHA-256), which bundled
configuration file describes it, how its class ids map to ASPRS codes,
which LAS dimensions and compute devices it needs, and how it is licensed.
The dock, the Processing algorithm, the model manager and the installer
all read this table; nothing else in the plugin hard-codes a model.

Users choose a classifier (Airborne, Mobile mapping, Railway, Power
lines), declared at the end of this file; each classifier runs the first
of its models (engines) that works on the computer. A classifier whose
``access`` text is set is not part of the free plugin: the dock and
Processing show where access is granted instead of running it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

from ..config import DEFAULT_CLASS_MAPPING, ClassInfo
from . import licence_config

_CORE_DIR = Path(__file__).resolve().parent
_GITHUB_RELEASES = "https://github.com/akharroubi/AerialLidarClassifier/releases/download"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    display_name: str
    family: str                       # "litept" or "segformer3d": picks the backend
    short_name: str                   # reads well after "the" in a sentence
    description: str
    resolution: str                   # human-readable voxel / grid size
    weights_filename: str
    weights_urls: Tuple[str, ...]     # tried in order; SHA-256 verified
    weights_sha256: str
    weights_size_mb: float
    config_filename: str              # bundled next to this file
    class_mapping: Dict[int, ClassInfo]
    class_summary: str                # one line for the UI
    supported_devices: Tuple[str, ...]
    required_dims: Tuple[str, ...] = ("X", "Y", "Z")
    extra_packages: Tuple[str, ...] = ()   # logical names resolved by the installer
    licence: str = ""
    attribution: str = ""
    # Kept empty since 1.4.1, in the place it had, for a script that reads
    # it or builds a ModelSpec by position: the works a model builds on, and
    # their links, are in core/credits.py.
    homepage: str = ""
    # The user can choose each class's LAS code (dock dialog, Processing
    # OUTPUT_CODES_JSON). Such models write the standard classification
    # field only.
    editable_codes: bool = False
    # A members' model: with a licence on this computer its weights are
    # downloaded through the licence service (utils/model_manager.py).
    licensed: bool = False
    # New fields go after those of 1.4.0, whose order is kept.
    # The name written in output files: the provenance record and, for a
    # model that can write a field of its own (the Airborne engines), the
    # description of that Extra Bytes field, where 12 characters at most
    # fit. The id stays internal: settings, folders and the licence service
    # use it. A file format since 1.4.1: never change a value.
    public_id: str = ""
    # Set for the engines of a classifier that has more than one: how the
    # panel and the messages name the engine ("standard engine").
    engine_name: str = ""

    @property
    def config_path(self) -> Path:
        return _CORE_DIR / self.config_filename

    def supports_device(self, device: str) -> bool:
        return str(device).lower().split(":")[0] in self.supported_devices

    def device_requirement_text(self) -> str:
        if self.supported_devices == ("cuda",):
            return "NVIDIA CUDA GPU required"
        return "runs on GPU or CPU"


# ---------------------------------------------------------------------------
# Airborne, NVIDIA GPU engine (default where a CUDA GPU is present)
# ---------------------------------------------------------------------------

_LITEPT_MAPPING: Dict[int, ClassInfo] = {
    1: ClassInfo(1, "Ground", 2, "#A87E55"),
    2: ClassInfo(2, "Vegetation", 5, "#228B22"),
    3: ClassInfo(3, "Cars", 1, "#C0C0C0"),
    4: ClassInfo(4, "Trucks", 1, "#C0C0C0"),
    5: ClassInfo(5, "Power lines", 14, "#FFA500"),
    6: ClassInfo(6, "Fences", 1, "#C0C0C0"),
    7: ClassInfo(7, "Poles", 15, "#FF00FF"),
    8: ClassInfo(8, "Buildings", 6, "#FF0000"),
}

LITEPT_L_DALES = ModelSpec(
    id="litept_l_dales_10cm",
    display_name="Airborne (NVIDIA GPU engine)",
    family="litept",
    short_name="Airborne NVIDIA GPU engine",
    description=(
        "Deep-learning model for airborne LiDAR. Eight classes: "
        "ground, vegetation, cars, trucks, power lines, fences, poles and buildings."
    ),
    resolution="",
    weights_filename="litept_l_dales_10cm_ema_fp16.pth",
    weights_urls=(
        # GitHub release "v1.1.0" is tagged v1.1.
        f"{_GITHUB_RELEASES}/v1.1/litept_l_dales_10cm_ema_fp16.pth",
    ),
    weights_sha256="849ba5089e629785fd64f5166cc35f999b758c68754573bf18122a277b09592b",  # noqa: E501  # pragma: allowlist secret
    weights_size_mb=171.8,
    config_filename="litept_l_dales_10cm.json",
    class_mapping=_LITEPT_MAPPING,
    class_summary=(
        "Ground 2, Vegetation 5, Building 6, Power lines 14, Poles 15; "
        "cars, trucks and fences to 1 (Unclassified)"
    ),
    supported_devices=("cuda",),
    extra_packages=("spconv", "scipy"),
    licence="Weights CC BY-NC 4.0",
    attribution="Model weights © 2026 Abderrazzaq Kharroubi.",
    public_id="airborne-gpu",
    engine_name="NVIDIA GPU engine",
)


# ---------------------------------------------------------------------------
# Airborne, standard engine (third-party weights, see THIRD_PARTY_NOTICES.md); runs everywhere
# ---------------------------------------------------------------------------

# The v1.0 mapping lives in config.py (DEFAULT_CLASS_MAPPING) and is reused
# unchanged so existing outputs stay comparable.
_SEGFORMER_MAPPING: Dict[int, ClassInfo] = DEFAULT_CLASS_MAPPING

SEGFORMER3D_URBANFILTERING = ModelSpec(
    id="segformer3d_urbanfiltering",
    display_name="Airborne (standard engine)",
    family="segformer3d",
    short_name="Airborne standard engine",
    description=(
        "Airborne engine for computers without a compatible NVIDIA GPU. "
        "Seven classes: ground, vegetation, "
        "vehicles, wiring, fence, pole, building. Runs on CUDA, Apple MPS "
        "or CPU."
    ),
    resolution="",
    weights_filename="urbanfiltering_als_esegformer3D_112_30cm_GPU3GB.pth",
    weights_urls=(
        "https://github.com/NRCan/TreeAIBox/releases/download/v1.0/"
        "urbanfiltering_als_esegformer3D_112_30cm_GPU3GB.pth",
        f"{_GITHUB_RELEASES}/v1.0.0/urbanfiltering_als_esegformer3D_112_30cm_GPU3GB.pth",
    ),
    weights_sha256="cddb791041d46a2e7be3c53d6e94157c9af2218e7ea5595bf3134c4390c1fbc0",  # noqa: E501  # pragma: allowlist secret
    weights_size_mb=17.3,
    config_filename="model_config.json",
    class_mapping=_SEGFORMER_MAPPING,
    class_summary=(
        "Ground 2, Vegetation 5, Building 6, Wiring 14, Pole 15; "
        "vehicles and fences to 1 (Unclassified)"
    ),
    supported_devices=("cuda", "mps", "cpu"),
    licence="Third-party weights, CC BY-NC 4.0 (see the credits)",
    attribution="Third-party weights, distributed unchanged.",
    public_id="airborne-std",
    engine_name="standard engine",
)


# The plugin reserves ID 0 for points without a prediction. MLS logits 0..8
# therefore become plugin model IDs 1..9 before the output mapping is applied.
_MLS_MAPPING: Dict[int, ClassInfo] = {
    1: ClassInfo(1, "Ground", 2, "#A87E55"),
    2: ClassInfo(2, "Low vegetation", 3, "#90EE90"),
    3: ClassInfo(3, "High vegetation", 5, "#228B22"),
    4: ClassInfo(4, "Building", 6, "#FF0000"),
    5: ClassInfo(5, "Pole like", 64, "#FF00FF"),
    6: ClassInfo(6, "Vehicle", 65, "#4169E1"),
    7: ClassInfo(7, "Fence barrier", 66, "#00CED1"),
    8: ClassInfo(8, "Wire", 14, "#FFA500"),
    9: ClassInfo(9, "Unknown", 1, "#C0C0C0"),
}

LITEPT_L_MLS = ModelSpec(
    id="litept_l_mls_5cm",
    display_name="Mobile mapping model",
    family="litept",
    short_name="Mobile mapping model",
    description=(
        "Deep-learning model for mobile mapping LiDAR, using XYZ only. "
        "Nine classes: ground, "
        "low vegetation, high vegetation, building, pole-like objects, "
        "vehicles, fences/barriers, wires and unknown. Output codes are editable."
    ),
    resolution="",
    weights_filename="litept_l_mls_5cm_fp16.pth",
    weights_urls=(
        f"{_GITHUB_RELEASES}/v1.2/litept_l_mls_5cm_fp16.pth",
    ),
    weights_sha256="d2fd555c9147a01a5fac655fdccb7d4efc86b79347dff30f02f0aa4c09fffda8",  # noqa: E501  # pragma: allowlist secret
    weights_size_mb=171.8,
    config_filename="litept_l_mls_5cm.json",
    class_mapping=_MLS_MAPPING,
    class_summary=(
        "Ground 2, Low vegetation 3, High vegetation 5, Building 6, "
        "Pole like 64, Vehicle 65, Fence/barrier 66, Wire 14, Unknown 1; "
        "64–66 are editable user-defined codes"
    ),
    supported_devices=("cuda",),
    extra_packages=("spconv", "scipy"),
    licence="Weights CC BY-NC 4.0",
    attribution="Model weights © 2026 Abderrazzaq Kharroubi.",
    public_id="mobile-mapping",
    editable_codes=True,
)


# Railway logits 0..6 become plugin model IDs 1..7. Default codes follow the
# ASPRS LAS 1.4 table where a class exists: ground 2, rail 10, wire 14
# (conductor), mast/pole 15 (transmission tower, the structure that carries
# the conductors), vegetation 5 as in the airborne models. Fences have no
# ASPRS class and take 64, the first user-definable code; other objects are
# 1 (unclassified). All codes are editable.
_RAIL_MAPPING: Dict[int, ClassInfo] = {
    1: ClassInfo(1, "Ground", 2, "#A87E55"),
    2: ClassInfo(2, "Rail", 10, "#E31A1C"),
    3: ClassInfo(3, "Pole", 15, "#FF00FF"),
    4: ClassInfo(4, "Wire", 14, "#FFA500"),
    5: ClassInfo(5, "Vegetation", 5, "#228B22"),
    6: ClassInfo(6, "Fence", 64, "#00CED1"),
    7: ClassInfo(7, "Other", 1, "#C0C0C0"),
}

LITEPT_L_RAIL = ModelSpec(
    id="litept_l_rail_5cm",
    display_name="Railway model",
    family="litept",
    short_name="Railway model",
    description=(
        "Deep-learning model for railway corridor LiDAR, using XYZ only. "
        "Seven classes: ground (with track bed and platforms), rails, poles "
        "(catenary masts, portals and their supports), overhead wires, "
        "vegetation, fences and barriers, and other objects. Output codes are editable."
    ),
    resolution="",
    weights_filename="litept_l_rail_5cm_fp16.pth",
    # A members' model: it comes through the licence service only (no public address).
    weights_urls=(),
    weights_sha256="bd3356898bcf79b04996493a89f45393f8c1868a0fd2e712792179d298f27237",  # noqa: E501  # pragma: allowlist secret
    weights_size_mb=171.8,
    config_filename="litept_l_rail_5cm.json",
    class_mapping=_RAIL_MAPPING,
    class_summary=(
        "Ground 2, Rail 10, Pole 15, Wire 14, Vegetation 5, Fence 64, Other 1; "
        "every code is editable (64 is user-defined)"
    ),
    supported_devices=("cuda",),
    extra_packages=("spconv", "scipy"),
    licence="Weights under the licence of the members' models "
            "(licence key, commercial use included; the file of plugin 1.3 also CC BY-NC-SA 4.0)",
    attribution="Model weights © 2026 Abderrazzaq Kharroubi.",
    public_id="railway",
    editable_codes=True,
    licensed=True,
)

# Power lines logits 0..5 become plugin model IDs 1..6. Default codes follow
# the ASPRS LAS 1.4 table: ground 2, high vegetation 5 (as in the airborne
# models), building 6, wire 14 (conductor), pole 15 (transmission tower, the
# structure that carries the conductors). Other objects (vehicles, fences,
# small objects) are 1 (unclassified), as in the Airborne model. All codes
# are editable.
_POWER_MAPPING: Dict[int, ClassInfo] = {
    1: ClassInfo(1, "Ground", 2, "#A87E55"),
    2: ClassInfo(2, "Vegetation", 5, "#228B22"),
    3: ClassInfo(3, "Building", 6, "#FF0000"),
    4: ClassInfo(4, "Wire", 14, "#FFA500"),
    5: ClassInfo(5, "Pole", 15, "#FF00FF"),
    6: ClassInfo(6, "Other", 1, "#C0C0C0"),
}

LITEPT_L_POWER = ModelSpec(
    id="litept_l_power_20cm",
    display_name="Power lines model",
    family="litept",
    short_name="Power lines model",
    description=(
        "Deep-learning model for airborne and drone LiDAR of power line corridors, "
        "using XYZ only (the height above ground is computed by the plugin). "
        "Six classes: ground, vegetation, buildings, wires (conductors and guy "
        "wires), poles (utility poles, towers and masts) and other objects. Not "
        "meant for city centres: the upper parts of towers higher than about 60 m "
        "can be labelled as wire. Output codes are editable."
    ),
    resolution="",
    weights_filename="litept_l_power_20cm_fp16.pth",
    # A members' model: it comes through the licence service only.
    weights_urls=(),
    weights_sha256="e63bf9c8af8efcdfb0f1b507578fff8127d8829e118484e5a63b5585526e472b",  # noqa: E501  # pragma: allowlist secret
    weights_size_mb=171.8,
    config_filename="litept_l_power_20cm.json",
    class_mapping=_POWER_MAPPING,
    class_summary=(
        "Ground 2, Vegetation 5, Building 6, Wire 14, Pole 15, Other 1; "
        "every code is editable"
    ),
    supported_devices=("cuda",),
    extra_packages=("spconv", "scipy"),
    licence="Weights under the licence of the members' models "
            "(licence key, commercial use included)",
    attribution="Model weights © 2026 Abderrazzaq Kharroubi.",
    public_id="power-lines",
    editable_codes=True,
    licensed=True,
)

# Every model (engine). Append only: the legacy Processing MODEL parameter
# of 1.1 and 1.2 stores an index into this tuple.
MODELS: Tuple[ModelSpec, ...] = (
    LITEPT_L_DALES, SEGFORMER3D_URBANFILTERING, LITEPT_L_MLS, LITEPT_L_RAIL, LITEPT_L_POWER,
)
DEFAULT_MODEL_ID = LITEPT_L_DALES.id
FALLBACK_MODEL_ID = SEGFORMER3D_URBANFILTERING.id


def get_model(model_id: Optional[str]) -> ModelSpec:
    for spec in MODELS:
        if spec.id == model_id:
            return spec
    raise KeyError(f"Unknown model id: {model_id!r}")


def default_model_for_device(device: str) -> ModelSpec:
    """The model the plugin proposes: the NVIDIA GPU engine on CUDA, the
    standard engine elsewhere."""
    for spec in MODELS:
        if spec.supports_device(device):
            return spec
    return SEGFORMER3D_URBANFILTERING


# ---------------------------------------------------------------------------
# Classifiers: what the user chooses (one per acquisition type)
# ---------------------------------------------------------------------------

def _entitled(classifier_id: str) -> bool:
    """Does the licence on this computer unlock ``classifier_id``? Asked at
    every refresh, answered from the licence file alone (no network)."""
    try:
        from ..utils import licence
        return bool(licence.entitled(classifier_id))
    except Exception:
        return False


@dataclass(frozen=True)
class Classifier:
    id: str
    display_name: str
    description: str
    # Preference order: the first engine that can run on the computer is
    # used. Airborne falls back to its standard engine where the NVIDIA GPU engine cannot run
    # (no NVIDIA CUDA GPU, macOS, or no spconv build for the GPU). Empty
    # for a classifier whose model is not distributed with the plugin.
    engines: Tuple[ModelSpec, ...] = ()
    # Set when the classifier is not part of the free plugin: one sentence
    # saying what unlocks it. Processing refuses the run with it while no
    # licence on this computer covers the classifier, and it is the tooltip
    # of the panel. The panel itself shows a lock screen: ``access_line``
    # and a button to ``access_url`` (the page that presents the licence).
    access: str = ""
    access_url: str = ""
    access_button: str = licence_config.PURCHASE_BUTTON
    access_line: str = "A licence key unlocks this model for one year."

    @property
    def primary(self) -> Optional[ModelSpec]:
        return self.engines[0] if self.engines else None

    @property
    def locked(self) -> bool:
        """True when the plugin does not run this classifier here: it has no
        model in this version, or it is a members' classifier (``access``)
        and no licence on this computer covers it."""
        if not self.engines:
            return True
        return bool(self.access) and not _entitled(self.id)

    @property
    def licensed_without_model(self) -> bool:
        """A licence covers this classifier, but this version has no model for it."""
        return not self.engines and bool(self.access) and _entitled(self.id)

    @property
    def list_label(self) -> str:
        """The name shown in selectors: locked classifiers say so before a click."""
        return f"{self.display_name} (members only)" if self.locked else self.display_name

    def access_message(self) -> str:
        """The access text with the page that presents the licence, for logs
        and Processing."""
        text = self.access or f"{self.display_name}: no model is distributed with the plugin."
        if not self.access_url:
            return text
        if not licence_config.available():
            # This build has no licence service: no key can be entered in it.
            return f"{text} Buy a licence: {self.access_url}"
        return (f"{text} 1. Buy a licence: {self.access_url} 2. Enter your key in the "
                "plugin menu, \"Licence of the members' models\".")


AIRBORNE = Classifier(
    id="airborne",
    display_name="Airborne classifier",
    description=(
        "Airborne LiDAR (ALS). NVIDIA GPU engine on NVIDIA CUDA GPUs; on other "
        "computers the standard engine (GPU or CPU)."
    ),
    engines=(LITEPT_L_DALES, SEGFORMER3D_URBANFILTERING),
)
MOBILE_MAPPING = Classifier(
    id="mobile_mapping",
    display_name="Mobile mapping classifier",
    description="Street mobile mapping LiDAR (MLS). NVIDIA CUDA GPU.",
    engines=(LITEPT_L_MLS,),
)
RAILWAY = Classifier(
    id="railway",
    display_name="Railway classifier",
    description="Railway corridor LiDAR. NVIDIA CUDA GPU.",
    engines=(LITEPT_L_RAIL,),
    # A members' model since 1.3.4: a licence key unlocks it. Its ModelSpec
    # keeps the legacy Processing MODEL index 3 and the saved output codes.
    access="The Railway model is unlocked by a licence key, valid for one year.",
    access_url=licence_config.PURCHASE_URLS["railway"],
)
POWER_LINES = Classifier(
    id="power_lines",
    display_name="Power lines classifier",
    description="Power line corridor LiDAR, airborne or drone. NVIDIA CUDA GPU.",
    engines=(LITEPT_L_POWER,),
    access="The Power lines model is unlocked by a licence key, valid for one year.",
    access_url=licence_config.PURCHASE_URLS["power_lines"],
)

# Processing saves CLASSIFIER as an index: append only.
CLASSIFIERS: Tuple[Classifier, ...] = (AIRBORNE, MOBILE_MAPPING, RAILWAY, POWER_LINES)
DEFAULT_CLASSIFIER_ID = AIRBORNE.id


def get_classifier(classifier_id: Optional[str]) -> Classifier:
    for classifier in CLASSIFIERS:
        if classifier.id == classifier_id:
            return classifier
    raise KeyError(f"Unknown classifier id: {classifier_id!r}")


def classifier_for_model(model_id: Optional[str]) -> Classifier:
    """The classifier an engine belongs to (settings saved by 1.1 / 1.2)."""
    for classifier in CLASSIFIERS:
        if any(spec.id == model_id for spec in classifier.engines):
            return classifier
    raise KeyError(f"Unknown model id: {model_id!r}")


def select_engine(classifier: Classifier, device: str,
                  runs_here: Callable[[ModelSpec, str], bool]) -> Optional[ModelSpec]:
    """First engine of ``classifier`` that ``runs_here`` on ``device``.

    When none can run, the primary engine is returned so its device or
    dependency gate can explain what is missing. ``None`` for a classifier
    without engines (its ``access`` text says where the model is).
    """
    for spec in classifier.engines:
        if runs_here(spec, device):
            return spec
    return classifier.primary


def model_locked(model_id: Optional[str]) -> bool:
    """True when the classifier owning ``model_id`` is not run by the plugin.

    The legacy Processing MODEL parameter names an engine directly, so the
    lock of its classifier has to be looked up from the model side.
    """
    try:
        return classifier_for_model(model_id).locked
    except KeyError:
        return False
