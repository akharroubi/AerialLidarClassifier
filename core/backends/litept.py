"""LitePT-L backend: crop-based inference on a point cloud in metres.

Runs spatial inference on one tile at a time:

1. remove an integer origin and work in float32 metres;
2. one representative per occupied model voxel (first point in order),
   with an exact voxel-membership projection back to every raw point;
3. cover the representatives with crops of at most ``points_per_crop``
   points within ``max_radius`` (regular centres, then one crop per
   still-uncovered point), each centred, floor-referenced and voxelised
   using the model's configured geometry features;
4. average the softmax probabilities of every visit per representative,
   argmax, and project to the raw points.

The second input of the network is a height. For most models it is the
height above the lowest point of the crop. A model whose card has a
``smrf`` section (Power lines) takes the height above the ground instead:
the ground filter of ``core/ground.py`` runs once on the tile, before the
crops, with the settings of the card.

Returns plugin model class ids 1..num_classes. Airborne has 8 classes, Mobile
Mapping 9, Railway 7 and Power lines 6. These are always the zero-based network output
indices plus one, including Mobile Mapping's ground and unknown classes. Zero
remains reserved for no prediction; coverage is complete or an error is raised.

CUDA only: the plugin runs the sparse convolutions of spconv on NVIDIA CUDA
GPUs. On GPU generations newer than spconv's compiled kernels (RTX 50
series with the CUDA 12.6 build), the NVIDIA driver compiles spconv's PTX
code on first use; ``load()`` does that work up front and says so.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import logging

from ..native_libraries import load_library

_LOG = logging.getLogger(__name__)

# Class names in the Airborne output order.
LITEPT_CLASS_NAMES = (
    "ground", "vegetation", "cars", "trucks",
    "power_lines", "fences", "poles", "buildings",
)


def _positive(value, label):
    if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
        raise ValueError(f"{label} must be a positive finite number")
    return value


class LitePTBackend:
    """Load once per run, predict per tile."""

    family = "litept"
    supported_devices = ("cuda",)

    def __init__(self, config_path, weights_path, log=None):
        self.config_path = Path(config_path)
        self.weights_path = Path(weights_path)
        # Messages worth showing the user (crop budget changes, OOM retries).
        self.log = log if log is not None else (lambda message: None)
        # The subset of those that can change the result (less context per
        # crop): the dock shows them visibly at the end of the run.
        self.notices = []
        self.card = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.architecture = dict(self.card["architecture"])
        self.num_classes = int(self.card["num_classes"])
        self.in_channels = int(self.card.get("in_channels", 2))
        self.grid_size = float(_positive(self.card["grid_size"], "grid_size"))
        evaluation = self.card["eval"]
        self.points_per_crop = int(_positive(evaluation["points_per_crop"], "points_per_crop"))
        self.max_radius = float(_positive(evaluation["max_radius"], "max_radius"))
        self.center_spacing = float(_positive(evaluation.get(
            "center_spacing", 2 * self.max_radius / (math.sqrt(3) * 1.1)
        ), "center_spacing"))
        self.amp = bool(evaluation.get("amp", False))
        # Settings of the ground filter for a model that takes the height
        # above ground as its second input; None for the other models.
        self.smrf = dict(self.card["smrf"]) if self.card.get("smrf") else None
        low, high = self.card.get("height_range", (-5.0, 150.0))
        self.height_range = (float(low), float(high))
        # The ground of the whole file, when the file is processed in tiles
        # (see prepare_ground); None: each predict() computes its own.
        self.ground = None
        self._ground_origin = None
        self.model = None
        self.device = None
        # The allocator mode of the run that made this backend (one of
        # cuda_allocator.MODES), taken when the run was created; None: the
        # user's preference as it is when the model is loaded.
        self.allocator_mode = None
        # Integer origin (metres) of the whole file when it is processed in
        # tiles: see set_reference_origin. None: each call uses its own.
        self.reference_origin = None

    @property
    def context_buffer_m(self) -> float:
        """Buffer a tile needs so that its core gets the crops of an untiled
        run (with the file's origin, see set_reference_origin).

        A core point is reached by crops centred up to one radius away; the
        regular centre of a grid cell is the first point of the cell, so the
        whole cell (one centre spacing) must be in the tile; and the "fill"
        crops centred on points that no regular crop reached depend on the
        coverage up to one more radius away. Hence two radii plus one
        spacing. Measured in 1.3.3 (Airborne, 60 m and 40 m tiles): 67
        labels of 1.08 M differ at radius + spacing, none at this value.

        Not a guarantee: the fill crops are placed one after another in
        cloud order, each where the previous ones left a gap, so on dense
        data (where fill crops do much of the covering) a tile window can
        move them further than any buffer and change labels, mostly near
        tile edges and sometimes further (Power lines, a dense corridor test
        file: 0.055 % of the labels with automatic tiles, 0.14 % with 100 m
        tiles). The placement is kept as it is, so that untiled results stay
        those of the published versions. Valid after load(), which may
        reduce the crops on small GPUs."""
        return 2.0 * float(self.max_radius) + float(self.center_spacing)

    def set_reference_origin(self, origin) -> None:
        """Use the file's origin for every following predict() call.

        predict() works in metres from an integer origin, and its regular
        crop centres are cells of a grid anchored there. With each tile's
        own origin, tiles placed their crops differently from an untiled
        run and tiling changed about 0.5 % of the labels; with the file's
        origin (the floor of its minimum, what an untiled run uses) every
        tile places them exactly where the untiled run does: measured in
        1.3.3, tiled Mobile Mapping labels identical to untiled. Integer
        metres keep the voxel grid aligned. None restores the default.
        """
        self.reference_origin = None if origin is None else np.floor(
            np.asarray(origin, dtype=np.float64))

    # ------------------------------------------------------------------
    # One ground for a file processed in tiles
    # ------------------------------------------------------------------
    # The ground filter is not local: what it calls ground can depend on
    # parts of the scene hundreds of metres away (measured: heights changed
    # by more than 20 cm up to 210 m from a cut). So the tiles of a file do
    # not each compute their own ground: the ground is computed once on the
    # whole file and every tile reads its heights from it. The ground is then
    # the same in every tile; the labels can still differ a little from an
    # untiled run (see context_buffer_m).

    @property
    def needs_ground(self) -> bool:
        """True for a model whose second input is the height above ground."""
        return self.smrf is not None

    def prepare_ground(self, xyz_m) -> None:
        """The whole file is in memory: compute its ground now. The following
        predict() calls (its tiles) take their heights from it. Does nothing
        for a model that does not use the height above ground."""
        if self.smrf is None:
            return
        from ..ground import smrf
        xyz = np.asarray(xyz_m, dtype=np.float64)
        origin = np.floor(xyz.min(axis=0))
        local = np.empty(xyz.shape, dtype=np.float32)
        for start in range(0, len(xyz), _CHUNK):
            local[start:start + _CHUNK] = xyz[start:start + _CHUNK] - origin
        try:
            model = smrf(local, **self.smrf)[2]
        except ValueError as exc:
            raise self._ground_failure(exc) from exc
        self.set_ground(model, origin)

    def ground_builder(self, lows, highs):
        """For a file that is not in memory: an object to feed with every
        point of the file, twice (``core.ground.GroundBuilder``), whose
        ``finish()`` result goes to ``set_ground`` with its ``origin``.
        ``None`` for a model that does not use the height above ground."""
        if self.smrf is None:
            return None
        from ..ground import GroundBuilder
        try:
            return GroundBuilder(lows, highs, **self.smrf)
        except ValueError as exc:
            raise self._ground_failure(exc) from exc

    def set_ground(self, model, origin) -> None:
        """``model``: the ground of the whole file, in metres from ``origin``
        (an integer origin, which also becomes the reference origin)."""
        self.ground = model
        self._ground_origin = np.floor(np.asarray(origin, dtype=np.float64))
        self.reference_origin = self._ground_origin.copy()

    def clear_ground(self) -> None:
        self.ground = None
        self._ground_origin = None

    def _the_name(self) -> str:
        """The model's name as the subject of a sentence."""
        name = self.card.get("display_name")
        return f"The {name}" if name else "This model"

    def _name_in_sentence(self) -> str:
        """The model's name inside a sentence."""
        name = self.card.get("display_name")
        return f"the {name}" if name else "this model"

    def _ground_failure(self, exc) -> RuntimeError:
        return RuntimeError(
            f"{self.card.get('display_name', 'The model')}: the height above ground could not "
            f"be computed ({exc}). The model needs ground returns, and a cloud whose extent "
            "fits one 1 m raster (cut a very large area into several files)."
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load(self, device: str = "cuda") -> None:
        import torch

        name = self._the_name()
        if device != "cuda":
            raise RuntimeError(
                f"{name} runs on NVIDIA CUDA GPUs only." + self._fallback_hint()
            )
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"{name} needs a CUDA GPU but this torch build has none. "
                "Reinstall the dependencies with Plugins > Repair dependencies "
                "(GPU installation)." + self._fallback_hint()
            )
        try:
            load_library("spconv.pytorch")
        except ImportError as exc:
            raise RuntimeError(
                f"{name} needs the spconv package, which is not installed "
                "in the plugin environment. " + _spconv_install_advice(torch)
                + self._fallback_hint()
            ) from exc
        # One fixed kernel per convolution shape, so that the labels do not
        # depend on spconv's timing of its kernels in this session.
        from ..spconv_kernels import pin_fp32_kernel
        pin_fp32_kernel(self.log)

        from ..litept.model import LitePT

        architecture = dict(self.architecture)
        architecture["in_channels"] = self.in_channels
        architecture["enc_mode"] = False
        backbone = LitePT(**architecture)
        out_channels = int(architecture["dec_channels"][0])
        head = torch.nn.Linear(out_channels, self.num_classes)

        from ...utils.weights import verified_weights
        with verified_weights(self.weights_path, self.card["id"]) as weights:
            state = torch.load(weights, map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise RuntimeError(f"The weights file of {self._name_in_sentence()} does not contain a state "
                               "dictionary.")
        backbone_state = {
            key[len("backbone."):]: value for key, value in state.items()
            if key.startswith("backbone.")
        }
        head_state = {
            key[len("seg_head."):]: value for key, value in state.items()
            if key.startswith("seg_head.")
        }
        if not backbone_state or not head_state:
            raise RuntimeError(
                f"The weights file of {self._name_in_sentence()} does not look like the weights of "
                "this model (expected tensors are missing)."
            )
        # Released weights use float16 storage; inference uses float32
        # parameters (attention casts to half internally).
        backbone.load_state_dict(
            {k: v.float() if v.is_floating_point() else v for k, v in backbone_state.items()},
            strict=True,
        )
        head.load_state_dict({k: v.float() for k, v in head_state.items()}, strict=True)

        # Before the first GPU allocation: the standard allocator on Windows
        # and on drivers without virtual memory management (shared vGPUs),
        # expandable segments elsewhere, or what the user chose in the
        # settings. A driver that refuses expandable segments anyway is
        # handled by a switch to the standard allocator and one retry.
        from ..cuda_allocator import (
            configure_cuda_allocator, recover_from_allocator_failure, restart_advice)
        configure_cuda_allocator(torch, log=self.log, mode=self.allocator_mode)

        try:
            backbone.to(device)
            head.to(device)
        except RuntimeError as exc:
            if not recover_from_allocator_failure(torch, exc, self.log):
                raise
            try:
                backbone.to(device)
                head.to(device)
            except RuntimeError as retry_exc:
                raise restart_advice(retry_exc) from retry_exc
        backbone.eval()
        head.eval()
        # Disable every serialization shuffle, including GridPooling's,
        # to keep inference deterministic.
        for module in backbone.modules():
            if hasattr(module, "shuffle_orders"):
                module.shuffle_orders = False
        self.model = (backbone, head)
        self.device = device

        # Each model has its own spatial context and memory requirements.
        # Retain the Airborne policy when no card profiles are present.
        try:
            total_gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        except Exception:
            total_gb = 0.0
        self._configure_crop_budget(total_gb)

        # spconv's kernels are compiled for GPU generations up to the one
        # its wheel knows; a newer GPU runs them through the driver's PTX
        # compiler, which takes seconds the first time. Do it now, with a
        # message, instead of silently inside the first crop of the run.
        build = spconv_build_needing_compilation(torch)
        if build is not None:
            self._compile_spconv_kernels(torch, build)

        # A GPU between two compiled capabilities (6.1: GTX 10 series, Quadro
        # P series) gets the kernels of its generation; one older than every
        # compiled capability has none. Both run one crop now, so a card that
        # cannot run them is named here and not inside the first file.
        from ..spconv_kernels import SAME_GENERATION, UNCOMPILED, use_compiled_kernels
        route, capability, used = use_compiled_kernels(torch, self.log)
        if route in (SAME_GENERATION, UNCOMPILED):
            self._check_spconv_kernels(torch, route, capability, used)

    def _configure_crop_budget(self, total_gb: float) -> None:
        """Apply a model-specific conservative budget for smaller GPUs."""
        profiles = self.card["eval"].get("low_memory_profiles")
        if profiles is not None:
            for profile in sorted(profiles, key=lambda item: item["below_gb"]):
                if 0 < total_gb < float(profile["below_gb"]):
                    points = min(self.points_per_crop, int(profile["points_per_crop"]))
                    radius = min(self.max_radius, float(profile["max_radius"]))
                    spacing = min(self.center_spacing, float(profile["center_spacing"]))
                    self._notice(
                        f"{self.card['display_name']}: GPU has {total_gb:.1f} GB; "
                        f"using {points:,}-point / {radius:g} m crops with less context "
                        "than the standard inference settings."
                    )
                    self._set_crop_budget(points, radius, spacing)
                    break
        elif 0 < total_gb < 7.5 and self.points_per_crop > 35_000:
            self._notice(
                f"{self.card.get('display_name', 'The model')}: GPU has {total_gb:.1f} GB, using 35 000-point / "
                "20 m crops instead of 70 000 / 30 m (less context per crop)."
            )
            self._set_crop_budget(35_000, 20.0)

    def _notice(self, message: str) -> None:
        """Log a message that can change the result and keep it for the
        visible summary at the end of the run."""
        self.log(message)
        if message not in self.notices:
            self.notices.append(message)

    def _set_crop_budget(self, points_per_crop: int, max_radius: float,
                         center_spacing: Optional[float] = None) -> None:
        self.points_per_crop = int(points_per_crop)
        self.max_radius = float(max_radius)
        self.center_spacing = (float(center_spacing) if center_spacing is not None
                               else 2 * self.max_radius / (math.sqrt(3) * 1.1))

    def _fallback_hint(self) -> str:
        """Advice for when this model cannot run: only the Airborne classifier
        has another engine; mobile mapping and railway data need this model."""
        try:
            from ..registry import classifier_for_model
            classifier = classifier_for_model(self.card.get("id"))
        except (ImportError, KeyError):
            return ""
        others = [spec for spec in classifier.engines if spec.id != self.card.get("id")]
        if not others:
            return ""
        engine = others[0].engine_name or "other engine"
        return (f" The {classifier.display_name} can run its {engine} "
                "instead: untick Use GPU in the dock; in Processing, run "
                "'Classify LiDAR point cloud' (aeriallidar:classify_point_cloud) on the "
                "CPU device, or with the 1.0-1.2 algorithm (aeriallidar:classify_lidar) "
                "choose MODEL=1.")

    def unload(self) -> None:
        self.model = None
        try:
            import torch
            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            _LOG.debug("Ignored non-fatal error", exc_info=True)
        self.device = None

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(
        self,
        xyz_m: np.ndarray,
        progress_callback: Optional[Callable[[float], None]] = None,
        cancel_callback: Optional[Callable[[], bool]] = None,
    ) -> np.ndarray:
        """Return one plugin model class id (1..num_classes) per input point."""
        import torch
        from scipy.spatial import cKDTree

        if self.model is None:
            raise RuntimeError("The backend must be loaded before predict()")
        xyz = np.asarray(xyz_m, dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
            raise ValueError("Expected a nonempty (N, 3) array of metres")
        n_points = len(xyz)
        for start in range(0, n_points, _CHUNK):
            if not np.isfinite(xyz[start:start + _CHUNK]).all():
                raise ValueError("Input coordinates contain NaN or infinite values")

        # float32 metres from an integer origin, converted chunk by chunk:
        # the same values as (xyz - origin).astype(float32) without a full
        # float64 temporary (24 B per point on tiles of 100 M points).
        origin = (np.floor(xyz.min(axis=0)) if self.reference_origin is None
                  else self.reference_origin)
        local = np.empty(xyz.shape, dtype=np.float32)
        for start in range(0, n_points, _CHUNK):
            local[start:start + _CHUNK] = xyz[start:start + _CHUNK] - origin
        del xyz

        # Height above ground of every point, for the models that take it.
        heights = None
        if self.smrf is not None and self.ground is not None:
            # A tile of a file whose ground was computed on the whole file.
            if not np.array_equal(origin, self._ground_origin):
                raise RuntimeError("The ground of the file and its tiles do not share one origin.")
            heights = self.ground.hag(local)
        elif self.smrf is not None:
            from ..ground import smrf
            try:
                heights = smrf(local, **self.smrf)[1]
            except ValueError as exc:
                # No ground cell at all, or an extent too large for one raster.
                raise self._ground_failure(exc) from exc

        keep, projection = _voxel_partition(local, self.grid_size)
        cloud = np.ascontiguousarray(local[keep])
        cloud_heights = None if heights is None else np.ascontiguousarray(heights[keep])
        del local, heights
        n_cloud = len(cloud)
        tree = cKDTree(cloud)

        sums = np.zeros((n_cloud, self.num_classes), dtype=np.float32)
        visits = np.zeros(n_cloud, dtype=np.uint32)
        k = min(self.points_per_crop, n_cloud)
        # Crop neighbours: the k nearest within max_radius. Bounding the search
        # by the radius returns the same points (measured in 1.3.3: identical
        # selections for 600 crops of real street data) and skips the far
        # ones: 16 % faster on dense street data, about 10 times faster
        # searches in sparse areas.
        search_bound = float(np.nextafter(self.max_radius, np.inf))

        def report(done, planned):
            if progress_callback is not None:
                # Fill crops are unknown in advance; keep a little headroom.
                progress_callback(min(99.0, 100.0 * done / max(planned * 1.15, 1)))

        oom_error = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
        from ..cuda_allocator import (
            looks_like_allocator_failure, recover_from_allocator_failure,
            release_cache_if_tight, restart_advice)
        recovered = False

        def forward_crop(selected: np.ndarray, center: np.ndarray) -> np.ndarray:
            coord = cloud[selected] - center.astype(np.float32)
            return self._forward_crop(
                coord, None if cloud_heights is None else cloud_heights[selected])

        def run_crop(index: int) -> None:
            nonlocal k, recovered
            if cancel_callback is not None and cancel_callback():
                raise InterruptedError()
            center = cloud[index]
            while True:
                distances, indices = tree.query(center, k=k, distance_upper_bound=search_bound)
                distances = np.atleast_1d(distances)
                indices = np.atleast_1d(indices)
                selected = indices[distances <= self.max_radius]
                if not len(selected):
                    selected = np.array([index], dtype=np.int64)
                if cloud_heights is not None:
                    # These models take each crop in cloud order (the other
                    # models keep the order of the search, as in the
                    # published versions).
                    selected = np.sort(selected)
                try:
                    probabilities = forward_crop(selected, center)
                    # Standard allocator: cached memory goes back to the card
                    # when the card runs short, before it spills into shared
                    # system memory.
                    release_cache_if_tight(torch)
                    break
                except oom_error as exc:
                    if not isinstance(exc, oom_error) and "out of memory" not in str(exc).lower():
                        raise
                    # Halve the crop for the rest of the run rather than
                    # dying: less context per crop, same coverage.
                    torch.cuda.empty_cache()
                    if k <= 5_000:
                        raise RuntimeError(
                            f"{self._the_name()} ran out of GPU "
                            f"memory even with {k:,}-point crops. Close other GPU "
                            "applications and run again." + self._fallback_hint()
                        ) from exc
                    k = max(5_000, k // 2)
                    self.points_per_crop = k
                    self._notice(
                        f"{self.card.get('display_name', 'The model')}: GPU out of memory; retrying with "
                        f"{k:,}-point crops (less context per crop) for the rest of the run."
                    )
                except RuntimeError as exc:
                    # The driver refused expandable segments mid-run: the
                    # standard allocator takes over and the crop is retried
                    # once; a second failure is not an allocator problem.
                    if not recovered and recover_from_allocator_failure(torch, exc, self.log):
                        recovered = True
                        continue
                    if recovered and looks_like_allocator_failure(exc):
                        raise restart_advice(exc) from exc
                    raise
            sums[selected] += probabilities
            visits[selected] += 1

        centres = list(_regular_center_indices(cloud, self.center_spacing))
        planned = len(centres)
        for done, centre in enumerate(centres, start=1):
            run_crop(centre)
            if done % 10 == 0 or done == planned:
                report(done, planned)

        # Fill: every representative must be visited at least once.
        done = planned
        chunk = 1_000_000
        for start in range(0, n_cloud, chunk):
            uncovered = np.flatnonzero(visits[start:start + chunk] == 0)
            for offset in uncovered:
                centre = start + int(offset)
                if visits[centre] == 0:
                    run_crop(centre)
                    done += 1
                    if done % 10 == 0:
                        report(done, planned)
        if np.any(visits == 0):
            raise RuntimeError("Model coverage is incomplete; refusing to write a result")

        sums /= visits[:, None]
        cloud_class = (sums.argmax(axis=1) + 1).astype(np.int32)
        if progress_callback is not None:
            progress_callback(100.0)
        return cloud_class[projection]

    def _forward_crop(self, coord: np.ndarray, heights: Optional[np.ndarray] = None) -> np.ndarray:
        """Class probabilities for one crop (float32 metres relative to its
        centre), one row per input point, through the loaded model.
        ``heights``: the height above ground of each point, for the models
        that take it."""
        import torch

        backbone, head = self.model
        device = torch.device(self.device)
        packed = _prepare_crop(coord, self.grid_size, heights, self.height_range)
        batch = {
            "coord": torch.from_numpy(packed["coord"]).to(device),
            "feat": torch.from_numpy(packed["feat"]).to(device),
            "grid_coord": torch.from_numpy(packed["grid_coord"]).to(device),
            "offset": torch.tensor([len(packed["coord"])], dtype=torch.long, device=device),
            "grid_size": self.grid_size,
        }
        with torch.inference_mode():
            if self.amp:
                with torch.autocast("cuda", dtype=torch.float16):
                    point = backbone(batch)
            else:
                point = backbone(batch)
            logits = head(point.feat.float())
        probabilities = logits.softmax(dim=1).cpu().numpy()
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("Non-finite inference probabilities")
        return probabilities[packed["inverse"]]

    def _compile_spconv_kernels(self, torch, build: str) -> float:
        """Run one synthetic crop so the driver compiles spconv's kernels for
        this GPU now (RTX 50 series with the CUDA 12.6 build). The compiled
        code stays in the driver's cache, so later sessions start faster.
        Returns the seconds it took."""
        import time

        name = self.card.get("display_name", "The model")
        cuda = _cuda_label(build)
        self.log(
            f"{name}: spconv's CUDA {cuda} kernels have no native build for this "
            f"GPU generation ({torch.cuda.get_device_name(0)}); the NVIDIA driver "
            "compiles them now, which can take 10 to 30 s the first time."
        )
        from ..cuda_allocator import recover_from_allocator_failure

        start = time.monotonic()
        try:
            try:
                self._forward_crop(_synthetic_crop(self.grid_size, self.max_radius))
            except RuntimeError as exc:
                # A driver refusing expandable segments is an allocator
                # problem, not a kernel one: standard allocator, one retry.
                if not recover_from_allocator_failure(torch, exc, self.log):
                    raise
                self._forward_crop(_synthetic_crop(self.grid_size, self.max_radius))
            torch.cuda.synchronize()
        except Exception as exc:
            detail = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
            raise RuntimeError(
                f"{self._the_name()} could not run spconv's CUDA {cuda} kernels on this GPU "
                f"({type(exc).__name__}: {detail}). Update the NVIDIA driver, then "
                "run again; if it persists, report it on the issue tracker with "
                "the plugin log." + self._fallback_hint()
            ) from exc
        elapsed = time.monotonic() - start
        self.log(f"{name}: spconv kernels ready ({elapsed:.1f} s).")
        return elapsed

    def _check_spconv_kernels(self, torch, route: str, capability, used) -> float:
        """Run one synthetic crop on a GPU whose compute capability has no
        compiled spconv kernels of its own: with the kernels of its
        generation (``used``), or, when spconv has none it can run, with
        spconv's own run-time compilation. Returns the seconds it took."""
        import time

        from ..cuda_allocator import recover_from_allocator_failure
        from ..spconv_kernels import UNCOMPILED

        name = self.card.get("display_name", "The model")
        gpu = f"{torch.cuda.get_device_name(0)}, compute capability {capability[0]}.{capability[1]}"
        if route == UNCOMPILED:
            self.log(
                f"{name}: spconv has no compiled kernels for this GPU ({gpu}); it "
                "tries to compile them now, which needs the NVIDIA CUDA Toolkit "
                "on this computer."
            )
        start = time.monotonic()
        try:
            try:
                self._forward_crop(_synthetic_crop(self.grid_size, self.max_radius))
            except RuntimeError as exc:
                # A driver refusing expandable segments is an allocator
                # problem, not a kernel one: standard allocator, one retry.
                if not recover_from_allocator_failure(torch, exc, self.log):
                    raise
                self._forward_crop(_synthetic_crop(self.grid_size, self.max_radius))
            torch.cuda.synchronize()
        except Exception as exc:
            detail = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
            if route == UNCOMPILED:
                raise RuntimeError(
                    f"{self._the_name()} cannot run on this GPU ({gpu}): spconv has no "
                    "kernels for this GPU generation and could not compile them "
                    f"({type(exc).__name__}: {detail}). It needs an NVIDIA GPU of "
                    "compute capability 6.0 or higher (GeForce GTX 10 series and "
                    "newer)." + self._fallback_hint()
                ) from exc
            raise RuntimeError(
                f"{self._the_name()} could not run spconv's kernels of compute capability "
                f"{used[0]}.{used[1]} on this GPU ({gpu}) "
                f"({type(exc).__name__}: {detail}). Update the NVIDIA driver, then "
                "run again; if it persists, report it on the issue tracker with "
                "the plugin log." + self._fallback_hint()
            ) from exc
        elapsed = time.monotonic() - start
        self.log(f"{name}: spconv kernels ready ({elapsed:.1f} s).")
        return elapsed


def installed_spconv_build() -> Optional[str]:
    """The CUDA tag of the installed spconv distribution (``"cu126"``), or
    ``None`` when no spconv-cuXXX distribution is installed."""
    try:
        from importlib import metadata
        for dist in metadata.distributions():
            dist_name = (dist.metadata["Name"] or "").lower()
            if dist_name.startswith("spconv-cu"):
                return dist_name[len("spconv-"):]
    except Exception:
        _LOG.debug("Could not inspect the spconv distribution", exc_info=True)
    return None


def _cuda_label(build: str) -> str:
    """``"cu126"`` -> ``"12.6"``."""
    digits = build[2:] if build.startswith("cu") else build
    return f"{digits[:2]}.{digits[2:]}" if len(digits) > 2 else digits


# Newest GPU compute capability (major) with native kernels in spconv's
# wheels: every published build (cu118 to cu126) stops at Hopper (9.x).
# Blackwell (10.x datacenter, 12.x GeForce RTX 50) runs the embedded PTX.
_SPCONV_NATIVE_MAJOR = 9


def spconv_build_needing_compilation(torch, device_index: int = 0) -> Optional[str]:
    """The installed spconv build when this GPU is newer than its compiled
    kernels (the driver then compiles PTX on first use), else ``None``."""
    try:
        major = int(torch.cuda.get_device_capability(device_index)[0])
    except Exception:
        return None
    if major <= _SPCONV_NATIVE_MAJOR:
        return None
    return installed_spconv_build()


def _spconv_install_advice(torch) -> str:
    """Why spconv is missing and what to do, by torch's CUDA build."""
    cuda = str(getattr(getattr(torch, "version", None), "cuda", "") or "")
    if cuda.startswith("12.8") or cuda.startswith("13"):
        return ("spconv has no build for CUDA " + cuda + "; on RTX 50 series GPUs the "
                "plugin installs its CUDA 12.6 build. Use Plugins > Repair dependencies "
                "to add it to the environment.")
    return "Use Plugins > Repair dependencies to install it."


def _synthetic_crop(grid_size: float, max_radius: float, points: int = 4000) -> np.ndarray:
    """A small deterministic crop (float32 metres, centred) exercising the
    same kernels as real data: a 'ground' slab with scattered objects."""
    rng = np.random.default_rng(0)
    radius = float(min(max_radius, max(4.0, 60.0 * grid_size)))
    xy = rng.uniform(-radius, radius, size=(points, 2)).astype(np.float32)
    z = np.where(rng.random(points) < 0.7,
                 rng.normal(0.0, 0.05, points),
                 rng.uniform(0.0, 8.0, points)).astype(np.float32)
    return np.column_stack([xy, z]).astype(np.float32)


# ---------------------------------------------------------------------------
# Geometry helpers (numpy only)
# ---------------------------------------------------------------------------

# Rows per step for the chunked conversions (bounds the temporaries).
_CHUNK = 4_000_000


def _voxel_cells(local: np.ndarray, start: int, grid_size: float) -> np.ndarray:
    """Integer voxel coordinates of one chunk, as floor(float64(local) / grid)."""
    chunk = local[start:start + _CHUNK].astype(np.float64)
    chunk /= float(grid_size)
    np.floor(chunk, out=chunk)
    # A float beyond the int64 range would wrap silently in the cast below.
    if len(chunk) and (chunk.max() >= 2.0 ** 62 or chunk.min() <= -2.0 ** 62):
        raise ValueError("Cloud extent too large for a 64-bit voxel key at this grid size")
    return chunk.astype(np.int64)


def _voxel_partition(local: np.ndarray, grid_size: float):
    """Representatives (first point per occupied voxel, in file order) and the
    raw -> representative index.

    Same result as np.unique(keys, return_index=True, return_inverse=True)
    on the voxel keys followed by a stable renumbering, at about half the
    peak memory on large tiles (measured: 89 to 44 B per point on 16 M
    points; little change below the 4 M-point chunk) (GitHub issue 10: a
    211 M-point tile needed more than 20 GB here). The keys are built chunk
    by chunk, the stable sort gives the first occurrence of each key, and
    the projection is stored as int32.
    """
    n = len(local)
    lo = np.full(3, np.iinfo(np.int64).max, dtype=np.int64)
    hi = np.full(3, np.iinfo(np.int64).min, dtype=np.int64)
    for start in range(0, n, _CHUNK):
        cells = _voxel_cells(local, start, grid_size)
        lo = np.minimum(lo, cells.min(axis=0))
        hi = np.maximum(hi, cells.max(axis=0))
    span = hi - lo + 1
    if int(span[0]) * int(span[1]) * int(span[2]) >= 2 ** 62:
        raise ValueError("Cloud extent too large for a 64-bit voxel key at this grid size")
    keys = np.empty(n, dtype=np.int64)
    for start in range(0, n, _CHUNK):
        cells = _voxel_cells(local, start, grid_size)
        cells -= lo
        keys[start:start + _CHUNK] = (cells[:, 0] * span[1] + cells[:, 1]) * span[2] + cells[:, 2]
    del cells

    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    starts = np.empty(n, dtype=bool)
    starts[:1] = True
    np.not_equal(keys[1:], keys[:-1], out=starts[1:])
    del keys
    first = order[starts]
    group = np.cumsum(starts, dtype=np.int64)
    del starts
    group -= 1
    inverse = np.empty(n, dtype=np.int64)
    inverse[order] = group
    del order, group

    # Renumber so that representatives keep file order (stable, like the reference).
    renumber = np.argsort(first, kind="stable")
    rank = np.empty_like(renumber)
    rank[renumber] = np.arange(len(renumber))
    projection = np.empty(n, dtype=np.int32 if len(rank) < 2 ** 31 else np.int64)
    for start in range(0, n, _CHUNK):
        projection[start:start + _CHUNK] = rank[inverse[start:start + _CHUNK]]
    return first[renumber], projection


def _prepare_crop(coord: np.ndarray, grid_size: float, heights: Optional[np.ndarray] = None,
                  height_range=(-5.0, 150.0)) -> dict:
    """Centre, floor-reference and voxelise one inference crop.

    ``coord`` is float32 and already relative to the crop centre. Returns
    the unique-voxel ``coord`` / ``feat`` / ``grid_coord`` arrays and the
    ``inverse`` that maps every input point to its voxel row. The features
    are a constant and a height: above the lowest point of the crop, or
    ``heights`` (above ground, clipped to ``height_range``) when given.
    """
    coord = np.array(coord, dtype=np.float32, copy=True)
    coord -= coord.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    coord[:, 2] -= coord[:, 2].min()
    if heights is None:
        height = coord[:, 2]
    else:
        height = np.clip(np.asarray(heights, dtype=np.float32).reshape(-1),
                         float(height_range[0]), float(height_range[1]))
    feat = np.column_stack([np.ones(len(coord), dtype=np.float32), height]).astype(np.float32)

    grid = np.floor(coord.astype(np.float64) / float(grid_size)).astype(np.int64)
    grid -= grid.min(axis=0)
    if grid.max() >= 65535:
        raise ValueError("A crop exceeds the model's 16-bit serialization depth")
    radix = int(grid.max()) + 1
    keys = (grid[:, 0] * radix + grid[:, 1]) * radix + grid[:, 2]
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    return {
        "coord": np.ascontiguousarray(coord[first]),
        "feat": np.ascontiguousarray(feat[first]),
        "grid_coord": np.ascontiguousarray(grid[first].astype(np.int32)),
        "inverse": np.asarray(inverse).reshape(-1),
    }


def _regular_center_indices(points: np.ndarray, spacing: float, chunk_size: int = 200_000):
    """One representative per occupied coarse XYZ cell, in cloud order."""
    seen = set()
    for start in range(0, len(points), chunk_size):
        grid = np.floor(points[start:start + chunk_size].astype(np.float64) / spacing).astype(np.int64)
        unique, first = np.unique(grid, axis=0, return_index=True)
        for j in np.argsort(first):
            cell = (int(unique[j, 0]), int(unique[j, 1]), int(unique[j, 2]))
            if cell not in seen:
                seen.add(cell)
                yield start + int(first[j])
