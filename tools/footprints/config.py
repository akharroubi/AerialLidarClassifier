"""Parameters and class schemes.

Every length default is expressed relative to the measured point spacing
where the methodology allows it (s = 1/sqrt(rho), s95 = P95 of 2D
nearest-neighbour distances). Values tagged [D] in the methodology are
engineering defaults to be calibrated on pilot tiles.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields
import json


# --------------------------------------------------------------------------
# Class codes read from the point cloud (ASPRS standard). "building" points
# feed the roof pool; "wall_extra" classes are searched for facade points;
# "candidate" classes would be a separate pool promoted only on evidence
# (none in the standard codes).
# --------------------------------------------------------------------------
CLASS_SCHEMES: dict[str, dict] = {
    "asprs": dict(name="ASPRS", building=[6], ground=[2], vegetation=[3, 4, 5],
                  water=[9], unclassified=[1], candidate=[], bridge=[17],
                  wall_extra=[1], walls_in_building=True),
}
DEFAULT_SCHEME = "asprs"


@dataclass
class Params:
    # ---- Stage 0: tiling / provenance
    tile_buffer: float = 50.0          # m, context buffer around a tile
    seed: int = 0

    # ---- Stage 1: cleaning and role labelling
    dtm_cell: float = 1.0              # m, DTM cell for height-above-ground
    min_hag: float = 1.0               # m, drop building pts lower than this
    sor_k: int = 8                     # statistical outlier removal
    sor_nsigma: float = 2.5
    normal_k: int = 12                 # PCA neighbours for normals
    wall_slope_deg: float = 72.5       # slope above which a point is a wall
    veg_planarity: float = 0.3         # planarity below this + not last return = veg
    max_density_planes: float = 20.0   # pts/m2 cap for plane detection only

    # ---- Stage 2: instance segmentation
    cluster_eps_k: float = 2.5         # eps = k * s95
    min_pts: int = 15
    min_pts_rho_k: float = 2.0         # min pts = max(min_pts, k*rho)
    min_area: float = 2.5              # m2
    gap_min_cells: int = 10            # conservation check: building-class returns left without output are
                                       # listed from this many 1 m cells; set it to the smallest building
                                       # you want to be told about
    z_datum: str = ""                  # label of the vertical datum of the input heights (it is not read
                                       # from the file); empty = "unknown"
    gap_bridge_min: float = 1.0        # m, bridge = max(gap_bridge_min, k*s)
    gap_bridge_k: float = 3.0
    gap_bridge_dh: float = 1.0         # m, max h70 difference to bridge
    gap_ground_min_cells: int = 3      # ground cells in a gap that prove an alley (fewer = stray returns)
    cand_planar_frac: float = 0.7      # promotion rules of a candidate class
    cand_min_area: float = 10.0
    cand_min_h70: float = 2.5
    low_structure_h: float = 2.0

    # ---- Stage 3: roof planes and attached-building splitting
    plane_k: int = 15
    plane_eps: float = 0.3             # m, point-to-plane distance
    plane_normal_deg: float = 41.4
    plane_min_pts: int = 15            # scaled by rho/8 above 8 pts/m2
    flat_slope_deg: float = 5.7
    split_step: float = 1.0            # m, vertical step for a split
    split_step_frac: float = 0.7       # share of boundary with that step
    split_min_area: float = 20.0       # m2, both parts
    split_ridge_deg: float = 30.0      # ridge azimuth change -> candidate only
    # experimental; off by default: on the 12 pilot areas it over-split real buildings
    # (wings / bays at different heights)
    enable_step_split: bool = False

    # ---- Stage 4: boundary tracing
    alpha_k: float = 2.0               # r = k * s95
    alpha_grow: float = 1.25
    alpha_max_k: float = 4.0
    hole_min_area: float = 4.0         # m2
    hole_ground_frac: float = 0.5
    enable_arcs: bool = True           # arc sections (bays, stair towers) between straight walls
    arc_allow_concave: bool = False    # concave arcs (rare in buildings; false fits in rear-yard notches)
    hole_min_width: float = 2.0        # m; narrower gaps are glass/gutter slivers, not courtyards
    hole_low_drop: float = 2.5         # m below the roof rim for a first return to count as 'deep'
    hole_low_share: float = 0.6        # share of first returns in the hole that must be deep
    hole_min_depth: float = 3.0        # m, median depth of hole returns below the roof rim

    # ---- Stage 5: regularization
    line_tol_k: float = 1.0            # inlier tolerance = k * s95
    line_min_pts: int = 5
    line_min_len: float = 1.0          # m, and >= 3*s
    line_min_len_k: float = 3.0
    snap_ortho_deg: float = 12.0       # max rotation of a line snapped to the main axes
    snap_diag_deg: float = 8.0         # max rotation of a line snapped to a 45 deg direction
    # a snap may also move the line's ends by at most max(snap_max_shift, k*s95): long walls that
    # are a few degrees off keep their true angle instead of being forced to 90 / 45 deg; shape
    # models that would force a long wall beyond this are not offered for that building
    snap_max_shift: float = 0.3        # m
    snap_max_shift_k: float = 0.0       # optional extra tolerance in units of s95
    # generalisation of short walls: in the free-angle (hybrid) model a line shorter than
    # max(2.5 m, 6 s) takes the nearest main axis even beyond snap_max_shift (its ends move < 0.5 m),
    # because its measured direction is unreliable and unsnapped short lines break the assembly.
    # False = snap_max_shift is an absolute cap for every line
    snap_short_axis: bool = True
    reg_models: str = "ortho,ortho45,hybrid"   # shape families offered to the model selection
    occam_bic_margin: float = 2.0      # within this many BIC units the simpler family wins
    destair: bool = True               # replace staircases on oblique walls by one straight edge
    stair_max_step: float = 2.5        # m, longest edge counted as a stair step (and >= 6*s)
    stair_line_tol: float = 0.5        # m, stair corners must lie within max(tol, 0.6*step) of a line
    stair_min_edges: int = 3           # shortest staircase (edges) that is replaced
    snap_diag_min_len: float = 2.0
    merge_offset: float = 0.5          # m, and >= 1.5*s
    merge_offset_k: float = 1.5
    extend_lines: float = 3.0          # m, for the arrangement
    complexity_c: float = 0.89         # graph-cut data weight
    circle_compactness: float = 0.9
    circle_iou: float = 0.9
    hausdorff_admissible: float = 1.0  # m, and >= 3*s
    hausdorff_admissible_k: float = 3.0
    min_edge: float = 0.5              # m, and >= 1.5*s
    min_angle_deg: float = 20.0
    neighbour_align_deg: float = 10.0
    neighbour_align_dist: float = 100.0

    # ---- Stage 6: edge-placement compensation
    bracket_k: float = 3.0             # search exterior returns within k*s

    # ---- Stage 7: wall footprint
    wall_below_eave: float = 0.3
    wall_outside: float = 0.3
    wall_inside: float = 1.5
    wall_tol: float = 0.15
    wall_min_pts: int = 10
    wall_min_pts_per_m: float = 3.0
    wall_min_zspan: float = 1.0
    wall_min_cover: float = 0.3
    overhang_clamp_min: float = -0.2
    overhang_clamp_max: float = 1.5
    regional_min_edges: int = 30
    prior_eave: float = 0.40           # [U] placeholders
    prior_gable: float = 0.15
    prior_flat: float = 0.0
    prior_other: float = 0.15
    wall_max_area_loss: float = 0.4
    reg_part_min_area: float = 10.0    # m2: a roof section the shape model leaves out is joined back when it
    reg_part_min_width: float = 2.0    # is this large and wide and reaches beyond the fit tolerance; area 0 = off.
                                       # 10 m2 is the size from which the conservation check lists a patch
    min_notch_width: float = 0.6       # m, inward slits / notches narrower than this are closed
    wall_step_merge: float = 0.3       # m, merge wall edges left parallel and offset by less than this
    wall_jog_min: float = 0.3          # m, one straight wall line takes one overhang when its edges' estimates
                                       # differ by less than this, and a connector shorter than this between
                                       # two offset edges becomes one vertex; 0 keeps every per-edge offset
                                       # by different per-edge overhangs (removes small wall steps)

    # ---- Stage 8: attributes
    ground_ring: float = 4.0           # m, h_ground search ring
    storey_height: float = 2.65
    max_floors: int = 5
    nodata_cell: float = 0.5
    large_building_area: float = 69000.0

    # ---- runtime
    workers: int = 0                   # worker processes; 0 = one per core but one, at most 8
    # ---- robustness
    min_ground_pts: int = 100          # fewer ground returns -> GROUND_UNSUPPORTED, heights unknown
    sor_local_ratio: float = 3.0       # outlier if mean kNN distance > ratio x neighbours' median
    sparse_second_pass: bool = True    # re-cluster leftover sparse building points with their own spacing

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Params":
        data = json.loads(text)
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


@dataclass
class Spacing:
    """Point-spacing descriptors used to scale every length parameter."""
    rho: float          # pts / m2
    s: float            # 1/sqrt(rho)
    s95: float          # P95 of 2D NN distances

    @classmethod
    def from_values(cls, rho: float, s95: float) -> "Spacing":
        rho = max(rho, 1e-6)
        return cls(rho=rho, s=1.0 / rho ** 0.5, s95=s95)
