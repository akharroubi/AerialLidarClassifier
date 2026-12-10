"""Validation against reference footprints (protocol V3-V6 of the methodology).

Matching: overlap graph (>=10% of either polygon) -> relation classes
(1:0, 0:1, 1:1, 1:n, n:1, n:m); strict one-to-one Hungarian assignment at
IoU >= 0.5; ISPRS-style >50% coverage rules; block-level (dissolved
components) evaluation for terraces / merged blocks.

Metrics: completeness / correctness / quality / F1, IoU (micro/macro),
Boundary IoU, PoLiS, HD95, RMS_d, boundary F1 at tolerances, N-ratio,
C-IoU, orthogonality error, area / centroid / orientation errors, and the
overhang decomposition (translation, systematic signed offset, NMAD, best
negative buffer).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shapely
import shapely.affinity
import networkx as nx
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

from .geom import densify_boundary, polygons_of

SIZE_BINS = [0, 25, 50, 100, 250, 1000, np.inf]
SIZE_LABELS = ["<25", "25-50", "50-100", "100-250", "250-1000", ">1000"]


# ------------------------------------------------------------------ pair metrics
def _vertices(g) -> np.ndarray:
    out = []
    for p in polygons_of(g):
        for ring in [p.exterior, *p.interiors]:
            out.append(np.asarray(ring.coords)[:-1])
    return np.vstack(out) if out else np.zeros((0, 2))


def boundary_iou(P, R, d: float) -> float:
    pb = P.intersection(P.boundary.buffer(d))
    rb = R.intersection(R.boundary.buffer(d))
    u = pb.union(rb).area
    return float(pb.intersection(rb).area / u) if u > 0 else 0.0


def polis(P, R) -> float:
    vp, vr = _vertices(P), _vertices(R)
    a = shapely.distance(shapely.points(vp), R.boundary).mean() if len(vp) else np.nan
    b = shapely.distance(shapely.points(vr), P.boundary).mean() if len(vr) else np.nan
    return float(0.5 * a + 0.5 * b)


def signed_samples(P, R, step: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Signed boundary distances, positive when P is larger than R.
    Returns (distances, weights) over samples of both boundaries."""
    sp = densify_boundary(P, step)
    sr = densify_boundary(R, step)
    dp = shapely.distance(shapely.points(sp), R.boundary)
    dp = np.where(shapely.contains_xy(R, sp[:, 0], sp[:, 1]), -dp, dp)
    dr = shapely.distance(shapely.points(sr), P.boundary)
    dr = np.where(shapely.contains_xy(P, sr[:, 0], sr[:, 1]), dr, -dr)
    d = np.r_[dp, dr]
    return d, np.full(len(d), step)


def orthogonality_error(P) -> float:
    errs = []
    for p in polygons_of(P):
        c = np.asarray(p.exterior.coords)[:-1]
        if len(c) < 3:
            continue
        a = np.roll(c, 1, axis=0) - c
        b = np.roll(c, -1, axis=0) - c
        ang = np.degrees(np.arccos(np.clip((a * b).sum(1) / np.maximum(
            np.hypot(*a.T) * np.hypot(*b.T), 1e-12), -1, 1)))
        errs.append(np.abs(ang - 90 * np.round(ang / 90)))
    return float(np.mean(np.concatenate(errs))) if errs else np.nan


def main_orientation(P) -> float:
    p = max(polygons_of(P), key=lambda g: g.area)
    mrr = p.minimum_rotated_rectangle
    c = np.asarray(mrr.exterior.coords)
    e = np.diff(c, axis=0)
    i = int(np.argmax(np.hypot(*e.T)))
    return float(np.degrees(np.arctan2(e[i, 1], e[i, 0])) % 90)


def pair_metrics(P, R, step: float = 0.25, tolerances=(0.25, 0.5, 1.0)) -> dict:
    inter = P.intersection(R).area
    uni = P.union(R).area
    iou = inter / uni if uni > 0 else 0.0
    sp = densify_boundary(P, step)
    sr = densify_boundary(R, step)
    dpr = shapely.distance(shapely.points(sp), R.boundary)
    drp = shapely.distance(shapely.points(sr), P.boundary)
    hd95 = float(max(np.percentile(dpr, 95), np.percentile(drp, 95)))
    both = np.r_[dpr, drp]
    keep = both <= 3.0
    rms = float(np.sqrt(np.mean(both[keep] ** 2))) if keep.any() else np.nan
    nP, nR = len(_vertices(P)), len(_vertices(R))
    out = dict(
        iou=iou, biou_05=boundary_iou(P, R, 0.5), biou_10=boundary_iou(P, R, 1.0),
        polis=polis(P, R), hd95=hd95, rms_d=rms, rms_discard=float(1 - keep.mean()),
        mean_dist=float(np.mean(both)),
        n_ratio=nP / max(nR, 1), ciou=iou * (1 - abs(nP - nR) / max(nP + nR, 1)),
        ortho_err=orthogonality_error(P),
        darea_rel=(P.area - R.area) / R.area if R.area > 0 else np.nan,
        dx=P.centroid.x - R.centroid.x, dy=P.centroid.y - R.centroid.y,
        dorient=float(min(abs(main_orientation(P) - main_orientation(R)),
                          90 - abs(main_orientation(P) - main_orientation(R)))),
        buffer_closed=(P.area - R.area) / ((P.length + R.length) / 2) if (P.length + R.length) > 0 else np.nan,
        area_ref=R.area, area_pred=P.area,
    )
    for t in tolerances:
        prec = float(np.mean(dpr <= t)) if len(dpr) else 0.0
        rec = float(np.mean(drp <= t)) if len(drp) else 0.0
        out[f"bf1_{t:.2f}"] = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    sd, _ = signed_samples(P, R, step)
    out["_signed"] = sd
    return out


# ------------------------------------------------------------------ matching
def overlap_graph(pred: list, ref: list, frac: float = 0.10):
    tree = shapely.STRtree(ref)
    pi, rj = tree.query(np.array(pred, dtype=object), predicate="intersects")
    edges = []
    if len(pi):
        inter = shapely.area(shapely.intersection(np.array(pred, dtype=object)[pi],
                                                  np.array(ref, dtype=object)[rj]))
        ap = shapely.area(np.array(pred, dtype=object)[pi])
        ar = shapely.area(np.array(ref, dtype=object)[rj])
        uni = ap + ar - inter
        for i, j, a, p_, r_, u in zip(pi, rj, inter, ap, ar, uni):
            if a >= frac * p_ or a >= frac * r_:
                edges.append((int(i), int(j), float(a), float(a / u) if u > 0 else 0.0))
    G = nx.Graph()
    G.add_nodes_from((("p", i) for i in range(len(pred))))
    G.add_nodes_from((("r", j) for j in range(len(ref))))
    for i, j, a, iou in edges:
        G.add_edge(("p", i), ("r", j), inter=a, iou=iou)
    return G, edges


def relation_classes(G) -> tuple[dict, list]:
    counts = {"1:0": 0, "0:1": 0, "1:1": 0, "1:n": 0, "n:1": 0, "n:m": 0}
    comps = []
    for comp in nx.connected_components(G):
        ps = sorted(i for t, i in comp if t == "p")
        rs = sorted(j for t, j in comp if t == "r")
        k = (len(ps), len(rs))
        if k[1] == 0:
            key = "1:0"     # prediction without reference (FP)
        elif k[0] == 0:
            key = "0:1"     # reference without prediction (FN)
        elif k == (1, 1):
            key = "1:1"
        elif k[0] == 1:
            key = "1:n"     # one prediction covers several references (merge)
        elif k[1] == 1:
            key = "n:1"     # several predictions for one reference (split)
        else:
            key = "n:m"
        counts[key] += 1
        comps.append((key, ps, rs))
    return counts, comps


def hungarian(edges, n_pred, n_ref, thr=0.5) -> list[tuple[int, int, float]]:
    good = [(i, j, iou) for i, j, _, iou in edges if iou >= thr]
    if not good:
        return []
    pis = sorted({i for i, _, _ in good})
    rjs = sorted({j for _, j, _ in good})
    pm = {v: k for k, v in enumerate(pis)}
    rm = {v: k for k, v in enumerate(rjs)}
    C = np.zeros((len(pis), len(rjs)))
    # cardinality first: every eligible match is worth more than any IoU difference
    big = len(good) + 1.0
    for i, j, iou in good:
        C[pm[i], rm[j]] = -(big + iou)
    a, b = linear_sum_assignment(C)
    return [(pis[x], rjs[y], -C[x, y] - big) for x, y in zip(a, b) if C[x, y] < 0]


def _wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


# ------------------------------------------------------------------ main
def _metric_inputs(pred, ref, eval_area):
    """Check one projected CRS and return geometries in metres for the metrics.

    Files remain in their own CRS. This only scales private copies for measurement;
    ``eval_area`` is supplied in the coordinates of the input layers, too.
    """
    from pyproj import CRS
    from .io_las import horizontal_unit
    if pred.crs is None or ref.crs is None:
        # Nothing says the units: the coordinates are taken as metres, as before, and said.
        import warnings
        warnings.warn("Validation: a layer has no CRS; its coordinates are taken as metres. "
                      "Assign the true CRS of both layers for figures in feet to be right.",
                      stacklevel=3)
        return pred, ref, eval_area
    pc, rc = CRS.from_user_input(pred.crs), CRS.from_user_input(ref.crs)
    if not pc.equals(rc, ignore_axis_order=True):
        raise ValueError("Validation needs both layers in the same CRS; reproject the reference first.")
    _unit, factor = horizontal_unit(pc)
    if factor is None:
        raise ValueError("Validation needs a projected CRS with a known unit of length.")
    if factor == 1.0:
        return pred, ref, eval_area

    def scale(g):
        return shapely.transform(g, lambda c: c * factor)

    def frame(g):
        result = g.copy()
        result.geometry = scale(np.asarray(g.geometry.values, dtype=object))
        return result

    return frame(pred), frame(ref), None if eval_area is None else scale(eval_area)


def validate(pred_gdf, ref_gdf, *, label: str = "", min_area: float = 2.5, step: float = 0.25,
             iou_thr: float = 0.5, eval_area=None, buffer_search: bool = True) -> dict:
    """Compare predicted footprints with reference footprints.

    Distances and step are in metres, min_area is in square metres. Both layers
    must share a projected CRS of known length units; coordinates in feet are
    converted for measurement. Layers without a CRS are measured as metres,
    with a warning. eval_area is in the input CRS; objects whose
    representative point is outside are ignored (ownership), both sides."""
    pred_gdf, ref_gdf, eval_area = _metric_inputs(pred_gdf, ref_gdf, eval_area)
    pred = [g for g in pred_gdf.geometry if g is not None and not g.is_empty and g.is_valid and g.area >= min_area]
    ref = [g for g in ref_gdf.geometry if g is not None and not g.is_empty and g.area >= min_area]
    ref = [g if g.is_valid else shapely.make_valid(g) for g in ref]
    if eval_area is not None:
        pred = [g for g in pred if eval_area.covers(g.representative_point())]
        ref = [g for g in ref if eval_area.covers(g.representative_point())]
    res = dict(label=label, n_pred=len(pred), n_ref=len(ref))
    if not pred or not ref:
        # an empty side is a failure, not a missing result (review R2-12, R3-07): every object of
        # the other side is a false positive / false negative and the scores are 0
        res["empty_side"] = dict(tp=0, fp=len(pred), fn=len(ref), completeness=0.0, correctness=0.0,
                                 quality=0.0, f1=0.0)
        return res
    G, edges = overlap_graph(pred, ref)
    counts, comps = relation_classes(G)
    res["relations"] = counts
    # ---- strict 1:1
    m = hungarian(edges, len(pred), len(ref), iou_thr)
    tp = len(m)
    fp, fn = len(pred) - tp, len(ref) - tp
    comp = tp / len(ref)
    corr = tp / len(pred)
    res["strict"] = dict(tp=tp, fp=fp, fn=fn, completeness=comp, correctness=corr,
                         quality=tp / (tp + fp + fn), f1=2 * comp * corr / (comp + corr) if comp + corr else 0.0,
                         completeness_ci=_wilson(tp, len(ref)), correctness_ci=_wilson(tp, len(pred)))
    # ---- ISPRS coverage rules
    pu = shapely.union_all(pred)
    ru = shapely.union_all(ref)
    rcov = shapely.area(shapely.intersection(np.array(ref, dtype=object), pu)) / shapely.area(np.array(ref, dtype=object))
    pcov = shapely.area(shapely.intersection(np.array(pred, dtype=object), ru)) / shapely.area(np.array(pred, dtype=object))
    ra = shapely.area(np.array(ref, dtype=object))
    big = ra >= 50
    res["isprs"] = dict(completeness=float((rcov > 0.5).mean()), correctness=float((pcov > 0.5).mean()),
                        completeness_ge50=float((rcov[big] > 0.5).mean()) if big.any() else np.nan,
                        completeness_area=float(ru.intersection(pu).area / ru.area),
                        correctness_area=float(pu.intersection(ru).area / pu.area))
    # by size class (reference)
    sz = pd.cut(ra, SIZE_BINS, labels=SIZE_LABELS, right=False)
    matched_ref = {j for _, j, _ in m}
    by = []
    for lab_ in SIZE_LABELS:
        sel = np.flatnonzero(np.asarray(sz == lab_))
        if len(sel):
            by.append(dict(size=lab_, n_ref=len(sel), isprs_completeness=float((rcov[sel] > 0.5).mean()),
                           strict_completeness=float(np.mean([j in matched_ref for j in sel]))))
    res["by_size"] = by
    # ---- area-level
    inter = pu.intersection(ru).area
    res["area"] = dict(iou_micro=float(inter / pu.union(ru).area))
    # ---- pair metrics on strict matches
    rows, signed = [], []
    for i, j, iou in m:
        pm_ = pair_metrics(pred[i], ref[j], step)
        signed.append(pm_.pop("_signed"))
        pm_.update(pred_idx=i, ref_idx=j)
        rows.append(pm_)
    df = pd.DataFrame(rows)
    res["pairs"] = _summ(df)
    # ---- block level: dissolve components with >=1 pred and >=1 ref
    brow, bsigned = [], []
    for key, ps, rs in comps:
        if ps and rs:
            P = shapely.union_all([pred[i] for i in ps])
            R = shapely.union_all([ref[j] for j in rs])
            pm_ = pair_metrics(P, R, step)
            bsigned.append(pm_.pop("_signed"))
            pm_["relation"] = key
            brow.append(pm_)
    bdf = pd.DataFrame(brow)
    res["blocks"] = _summ(bdf)
    if len(bdf):
        res["blocks"]["by_relation"] = bdf.groupby("relation")["iou"].agg(["count", "median"]).reset_index().to_dict("records")
    # ---- overhang decomposition (V5) on strict pairs
    res["offset"] = offset_decomposition(df, signed, [pred[i] for i, _, _ in m], [ref[j] for _, j, _ in m],
                                         buffer_search)
    res["_pairs_df"] = df
    res["_blocks_df"] = bdf
    res["_signed"] = signed
    res["_rcov"] = rcov
    res["_ref_area"] = ra
    res["_matches"] = m
    return res


def _summ(df: pd.DataFrame) -> dict:
    if df is None or len(df) == 0:
        return dict(n=0)
    out = dict(n=int(len(df)))
    for c in ("iou", "biou_05", "biou_10", "polis", "hd95", "rms_d", "mean_dist", "n_ratio", "ciou",
              "ortho_err", "darea_rel", "dorient", "bf1_0.25", "bf1_0.50", "bf1_1.00", "buffer_closed"):
        if c in df:
            v = df[c].astype(float).dropna()
            if len(v):
                out[c] = dict(median=float(v.median()), mean=float(v.mean()), p90=float(v.quantile(0.9)))
    if {"area_pred", "area_ref", "iou"} <= set(df.columns):
        inter = df["iou"] * (df["area_pred"] + df["area_ref"]) / (1 + df["iou"])
        uni = df["area_pred"] + df["area_ref"] - inter
        out["iou_micro"] = float(inter.sum() / uni.sum())
    return out


def offset_decomposition(df, signed, P_list, R_list, buffer_search=True) -> dict:
    if len(df) == 0:
        return {}
    dx, dy = float(df["dx"].median()), float(df["dy"].median())
    d = np.concatenate(signed) if signed else np.zeros(0)
    keep = np.abs(d) <= 3.0
    dd = d[keep]
    mu = float(np.median(dd)) if len(dd) else np.nan
    nmad = float(1.4826 * np.median(np.abs(dd - mu))) if len(dd) else np.nan
    out = dict(translation_dx=dx, translation_dy=dy, mu_sys=mu, sigma_nmad=nmad,
               excluded_frac=float(1 - keep.mean()) if len(d) else np.nan,
               buffer_closed_median=float(df["buffer_closed"].median()))
    if buffer_search and P_list:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(P_list), min(300, len(P_list)), replace=False)
        Ps = np.array([shapely.affinity.translate(P_list[i], -dx, -dy) for i in idx], dtype=object)
        Rs = np.array([R_list[i] for i in idx], dtype=object)
        best, bb = -1, 0.0
        for b in np.arange(-1.5, 1.5001, 0.05):
            Pb = shapely.buffer(Ps, -b, join_style="mitre")
            it = shapely.area(shapely.intersection(Pb, Rs)).sum()
            un = shapely.area(shapely.union(Pb, Rs)).sum()
            v = it / un if un > 0 else 0
            if v > best:
                best, bb = v, float(b)
        it0 = shapely.area(shapely.intersection(Ps, Rs)).sum()
        un0 = shapely.area(shapely.union(Ps, Rs)).sum()
        out.update(best_negative_buffer=bb, iou_micro_after_shift_buffer=float(best),
                   iou_micro_after_shift=float(it0 / un0) if un0 else np.nan)
    return out


# ------------------------------------------------------------------ report
def to_markdown(results: list[dict]) -> str:
    L = ["| Comparison | Pred / Ref | Strict TP/FP/FN | Compl. | Corr. | F1 | ISPRS compl. >=50 m2 | Area IoU | "
         "Median IoU | PoLiS med | HD95 med | BF1@0.5 | Block IoU med | mu_sys | NMAD | b* |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def f(x, k=3):
        return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{k}f}"
    for r in results:
        if "strict" not in r:
            e = r.get("empty_side") or dict(tp=0, fp=r.get("n_pred"), fn=r.get("n_ref"))
            L.append(f"| {r['label']} | {r.get('n_pred')} / {r.get('n_ref')} | {e['tp']}/{e['fp']}/{e['fn']} | "
                     "0.000 | 0.000 | 0.000 |" + " - |" * 10)
            continue
        s, p, b, o = r["strict"], r["pairs"], r["blocks"], r["offset"]
        g = lambda d, k: d.get(k, {}).get("median") if isinstance(d.get(k), dict) else None
        L.append(f"| {r['label']} | {r['n_pred']} / {r['n_ref']} | {s['tp']}/{s['fp']}/{s['fn']} | "
                 f"{f(s['completeness'])} | {f(s['correctness'])} | {f(s['f1'])} | "
                 f"{f(r['isprs']['completeness_ge50'])} | {f(r['area']['iou_micro'])} | {f(g(p, 'iou'))} | "
                 f"{f(g(p, 'polis'), 2)} | {f(g(p, 'hd95'), 2)} | {f(g(p, 'bf1_0.50'))} | {f(g(b, 'iou'))} | "
                 f"{f(o.get('mu_sys'), 2)} | {f(o.get('sigma_nmad'), 2)} | {f(o.get('best_negative_buffer'), 2)} |")
    return "\n".join(L)


def strip_private(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def dump_json(results: list[dict], path) -> None:
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, tuple):
            return list(o)
        return str(o)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump([strip_private(r) for r in results], fh, indent=2, default=conv)
