"""Labels and the per-cell / per-window tables of an AFT run; napari-free.

``prepare_labels`` (shape table of the un-eroded labels, optional border-cell exclusion,
per-label erosion) feeds ``aft_local_order`` with the union of the eroded labels as its mask;
``cell_table`` then assigns a window to cell L iff its centre lies in eroded label L and
computes the cell's order parameter on the image grid with every other window NaN (identical
to calling the reference with ``im_mask = eroded_labels == L``). ``per_cell_aft`` is the two
steps in one call, ``field_table`` the one-row table of a whole-field run, ``windows_table``
one row per window and ``local_order_grid`` the per-window local order.

Not in reference AFT: per-label erosion, the border flag, the per-cell director / coherence /
spread, the cell long axis and the alignment to it, and the permutation null columns.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from .aft import (
    REFERENCE_PARAMS,
    AFTParams,
    AFTResult,
    aft_local_order,
    axial_stats,
    order_null,
    order_parameter,
)
from .progress import Progress


def erode_labels(labels: np.ndarray, radius_px: float) -> np.ndarray:
    """Per-label erosion: a pixel of label L stays iff no background or other-label pixel lies
    within ``radius_px`` (EDT(labels == L) > r); the image edge does not erode. Identical to
    AFT_Fiji.groovy ``labelErosionPx`` (computed per bounding box + margin for speed)."""
    from scipy.ndimage import distance_transform_edt, find_objects

    if radius_px <= 0:
        return labels.copy()
    out = np.zeros_like(labels)
    pad = int(np.ceil(radius_px)) + 1
    H, W = labels.shape
    for L, sl in enumerate(find_objects(labels), start=1):
        if sl is None:
            continue
        r0, r1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, H)
        c0, c1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, W)
        m = labels[r0:r1, c0:c1] == L
        keep = m & (distance_transform_edt(m) > radius_px)
        out[r0:r1, c0:c1][keep] = L
    return out


def label_shape(labels: np.ndarray) -> pd.DataFrame:
    """Per (un-eroded) label: area, centroid, border flag, long-axis angle (AFT convention,
    deg) and aspect ratio sqrt(l1/l2) from the second moments."""
    from scipy.ndimage import find_objects

    H, W = labels.shape
    rows = []
    for L, sl in enumerate(find_objects(labels), start=1):
        if sl is None:
            continue
        y, x = np.nonzero(labels[sl] == L)
        y = y + sl[0].start
        x = x + sl[1].start
        cx, cy = x.mean(), y.mean()
        mu20 = np.mean((x - cx) ** 2)
        mu02 = np.mean((y - cy) ** 2)
        mu11 = np.mean((x - cx) * (y - cy))
        axis = -0.5 * np.arctan2(2 * mu11, mu20 - mu02)
        if axis <= -np.pi / 2:
            axis += np.pi
        root = 0.5 * np.sqrt(4 * mu11**2 + (mu20 - mu02) ** 2)
        l1, l2 = 0.5 * (mu20 + mu02) + root, 0.5 * (mu20 + mu02) - root
        rows.append(
            {
                "label": L,
                "area_px": len(x),
                "centroid_x_px": cx,
                "centroid_y_px": cy,
                "touches_border": int(
                    x.min() == 0
                    or y.min() == 0
                    or x.max() == W - 1
                    or y.max() == H - 1
                ),
                "cell_long_axis_deg": float(np.degrees(axis)),
                "cell_aspect_ratio": float(np.sqrt(l1 / l2))
                if l2 > 0
                else np.inf,
            }
        )
    cols = [
        "label",
        "area_px",
        "centroid_x_px",
        "centroid_y_px",
        "touches_border",
        "cell_long_axis_deg",
        "cell_aspect_ratio",
    ]
    return pd.DataFrame(rows, columns=cols)


def prepare_labels(
    labels: np.ndarray, params: AFTParams, exclude_border: bool = False
):
    """(labels, shape table, eroded labels) as used by ``per_cell_aft``: shape from the
    un-eroded labels, border cells optionally dropped, then per-label erosion."""
    labels = np.asarray(labels).astype(np.int32)
    shape = label_shape(labels)
    if exclude_border and len(shape):
        drop = shape.loc[shape.touches_border == 1, "label"].to_numpy()
        labels = np.where(np.isin(labels, drop), 0, labels)
        shape = shape[shape.touches_border == 0]
    return labels, shape, erode_labels(labels, params.erosion_px)


def _cell_crop(inc_full: np.ndarray, n: int):
    """Grid crop around a cell's windows with margin n, clipped only at the true grid edge:
    centres within n of the grid edge stay excluded (reference), margin rows/cols elsewhere are
    NaN anyway."""
    rr, cc = np.nonzero(inc_full)
    return (
        slice(max(0, rr.min() - n), min(inc_full.shape[0], rr.max() + n + 1)),
        slice(max(0, cc.min() - n), min(inc_full.shape[1], cc.max() + n + 1)),
    )


def _cell_cols(n_null: int) -> list[str]:
    """``cell_table`` columns before the parameters, in row order."""
    null = ["order_null", "order_excess"] if n_null > 0 else []
    return [
        "label",
        "n_windows",
        "n_valid_windows",
        "n_order_centres",
        "order_parameter",
        "order_parameter_mean",
        *null,
        "director_angle_deg",
        "director_coherence_R",
        "circular_spread_deg",
        "mean_eccentricity",
        "area_px",
        "area_eroded_px",
        "touches_border",
        "centroid_x_px",
        "centroid_y_px",
        "cell_long_axis_deg",
        "cell_aspect_ratio",
        "director_vs_long_axis_cos2dtheta",
        "mean_window_vs_long_axis_cos2dtheta",
    ]


def cell_table(
    res: AFTResult,
    labels: np.ndarray,
    eroded: np.ndarray,
    shape: pd.DataFrame,
    n_null: int = 0,
    seed: int = 0,
) -> pd.DataFrame:
    """Per-cell table from an AFT run on the union of the eroded labels (second half of
    ``per_cell_aft``; columns as AFT_Fiji.groovy *_AFT_cells.csv plus null and parameters)."""
    p = res.params
    wlab = eroded[np.ix_(res.rpos, res.cpos)]
    eroded_area = np.bincount(eroded.ravel(), minlength=int(labels.max()) + 1)
    rng = np.random.default_rng(seed)
    n = p.neighbourhood_radius
    rows = []
    for g in shape.itertuples(index=False):
        L = g.label
        inc_full = wlab == L
        th = None
        if inc_full.any():
            sl = _cell_crop(inc_full, n)
            inc = inc_full[sl]
            th = np.where(inc, res.theta[sl], np.nan)
            op, opm, ncent = order_parameter(th, n)
            ecc = res.eccentricity[sl][inc]
            vals = th[inc]
        else:
            op, opm, ncent, ecc, vals = (
                np.nan,
                np.nan,
                0,
                np.array([]),
                np.array([]),
            )
        fin = vals[np.isfinite(vals)]
        nvalid = int(fin.size)
        dirn, R, spread = axial_stats(vals)
        ax = np.radians(g.cell_long_axis_deg)
        row = {
            "label": L,
            "n_windows": int(inc_full.sum()),
            "n_valid_windows": nvalid,
            "n_order_centres": ncent,
            "order_parameter": op,
            "order_parameter_mean": opm,
        }
        if n_null > 0:
            row["order_null"] = (
                order_null(th, n, n_null, rng) if nvalid > 1 else np.nan
            )
            row["order_excess"] = op - row["order_null"]
        row.update(
            director_angle_deg=dirn,
            director_coherence_R=R,
            circular_spread_deg=spread,
            mean_eccentricity=float(np.nanmean(ecc)) if nvalid else np.nan,
            area_px=g.area_px,
            area_eroded_px=int(eroded_area[L]),
            touches_border=g.touches_border,
            centroid_x_px=g.centroid_x_px,
            centroid_y_px=g.centroid_y_px,
            cell_long_axis_deg=g.cell_long_axis_deg,
            cell_aspect_ratio=g.cell_aspect_ratio,
            director_vs_long_axis_cos2dtheta=(
                float(np.cos(2 * (np.radians(dirn) - ax)))
                if nvalid
                else np.nan
            ),
            mean_window_vs_long_axis_cos2dtheta=(
                float(np.mean(np.cos(2 * (fin - ax)))) if nvalid else np.nan
            ),
        )
        rows.append(row)
    # no cells left (e.g. all excluded): keep the columns so callers can still index them
    df = pd.DataFrame(rows, columns=None if rows else _cell_cols(n_null))
    for k, v in asdict(p).items():
        df[k] = v
    return df


def per_cell_aft(
    image: np.ndarray,
    labels: np.ndarray,
    params: AFTParams = REFERENCE_PARAMS,
    n_null: int = 0,
    exclude_border: bool = False,
    seed: int = 0,
    batch: int | None = None,
    return_result: bool = False,
    progress: Progress | None = None,
):
    """Per-cell AFT on one channel.

    Labels are eroded by params.erosion_px; AFT runs once on the union of the eroded labels;
    a window belongs to cell L iff its centre lies in eroded label L; the per-cell order
    parameter uses the image grid with all other windows NaN (identical to calling the
    reference with im_mask = eroded_labels == L).

    ``n_null`` > 0 adds ``order_null`` (median over n_null repeats of the OP after permuting
    the cell's valid angles over its valid windows) and ``order_excess`` = OP - null.

    Returns a DataFrame (one row per cell; columns as AFT_Fiji.groovy *_AFT_cells.csv, plus the
    null columns and the parameters); with ``return_result`` also (AFTResult, eroded_labels).
    """
    if np.shape(labels) != np.shape(image):
        raise ValueError(
            f"labels {np.shape(labels)} != image {np.shape(image)}"
        )
    labels, shape, labE = prepare_labels(labels, params, exclude_border)
    res = aft_local_order(
        image, params, mask=labE > 0, batch=batch, progress=progress
    )
    df = cell_table(res, labels, labE, shape, n_null, seed)
    return (df, res, labE) if return_result else df


def field_table(
    res: AFTResult, n_null: int = 0, seed: int = 0
) -> pd.DataFrame:
    """One-row table for a whole-field run (label 0 = the whole image, as the Fiji port's
    *_AFT_field.csv): same columns as ``cell_table``; the shape columns are NaN."""
    ones = np.ones(
        (int(res.rpos.max(initial=0)) + 1, int(res.cpos.max(initial=0)) + 1),
        np.int32,
    )
    shape = pd.DataFrame(
        [
            {
                "label": 1,
                "area_px": np.nan,
                "centroid_x_px": np.nan,
                "centroid_y_px": np.nan,
                "touches_border": 1,
                "cell_long_axis_deg": np.nan,
                "cell_aspect_ratio": np.nan,
            }
        ]
    )
    df = cell_table(res, ones, ones, shape, n_null, seed)
    df["label"] = 0
    df["area_eroded_px"] = np.nan
    return df


def windows_table(
    res: AFTResult, labels: np.ndarray | None = None, only_in_mask: bool = True
) -> pd.DataFrame:
    """One row per window: label, row, col, x, y, theta_rad, theta_deg, eccentricity,
    window_mean (layout of AFT_Fiji.groovy *_AFT_windows.csv, plus window_mean)."""
    I, J = np.meshgrid(
        np.arange(len(res.rpos)), np.arange(len(res.cpos)), indexing="ij"
    )
    x = res.cpos[J.ravel()]
    y = res.rpos[I.ravel()]
    df = pd.DataFrame(
        {
            "row": I.ravel(),
            "col": J.ravel(),
            "x": x,
            "y": y,
            "theta_rad": res.theta.ravel(),
            "theta_deg": np.degrees(res.theta.ravel()),
            "eccentricity": res.eccentricity.ravel(),
            "window_mean": res.window_mean.ravel(),
            "in_mask": res.in_mask.ravel(),
        }
    )
    df.insert(0, "label", labels[y, x] if labels is not None else 0)
    if only_in_mask:
        df = df[df.in_mask]
        if labels is not None:
            df = df[df.label > 0]
    return df.drop(columns="in_mask").reset_index(drop=True)


def local_order_grid(
    res: AFTResult, eroded_labels: np.ndarray | None, neighbourhood_radius: int
) -> np.ndarray:
    """Per-window local order parameter (the values whose median is the cell's OP), computed per
    cell exactly as in per_cell_aft (only same-cell neighbours count). NaN where undefined.
    ``eroded_labels`` None = whole field (reference ``calculate_order_parameter`` map)."""
    n = int(neighbourhood_radius)
    if eroded_labels is None:
        return order_parameter(res.theta, n, return_map=True)[3]
    wl = eroded_labels[np.ix_(res.rpos, res.cpos)]
    out = np.full(res.theta.shape, np.nan)
    for L in np.unique(wl[wl > 0]):
        inc = wl == L
        sl = _cell_crop(inc, n)
        loc = order_parameter(
            np.where(inc[sl], res.theta[sl], np.nan), n, return_map=True
        )[3]
        sub = out[sl]
        sub[inc[sl]] = loc[inc[sl]]
    return out
