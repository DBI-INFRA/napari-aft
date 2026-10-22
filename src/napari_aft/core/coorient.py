"""Co-orientation of two channels: window-by-window agreement of their AFT angles. Not in
reference AFT; napari-free.

Ported from the EmmaMeibom project's validated ``cross_channel_agreement.py``. Both channels
are analysed on the same window grid with identical parameters (same image shape, window,
overlap, pre-blur, thresholds, mask); per cell, over the windows valid in BOTH channels:

* ``agreement_cos2d`` = mean cos 2(θA − θB): 1 = identical, 0 = unrelated, −1 = orthogonal;
* ``median_abs_diff_deg`` = median |axial angle difference| in degrees (0 … 90);
* ``n_coorient_windows`` = the number of those windows (the script's ``n``).

Noise in the two channels is independent, so their agreement measures how much of each field
is signal. A window belongs to a cell as in ``cell_table`` (centre pixel in the eroded label;
border cells removed before erosion if requested); without labels the whole field is one row
(label 0).

Permutation null (``agreement_null``, with ``n_null`` > 0, as ``order_null``): the median over
``n_null`` repeats of the agreement after permuting channel B's angles over the cell's windows
valid in both channels. It keeps both angle distributions and destroys the window-by-window
correspondence, so it is the agreement two fields reach by sharing a cell-wide direction alone
(its expectation is Re(z̄_A · conj(z̄_B)) with z̄ = mean exp(2iθ), i.e. R_A R_B cos 2(φA − φB)).
``agreement_excess`` = agreement − null is the window-level part.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .aft import AFTResult

# appended to the per-cell table (``coorientation_table``) and the windows table
CELL_COLS = ["n_coorient_windows", "agreement_cos2d", "median_abs_diff_deg"]
NULL_COLS = ["agreement_null", "agreement_excess"]
WINDOW_COLS = [
    "theta_b_rad",
    "theta_b_deg",
    "eccentricity_b",
    "window_mean_b",
    "angle_diff_deg",
    "cos2_angle_diff",
]


def check_same_grid(a: AFTResult, b: AFTResult):
    """ValueError unless the two runs share the window grid, the mask and the parameters."""
    same = (
        np.array_equal(a.rpos, b.rpos)
        and np.array_equal(a.cpos, b.cpos)
        and np.array_equal(a.in_mask, b.in_mask)
        and a.params == b.params
    )
    if not same:
        raise ValueError(
            "co-orientation needs two runs on the same window grid and mask with "
            "identical parameters"
        )


def angle_difference(theta_a: np.ndarray, theta_b: np.ndarray) -> np.ndarray:
    """Axial (period π) difference θA − θB in radians, wrapped to (−π/2, π/2]; NaN where
    either angle is NaN. Its absolute value in degrees is the script's per-window
    |axial angle difference|."""
    d = np.asarray(theta_a, float) - np.asarray(theta_b, float)
    return np.angle(np.exp(2j * d)) / 2


def agreement(
    theta_a: np.ndarray, theta_b: np.ndarray
) -> tuple[int, float, float]:
    """(n, mean cos 2(θA − θB), median |axial difference| in degrees) over the windows where
    both angles are finite, exactly as ``cross_channel_agreement.py``; (0, NaN, NaN) if none."""
    a, b = np.asarray(theta_a, float), np.asarray(theta_b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if not m.any():
        return 0, np.nan, np.nan
    d = a[m] - b[m]
    ad = np.degrees(np.abs(angle_difference(a[m], b[m])))
    return int(m.sum()), float(np.mean(np.cos(2 * d))), float(np.median(ad))


def agreement_null(
    theta_a: np.ndarray,
    theta_b: np.ndarray,
    n_null: int,
    rng: np.random.Generator | None = None,
) -> float:
    """Permutation null of ``agreement`` (see the module docstring): median over ``n_null``
    repeats of mean cos 2(θA − permuted θB) over the windows valid in both. NaN if fewer
    than two such windows or ``n_null`` <= 0."""
    rng = rng if rng is not None else np.random.default_rng(0)
    a, b = np.asarray(theta_a, float), np.asarray(theta_b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if n_null <= 0 or m.sum() <= 1:
        return np.nan
    a, b = a[m], b[m]
    return float(
        np.median(
            [
                np.mean(np.cos(2 * (a - rng.permutation(b))))
                for _ in range(n_null)
            ]
        )
    )


def coorientation_table(
    a: AFTResult,
    b: AFTResult,
    eroded: np.ndarray | None = None,
    labels=None,
    n_null: int = 0,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per cell of ``labels`` (in that order; the cell table's labels) with
    ``CELL_COLS`` (plus ``NULL_COLS`` if ``n_null`` > 0). A window belongs to cell L iff its
    centre lies in ``eroded`` label L, as in ``cell_table``. ``eroded`` None = whole field:
    one row, label 0, over every window of the grid."""
    check_same_grid(a, b)
    if eroded is None:
        labels = [0]
        wlab = np.zeros(a.theta.shape, int)
    else:
        wlab = np.asarray(eroded)[np.ix_(a.rpos, a.cpos)]
    rng = np.random.default_rng(seed)
    rows = []
    for L in labels:
        inc = wlab == L
        ta, tb = a.theta[inc], b.theta[inc]
        n, cos2d, med = agreement(ta, tb)
        row = {
            "label": int(L),
            "n_coorient_windows": n,
            "agreement_cos2d": cos2d,
            "median_abs_diff_deg": med,
        }
        if n_null > 0:
            row["agreement_null"] = (
                agreement_null(ta, tb, n_null, rng) if n > 1 else np.nan
            )
            row["agreement_excess"] = cos2d - row["agreement_null"]
        rows.append(row)
    cols = ["label", *CELL_COLS, *(NULL_COLS if n_null > 0 else [])]
    return pd.DataFrame(rows, columns=cols)


def cos2_grid(a: AFTResult, b: AFTResult) -> np.ndarray:
    """Per-window cos 2(θA − θB) on the window grid (NaN where either channel is NaN): the
    values whose mean over a cell's windows is its ``agreement_cos2d``."""
    check_same_grid(a, b)
    return np.cos(2 * (a.theta - b.theta))


def windows_columns(
    a: AFTResult, b: AFTResult, rows: np.ndarray, cols: np.ndarray
) -> pd.DataFrame:
    """``WINDOW_COLS`` for the windows at grid (row, col): channel B's angle, eccentricity
    and window mean, and the signed axial difference θA − θB (deg, (−90, 90]) with its
    cos 2Δθ."""
    check_same_grid(a, b)
    tb = b.theta[rows, cols]
    d = angle_difference(a.theta[rows, cols], tb)
    return pd.DataFrame(
        {
            "theta_b_rad": tb,
            "theta_b_deg": np.degrees(tb),
            "eccentricity_b": b.eccentricity[rows, cols],
            "window_mean_b": b.window_mean[rows, cols],
            "angle_diff_deg": np.degrees(d),
            "cos2_angle_diff": np.cos(2 * (a.theta[rows, cols] - tb)),
        }
    )
