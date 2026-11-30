"""AFT windows as line segments (napari Vectors data, napari-free).

``vectors_data`` turns a run's window grid into the (N, 2, 2) array and the per-segment
features that the widget's ``*_AFT_vectors`` layer shows. It needs only numpy / pandas, so a
headless caller can build the same segments (e.g. to draw them with matplotlib or save them)
without napari.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .run import AFTRun, CropPreview


def vectors_data(
    run: AFTRun | CropPreview, line_frac: float = 0.9
) -> tuple[np.ndarray, pd.DataFrame]:
    """(data, features) for a napari Vectors layer: one centered segment per valid window.

    ``run``: anything with ``result`` (an ``AFTResult``) and ``local_order`` (the (nr, nc)
    grid), e.g. an ``AFTRun`` or a ``CropPreview``.

    ``data`` has shape (N, 2, 2), N = the windows with a finite θ (in the mask, above both
    thresholds), in row-major grid order. As napari's Vectors layer expects, ``data[i, 0]``
    is the segment's start and ``data[i, 1]`` its projection (start + projection = end),
    both in (row, col) px of the analyzed image (a ``CropPreview``'s are in crop px: add its
    ``offset``). The segment is centered on the window center. θ is CCW from +x with y up, so
    the projection is (-sin θ, cos θ) × L. Every segment has the same length
    L = ``line_frac`` × step (``params.step``, at least 1 px). The length does not encode
    eccentricity (windows below ``eccentricity_thresh`` have no θ and get no segment).

    ``features``: one row per segment, ``theta_deg``, ``eccentricity``, ``local_order`` (NaN
    at the grid edge / outside cells) and the window's grid ``row`` / ``col``.
    """
    res = run.result
    ok = np.isfinite(res.theta)
    ii, jj = np.nonzero(ok)
    th = res.theta[ok]
    L = line_frac * max(res.params.step, 1)
    d = np.stack([-np.sin(th), np.cos(th)], axis=1) * L
    center = np.stack([res.rpos[ii], res.cpos[jj]], axis=1).astype(float)
    data = np.stack([center - d / 2, d], axis=1)
    feats = pd.DataFrame(
        {
            "theta_deg": np.degrees(th),
            "eccentricity": res.eccentricity[ok],
            "local_order": run.local_order[ok],
            "row": ii,
            "col": jj,
        }
    )
    return data, feats
