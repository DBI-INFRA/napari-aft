"""Length scale (window × neighbourhood radius) of one image: the single-sample scan of the AFT
order parameter over a grid of window sizes and neighbourhood radii. Pure numpy/scipy; no
napari.

The θ grid of an AFT run depends on the window size and the pre-blur σ (and on the overlap,
the thresholds and the mask, which are fixed for one scan), but not on the neighbourhood
radius. ``ThetaCache`` therefore runs AFT once per (window, σ) and keeps the ``AFTResult``;
the order parameter for every radius is then recomputed from the cached grid, which costs
milliseconds. Every value is exactly what a full run with those parameters gives (same
``aft_local_order`` / ``order_parameter`` / per-cell crop as ``cell_table``).

``iter_scan`` is the single-sample scan (one image, per cell or whole field): a long table
with one row per (window, radius, cell), plus the permutation null and ``order_excess`` (not
in reference AFT) when ``n_null`` > 0. ``scan_summary`` reduces it to one cell or to the
median over cells, ``scan_matrix`` pivots it to a (window × radius) array, the layout of the
reference ``parameter_search`` heatmap.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace

import numpy as np
import pandas as pd

from .aft import (
    AFTParams,
    AFTResult,
    iter_aft_local_order,
    order_null,
    order_parameter,
    preprocess,
)
from .cells import _cell_crop, prepare_labels
from .progress import UNITS, drain, scaled

# the project's per-cell scan (analysis/01_aft_parameter_scan): 2-16 µm at 0.124 µm/px
DEFAULT_WINDOWS = (17, 25, 33, 49, 65, 97, 129)
DEFAULT_RADII = (1, 2, 3)
SCAN_COLS = [
    "label",
    "window_size",
    "neighbourhood_radius",
    "step_px",
    "n_windows",
    "n_valid_windows",
    "n_order_centres",
    "order_parameter",
    "order_parameter_mean",
    "order_null",
    "order_excess",
]
METRICS = [
    "order_parameter",
    "order_parameter_mean",
    "order_null",
    "order_excess",
]


def odd(window_size: int) -> int:
    """Window size as AFT uses it (even sizes are made odd, as the reference)."""
    return AFTParams(window_size=window_size).window_size


class ThetaCache:
    """AFT θ grids of one image, keyed by (window size, pre-blur σ).

    ``params`` supplies the fixed overlap and thresholds (its window size, σ and radius are
    ignored); ``mask`` restricts the analysed windows (reference: centre pixel in the mask).
    The pre-blurred image is cached per σ too.
    """

    def __init__(
        self,
        image: np.ndarray,
        params: AFTParams | None = None,
        mask: np.ndarray | None = None,
    ):
        self._grids: dict[tuple[int, float], AFTResult] = {}
        self._pre: dict[float, np.ndarray] = {}
        self.bind(image, params, mask)

    @staticmethod
    def _fixed(p: AFTParams) -> tuple:
        return p.overlap, p.intensity_thresh, p.eccentricity_thresh

    def bind(
        self,
        image: np.ndarray,
        params: AFTParams | None = None,
        mask: np.ndarray | None = None,
    ) -> bool:
        """(Re)bind to an image, fixed parameters and mask. The cached grids are kept iff all
        three are unchanged (compared by value); returns whether they were kept."""
        image = np.asarray(image)
        if image.ndim != 2:
            raise ValueError(f"expects a 2D image, got {image.shape}")
        params = params or AFTParams()
        mask = None if mask is None else np.asarray(mask, bool)
        same = (
            getattr(self, "image", None) is not None
            and self._fixed(params) == self._fixed(self.params)
            and np.array_equal(image, self.image)
            and (
                (mask is None and self.mask is None)
                or (
                    mask is not None
                    and self.mask is not None
                    and np.array_equal(mask, self.mask)
                )
            )
        )
        if (
            not same
        ):  # copies: the caller's arrays may be edited in place later
            self._grids.clear()
            self._pre.clear()
            self.image = np.array(image)
            self.mask = None if mask is None else mask.copy()
        self.params = params
        return same

    @staticmethod
    def key(window_size: int, blur_sigma: float = 0.0) -> tuple[int, float]:
        return odd(window_size), float(blur_sigma)

    def __contains__(self, key) -> bool:
        return self.key(*key) in self._grids

    def __len__(self) -> int:
        return len(self._grids)

    def _preprocessed(self, blur_sigma: float) -> np.ndarray:
        if blur_sigma not in self._pre:
            self._pre[blur_sigma] = preprocess(self.image, blur_sigma)
        return self._pre[blur_sigma]

    def iter_get(
        self, window_size: int, blur_sigma: float | None = None
    ) -> Iterator[tuple[int, int]]:
        """Generator: yields AFT batch progress on a cache miss; returns the AFTResult.
        ``blur_sigma`` None = ``params.blur_sigma``."""
        sigma = self.params.blur_sigma if blur_sigma is None else blur_sigma
        k = self.key(window_size, sigma)
        if k not in self._grids:
            p = replace(self.params, window_size=k[0], blur_sigma=k[1])
            res = yield from iter_aft_local_order(
                self._preprocessed(k[1]),
                replace(p, blur_sigma=0.0),
                mask=self.mask,
            )
            res.params = p  # the grid was computed on the pre-blurred image
            self._grids[k] = res
        return self._grids[k]

    def get(self, window_size: int, blur_sigma: float | None = None):
        return drain(self.iter_get(window_size, blur_sigma))


def _orders(
    theta: np.ndarray,
    label: int,
    n_windows: int,
    p: AFTParams,
    radii: Sequence[int],
    n_null: int,
    rng: np.random.Generator,
    crop=None,
) -> list[dict]:
    """Rows for one cell (or the field) and every radius. ``crop(n)`` -> (theta, n_windows) of
    the cell for radius n (the grid crop of ``cell_table``); None = the whole grid."""
    rows = []
    for n in radii:
        th = theta if crop is None else crop(n)
        op, opm, ncent = order_parameter(th, n)
        row = {
            "label": label,
            "window_size": p.window_size,
            "neighbourhood_radius": int(n),
            "step_px": p.step,
            "n_windows": n_windows,
            "n_valid_windows": int(np.isfinite(th).sum()),
            "n_order_centres": ncent,
            "order_parameter": op,
            "order_parameter_mean": opm,
            "order_null": np.nan,
            "order_excess": np.nan,
        }
        if n_null > 0:
            row["order_null"] = (
                order_null(th, n, n_null, rng)
                if row["n_valid_windows"] > 1
                else np.nan
            )
            row["order_excess"] = op - row["order_null"]
        rows.append(row)
    return rows


def scan_rows(
    res: AFTResult,
    radii: Sequence[int],
    eroded: np.ndarray | None = None,
    cells: Sequence[int] | None = None,
    n_null: int = 0,
    rng: np.random.Generator | None = None,
) -> list[dict]:
    """Order parameter of one cached grid for every radius: per cell of ``eroded`` (the
    cells in ``cells``; their windows = centre pixel in the eroded label, all other windows
    NaN, as ``cell_table``) or, without labels, for the whole grid (label 0)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    p = res.params
    if eroded is None:
        return _orders(
            res.theta, 0, int(res.in_mask.sum()), p, radii, n_null, rng
        )
    wlab = eroded[np.ix_(res.rpos, res.cpos)]
    rows = []
    for L in cells:
        inc_full = wlab == L
        if not inc_full.any():
            rows += _orders(
                np.full((0, 0), np.nan), int(L), 0, p, radii, n_null, rng
            )
            continue

        def crop(n, inc_full=inc_full):
            sl = _cell_crop(inc_full, n)
            return np.where(inc_full[sl], res.theta[sl], np.nan)

        rows += _orders(
            None, int(L), int(inc_full.sum()), p, radii, n_null, rng, crop
        )
    return rows


def iter_scan(
    image: np.ndarray,
    labels: np.ndarray | None,
    params: AFTParams,
    window_sizes: Sequence[int] = DEFAULT_WINDOWS,
    radii: Sequence[int] = DEFAULT_RADII,
    n_null: int = 0,
    exclude_border: bool = False,
    seed: int = 0,
    cache: ThetaCache | None = None,
) -> Iterator[tuple[int, int]]:
    """Single-sample scan. Yields (done, total) progress in ``UNITS`` per window size; returns
    the long table (``SCAN_COLS``, one row per window × radius × cell; label 0 = whole field).
    ``order_null`` / ``order_excess`` stay NaN unless ``n_null`` > 0.

    With labels: erosion, border exclusion and the window-to-cell assignment are those of
    ``per_cell_aft`` (AFT on the union of the eroded labels). ``params`` gives the overlap,
    thresholds, σ and erosion; its window size and radius are replaced by the scanned ones.
    Window sizes are made odd and de-duplicated. ``cache`` reuses θ grids across scans of the
    same image, mask and fixed parameters (``ThetaCache.bind`` clears it otherwise).
    """
    image = np.asarray(image)
    windows = sorted({odd(w) for w in window_sizes})
    radii = sorted({int(n) for n in radii})
    if not windows or not radii or min(radii) < 1:
        raise ValueError("need at least one window size and radii >= 1")
    eroded = cells = None
    if labels is not None:
        if np.shape(labels) != image.shape:
            raise ValueError(
                f"labels {np.shape(labels)} != image {image.shape}"
            )
        _, shape, eroded = prepare_labels(labels, params, exclude_border)
        cells = shape["label"].to_numpy()
    mask = None if eroded is None else eroded > 0
    if cache is None:
        cache = ThetaCache(image, params, mask)
    else:
        cache.bind(image, params, mask)
    rng = np.random.default_rng(seed)
    total = len(windows) * UNITS
    rows = []
    for k, ws in enumerate(windows):
        res = yield from scaled(
            cache.iter_get(ws, params.blur_sigma), k * UNITS, UNITS - 1, total
        )
        rows += scan_rows(res, radii, eroded, cells, n_null, rng)
        yield (k + 1) * UNITS, total
    return pd.DataFrame(rows, columns=SCAN_COLS)


def scan(image, labels=None, params: AFTParams | None = None, **kw):
    """Blocking ``iter_scan``."""
    return drain(iter_scan(image, labels, params or AFTParams(), **kw))


def scan_summary(df: pd.DataFrame, label: int | None = None) -> pd.DataFrame:
    """One row per (window, radius): the rows of one cell (``label``), or the median over
    cells (NaN-ignoring; ``n_cells`` = cells with a finite order parameter)."""
    key = ["window_size", "neighbourhood_radius"]
    if label is not None:
        out = df[df["label"] == label].sort_values(key)
        return out.reset_index(drop=True)
    g = df.groupby(key, sort=True)
    out = g[METRICS].median()
    out["n_cells"] = g["order_parameter"].count()
    return out.reset_index()


def scan_matrix(
    summary: pd.DataFrame, value: str = "order_parameter"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(window sizes, radii, values[window, radius]) of a one-row-per-(window, radius) table,
    as the reference ``parameter_search`` heatmap is laid out."""
    m = summary.pivot(
        index="window_size", columns="neighbourhood_radius", values=value
    )
    return m.index.to_numpy(), m.columns.to_numpy(), m.to_numpy(float)
