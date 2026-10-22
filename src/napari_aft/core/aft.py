"""
AFT (Alignment by Fourier Transform) core: local orientation on a window grid, the AFT order
parameter and per-cell tables. Pure numpy/scipy/scikit-image; no napari, no cv2.

Reference behaviour
-------------------
``aft_local_order`` + ``order_parameter`` reproduce the reference Python AFT
(OakesLab, ``Python_implementation/AFT_tools.py``: ``image_local_order`` and
``calculate_order_parameter``; Marcotti et al. 2021, Front. Comput. Sci. 3:745831):

* window grid  r, c = radius, radius+step, ... < N-radius,  step = int(ws*overlap)
  (an even ws is made odd; larger ``overlap`` = larger step, the reference's naming);
* a window belongs to the mask iff its centre pixel is in the mask;
* ``mean(window) > intensity_thresh`` on the (optionally pre-blurred) image;
* periodic + smooth decomposition (Moisan 2011) incl. the reference's fx[0,0]=0 special case;
* |fftshift(fft2(p))| (no log, DC kept) times the disk mask
  ``rint(cv2.filter2D(delta, disk(radius*0.5))) == 1`` (rebuilt here without cv2,
  including the half-pixel offset of even-sized disks);
* least second moments -> theta (+pi/2, wrapped to (-pi/2, pi/2]) and eccentricity;
* ``ecc < eccentricity_thresh`` -> NaN;
* order parameter = median over grid-interior centres of 2*nanmean(cos^2(dtheta) - 1/2)
  over the (2n+1)^2 - 1 neighbours.

Windows are processed in vectorised batches (scipy.fft, multithreaded). Results agree with the
reference to floating-point round-off (summation order differs); ``tests/test_reference.py``
checks this against fixtures produced by the unmodified ``AFT_tools.py``.

Additions that are NOT part of reference AFT (all neutral at their defaults): Gaussian
pre-blur, a mean-based order parameter and a permutation null (``order_null``). Labels, the
per-cell tables and their additions (erosion, border flag, director, long axis) are in
``core.cells``.

Angle convention (as reference): degrees in (-90, 90], counter-clockwise from +x with y
pointing UP on the displayed image (45 deg runs bottom-left -> top-right on screen).

Ported from the EmmaMeibom project's validated ``aft_pipeline.py`` (section 3), which follows
the MIT-licensed reference (https://github.com/OakesLab/AFT-Alignment_by_Fourier_Transform).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .progress import Progress, drain


@dataclass
class AFTParams:
    """AFT parameters. Defaults = reference AFT defaults (no additions).

    window_size : px (made odd).
    overlap     : step = int(window_size * overlap); reference naming (larger = less overlap).
    neighbourhood_radius : order-parameter neighbourhood in windows ((2n+1)^2 block).
    intensity_thresh     : window analysed iff mean(window) > this (after pre-blur).
    eccentricity_thresh  : ecc < this -> NaN (0 = off; 0.4 inflates OP by selection).
    blur_sigma  : Gaussian pre-blur, px (not in reference AFT; scipy, mode='nearest').
    erosion_px  : per-label erosion before windows are assigned to cells (not in reference).
    """

    window_size: int = 33
    overlap: float = 0.5
    neighbourhood_radius: int = 2
    intensity_thresh: float = 0.0
    eccentricity_thresh: float = 0.0
    blur_sigma: float = 0.0
    erosion_px: float = 0.0

    def __post_init__(self):
        self.window_size = int(self.window_size)
        if self.window_size % 2 == 0:
            self.window_size += 1
        self.neighbourhood_radius = int(self.neighbourhood_radius)

    @property
    def radius(self) -> int:
        return self.window_size // 2

    @property
    def step(self) -> int:
        return int(self.window_size * self.overlap)

    @property
    def is_reference(self) -> bool:
        """True if none of the non-reference additions is active."""
        return self.blur_sigma == 0 and self.erosion_px == 0

    @property
    def neighbourhood_extent(self) -> int:
        """px covered by the (2n+1) windows of one neighbourhood side: (2n+1) × step."""
        return (2 * self.neighbourhood_radius + 1) * self.step


REFERENCE_PARAMS = AFTParams()


@dataclass
class AFTResult:
    """Window grid of one AFT run (grid index [i, j] <-> pixel (row=rpos[i], col=cpos[j]))."""

    rpos: np.ndarray  # window-centre rows (px)
    cpos: np.ndarray  # window-centre cols (px)
    theta: np.ndarray  # (nr, nc) radians, NaN = not analysed / rejected
    eccentricity: np.ndarray  # (nr, nc)
    window_mean: (
        np.ndarray
    )  # (nr, nc) mean intensity of in-mask windows, NaN elsewhere
    in_mask: np.ndarray  # (nr, nc) bool, centre pixel in mask
    params: AFTParams
    runtime_s: float = 0.0

    @property
    def n_valid(self) -> int:
        return int(np.isfinite(self.theta).sum())


class AFTCancelled(Exception):
    """Raised by a progress callback to abort a run."""


# ---------------------------------------------------------------------------------------------
# windows
# ---------------------------------------------------------------------------------------------
def _disk_window_mask(window_size: int) -> np.ndarray:
    """Replicates ``np.rint(cv2.filter2D(delta, -1, skimage.morphology.disk(radius*0.5))) == 1``
    of AFT_tools.image_local_order without cv2: correlation with the kernel anchored at
    (kh//2, kw//2), so an even-sized disk is off-centre by half a pixel, as in cv2."""
    from skimage.morphology import disk

    radius = window_size // 2
    k = np.asarray(disk(radius * 0.5), dtype=np.float64)
    kh, kw = k.shape
    c = window_size // 2
    u = c - np.arange(window_size) + kh // 2  # kernel row for window row i
    v = c - np.arange(window_size) + kw // 2  # kernel col for window col j
    ok_u, ok_v = (u >= 0) & (u < kh), (v >= 0) & (v < kw)
    out = np.zeros((window_size, window_size))
    out[np.ix_(ok_u, ok_v)] = k[np.ix_(u[ok_u], v[ok_v])]
    return np.rint(out) == 1


def _grid(shape: tuple[int, int], p: AFTParams):
    H, W = shape
    r = p.radius
    if p.step < 1:
        raise ValueError(
            f"step = int(window_size*overlap) = {p.step}; increase overlap"
        )
    return np.arange(r, H - r, p.step), np.arange(r, W - r, p.step)


@dataclass(frozen=True)
class _WindowKernel:
    """Per-window-size constants of ``_batch_orientation`` (see there)."""

    n: int
    # fft2(v) * denom = d_r(kx) * row_term + d_c(ky) * col_term on the half-plane, with
    # denom = Moisan 0.5/(2 - cos - cos) and the edge rows / columns' phase factors
    row_term: np.ndarray  # (n, n//2+1) (1 - exp(2 pi i ky / n)) * denom
    col_term: np.ndarray  # (n, n//2+1) (1 - exp(2 pi i kx / n)) * denom
    weights: np.ndarray  # (n*(n//2+1), 6) moment weights on the half-plane


@lru_cache(maxsize=16)
def _window_kernel(n: int) -> _WindowKernel:
    """Disk mask times the six moment weights (1, x, y, xy, x², y² in fftshifted coordinates),
    moved to unshifted FFT order and folded onto the rfft half-plane: |F(k)| = |F(-k)| for a
    real window, so the weight of a dropped frequency is added to its mirror."""
    from scipy.fft import ifftshift

    h = n // 2 + 1
    yc, xc = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    xc, yc = xc.astype(np.float64), yc.astype(np.float64)
    w = np.stack([np.ones_like(xc), xc, yc, xc * yc, xc * xc, yc * yc], -1)
    w = ifftshift(w * _disk_window_mask(n)[..., None], axes=(0, 1))
    folded = w[:, :h].copy()
    # columns whose mirror n - kx is not in the half-plane
    kx = np.arange(1, h)
    kx = kx[n - kx >= h]
    folded[:, kx] += w[(-np.arange(n)) % n][:, n - kx]
    fx = np.tile(np.cos(2 * np.pi * np.arange(n) / n), (n, 1))
    fy = fx.T.copy()
    fx[0, 0] = 0  # the reference's special case (no division by zero at DC)
    denom = (0.5 / (2 - fx - fy))[:, :h]
    shift = 1 - np.exp(2j * np.pi * np.arange(n) / n)
    return _WindowKernel(
        n,
        shift[:, None] * denom,
        shift[:h] * denom,
        folded.reshape(n * h, 6),
    )


def _batch_orientation(win: np.ndarray, workers: int):
    """theta, ecc for a batch of float32 windows (B, ws, ws); same maths as the reference
    periodic_decomposition + fft + image_norm + least_moment, rearranged:

    * p = win - s with s = ifft2(fft2(v) * denom), so fft2(p) = fft2(win) - fft2(v) * denom
      (no inverse FFT; the form the reference gives in a comment);
    * v is zero except on the window's edge rows / columns, so fft2(v) is two 1D FFTs of the
      edge differences;
    * windows are real, so only the rfft half-plane is computed and the moment weights are
      folded onto it (``_window_kernel``); the six moments are one matrix product.
    """
    from scipy.fft import fft, rfft, rfft2

    B, n, _ = win.shape
    k = _window_kernel(n)
    # v = d_r on row 0, -d_r on row n-1, plus d_c on column 0, -d_c on column n-1; the
    # differences in the window's dtype, as the reference
    d_r = (win[:, 0, :] - win[:, -1, :]).astype(np.float64)
    d_c = (win[:, :, 0] - win[:, :, -1]).astype(np.float64)
    d_r = rfft(d_r, axis=-1, workers=workers)
    d_c = fft(d_c, axis=-1, workers=workers)
    F = rfft2(win.astype(np.float64), axes=(1, 2), workers=workers)
    corr = np.multiply(d_r[:, None, :], k.row_term)
    F -= corr
    F -= np.multiply(d_c[:, :, None], k.col_term, out=corr)
    M00, M10, M01, M11, M20, M02 = (np.abs(F).reshape(B, -1) @ k.weights).T
    xave, yave = M10 / M00, M01 / M00
    mu20 = M20 / M00 - xave**2
    mu02 = M02 / M00 - yave**2
    mu11 = M11 / M00 - xave * yave
    theta = -0.5 * np.arctan2(2 * mu11, mu20 - mu02)
    root = 0.5 * np.sqrt(4 * mu11**2 + (mu20 - mu02) ** 2)
    l1 = 0.5 * (mu20 + mu02) + root
    l2 = 0.5 * (mu20 + mu02) - root
    ecc = np.sqrt(1 - l2 / l1)
    theta = theta + np.pi / 2
    theta = np.where(theta > np.pi / 2, theta - np.pi, theta)
    return theta, ecc


def preprocess(image: np.ndarray, blur_sigma: float = 0.0) -> np.ndarray:
    """Optional Gaussian pre-blur (scipy, mode='nearest', truncate 4). sigma 0 returns the
    input unchanged (original dtype), which reproduces reference AFT exactly."""
    if blur_sigma and blur_sigma > 0:
        from scipy.ndimage import gaussian_filter

        return gaussian_filter(
            image.astype(np.float64), blur_sigma, mode="nearest", truncate=4.0
        )
    return image


def iter_aft_local_order(
    image: np.ndarray,
    params: AFTParams = REFERENCE_PARAMS,
    mask: np.ndarray | None = None,
    batch: int | None = None,
    workers: int = -1,
) -> Iterator[tuple[int, int]]:
    """Generator form of ``aft_local_order``: yields (windows done, windows total) after every
    batch and *returns* the AFTResult (``res = yield from iter_aft_local_order(...)``). Used by
    the widget's thread worker, so a run can report progress and be cancelled between batches."""
    from numpy.lib.stride_tricks import sliding_window_view

    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError(f"expects a 2D image, got {image.shape}")
    t0 = time.time()
    p = params
    im = preprocess(image, p.blur_sigma)
    ws, rad = p.window_size, p.radius
    rpos, cpos = _grid(im.shape, p)
    nr, nc = len(rpos), len(cpos)
    theta = np.full((nr, nc), np.nan)
    ecc = np.full((nr, nc), np.nan)
    wmean = np.full((nr, nc), np.nan)
    if mask is None:
        in_mask = np.ones((nr, nc), bool)
    else:
        if mask.shape != im.shape:
            raise ValueError(
                f"mask shape {mask.shape} != image shape {im.shape}"
            )
        in_mask = np.asarray(mask)[np.ix_(rpos, cpos)].astype(bool)
    if nr == 0 or nc == 0:
        return AFTResult(
            rpos, cpos, theta, ecc, wmean, in_mask, p, time.time() - t0
        )
    batch = batch or max(64, int(5e6 // ws**2))

    views = sliding_window_view(
        im, (ws, ws)
    )  # (H-ws+1, W-ws+1, ws, ws), no copy
    ii, jj = np.nonzero(in_mask)
    total = len(ii)
    for b0 in range(0, total, batch):
        bi, bj = ii[b0 : b0 + batch], jj[b0 : b0 + batch]
        raw = views[
            rpos[bi] - rad, cpos[bj] - rad
        ]  # (B, ws, ws) copy, original dtype
        m = raw.mean(axis=(1, 2))  # np.mean dtype rules, as the reference
        wmean[bi, bj] = m
        keep = m > p.intensity_thresh
        if keep.any():
            th, ec = _batch_orientation(raw[keep].astype(np.float32), workers)
            bad = ec < p.eccentricity_thresh
            th[bad] = np.nan
            ec[bad] = np.nan
            theta[bi[keep], bj[keep]] = th
            ecc[bi[keep], bj[keep]] = ec
        yield min(b0 + batch, total), total
    return AFTResult(
        rpos, cpos, theta, ecc, wmean, in_mask, p, time.time() - t0
    )


def aft_local_order(
    image: np.ndarray,
    params: AFTParams = REFERENCE_PARAMS,
    mask: np.ndarray | None = None,
    batch: int | None = None,
    workers: int = -1,
    progress: Progress | None = None,
) -> AFTResult:
    """Local orientation (theta, eccentricity) on the AFT window grid of a 2D image.

    ``mask`` (bool or label image): only windows whose centre pixel is in the mask are analysed
    (reference behaviour). The pre-blur (params.blur_sigma) is applied to the whole image
    first. Erosion is NOT applied here -- pass an eroded mask (``per_cell_aft`` does this).
    ``batch`` = windows per FFT batch (default: ~5e6 pixels per batch). ``progress(done, total)``
    is called after every batch (raise ``AFTCancelled`` in it to abort).
    """
    return drain(
        iter_aft_local_order(image, params, mask, batch, workers), progress
    )


# ---------------------------------------------------------------------------------------------
# order parameter
# ---------------------------------------------------------------------------------------------
def _block_sums(a: np.ndarray, n: int) -> np.ndarray:
    """Sums over the (2n+1)^2 block around every grid position at least n from the edge, over
    the last two axes (sliding sums along each axis in turn)."""
    w = 2 * n + 1
    c = np.cumsum(a, axis=-1)
    a = np.concatenate([c[..., w - 1 : w], c[..., w:] - c[..., :-w]], axis=-1)
    c = np.cumsum(a, axis=-2)
    return np.concatenate(
        [c[..., w - 1 : w, :], c[..., w:, :] - c[..., :-w, :]], axis=-2
    )


def _local_order(theta: np.ndarray, n: int) -> np.ndarray:
    """Local order of every grid position at least n from the edge, over the last two axes:
    2*nanmean(cos^2(theta_nb - theta_c) - 1/2) = nanmean(cos 2(theta_nb - theta_c)) over the
    other windows of the block, NaN if theta_c or every neighbour is NaN. With
    cos 2(a - b) = cos2a cos2b + sin2a sin2b this is (C_c ΣC_nb + S_c ΣS_nb) / #nb with
    C, S = cos 2θ, sin 2θ (0 where NaN), so no trigonometry per neighbour pair."""
    ok = np.isfinite(theta)
    t2 = 2 * np.where(ok, theta, 0.0)
    C, S, K = np.cos(t2) * ok, np.sin(t2) * ok, ok.astype(np.float64)
    inner = (..., slice(n, theta.shape[-2] - n), slice(n, theta.shape[-1] - n))
    # block sums minus the centre = sums over the neighbours
    sc = _block_sums(C, n) - C[inner]
    ss = _block_sums(S, n) - S[inner]
    k = _block_sums(K, n) - K[inner]
    valid = ok[inner] & (k > 0.5)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(valid, (C[inner] * sc + S[inner] * ss) / k, np.nan)


def order_parameter(
    theta: np.ndarray, neighbourhood_radius: int, return_map: bool = False
):
    """AFT order parameter of a theta grid (reference ``calculate_order_parameter``, vectorised).

    For every grid position at least n windows from the GRID edge whose own theta is finite:
    2*nanmean(cos^2(theta_nb - theta_c) - 1/2) over the other windows of the (2n+1)^2 block
    (skipped if all neighbours are NaN). Returns (median, mean, n_centres[, local_map]).
    """
    n = int(neighbourhood_radius)
    nr, nc = theta.shape
    local = np.full(theta.shape, np.nan)
    if nr <= 2 * n or nc <= 2 * n:
        return (
            (np.nan, np.nan, 0, local) if return_map else (np.nan, np.nan, 0)
        )
    inner = _local_order(theta, n)
    local[n : nr - n, n : nc - n] = inner
    vals = inner[np.isfinite(inner)]
    med = float(np.median(vals)) if vals.size else np.nan
    mean = float(np.mean(vals)) if vals.size else np.nan
    return (
        (med, mean, int(vals.size), local)
        if return_map
        else (med, mean, int(vals.size))
    )


NULL_CHUNK = 2_000_000  # grid positions per vectorised batch of permutations


def order_null(
    theta: np.ndarray,
    neighbourhood_radius: int,
    n_null: int,
    rng: np.random.Generator | None = None,
) -> float:
    """Permutation null (not in reference AFT): median over ``n_null`` repeats of the order
    parameter after permuting the finite angles over the finite windows of ``theta``. Keeps the
    window layout and the angle distribution, destroys the spatial arrangement. NaN if fewer
    than two valid windows or no repeat yields a value. The repeats are computed in batches
    (``NULL_CHUNK`` grid positions each)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    vi = np.nonzero(np.isfinite(theta))
    if n_null <= 0 or vi[0].size <= 1:
        return np.nan
    n = int(neighbourhood_radius)
    nr, nc = theta.shape
    if nr <= 2 * n or nc <= 2 * n:
        return np.nan
    chunk = max(1, NULL_CHUNK // theta.size)
    nulls = []
    for k0 in range(0, n_null, chunk):
        ts = np.repeat(theta[None], min(chunk, n_null - k0), axis=0)
        for t in ts:
            t[vi] = rng.permutation(theta[vi])
        for loc in _local_order(ts, n):
            v = loc[np.isfinite(loc)]
            nulls.append(float(np.median(v)) if v.size else np.nan)
    return nan_median(nulls)


def nan_median(values) -> float:
    """Median ignoring NaN; NaN (without a warning) if no value is finite."""
    v = np.asarray(values, float)
    return float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan


def axial_stats(theta: np.ndarray):
    """Axial (period pi) director (deg), resultant length R of the doubled angles, and
    circular spread 0.5*sqrt(-2 ln R) (deg)."""
    th = theta[np.isfinite(theta)]
    if th.size == 0:
        return np.nan, np.nan, np.nan
    z = np.mean(np.exp(2j * th))
    R = float(np.abs(z))
    spread = (
        float(np.degrees(0.5 * np.sqrt(-2 * np.log(R)))) if R > 0 else np.nan
    )
    return float(np.degrees(0.5 * np.angle(z))), R, spread


def field_aft(
    image: np.ndarray,
    params: AFTParams = REFERENCE_PARAMS,
    mask: np.ndarray | None = None,
):
    """Whole-field AFT (reference usage without labels; optional binary mask, no erosion).
    Returns (order_parameter, AFTResult)."""
    res = aft_local_order(image, params, mask=mask)
    return order_parameter(res.theta, params.neighbourhood_radius)[0], res
