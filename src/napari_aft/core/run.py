"""One complete AFT run (per cell or whole field) as a progress generator; napari-free.

``iter_run`` is what the widget's thread worker drives; ``run`` drains it. The returned
``AFTRun`` holds everything the layers and the exports need.

With a second channel (``image_b``, co-orientation; not in standard AFT) AFT also runs on
that channel with identical parameters and mask, and the per-cell co-orientation columns
(``core.coorient``) are appended to the cells and windows tables.

``run_crop`` is the live window preview: AFT on a crop whose origin is snapped to the full
image's window grid, so its θ equal those of a full run (the pre-blur and the erosion see a
margin around the crop, so they are not cut at its edge either).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd

from .aft import (
    AFTParams,
    AFTResult,
    aft_local_order,
    iter_aft_local_order,
    preprocess,
)
from .cells import (
    cell_table,
    erode_labels,
    field_table,
    local_order_grid,
    prepare_labels,
    windows_table,
)
from .coorient import coorientation_table, cos2_grid, windows_columns
from .pixel_size import PixelSize
from .pixel_size import lengths_um as um_lengths
from .progress import drain

# live preview crop side: up to PREVIEW_MAX_PX px and PREVIEW_MAX_WINDOWS windows (dense grids
# get a smaller crop)
PREVIEW_MAX_PX = 1024
PREVIEW_MAX_WINDOWS = 128


@dataclass
class AFTRun:
    """Result of ``iter_run``. ``labels`` / ``eroded`` are None for a whole-field run."""

    params: AFTParams
    result: AFTResult
    cells: pd.DataFrame
    windows: pd.DataFrame
    local_order: (
        np.ndarray
    )  # (nr, nc) per-window local OP (same-cell neighbours only)
    labels: np.ndarray | None = (
        None  # analysed labels (border cells removed if requested)
    )
    eroded: np.ndarray | None = None
    info: dict = field(default_factory=dict)
    # second channel on the same grid (co-orientation; not in standard AFT), else None
    result_b: AFTResult | None = None

    @property
    def per_cell(self) -> bool:
        return self.labels is not None

    @property
    def coorientation(self) -> np.ndarray | None:
        """Per-window cos 2(θA − θB) on the window grid, or None without a second channel."""
        if self.result_b is None:
            return None
        return cos2_grid(self.result, self.result_b)


def params_record(
    p: AFTParams,
    pixel_size: PixelSize | None = None,
    lengths_um: dict | None = None,
    **extra,
) -> dict:
    """Parameters (px) plus derived lengths, for layer metadata and the params YAML provenance.
    With a known ``pixel_size``: ``pixel_size`` (µm per px, source, detail) and the lengths in
    µm (``params_um``); ``lengths_um``: the µm lengths of the preset the px values were
    converted from. Without a pixel size the record is px only."""
    d = asdict(p)
    d.update(
        radius_px=p.radius,
        step_px=p.step,
        neighbourhood_extent_px=p.neighbourhood_extent,
    )
    rec = dict(params_px=d, **extra)
    if pixel_size is not None and pixel_size.known:
        rec["pixel_size"] = pixel_size.record()
        rec["params_um"] = um_lengths(p, pixel_size.um)
        if lengths_um:
            rec["preset_lengths_um"] = dict(lengths_um)
    return rec


def run_record(
    p: AFTParams,
    pixel_size: PixelSize | None,
    lengths_um: dict | None,
    image: str | None,
    channel: int | None,
    labels: str | None,
    exclude_border: bool,
    n_null: int,
    coorientation: dict | None = None,
    **extra,
) -> dict:
    """Provenance of one run, as the layer metadata and the params YAML's ``provenance``
    hold it (widget and batch alike): ``params_record`` with the plugin version, the input
    names (image, 1-based channel, labels), the run options and whether the parameters are
    standard AFT (no additions); then ``coorientation`` ({image, channel} of a second channel)
    if given, then ``extra`` (e.g. the batch's file names)."""
    from .. import __version__

    co = {"coorientation": coorientation} if coorientation is not None else {}
    return params_record(
        p,
        pixel_size,
        lengths_um,
        napari_aft_version=__version__,
        image=image,
        channel=channel,
        labels=labels,
        exclude_border=bool(exclude_border),
        n_null=int(n_null),
        standard_aft=p.is_standard,
        **co,
        **extra,
    )


def _part(gen, k: int, n: int):
    """Progress of the k-th of ``n`` runs over the same windows: (done, total) of ``gen``
    yielded as (k * total + done, n * total); returns its return value."""
    while True:
        try:
            done, total = next(gen)
        except StopIteration as stop:
            return stop.value
        yield k * total + done, n * total


def iter_run(
    image: np.ndarray,
    labels: np.ndarray | None,
    params: AFTParams,
    n_null: int = 0,
    exclude_border: bool = False,
    seed: int = 0,
    image_b: np.ndarray | None = None,
    workers: int = -1,
) -> Iterator[tuple[int, int]]:
    """Yields (done, total) window batches; returns an ``AFTRun``.

    With labels: identical to ``per_cell_aft`` (erode, AFT on the union of eroded labels, per-cell
    table). Without: whole-field AFT and a one-row table with label 0.

    ``image_b`` (co-orientation, not in standard AFT): a second channel of the same shape,
    analysed with the same parameters and mask; ``coorient.CELL_COLS`` (and, with ``n_null``,
    ``NULL_COLS``) are appended to the cells table and ``coorient.WINDOW_COLS`` to the windows
    table. Without it the tables are exactly those of a single-channel run.

    ``workers``: threads per FFT (``scipy.fft``; -1 = all cores), for both channels.
    """
    image = np.asarray(image)
    n = 1
    if image_b is not None:
        image_b = np.asarray(image_b)
        if image_b.shape != image.shape:
            raise ValueError(
                f"second channel {image_b.shape} != image {image.shape}"
            )
        n = 2
    labE = None
    if labels is not None:
        if np.shape(labels) != image.shape:
            raise ValueError(
                f"labels {np.shape(labels)} != image {image.shape}"
            )
        labels, shape, labE = prepare_labels(labels, params, exclude_border)
    mask = None if labE is None else labE > 0
    res = yield from _part(
        iter_aft_local_order(image, params, mask, workers=workers), 0, n
    )
    if labE is not None:
        cells = cell_table(res, labels, labE, shape, n_null, seed)
    else:
        cells = field_table(res, n_null, seed)
    windows = windows_table(res, labE)
    local = local_order_grid(res, labE, params.neighbourhood_radius)
    res_b = None
    if image_b is not None:
        res_b = yield from _part(
            iter_aft_local_order(image_b, params, mask, workers=workers),
            1,
            n,
        )
        co = coorientation_table(
            res, res_b, labE, cells["label"].to_numpy(), n_null, seed
        )
        cells = cells.assign(
            **{k: co[k].to_numpy() for k in co.columns if k != "label"}
        )
        # windows_table rows: the in-mask windows in row-major order
        win = windows_columns(res, res_b, *np.nonzero(res.in_mask))
        windows = windows.assign(**{k: win[k].to_numpy() for k in win})
    return AFTRun(
        params, res, cells, windows, local, labels, labE, result_b=res_b
    )


def run(image, labels=None, params: AFTParams | None = None, **kw) -> AFTRun:
    """Blocking ``iter_run`` (keywords as there, e.g. ``image_b``, ``workers``)."""
    return drain(iter_run(image, labels, params or AFTParams(), **kw))


@dataclass
class CropPreview:
    """Result of ``run_crop``: the window grid in crop px (``result.rpos`` / ``cpos``);
    ``box`` = (row0, row1, col0, col1) of the crop in image px."""

    result: AFTResult
    local_order: np.ndarray
    box: tuple[int, int, int, int]

    @property
    def offset(self) -> np.ndarray:
        return np.array([self.box[0], self.box[2]], float)

    @property
    def median_local_order(self) -> float:
        v = self.local_order[np.isfinite(self.local_order)]
        return float(np.median(v)) if v.size else np.nan


def preview_side(params: AFTParams) -> int:
    """Largest live-preview crop side (px): ``PREVIEW_MAX_PX``, or less for a grid denser
    than ``PREVIEW_MAX_WINDOWS`` windows per side."""
    return min(
        PREVIEW_MAX_PX,
        PREVIEW_MAX_WINDOWS * max(params.step, 1) + params.window_size,
    )


def snap_box(
    shape: tuple[int, int],
    box: tuple[float, float, float, float],
    params: AFTParams,
    max_px: int | None = None,
) -> tuple[int, int, int, int]:
    """Clip a (row0, row1, col0, col1) region to the image, cut it to its central ``max_px``
    per side (default ``preview_side``), and move its origin down to a multiple of the grid
    step, so its windows sit on the full image's grid."""
    max_px = max_px or preview_side(params)
    out = []
    for n, lo, hi in zip(shape, box[0::2], box[1::2], strict=True):
        lo, hi = sorted((float(lo), float(hi)))
        lo, hi = max(int(np.floor(lo)), 0), min(int(np.ceil(hi)), n)
        if hi - lo > max_px:
            lo += (hi - lo - max_px) // 2
            hi = lo + max_px
        lo -= lo % max(params.step, 1)
        out += [lo, max(hi, lo)]
    return tuple(out)


def _pad(box, shape, margin: int):
    """(padded slices, slices of ``box`` inside the padded crop)."""
    r0, r1, c0, c1 = box
    pr0, pc0 = max(r0 - margin, 0), max(c0 - margin, 0)
    pr1, pc1 = min(r1 + margin, shape[0]), min(c1 + margin, shape[1])
    return (slice(pr0, pr1), slice(pc0, pc1)), (
        slice(r0 - pr0, r1 - pr0),
        slice(c0 - pc0, c1 - pc0),
    )


def run_crop(
    image: np.ndarray,
    labels: np.ndarray | None,
    params: AFTParams,
    box: tuple[float, float, float, float],
    exclude_border: bool = False,
    max_px: int | None = None,
    workers: int = -1,
) -> CropPreview:
    """AFT on a crop (live preview). ``box`` = (row0, row1, col0, col1) in image px, snapped
    with ``snap_box``. θ, eccentricity and the window-to-mask assignment equal those of
    ``iter_run`` on the whole image in that region: the pre-blur and the per-label erosion are
    computed on the crop plus a margin of their kernel radius, and border cells are those
    touching the full image's edge. The local order is computed within the crop (cells and
    the grid edge are cut there)."""
    image = np.asarray(image)
    box = snap_box(image.shape, box, params, max_px)
    p = params
    sig = p.blur_sigma if p.blur_sigma > 0 else 0.0
    outer, inner = _pad(
        box, image.shape, int(4.0 * sig + 0.5) + 1 if sig else 0
    )
    crop = preprocess(image[outer], sig)[inner]
    eroded = None
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != image.shape:
            raise ValueError(f"labels {labels.shape} != image {image.shape}")
        e = int(np.ceil(p.erosion_px)) + 1 if p.erosion_px > 0 else 0
        outer, inner = _pad(box, image.shape, e)
        lab = labels[outer].astype(np.int32)
        if exclude_border:
            edge = np.concatenate(
                [labels[0], labels[-1], labels[:, 0], labels[:, -1]]
            )
            lab = np.where(np.isin(lab, edge[edge > 0]), 0, lab)
        eroded = erode_labels(lab, p.erosion_px)[inner]
    res = aft_local_order(
        crop,
        replace(p, blur_sigma=0.0),
        mask=None if eroded is None else eroded > 0,
        workers=workers,
    )
    res.params = p
    local = local_order_grid(res, eroded, p.neighbourhood_radius)
    return CropPreview(res, local, box)
