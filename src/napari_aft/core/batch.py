"""Batch over a folder of image / mask pairs; napari-free.

The pairs come from ``core.pairing`` (``pair_folder``) and the files are read with
``core.reading`` (bioio). Every image is analysed as one 2D plane by the widget's code path:
``iter_run`` on the plane (per cell with a mask, else the whole field: rule ``none``, or no
mask found for the image), then ``export_run``.
A batch result is therefore the same as opening that image (and its mask as labels) in the
widget, running it with the same parameters and exporting: the same ``*_AFT_cells.csv``,
``*_AFT_windows.csv`` and ``*_AFT_params.yaml`` (whose provenance adds the batch's file names
under ``batch``).

Outputs go to a separate folder (default ``<image folder>/output``),
never into the image or mask folder. ``AFT_batch_summary.csv`` has one row per image
(``SUMMARY_COLS``; rewritten after every image, so a cancelled batch keeps what is done) plus
one row per unused mask. Its ``median_order_parameter`` is the order parameter of the
image's window grid, every window
whose centre lies in the mask (with labels: in any cell) analysed, neighbours across cells
included. ``median_cell_order_parameter`` (not in standard AFT) is the median of the cells'
order parameters (NaN cells ignored).

Co-orientation (``core.coorient``, not in standard AFT): with a second channel index
(``channel_b``, 0-based along C or S like ``channel``) every image is also analysed on that
channel with the same parameters and mask, and the per-cell co-orientation columns are
appended to its cells and windows CSVs; the summary then adds ``SUMMARY_COLS_COORIENT``
(the second channel and the median of the cells' ``agreement_cos2d``). An image without that
channel (single-channel file, index out of range, or the analysed channel itself) is an
error for that image.

Pixel size (``core.pixel_size``): per image, the file's bioio ``physical_pixel_sizes``
(``file metadata``), unless ``um_per_px`` gives one for all images (from Python). With a pixel size
the exports get their µm columns, and a preset in µm (``ParamSet.lengths_um``) is converted
to px for every image; a µm preset and an image without a pixel size is an error for that
image (never silently px). The summary lists each image's pixel size and its source.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from . import pixel_size as px
from .aft import nan_median, order_parameter
from .export import export_run, run_stem
from .pairing import BatchItem, Pairing
from .params_yaml import ParamSet
from .progress import UNITS, drain, scaled
from .reading import (
    MASK_AUTO,
    coorientation_plane,
    image_plane,
    open_image,
    pixel_size_of,
    read_mask,
)
from .run import AFTRun, iter_run, run_record

OUTPUT_DIR = "output"
SUMMARY_NAME = "AFT_batch_summary.csv"
OK, SKIPPED, ERROR, UNUSED = "ok", "skipped", "error", "unused mask"
SUMMARY_COLS = [
    "image",
    "mask",
    "mask_type",
    "channel",
    "status",
    "error",
    "n_cells",
    "n_windows",
    "n_valid_windows",
    "median_order_parameter",
    "median_cell_order_parameter",
    "output_stem",
    "pixel_size_um",
    "pixel_size_source",
]
# appended to the summary with a co-orientation channel (not in standard AFT)
SUMMARY_COLS_COORIENT = ["channel_b", "median_cell_agreement_cos2d"]


def default_output(image_dir: str | Path) -> Path:
    return Path(image_dir) / OUTPUT_DIR


def check_output(outdir: str | Path, pairing: Pairing) -> Path:
    """The output folder; ValueError if it is the image or the mask folder (inputs are never
    overwritten, and the outputs stay apart from them)."""
    out = Path(outdir)
    if out.resolve() in {
        pairing.image_dir.resolve(),
        pairing.mask_dir.resolve(),
    }:
        raise ValueError(
            "choose an output folder other than the image / mask folder"
        )
    return out


def output_stem(image: str | Path, channel: int | None) -> str:
    """Output file prefix of an image, as the widget's export of a layer named after the
    file: the file name without extension (made file-safe) plus ``_C<channel>``."""
    return run_stem(Path(image).stem, channel)


def provenance(
    paramset: ParamSet,
    image: str | Path,
    mask: str | Path | None,
    channel: int | None,
    pixel_size: px.PixelSize | None = None,
    channel_b: int | None = None,
    **batch,
) -> dict:
    """The widget's run metadata for this image and mask (layers named after the files), plus
    ``batch`` (file names, mask type, pairing rule). ``channel_b`` (1-based): the
    co-orientation channel of the same file, recorded under ``coorientation``."""
    co = None
    if channel_b is not None:
        co = {"image": Path(image).stem, "channel": channel_b}
    return run_record(
        paramset.params,
        pixel_size,
        paramset.lengths_um,
        image=Path(image).stem,
        channel=channel,
        labels=Path(mask).stem if mask is not None else None,
        exclude_border=paramset.exclude_border,
        n_null=paramset.n_null,
        coorientation=co,
        batch={
            "image_file": Path(image).name,
            "mask_file": Path(mask).name if mask is not None else None,
            **batch,
        },
    )


def iter_analyse(
    item: BatchItem,
    outdir: str | Path,
    paramset: ParamSet,
    channel: int = 0,
    mask_type: str = MASK_AUTO,
    taken: dict[str, str] | None = None,
    um_per_px: float | None = None,
    channel_b: int | None = None,
    workers: int = -1,
) -> Iterator[tuple[int, int]]:
    """One image: read its plane, pixel size and mask, ``iter_run``, ``export_run``. Yields the
    run's (done, total); returns (summary row, AFTRun, {kind: path}). ``taken`` maps the output
    stems already written in this batch to their image; a clash is an error (nothing is
    replaced) and the new stem is added. ``um_per_px``: manual pixel size for every image
    (None = each file's metadata); a µm preset is converted with the image's pixel size.
    ``channel_b``: 0-based co-orientation channel (``coorientation_plane``), None = off.
    ``workers``: threads per FFT (``scipy.fft``; -1 = all cores)."""
    image = open_image(item.image)
    plane, ch = image_plane(image, channel)
    plane_b, ch_b = None, None
    if channel_b is not None:
        plane_b, ch_b = coorientation_plane(image, channel_b, ch)
    size = pixel_size_of(image, um_per_px)
    stem = output_stem(item.image, ch)
    if taken is not None and stem in taken:
        raise ValueError(
            f"output name {stem} is already used by {taken[stem]}; rename one"
        )
    labels, kind = None, None
    if item.mask is not None:
        labels, kind = read_mask(item.mask, plane.shape, mask_type)
    if paramset.is_um and not size.known:
        raise ValueError(
            f"preset '{paramset.name}' gives lengths in µm and the file has no pixel "
            "size"
        )
    paramset = paramset.to_px(size.um)
    p = paramset.params
    if p.step < 1:
        raise ValueError(
            f"step = int(window_size*overlap) = {p.step}; increase overlap"
        )
    run: AFTRun = yield from iter_run(
        plane,
        labels,
        p,
        n_null=int(paramset.n_null),
        exclude_border=bool(paramset.exclude_border),
        image_b=plane_b,
        workers=workers,
    )
    prov = provenance(
        paramset,
        item.image,
        item.mask,
        ch,
        size,
        channel_b=ch_b,
        mask_type=kind,
        pairing=item.rule,
    )
    run.info.update(prov)
    if taken is not None:
        taken[stem] = Path(item.image).name
    paths = export_run(
        run,
        outdir,
        stem,
        paramset,
        prov,
        file=Path(item.image).stem,
        channel=ch,
        um_per_px=size.um,
    )
    row = {
        "mask_type": kind or "none",
        "channel": ch,
        "status": OK,
        "n_cells": len(run.cells) if run.per_cell else np.nan,
        "n_windows": int(run.result.in_mask.sum()),
        "n_valid_windows": run.result.n_valid,
        "median_order_parameter": order_parameter(
            run.result.theta, p.neighbourhood_radius
        )[0],
        "median_cell_order_parameter": nan_median(
            run.cells["order_parameter"]
        ),
        "output_stem": stem,
        "pixel_size_um": size.um if size.known else np.nan,
        "pixel_size_source": size.source,
    }
    if channel_b is not None:
        row["channel_b"] = ch_b
        row["median_cell_agreement_cos2d"] = nan_median(
            run.cells["agreement_cos2d"]
        )
    return row, run, paths


def iter_batch(
    pairing: Pairing,
    outdir: str | Path,
    paramset: ParamSet,
    channel: int = 0,
    mask_type: str = MASK_AUTO,
    um_per_px: float | None = None,
    channel_b: int | None = None,
    workers: int = -1,
) -> Iterator[tuple[int, int]]:
    """Analyse every image of ``pairing``. Yields (done, total) progress (``UNITS`` per
    image); returns the summary table (``SUMMARY_COLS``), which is also written to
    ``outdir/AFT_batch_summary.csv`` after every image. An error in one image (no reader,
    not one 2D plane, mask of another shape, µm preset without a pixel size, ...) is
    reported in its row and the batch goes on. ``um_per_px``: manual pixel size for every
    image (None = each file's metadata). ``channel_b``: 0-based co-orientation channel
    (None = off); adds ``SUMMARY_COLS_COORIENT`` to the summary. ``workers``: threads per
    FFT (``scipy.fft``; -1 = all cores)."""
    out = check_output(outdir, pairing)
    out.mkdir(parents=True, exist_ok=True)
    n = max(len(pairing.items), 1)
    rows, stems = [], {}
    cols = SUMMARY_COLS + (
        SUMMARY_COLS_COORIENT if channel_b is not None else []
    )
    summary = pd.DataFrame(columns=cols)
    for k, item in enumerate(pairing.items):
        row = {
            "image": item.image.name,
            "mask": item.mask.name if item.mask is not None else "",
            "status": SKIPPED,
            "error": item.skip,
        }
        if not item.skip:
            try:
                gen = iter_analyse(
                    item,
                    out,
                    paramset,
                    channel,
                    mask_type,
                    stems,
                    um_per_px,
                    channel_b,
                    workers,
                )
                res, _run, _paths = yield from scaled(
                    gen, k * UNITS, UNITS - 1, n * UNITS
                )
                row.update(res, error="")
            except Exception as e:  # noqa: BLE001 - reported per image
                row.update(status=ERROR, error=str(e) or type(e).__name__)
        rows.append(row)
        summary = _summary(rows, pairing, cols)
        summary.to_csv(out / SUMMARY_NAME, index=False)
        yield (k + 1) * UNITS, n * UNITS
    return summary


def _summary(
    rows: list[dict], pairing: Pairing, cols: list[str] = SUMMARY_COLS
) -> pd.DataFrame:
    extra = [
        {"image": "", "mask": m.name, "status": UNUSED, "error": why}
        for m, why in pairing.unused_masks
    ]
    return pd.DataFrame(rows + extra, columns=cols)


def batch(pairing: Pairing, outdir, paramset: ParamSet, **kw) -> pd.DataFrame:
    """Blocking ``iter_batch``."""
    return drain(iter_batch(pairing, outdir, paramset, **kw))
