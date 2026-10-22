"""Reading image and mask files with bioio; napari-free.

``open_image`` gives a bioio ``BioImage``, whose reader bioio picks from the installed bioio
plugins (TIFF / OME-TIFF and PNG / JPG with the required ones, more formats with further
plugins installed by the user). ``image_extensions`` asks bioio's plugin registry which file
extensions those plugins read, every time, so a plugin installed later is picked up.

Every image is analysed as one 2D plane in bioio's standard dimensions (T, C, Z, Y, X, plus
S for RGB samples; ``plane_selection`` / ``image_plane``): the channel is taken along C, or
along S for RGB(A); a T or Z axis longer than 1 (stack or time series), several scenes, any
other axis longer than 1 or both C and S are an error. ``coorientation_plane`` reads a
second channel of the same file (co-orientation, not in reference AFT) and ``viewer_data``
the channel stack or RGB image to show in napari. Masks (``read_mask`` / ``mask_labels``)
must be one 2D plane; they are labels (one region per value) or binary (every non-zero
pixel one region, label 1, as the reference's logical masks). ``pixel_size_of`` is the pixel
size of an image: a manual value (from Python), else the file's metadata (``core.pixel_size``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import pixel_size as px

MASK_AUTO, MASK_LABELS, MASK_BINARY = "auto", "labels", "binary"
MASK_TYPES = (MASK_AUTO, MASK_LABELS, MASK_BINARY)


def image_extensions() -> tuple[str, ...]:
    """Extensions (lower case, with the dot, e.g. ``.ome.tif``) for which an installed bioio
    reader plugin exists, longest first. Asked from bioio every time (as ``BioImage`` does),
    so a reader plugin installed later is picked up without a code change."""
    from bioio.plugins import get_plugins

    return tuple(
        sorted({e.lower() for e in get_plugins(use_cache=False)}, key=len)[
            ::-1
        ]
    )


def is_image_name(name: str, exts: tuple[str, ...] | None = None) -> bool:
    """True if a bioio reader is registered for the extension of ``name`` (bioio picks its
    reader by extension, so other files cannot be read)."""
    name = name.lower()
    return any(name.endswith(e) for e in exts or image_extensions())


def open_image(path: str | Path):
    """A bioio ``BioImage`` of ``path`` (the reader is chosen from the installed plugins;
    bioio's error, e.g. no reader for the format, is raised as it is)."""
    from bioio import BioImage

    with px.quiet_bioio():
        return BioImage(path)


def _sizes(image) -> dict[str, int]:
    return dict(zip(image.dims.order, image.shape, strict=True))


def _dims_text(sizes: dict) -> str:
    return " ".join(f"{d}={n}" for d, n in sizes.items())


def plane_selection(image, channel: int = 0) -> tuple[dict, int | None, str]:
    """(index of every dimension except Y and X, 1-based channel or None, channel axis
    ``C`` / ``S`` / "") selecting one 2D plane of a bioio image: the 0-based ``channel``
    along C, or along S (RGB samples); ignored for a single channel. ValueError for several
    scenes, T or Z > 1 (stacks and time series are not analysed), any other axis > 1, both C
    and S > 1, or a channel out of range."""
    if len(getattr(image, "scenes", ())) > 1:
        raise ValueError(
            f"{len(image.scenes)} scenes: only single-scene files are analysed"
        )
    sizes = _sizes(image)
    for d, n in sizes.items():
        if d in "YXCS" or n == 1:
            continue
        if d in "TZ":
            raise ValueError(
                f"stack/time series not supported ({d}={n}; dims "
                f"{_dims_text(sizes)}): only one 2D plane per file is analysed"
            )
        raise ValueError(f"axis {d}={n} not supported ({_dims_text(sizes)})")
    multi = [d for d in "CS" if sizes.get(d, 1) > 1]
    if len(multi) > 1:
        raise ValueError(
            f"both channels and RGB samples ({_dims_text(sizes)}): not supported"
        )
    sel = {d: 0 for d in sizes if d not in "YX"}
    if not multi:
        return sel, None, ""
    ax = multi[0]
    if not 0 <= int(channel) < sizes[ax]:
        raise ValueError(
            f"channel {int(channel)} out of range: {sizes[ax]} "
            f"{'channels' if ax == 'C' else 'RGB samples'} ({_dims_text(sizes)})"
        )
    sel[ax] = int(channel)
    return sel, int(channel) + 1, ax


def image_plane(image, channel: int = 0) -> tuple[np.ndarray, int | None]:
    """(2D plane, 1-based channel or None) of a bioio image (``plane_selection``)."""
    sel, ch, _ = plane_selection(image, channel)
    with px.quiet_bioio():
        return np.asarray(image.get_image_data("YX", **sel)), ch


def read_plane(
    path: str | Path, channel: int = 0
) -> tuple[np.ndarray, int | None]:
    """(2D plane, 1-based channel or None) of an image file, as the widget's ``image_plane``
    of that file opened in the viewer (``image_plane``)."""
    return image_plane(open_image(path), channel)


def coorientation_plane(
    image, channel_b: int, channel: int | None
) -> tuple[np.ndarray, int]:
    """(2D plane, 1-based channel) of the co-orientation channel ``channel_b`` (0-based) of a
    bioio image whose analysed channel is ``channel`` (1-based, None for a single-channel
    file). ValueError if the file has a single channel, ``channel_b`` is out of range or is
    the analysed channel."""
    try:
        sel, ch_b, ax = plane_selection(image, channel_b)
    except ValueError as e:
        raise ValueError(f"co-orientation {e}") from None
    if not ax:
        raise ValueError(
            f"co-orientation channel {int(channel_b)}: the file has a single channel"
        )
    if ch_b == channel:
        raise ValueError(
            f"co-orientation channel {int(channel_b)} is the analysed channel"
        )
    with px.quiet_bioio():
        return np.asarray(image.get_image_data("YX", **sel)), ch_b


def viewer_data(
    image, channel: int = 0
) -> tuple[np.ndarray, str | None, bool]:
    """(data, channel axis, RGB) to show a bioio image in napari so that the widget's plane
    with ``channel`` is the one ``image_plane`` gives: a channel stack (C, Y, X; axis
    ``C``), an RGB(A) image (Y, X, S; axis ``S``, RGB True), else the plane itself (a single
    channel, or samples that are not RGB; axis None). ValueError as ``plane_selection``."""
    sel, _ch, ax = plane_selection(image, channel)
    rest = {d: i for d, i in sel.items() if d != ax}
    rgb = ax == "S" and image.dims.S in (3, 4)
    with px.quiet_bioio():
        if ax == "C":
            data = image.get_image_data("CYX", **rest)
        elif rgb:
            data = image.get_image_data("YXS", **rest)
        else:
            data, ax = image_plane(image, channel)[0], None
    return data, ax, rgb


def mask_labels(
    m: np.ndarray, shape: tuple, mask_type: str = MASK_AUTO
) -> tuple[np.ndarray, str]:
    """(int32 labels, ``labels`` / ``binary``) of mask pixel data for an image plane of
    ``shape``. ``binary``: every non-zero pixel is one region, label 1 (reference logical
    mask); ``labels``: the values are the cells; ``auto``: binary iff the mask has one
    non-zero value. ValueError for a mask of another shape, empty, negative or not
    integer-valued."""
    if mask_type not in MASK_TYPES:
        raise ValueError(f"mask type {mask_type!r}; one of {MASK_TYPES}")
    m = np.asarray(m)
    if m.shape != tuple(shape):
        raise ValueError(f"mask {m.shape} != image plane {tuple(shape)}")
    if m.dtype == bool:
        m = m.astype(np.uint8)
    elif not np.issubdtype(m.dtype, np.integer):
        if not np.all(np.isfinite(m)) or np.any(m != np.round(m)):
            raise ValueError("mask has non-integer values")
        m = m.astype(np.int64)
    if m.min() < 0:
        raise ValueError("mask has negative values")
    values = np.unique(m[m != 0])
    if values.size == 0:
        raise ValueError("mask is empty (no non-zero pixel)")
    if mask_type == MASK_BINARY or (
        mask_type == MASK_AUTO and values.size == 1
    ):
        return (m != 0).astype(np.int32), MASK_BINARY
    if values[-1] > np.iinfo(np.int32).max:
        raise ValueError("mask labels exceed int32")
    return m.astype(np.int32), MASK_LABELS


def read_mask(
    path: str | Path, shape: tuple, mask_type: str = MASK_AUTO
) -> tuple[np.ndarray, str]:
    """(int32 labels, ``labels`` / ``binary``) of a mask file (``mask_labels``). The mask
    must be one 2D plane: every axis but Y and X of size 1, no channels or RGB samples."""
    if mask_type not in MASK_TYPES:
        raise ValueError(f"mask type {mask_type!r}; one of {MASK_TYPES}")
    image = open_image(path)
    sizes = _sizes(image)
    if any(n > 1 for d, n in sizes.items() if d not in "YX"):
        raise ValueError(f"mask is not a 2D image ({_dims_text(sizes)})")
    return mask_labels(image_plane(image)[0], shape, mask_type)


def pixel_size_of(image, um_per_px: float | None = None) -> px.PixelSize:
    """Pixel size used for an image of a batch: the manual ``um_per_px`` for all images,
    else the file's bioio metadata, else none."""
    if um_per_px is not None:
        return px.manual(um_per_px)
    return px.from_bioimage(image) or px.NO_PIXEL_SIZE
