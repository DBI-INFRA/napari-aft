"""Pixel size (µm per px) of an analysed image, with its source, and the µm -> px rules for
presets; napari-free. The analysis itself always runs in px; the pixel size only adds µm
readouts and µm export columns, and converts presets defined in µm (not in reference AFT).

Sources, in order of precedence (the first that gives a value is used):

1. ``manual``: a value given from Python (``batch``'s ``um_per_px``); the widget only
   detects.
2. ``layer``: a napari layer's y/x ``scale`` whose ``units`` (napari >= 0.6) are a length.
   napari's default unit is ``pixel``, which is not a length, so an uncalibrated layer is
   skipped; a scale without a length unit is never taken as µm, and a scale of exactly 1 is
   napari's default and is not taken as a calibration either (pass 1 from Python if it is).
3. ``file metadata``: ``physical_pixel_sizes`` of the file read by bioio (OME metadata, ImageJ
   calibration, the vendor formats of the bioio plugins), from a reader object in the
   layer's ``metadata`` or from the file a layer was opened from (``layer.source.path``).
   bioio returns these numbers without units: µm, except for OME metadata, whose
   ``PhysicalSize*Unit`` is applied here.
   bioio-tifffile reports the TIFF resolution tags as µm even when the file only has a
   default (1 px per unit, 72 dpi), so a TIFF without OME metadata counts only with ImageJ
   metadata that gives a length unit.
4. ``none``: no pixel size; everything stays in px.

A pixel that is not square (y and x differ by more than 1 %) uses the mean of the two, and
``detail`` says so.

µm -> px (``window_px``, ``sigma_px``, ``erosion_px``): the window size is the nearest odd
integer (``2 * floor(x / 2) + 1``; an exact even value goes up) and at least ``MIN_WINDOW``;
the pre-blur σ is rounded to 0.01 px (the widget's precision); the erosion to whole px
(halves up). Neighbourhood radius (windows) and overlap (a fraction) have no unit.
"""

from __future__ import annotations

import contextlib
import logging
import math
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

MANUAL, LAYER, FILE, NONE = "manual", "layer", "file metadata", "none"
SOURCES = (MANUAL, LAYER, FILE, NONE)
MIN_WINDOW = 5  # smallest window size (px) of the widget and of µm presets
ANISOTROPY = (
    0.01  # y / x pixel sizes differing by more are reported as anisotropic
)
# length unit (lower case, as written by napari / pint, ImageJ, OME) -> µm
UNIT_UM = {
    "m": 1e6,
    "meter": 1e6,
    "metre": 1e6,
    "cm": 1e4,
    "centimeter": 1e4,
    "centimetre": 1e4,
    "mm": 1e3,
    "millimeter": 1e3,
    "millimetre": 1e3,
    "µm": 1.0,
    "μm": 1.0,  # Greek mu
    "um": 1.0,
    "\\u00b5m": 1.0,  # ImageJ's escaped µ
    "micron": 1.0,
    "microns": 1.0,
    "micrometer": 1.0,
    "micrometre": 1.0,
    "nm": 1e-3,
    "nanometer": 1e-3,
    "nanometre": 1e-3,
    "pm": 1e-6,
    "picometer": 1e-6,
    "å": 1e-4,
    "angstrom": 1e-4,
}


@dataclass(frozen=True)
class PixelSize:
    """µm per px (None = unknown), where it comes from (``SOURCES``) and a detail line."""

    um: float | None = None
    source: str = NONE
    detail: str = ""

    @property
    def known(self) -> bool:
        return self.um is not None

    def describe(self) -> str:
        """``0.124 µm/px (layer: scale in micrometer)``, or ``none: lengths in px only``."""
        if not self.known:
            return "none: lengths in px only" + (
                f" ({self.detail})" if self.detail else ""
            )
        where = f"{self.source}: {self.detail}" if self.detail else self.source
        return f"{self.um:.4g} µm/px ({where})"

    def record(self) -> dict:
        """For layer metadata and the params YAML provenance."""
        return {
            "um_per_px": self.um,
            "source": self.source,
            "detail": self.detail,
        }


NO_PIXEL_SIZE = PixelSize()


def length_um(value: float, unit) -> float | None:
    """``value`` in ``unit`` (a pint unit, as napari's layer units, or a string) in µm; None
    if the unit is not a length (e.g. ``pixel``) or unknown."""
    if unit is None:
        return None
    f = UNIT_UM.get(str(getattr(unit, "value", unit)).strip().lower())
    return None if f is None else float(value) * f


def _combine(y: float, x: float, source: str, detail: str) -> PixelSize:
    if abs(y - x) <= ANISOTROPY * max(y, x):
        return PixelSize(x, source, detail)
    return PixelSize(
        0.5 * (y + x),
        source,
        f"{detail}; anisotropic y {y:.4g} / x {x:.4g} µm, mean used",
    )


def manual(um: float) -> PixelSize:
    return PixelSize(float(um), MANUAL)


# ---------------------------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------------------------
def from_layer_units(layer) -> PixelSize | None:
    """Layer y/x ``scale`` with length ``units`` (napari >= 0.6); None otherwise."""
    units, scale = getattr(layer, "units", None), getattr(layer, "scale", None)
    if units is None or scale is None or len(scale) < 2:
        return None
    sy, sx = float(scale[-2]), float(scale[-1])
    if sy == 1 and sx == 1:
        return None
    uy, ux = (units, units) if isinstance(units, str) else tuple(units[-2:])
    y, x = length_um(sy, uy), length_um(sx, ux)
    if y is None or x is None or y <= 0 or x <= 0:
        return None
    return _combine(y, x, LAYER, f"scale in {ux}")


@contextlib.contextmanager
def quiet_bioio():
    """bioio logs every reader that declines a file and warns about TIFF resolution tags it
    cannot read; both are expected here (the next reader takes the file, or the file has no
    pixel size)."""
    log = logging.getLogger("bioio.bio_image")
    level = log.level
    log.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Could not parse tiff pixel size"
            )
            yield
    finally:
        log.setLevel(level)


def _tiff_untrusted(image) -> bool:
    """A bioio-tifffile reader without ImageJ metadata giving a length unit: its pixel size
    is the TIFF resolution tags taken as µm, often a default (see the module docstring)."""
    reader = getattr(image, "reader", image)
    if not type(reader).__module__.startswith("bioio_tifffile"):
        return False
    with quiet_bioio():
        md = getattr(image, "metadata", None)
    if not isinstance(md, str) or not md.startswith("ImageJ="):
        return True
    for line in md.splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "unit":
            return length_um(1.0, value) is None
    return True


def _ome_units(image) -> tuple | None:
    """(y unit, x unit) of the current scene's OME ``Pixels``, if the reader's metadata is
    OME (ome-types); bioio returns OME physical sizes in the file's unit, not in µm."""
    with quiet_bioio():
        images = getattr(getattr(image, "metadata", None), "images", None)
    if not images:
        return None
    pixels = images[int(getattr(image, "current_scene_index", 0) or 0)].pixels
    return pixels.physical_size_y_unit, pixels.physical_size_x_unit


def from_bioimage(image, name: str = "") -> PixelSize | None:
    """``physical_pixel_sizes`` (Y, X) of a bioio ``BioImage`` (or any object with that
    attribute) in µm; None if missing, not positive, or an uncalibrated TIFF. bioio gives
    the values without units: µm, except OME metadata in its own unit (converted here)."""
    try:
        with quiet_bioio():
            pps = image.physical_pixel_sizes
        y, x = float(pps.Y), float(pps.X)
        units = _ome_units(image)
    except Exception:  # noqa: BLE001 - any reader failure = no pixel size
        return None
    if units is not None:
        y, x = length_um(y, units[0]), length_um(x, units[1])
        if y is None or x is None:
            return None
    if not (y > 0 and x > 0 and math.isfinite(y) and math.isfinite(x)):
        return None
    if _tiff_untrusted(image):
        return None
    return _combine(y, x, FILE, name or "physical_pixel_sizes")


def from_file(path: str | Path) -> PixelSize:
    """Pixel size from a file's metadata (bioio); ``none`` (with the reason) otherwise."""
    p = Path(path)
    try:
        mtime = p.stat().st_mtime
    except OSError as e:
        return PixelSize(detail=f"{p.name}: {e.strerror or e}")
    return _from_file_cached(str(p), mtime)


@lru_cache(maxsize=64)
def _from_file_cached(path: str, _mtime: float) -> PixelSize:
    from .reading import open_image

    name = Path(path).name
    try:
        image = open_image(path)
    except Exception as e:  # noqa: BLE001 - unreadable: no pixel size
        return PixelSize(detail=f"{name}: {e}".split("\n")[0][:200])
    return from_bioimage(image, name) or PixelSize(
        detail=f"{name} has no pixel size"
    )


def _from_metadata(md) -> PixelSize | None:
    """A reader object in ``layer.metadata`` with ``physical_pixel_sizes`` (e.g. a bioio
    ``BioImage`` kept by napari-bioio)."""
    if not isinstance(md, dict):
        return None
    for key, v in md.items():
        if hasattr(v, "physical_pixel_sizes") and (
            hit := from_bioimage(v, f"layer metadata '{key}'")
        ):
            return hit
    return None


def from_layer(layer) -> PixelSize:
    """Detected pixel size of a napari layer (or anything with the same attributes): layer
    scale + units, else a reader object in its metadata, else its source file, else none."""
    hit = from_layer_units(layer) or _from_metadata(
        getattr(layer, "metadata", None)
    )
    if hit is not None:
        return hit
    path = getattr(getattr(layer, "source", None), "path", None)
    if path:
        return from_file(path)
    scale = getattr(layer, "scale", None)
    if scale is not None and len(scale) >= 2 and tuple(scale[-2:]) != (1, 1):
        return PixelSize(detail="the layer scale has no length unit")
    return NO_PIXEL_SIZE


def resolve(manual_um: float | None, detected: PixelSize) -> PixelSize:
    """The pixel size in use: a manual value wins over the detected one."""
    return manual(manual_um) if manual_um is not None else detected


# ---------------------------------------------------------------------------------------------
# µm <-> px
# ---------------------------------------------------------------------------------------------
def to_um(px: float, um_per_px: float) -> float:
    return float(px) * float(um_per_px)


def window_px(um: float, um_per_px: float, minimum: int = MIN_WINDOW) -> int:
    """Window size in px for ``um``: the nearest odd integer, at least ``minimum``."""
    x = float(um) / float(um_per_px)
    return max(2 * math.floor(x / 2) + 1, minimum + (minimum % 2 == 0))


def sigma_px(um: float, um_per_px: float) -> float:
    """Pre-blur σ in px for ``um``, rounded to 0.01 px."""
    return round(float(um) / float(um_per_px), 2)


def erosion_px(um: float, um_per_px: float) -> int:
    """Label erosion in whole px for ``um`` (halves up)."""
    return math.floor(float(um) / float(um_per_px) + 0.5)


def lengths_um(p, um_per_px: float) -> dict:
    """The px lengths of ``AFTParams`` (and the derived step / neighbourhood) in µm."""
    return {
        "window_size_um": to_um(p.window_size, um_per_px),
        "radius_um": to_um(p.radius, um_per_px),
        "step_um": to_um(p.step, um_per_px),
        "neighbourhood_extent_um": to_um(p.neighbourhood_extent, um_per_px),
        "blur_sigma_um": to_um(p.blur_sigma, um_per_px),
        "erosion_um": to_um(p.erosion_px, um_per_px),
    }


def fmt_um(um: float) -> str:
    """A length in µm for readouts: 3 significant digits (2 below 1 µm, whole µm from 100)."""
    if um >= 100:
        return f"{um:.0f} µm"
    return f"{um:.3g} µm" if um >= 1 else f"{um:.2g} µm"
