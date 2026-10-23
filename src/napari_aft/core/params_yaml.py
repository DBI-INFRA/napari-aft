"""AFT parameter sets as YAML (presets and the parameters written next to each run's results).

Schema version 2, lengths in px (written for every px preset; unchanged)::

    napari_aft_params: 2
    name: Default
    preprocessing:
      blur_sigma: 2.0
      erosion: 8
      exclude_border: false
    aft:
      window_size: 49
      overlap: 0.5
      neighbourhood_radius: 2
      intensity_threshold: 0.0
      eccentricity_threshold: 0.0
      null_permutations: 20
    provenance: {...}               # optional (run metadata); ignored on import

Schema version 3 (``UM_SCHEMA_VERSION``) is version 2 plus a required ``length_unit``
(``px`` or ``um``). It is written for presets whose lengths are in µm (not in standard AFT),
so older plugin versions refuse them instead of reading µm as px::

    napari_aft_params: 3
    name: Fibroblast actin
    length_unit: um
    preprocessing: {blur_sigma: 0.25, erosion: 1.0, exclude_border: false}
    aft: {window_size: 6.05, overlap: 0.5, neighbourhood_radius: 2, ...}

The lengths of a µm preset (``ParamSet.lengths_um``) are converted to px for each image
(``ParamSet.to_px``, rules in ``core.pixel_size``: window to the nearest odd integer >=
``MIN_WINDOW``, σ to 0.01 px, erosion to whole px); neighbourhood radius (windows) and overlap
have no unit. Version 1 files (lengths as ``{px: .., um: ..}``, plus ``pixel_size_um``) are
still read: the ``px`` value is used and everything else is ignored. napari-free.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from . import pixel_size as px
from .aft import AFTParams

SCHEMA_KEY = "napari_aft_params"
SCHEMA_VERSION = 2  # written for px presets (the format is unchanged)
UM_SCHEMA_VERSION = 3  # written for µm presets: version 2 + length_unit
MAX_SCHEMA_VERSION = UM_SCHEMA_VERSION
UNIT_PX, UNIT_UM = "px", "um"
# lengths a µm preset gives in µm (keys of ParamSet.lengths_um)
LENGTHS = ("window_size", "blur_sigma", "erosion")


@dataclass
class ParamSet:
    """Everything a preset sets: AFT + preprocessing parameters and the null repeats.

    ``lengths_um`` (``LENGTHS`` -> µm) is set for a preset defined in µm; ``params`` then
    holds its lengths converted at ``um_per_px`` (``to_px``), or the default lengths
    while it has not been converted (``um_per_px`` None)."""

    name: str
    params: AFTParams
    n_null: int = 20
    exclude_border: bool = False
    lengths_um: dict | None = None
    um_per_px: float | None = None

    @property
    def is_um(self) -> bool:
        return self.lengths_um is not None

    def to_px(self, um_per_px: float | None) -> ParamSet:
        """This preset for an image of ``um_per_px``: a µm preset gets its lengths in px
        (``conversion``); a px preset is returned as it is. ValueError for a µm preset
        without a pixel size."""
        if not self.is_um:
            return self
        if not um_per_px:
            raise ValueError(
                f"preset '{self.name}' gives lengths in µm: it needs a pixel size"
            )
        c = conversion(self.lengths_um, um_per_px)
        p = replace(
            self.params,
            window_size=c["window_size"][2],
            blur_sigma=c["blur_sigma"][2],
            erosion_px=float(c["erosion"][2]),
        )
        return replace(self, params=p, um_per_px=float(um_per_px))

    def in_um(self, um_per_px: float) -> ParamSet:
        """This preset with its current px lengths given in µm (6 significant digits), e.g.
        to export a µm preset from px values."""
        p = self.params
        lengths = {
            "window_size": p.window_size,
            "blur_sigma": p.blur_sigma,
            "erosion": p.erosion_px,
        }
        um = {k: float(f"{v * um_per_px:.6g}") for k, v in lengths.items()}
        return replace(self, lengths_um=um, um_per_px=float(um_per_px))


def conversion(lengths_um: dict, um_per_px: float) -> dict:
    """{length: (µm, exact px, px used)} of a µm preset at ``um_per_px`` (the rules of
    ``core.pixel_size``)."""
    rules = {
        "window_size": px.window_px,
        "blur_sigma": px.sigma_px,
        "erosion": px.erosion_px,
    }
    return {
        k: (
            float(lengths_um[k]),
            float(lengths_um[k]) / um_per_px,
            rules[k](lengths_um[k], um_per_px),
        )
        for k in LENGTHS
    }


def to_dict(ps: ParamSet, provenance: dict | None = None) -> dict:
    p = ps.params
    if ps.is_um:
        um = ps.lengths_um
        head = {
            SCHEMA_KEY: UM_SCHEMA_VERSION,
            "name": ps.name,
            "length_unit": UNIT_UM,
        }
        window, sigma, erosion = (
            _num(um["window_size"]),
            _num(um["blur_sigma"]),
            _num(um["erosion"]),
        )
    else:
        head = {SCHEMA_KEY: SCHEMA_VERSION, "name": ps.name}
        window, sigma, erosion = (
            int(p.window_size),
            float(p.blur_sigma),
            _num(p.erosion_px),
        )
    d = {
        **head,
        "preprocessing": {
            "blur_sigma": sigma,
            "erosion": erosion,
            "exclude_border": bool(ps.exclude_border),
        },
        "aft": {
            "window_size": window,
            "overlap": float(p.overlap),
            "neighbourhood_radius": int(p.neighbourhood_radius),
            "intensity_threshold": float(p.intensity_thresh),
            "eccentricity_threshold": float(p.eccentricity_thresh),
            "null_permutations": int(ps.n_null),
        },
    }
    if provenance:
        d["provenance"] = provenance
    return d


def _num(v) -> int | float:
    """Integral values as int (``erosion: 8``), others as float."""
    v = float(v)
    return int(v) if v.is_integer() else v


def _px(v, default: float) -> float:
    """A length entry -> px: a plain number, or the ``px`` of a version-1 ``{px, um}`` dict."""
    if isinstance(v, dict):
        v = v.get("px")
    return default if v is None else float(v)


def _length_unit(d: dict) -> str:
    """``px`` for versions 1-2; versions >= 3 must give ``length_unit`` (px or um)."""
    if int(d[SCHEMA_KEY]) < UM_SCHEMA_VERSION:
        return UNIT_PX
    unit = d.get("length_unit")
    if unit not in (UNIT_PX, UNIT_UM):
        raise ValueError(
            f"parameter file version {d[SCHEMA_KEY]} needs length_unit: px or um "
            f"(got {unit!r})"
        )
    return unit


def from_dict(d: dict) -> ParamSet:
    """ParamSet from a schema dict (any version up to ``MAX_SCHEMA_VERSION``). A µm preset
    comes back unconverted: ``to_px`` gives its px lengths for an image."""
    if not isinstance(d, dict) or SCHEMA_KEY not in d:
        raise ValueError(
            f"not a napari-aft parameter file (missing '{SCHEMA_KEY}')"
        )
    if int(d[SCHEMA_KEY]) > MAX_SCHEMA_VERSION:
        raise ValueError(
            f"parameter file version {d[SCHEMA_KEY]} is newer than {MAX_SCHEMA_VERSION}"
        )
    unit = _length_unit(d)
    ref = AFTParams()
    pre, aft = d.get("preprocessing") or {}, d.get("aft") or {}
    lengths_um = None
    if unit == UNIT_UM:
        if aft.get("window_size") is None:
            raise ValueError("a µm preset needs aft.window_size (µm)")
        lengths_um = {
            "window_size": float(aft["window_size"]),
            "blur_sigma": float(pre.get("blur_sigma") or 0.0),
            "erosion": float(pre.get("erosion") or 0.0),
        }
        if lengths_um["window_size"] <= 0 or min(lengths_um.values()) < 0:
            raise ValueError("µm lengths must be >= 0 (window > 0)")
        ws, sigma, erosion = ref.window_size, 0.0, 0.0  # until to_px
    else:
        ws = round(_px(aft.get("window_size"), ref.window_size))
        sigma = _px(pre.get("blur_sigma"), 0.0)
        erosion = _px(pre.get("erosion"), 0.0)
    p = AFTParams(
        window_size=ws + (ws % 2 == 0),
        overlap=float(aft.get("overlap", ref.overlap)),
        neighbourhood_radius=int(
            aft.get("neighbourhood_radius", ref.neighbourhood_radius)
        ),
        intensity_thresh=float(
            aft.get("intensity_threshold", ref.intensity_thresh)
        ),
        eccentricity_thresh=float(
            aft.get("eccentricity_threshold", ref.eccentricity_thresh)
        ),
        blur_sigma=sigma,
        erosion_px=erosion,
    )
    return ParamSet(
        str(d.get("name") or "Imported"),
        p,
        int(aft.get("null_permutations", 20)),
        bool(pre.get("exclude_border", False)),
        lengths_um,
    )


def save(
    path: str | Path, ps: ParamSet, provenance: dict | None = None
) -> Path:
    import yaml

    path = Path(path)
    path.write_text(
        yaml.safe_dump(
            _plain(to_dict(ps, provenance)),
            sort_keys=False,
            allow_unicode=True,
        )
    )
    return path


def load_dict(path: str | Path) -> dict:
    import yaml

    d = yaml.safe_load(Path(path).read_text())
    from_dict(d)  # validate
    return d


def load(path: str | Path) -> ParamSet:
    return from_dict(load_dict(path))


def _plain(v):
    """numpy scalars / tuples / NaN -> YAML-safe builtins."""
    import math

    import numpy as np

    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_plain(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if v is None or isinstance(v, bool | int | float | str):
        return v
    return str(v)


DEFAULT_PRESET = ParamSet("Default", AFTParams(), n_null=20)  # standard AFT
DEFAULT_PRESET_DICT = to_dict(DEFAULT_PRESET)
__all__ = [
    "DEFAULT_PRESET",
    "DEFAULT_PRESET_DICT",
    "ParamSet",
    "conversion",
    "from_dict",
    "load",
    "load_dict",
    "save",
    "to_dict",
]
