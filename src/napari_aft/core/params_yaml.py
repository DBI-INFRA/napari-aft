"""AFT parameter sets as YAML (presets and the parameters written next to each run's results).

Schema (version 2; all lengths in px)::

    napari_aft_params: 2
    name: Reference AFT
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

Version 1 files (lengths as ``{px: .., um: ..}``, plus ``pixel_size_um``) are still read: the
``px`` value is used and everything else is ignored. napari-free.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .aft import AFTParams

SCHEMA_KEY = "napari_aft_params"
SCHEMA_VERSION = 2


@dataclass
class ParamSet:
    """Everything a preset sets: AFT + preprocessing parameters and the null repeats."""

    name: str
    params: AFTParams
    n_null: int = 20
    exclude_border: bool = False


def to_dict(ps: ParamSet, provenance: dict | None = None) -> dict:
    p = ps.params
    d = {
        SCHEMA_KEY: SCHEMA_VERSION,
        "name": ps.name,
        "preprocessing": {
            "blur_sigma": float(p.blur_sigma),
            "erosion": _num(p.erosion_px),
            "exclude_border": bool(ps.exclude_border),
        },
        "aft": {
            "window_size": int(p.window_size),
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


def from_dict(d: dict) -> ParamSet:
    """ParamSet from a schema dict (any version up to ``SCHEMA_VERSION``)."""
    if not isinstance(d, dict) or SCHEMA_KEY not in d:
        raise ValueError(
            f"not a napari-aft parameter file (missing '{SCHEMA_KEY}')"
        )
    if int(d[SCHEMA_KEY]) > SCHEMA_VERSION:
        raise ValueError(
            f"parameter file version {d[SCHEMA_KEY]} is newer than {SCHEMA_VERSION}"
        )
    ref = AFTParams()
    pre, aft = d.get("preprocessing") or {}, d.get("aft") or {}
    ws = round(_px(aft.get("window_size"), ref.window_size))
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
        blur_sigma=_px(pre.get("blur_sigma"), 0.0),
        erosion_px=_px(pre.get("erosion"), 0.0),
    )
    return ParamSet(
        str(d.get("name") or "Imported"),
        p,
        int(aft.get("null_permutations", 20)),
        bool(pre.get("exclude_border", False)),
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


REFERENCE = ParamSet("Reference AFT", AFTParams(), n_null=20)
REFERENCE_DICT = to_dict(REFERENCE)
__all__ = [
    "REFERENCE",
    "REFERENCE_DICT",
    "ParamSet",
    "from_dict",
    "load",
    "load_dict",
    "save",
    "to_dict",
]
