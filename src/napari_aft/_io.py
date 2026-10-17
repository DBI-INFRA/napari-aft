"""Export of one AFT run: ``<stem>_AFT_cells.csv``, ``<stem>_AFT_windows.csv``, ``<stem>_AFT_params.yaml``.

The params YAML uses the preset schema (``core.params_yaml``), so a run's parameters can be
re-imported as a preset; the run metadata goes under ``provenance`` (ignored on import).

The cells CSV keeps the column names of the project's Python/Fiji per-cell tables
(``per_cell_aft``), with ``file`` and ``channel`` in front. All lengths and areas are in px.
NaN is written as an empty field.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .core import params_yaml
from .core.run import AFTRun


def safe_stem(name: str) -> str:
    return re.sub(r"[^\w.+-]+", "_", str(name)).strip("_") or "image"


def cells_frame(
    run: AFTRun, file: str = "", channel: int | None = None
) -> pd.DataFrame:
    df = run.cells.copy()
    df.insert(0, "file", file)
    df.insert(1, "channel", channel if channel is not None else np.nan)
    return df


def export_run(
    run: AFTRun,
    outdir: str | Path,
    stem: str,
    paramset: params_yaml.ParamSet,
    provenance: dict | None = None,
    file: str = "",
    channel: int | None = None,
) -> dict[str, Path]:
    """Write the three files; returns {kind: path}."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    stem = safe_stem(stem)
    paths = {
        "cells": out / f"{stem}_AFT_cells.csv",
        "windows": out / f"{stem}_AFT_windows.csv",
        "params": out / f"{stem}_AFT_params.yaml",
    }
    cells_frame(run, file or stem, channel).to_csv(paths["cells"], index=False)
    run.windows.to_csv(paths["windows"], index=False)
    params_yaml.save(paths["params"], paramset, provenance)
    return paths
