"""Export of one AFT run (napari-free): ``<stem>_AFT_cells.csv``, ``<stem>_AFT_windows.csv``, ``<stem>_AFT_params.yaml``.

The params YAML uses the preset schema (``core.params_yaml``), so a run's parameters can be
re-imported as a preset; the run metadata goes under ``provenance`` (ignored on import).

The cells CSV keeps the column names of the project's Python/Fiji per-cell tables
(``per_cell_aft``), with ``file`` and ``channel`` in front. All lengths and areas are in px.
A run with a second channel (co-orientation, not in reference AFT) has its columns
(``core.coorient``) appended to the cells and windows tables after these; without one the
files are exactly those of a single-channel run.
With a pixel size (``um_per_px``), µm columns are appended after all of these (``UM_CELL_COLS``,
``UM_WINDOW_COLS``); without one, the files are px only. NaN is written as an empty field.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import params_yaml
from .pixel_size import lengths_um
from .run import AFTRun

# appended to the cells CSV with a pixel size: µm per px, areas, centroid, parameter lengths
UM_CELL_COLS = [
    "pixel_size_um",
    "area_um2",
    "area_eroded_um2",
    "centroid_x_um",
    "centroid_y_um",
    "window_size_um",
    "step_um",
    "neighbourhood_extent_um",
    "blur_sigma_um",
    "erosion_um",
]
UM_WINDOW_COLS = ["x_um", "y_um"]  # window centre


def safe_stem(name: str) -> str:
    return re.sub(r"[^\w.+-]+", "_", str(name)).strip("_") or "image"


def run_stem(name: str, channel: int | None) -> str:
    """Output file prefix of a run on image ``name`` (a layer name, or a file name without
    its extension): ``name`` made file-safe, plus ``_C<channel>`` (1-based) when a channel
    was chosen."""
    return safe_stem(name) + (f"_C{channel}" if channel is not None else "")


def cells_frame(
    run: AFTRun,
    file: str = "",
    channel: int | None = None,
    um_per_px: float | None = None,
) -> pd.DataFrame:
    df = run.cells.copy()
    df.insert(0, "file", file)
    df.insert(1, "channel", channel if channel is not None else np.nan)
    if um_per_px:
        a = um_per_px**2
        um = lengths_um(run.params, um_per_px)
        df["pixel_size_um"] = um_per_px
        df["area_um2"] = df["area_px"] * a
        df["area_eroded_um2"] = df["area_eroded_px"] * a
        df["centroid_x_um"] = df["centroid_x_px"] * um_per_px
        df["centroid_y_um"] = df["centroid_y_px"] * um_per_px
        for k in UM_CELL_COLS[5:]:
            df[k] = um[k]
    return df


def windows_frame(run: AFTRun, um_per_px: float | None = None) -> pd.DataFrame:
    df = run.windows
    if um_per_px:
        df = df.assign(x_um=df["x"] * um_per_px, y_um=df["y"] * um_per_px)
    return df


def export_run(
    run: AFTRun,
    outdir: str | Path,
    stem: str,
    paramset: params_yaml.ParamSet,
    provenance: dict | None = None,
    file: str = "",
    channel: int | None = None,
    um_per_px: float | None = None,
) -> dict[str, Path]:
    """Write the three files; returns {kind: path}. ``um_per_px`` adds the µm columns."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    stem = safe_stem(stem)
    paths = {
        "cells": out / f"{stem}_AFT_cells.csv",
        "windows": out / f"{stem}_AFT_windows.csv",
        "params": out / f"{stem}_AFT_params.yaml",
    }
    cells_frame(run, file or stem, channel, um_per_px).to_csv(
        paths["cells"], index=False
    )
    windows_frame(run, um_per_px).to_csv(paths["windows"], index=False)
    params_yaml.save(paths["params"], paramset, provenance)
    return paths
