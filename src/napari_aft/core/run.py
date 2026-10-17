"""One complete AFT run (per cell or whole field) as a progress generator; napari-free.

``iter_run`` is what the widget's thread worker drives; ``run`` drains it. The returned
``AFTRun`` holds everything the layers and the exports need, so 0.2/0.3 (preview, scans) can
reuse it on crops.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .aft import (
    AFTParams,
    AFTResult,
    _drain,
    cell_table,
    field_table,
    iter_aft_local_order,
    local_order_grid,
    prepare_labels,
    windows_table,
)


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

    @property
    def per_cell(self) -> bool:
        return self.labels is not None


def params_record(p: AFTParams, **extra) -> dict:
    """Parameters (px) plus derived lengths, for layer metadata and the params YAML provenance."""
    d = asdict(p)
    d.update(
        radius_px=p.radius,
        step_px=p.step,
        neighbourhood_extent_px=(2 * p.neighbourhood_radius + 1) * p.step,
    )
    return dict(params_px=d, **extra)


def iter_run(
    image: np.ndarray,
    labels: np.ndarray | None,
    params: AFTParams,
    n_null: int = 0,
    exclude_border: bool = False,
    seed: int = 0,
) -> Iterator[tuple[int, int]]:
    """Yields (done, total) window batches; returns an ``AFTRun``.

    With labels: identical to ``per_cell_aft`` (erode, AFT on the union of eroded labels, per-cell
    table). Without: whole-field AFT (reference usage) and a one-row table with label 0.
    """
    image = np.asarray(image)
    if labels is not None:
        if np.shape(labels) != image.shape:
            raise ValueError(
                f"labels {np.shape(labels)} != image {image.shape}"
            )
        labels, shape, labE = prepare_labels(labels, params, exclude_border)
        res = yield from iter_aft_local_order(image, params, mask=labE > 0)
        cells = cell_table(res, labels, labE, shape, n_null, seed)
        windows = windows_table(res, labE)
        local = local_order_grid(res, labE, params.neighbourhood_radius)
    else:
        labE = None
        res = yield from iter_aft_local_order(image, params)
        cells = field_table(res, n_null, seed)
        windows = windows_table(res, None)
        local = local_order_grid(res, None, params.neighbourhood_radius)
    return AFTRun(params, res, cells, windows, local, labels, labE)


def run(image, labels=None, params: AFTParams | None = None, **kw) -> AFTRun:
    """Blocking ``iter_run``."""
    return _drain(iter_run(image, labels, params or AFTParams(), **kw))
