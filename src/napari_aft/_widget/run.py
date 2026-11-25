"""Run AFT (the AFT tab) and its results (the Results tab).

*Run AFT* runs AFT on the chosen inputs with the current parameters (a background job) and
adds the output layers. Its status line, under the button, is the widget's: other sections
report there through ``Shared.status``. The Results tab holds the per-cell table (a click on
a row zooms to that cell) and *Export results…*.
"""

from __future__ import annotations

import numpy as np
from magicgui.widgets import PushButton
from qtpy.QtWidgets import QFileDialog

from .._layers import add_run_layers
from .._viewport import focus_cell
from ..core.export import export_run, run_stem
from ..core.run import AFTRun, iter_run
from .form import info_label, pair, progress_bar, show_text
from .tables import RIGHT, TABLE_H, Stretch, fill, make_table, set_header
from .tasks import BackgroundTask

# results table: column -> short header (full name in the header tooltip); the CSV keeps all
# columns
TABLE_COLS = {
    "label": "Cell",
    "order_parameter": "OP",
    "order_excess": "OP excess",
    "n_valid_windows": "Windows",
}


def _header(cols: dict) -> list[tuple[str, str]]:
    return [(short, col) for col, short in cols.items()]


def _cell_text(v) -> str:
    """A results-table value: 3 decimals, integers as such, blank if missing or NaN."""
    if v is None or (
        isinstance(v, float | np.floating) and not np.isfinite(v)
    ):
        return ""
    if isinstance(v, float | np.floating):
        return f"{v:.3f}"
    return str(int(v))


class RunSection:
    """The *Run AFT* rows of the AFT tab and the *Results* tab; holds the last run and its
    output layers."""

    def __init__(self, shared):
        self.shared = shared
        self.viewer = shared.viewer
        self.last_run: AFTRun | None = None
        self._run_ctx: dict = {}
        self.output_layers: dict = {}
        self.run_button = PushButton(text="Run AFT")
        self.cancel_button = PushButton(text="Cancel", enabled=False)
        self.status = info_label()
        self.progress = progress_bar()
        self.table = make_table(
            _header(TABLE_COLS),
            Stretch,
            (TABLE_H, 2 * TABLE_H),
            "Click a row to zoom to that cell",
            rows=True,
        )
        self.table.horizontalHeader().setMinimumSectionSize(36)
        self.export_button = PushButton(
            text="Export results…",
            enabled=False,
            tooltip="<image>_AFT_cells.csv (all columns), _AFT_windows.csv, "
            "_AFT_params.yaml",
        )
        self.export_status = info_label()
        self.run_task = BackgroundTask(
            self.run_button,
            self.cancel_button,
            self.progress,
            self._set_status,
            "Cancelled.",
            has_result=lambda: self.last_run is not None,
            on_finished=shared.refresh,
        )
        form = shared.form
        form.add_rows(
            "AFT",
            [
                (None, pair(self.run_button, self.cancel_button), None),
                (None, self.progress, None),
                (None, self.status, None),
            ],
        )
        form.add_page(
            "Results",
            [
                (None, self.table, None),
                (None, self.export_button, None),
                (None, self.export_status, None),
            ],
        )
        self.table.cellClicked.connect(self._on_table_click)
        self.run_button.changed.connect(self.run)
        self.export_button.changed.connect(lambda: self.export())
        shared.status.connect(self._set_status)
        shared.params_changed.connect(self._on_params)

    def stop(self):
        self.run_task.cancel()

    def _on_params(self, p):
        self.run_button.enabled = self.run_task.idle and p.step >= 1

    def _set_status(self, s: str):
        show_text(self.status, s)

    # -- run ----------------------------------------------------------------------------------
    def run(self, *_):
        """Start a run in a thread worker (progress + cancel). Returns the worker."""
        inputs = self.shared.inputs
        if not self.run_task.idle or inputs.image_layer is None:
            if inputs.image_layer is None:
                self._set_status("Choose an image layer.")
            return None
        try:
            image, ch = inputs.image_plane()
            labels = inputs.labels_plane()
            if image.ndim != 2:
                raise ValueError(
                    f"analysed plane is {image.shape}; choose the channel axis / RGB channel"
                )
            if labels is not None and labels.shape != image.shape:
                raise ValueError(
                    f"labels {labels.shape} != image plane {image.shape}"
                )
        except Exception as e:
            self._set_status(f"Error: {e}")
            return None
        ps = self.shared.parameters.paramset()
        p = ps.params
        ctx = {
            "image_layer": inputs.image_layer,
            "image_name": inputs.image_layer.name,  # exports keep the name at run time
            "channel": ch,
            "params": p,
            "paramset": ps,
            "metadata": self.shared.metadata(p, ch),
            "pixel_size": inputs.pixel_size(),
        }
        kw = {"n_null": ps.n_null, "exclude_border": ps.exclude_border}
        return self.run_task.start(
            lambda: iter_run(image, labels, p, **kw),
            lambda r: self._on_done(r, ctx),
        )

    def cancel(self, *_):
        self.run_task.cancel()

    def _on_done(self, run: AFTRun, ctx: dict):
        self._run_ctx = ctx
        self.shared.run_done.emit()
        run.info.update(ctx["metadata"])
        self.last_run = run
        lyr = ctx["image_layer"]
        if lyr in self.viewer.layers:
            self.output_layers = add_run_layers(
                self.viewer,
                run,
                lyr,
                ctx["metadata"],
                vector_colour=self.shared.vector_colour,
            )
        self._fill_table(run)
        self.export_button.enabled = True
        show_text(self.export_status, "")

    # -- results ------------------------------------------------------------------------------
    def _fill_table(self, run: AFTRun):
        """Compact view (4 columns, 3 decimals); missing columns (e.g. no null) stay
        blank."""
        df = run.cells
        set_header(self.table, _header(TABLE_COLS))
        columns = [
            df[col].to_numpy() if col in df.columns else [None] * len(df)
            for col in TABLE_COLS
        ]
        rows = [
            [_cell_text(v) for v in row] for row in zip(*columns, strict=True)
        ]
        fill(self.table, rows, align=RIGHT)

    def _on_table_click(self, row: int, _col: int = 0):
        run = self.last_run
        if run is None or not run.per_cell:
            return
        label = int(run.cells["label"].iloc[row])
        focus_cell(
            self.viewer, run.labels, label, self._run_ctx.get("image_layer")
        )

    def export(self, outdir: str | None = None) -> dict | None:
        """Write <image>_AFT_cells.csv, <image>_AFT_windows.csv, <image>_AFT_params.yaml
        (re-importable)."""
        run = self.last_run
        if run is None:
            return None
        if outdir is None:
            outdir = QFileDialog.getExistingDirectory(
                self.shared.dialog_parent, "Export AFT results to folder"
            )
            if not outdir:
                return None
        ctx = self._run_ctx
        try:
            paths = export_run(
                run,
                outdir,
                run_stem(ctx["image_name"], ctx.get("channel")),
                ctx["paramset"],
                ctx["metadata"],
                file=ctx["image_name"],
                channel=ctx.get("channel"),
                um_per_px=ctx["pixel_size"].um,
            )
        except Exception as e:
            show_text(self.export_status, f"Export failed: {e}")
            return None
        show_text(
            self.export_status,
            "Exported: " + ", ".join(p.name for p in paths.values()),
        )
        return paths
