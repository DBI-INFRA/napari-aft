"""Parameter search tab: the order parameter vs window size, one line per neighbourhood
radius (``core.scan``), on the analysed plane with the other parameters of the AFT tab, in a
background job; θ grids are cached across scans. With labels the plot shows the median over
cells or one cell (the *Plot* row appears once there is that choice).
"""

from __future__ import annotations

import re

from magicgui.widgets import ComboBox, LineEdit, PushButton

from ..core.scan import (
    DEFAULT_RADII,
    DEFAULT_WINDOWS,
    ThetaCache,
    iter_scan,
    scan_summary,
)
from .form import info_label, pair, progress_bar, show_text
from .plots import PLOT_H, SERIES, PlotArea, draw_scan
from .tasks import BackgroundTask


def parse_ints(
    text: str, what: str, lo: int, most: int | None = None
) -> list[int]:
    """Comma/space-separated integers >= ``lo`` (sorted, unique); ValueError otherwise."""
    try:
        vals = sorted(
            {int(t) for t in re.split(r"[,;\s]+", text.strip()) if t}
        )
    except ValueError:
        raise ValueError(f"{what}: integers separated by commas") from None
    if not vals or vals[0] < lo:
        raise ValueError(f"{what}: at least one value, all >= {lo}")
    if most is not None and len(vals) > most:
        raise ValueError(f"{what}: at most {most} values")
    return vals


class ScanSection:
    """The *Parameter search* tab."""

    def __init__(self, shared):
        self.shared = shared
        self.last_scan = None
        self._per_cell = False  # of the running / last scan
        self._theta_cache: ThetaCache | None = None
        self.scan_windows = LineEdit(
            value=", ".join(map(str, DEFAULT_WINDOWS)),
            tooltip="Window sizes to scan (px), separated by commas; even sizes are "
            "made odd. The other parameters are those of the AFT tab.",
        )
        self.scan_radii = LineEdit(
            value=", ".join(map(str, DEFAULT_RADII)),
            tooltip="Neighbourhood radii n to scan, up to 8: the order parameter of a "
            "window compares it with the (2n+1)×(2n+1) windows around it. One line "
            "per radius; AFT runs once per window size and every radius reuses it.",
        )
        self.scan_button = PushButton(
            text="Scan",
            tooltip="Order parameter vs window size, one line per radius, on the "
            "analysed plane (per cell with labels). With null permutations > 0, "
            "the permutation null (dashed) is added (not in reference AFT).",
        )
        self.scan_cancel_button = PushButton(text="Cancel", enabled=False)
        self.scan_status = info_label()
        self.scan_progress = progress_bar()
        self.scan_show = ComboBox(
            choices=[],
            tooltip="Plot the median over cells or one cell",
        )
        self.scan_plot = PlotArea(PLOT_H)
        self.plot_box = self.scan_plot.box
        self.scan_task = BackgroundTask(
            self.scan_button,
            self.scan_cancel_button,
            self.scan_progress,
            self._set_scan_status,
            "Scan cancelled.",
            has_result=lambda: self.last_scan is not None,
            on_finished=shared.refresh,
        )
        shared.form.add_page(
            "Parameter search",
            [
                ("Window sizes (px)", self.scan_windows, None),
                ("Neighbourhood radii", self.scan_radii, None),
                (
                    None,
                    pair(self.scan_button, self.scan_cancel_button),
                    None,
                ),
                (None, self.scan_status, None),
                (None, self.scan_progress, None),
                ("Plot", self.scan_show, None),
                (None, self.plot_box, None),
            ],
        )
        shared.form.set_row_visible(self.scan_show, False)
        self.scan_show.changed.connect(lambda *_: self.plot_scan())
        self.scan_button.changed.connect(self.scan)
        shared.params_changed.connect(self._on_params)

    @property
    def canvas(self):
        return self.scan_plot.canvas

    def stop(self):
        """Cancel the scan (the widget is closing)."""
        self.scan_task.cancel()

    def _on_params(self, p):
        self.scan_button.enabled = self.scan_task.idle and p.step >= 1

    def scan(self, *_):
        """Start the scan in a thread worker (progress + cancel). Returns the worker."""
        if not self.scan_task.idle:
            return None
        inputs = self.shared.inputs
        if inputs.image_layer is None:
            self._set_scan_status("Choose an image layer.")
            return None
        try:
            windows = parse_ints(self.scan_windows.value, "Window sizes", 3)
            radii = parse_ints(
                self.scan_radii.value,
                "Neighbourhood radii",
                1,
                len(SERIES["dark"]),
            )
            image, _ = inputs.image_plane()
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
            self._set_scan_status(f"Error: {e}")
            return None
        ps = self.shared.parameters.paramset()
        p = ps.params
        if self._theta_cache is None:
            self._theta_cache = ThetaCache(image, p)
        kw = {
            "window_sizes": windows,
            "radii": radii,
            "n_null": ps.n_null,
            "exclude_border": ps.exclude_border,
            "cache": self._theta_cache,
        }
        self._per_cell = labels is not None
        return self.scan_task.start(
            lambda: iter_scan(image, labels, p, **kw), self._on_scan_done
        )

    def cancel_scan(self, *_):
        self.scan_task.cancel()

    def _set_scan_status(self, s: str):
        show_text(self.scan_status, s)

    def _on_scan_done(self, df):
        self.last_scan = df
        if self._per_cell:
            cells = sorted(df["label"].unique())
            choices = [(f"median over {len(cells)} cells", None)] + [
                (f"cell {L}", int(L)) for L in cells
            ]
        else:
            choices = [("whole field", 0)]
        self.scan_show.choices = choices
        self.scan_show.value = choices[0][1]
        self.shared.form.set_row_visible(self.scan_show, len(choices) > 1)
        self.plot_scan()

    def plot_scan(self):
        """Draw the last scan (``plots.draw_scan``). Returns the Figure."""
        if self.last_scan is None:
            return None
        fig, th = self.scan_plot.figure(self.shared.theme)
        draw_scan(fig, th, scan_summary(self.last_scan, self.scan_show.value))
        self.scan_plot.draw()
        return fig
