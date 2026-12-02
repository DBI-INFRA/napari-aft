"""Vector color, live preview and parameter preview, in the AFT tab.

*Vector color* colors every AFT vectors layer (runs and the preview) and recolors existing
ones. A color feature picked in napari's layer controls of such a layer sets *Vector color*.
*Live preview* re-runs AFT on the current view, cut to its central ``preview_side`` px,
whenever a parameter, the input or the view changes. The crop sits on the full image's window
grid, so its vectors equal those of a full run (``core.run.run_crop``). *Show window to
scale* draws one window and one neighborhood block to scale on the same crop, without an AFT
run.
The preview runs on the GUI thread, so its debounce is twice the last update's duration,
within ``PREVIEW_DEBOUNCE_MS``. Fast previews follow at once and slow ones do not stall
panning.
"""

from __future__ import annotations

import time

import numpy as np
from magicgui.widgets import CheckBox, ComboBox
from qtpy.QtCore import QTimer

from .._layers import (
    VECTOR_COLORS,
    recolor_vectors,
    remove_layers,
    update_preview_layers,
    vector_color_mode,
)
from .._viewport import view_box
from ..core.run import CropPreview, run_crop, snap_box
from .form import HSPACE, colorbar, info_label, pair, set_colorbar, show_text

PREVIEW_DEBOUNCE_MS = (40, 250)  # min, max


class PreviewSection:
    """*Vector color* and the *Live preview* / *Show window to scale* rows of the AFT tab. It
    holds the preview layers."""

    def __init__(self, shared):
        self.shared = shared
        self.viewer = shared.viewer
        self.preview: CropPreview | None = None
        self.preview_layers: dict = {}
        self._preview_stem: str | None = None
        self._preview_timer = QTimer(shared)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(PREVIEW_DEBOUNCE_MS[0])
        self._preview_timer.timeout.connect(self.update_preview)
        self.vector_color = ComboBox(choices=list(VECTOR_COLORS), value=shared.vector_color)
        self.legend = colorbar()
        self._set_legend(shared.vector_color)
        self.live = CheckBox(text="Live preview", value=False)
        self.param_preview = CheckBox(text="Show window to scale", value=False)
        self.preview_status = info_label()
        shared.form.add_rows(
            "AFT",
            [
                ("Vector color", self.vector_color, None),
                (None, self.legend, None),
                # full width: both labels fit a narrow dock
                (
                    None,
                    pair(self.live, self.param_preview, spacing=HSPACE),
                    None,
                ),
                (None, self.preview_status, None),
            ],
        )
        self.vector_color.changed.connect(self._on_vector_color)
        self.live.changed.connect(self._on_toggle)
        self.param_preview.changed.connect(self._on_toggle)
        shared.selection_changed.connect(self.schedule_preview)
        shared.params_changed.connect(self.schedule_preview)
        shared.run_done.connect(self.end_previews)

    def stop(self):
        """Stop the preview (the widget is closing)."""
        self._preview_timer.stop()

    def _on_vector_color(self, mode: str):
        """Recolor every AFT vectors layer in the viewer (no re-run)."""
        self.shared.vector_color = mode
        self._set_legend(mode)
        recolor_vectors(self.viewer, mode)

    def _set_legend(self, mode: str):
        from napari.utils.colormaps import ensure_colormap

        _, cmap, (lo, hi) = VECTOR_COLORS[mode]
        unit = "°" if mode == "orientation" else ""
        colors = ensure_colormap(cmap).map(np.linspace(0, 1, 64))
        set_colorbar(self.legend, colors, f"{lo:g}{unit}".replace("-", "−"), f"{hi:g}{unit}")

    def on_layer_color(self, event):
        """An AFT vectors layer changed color: follow a feature picked in napari's layer
        controls, so its colormap and limits match the feature."""
        mode = vector_color_mode(event.source)
        if mode and mode != self.vector_color.value:
            self.vector_color.value = mode

    # -- live preview -------------------------------------------------------------------------
    @property
    def previewing(self) -> bool:
        return self.live.value or self.param_preview.value

    def on_view(self, *_):
        self.schedule_preview()

    def _on_toggle(self, *_):
        if self.previewing:
            self.update_preview()
        else:
            self._preview_timer.stop()
            self.remove_preview()

    def end_previews(self, *_):
        """Untick both previews and remove their layers (a run's results came in)."""
        with self.live.changed.blocked(), self.param_preview.changed.blocked():
            self.live.value = self.param_preview.value = False
        self._on_toggle()

    def schedule_preview(self, *_):
        """Debounced preview update (restarts the timer on every change)."""
        if self.previewing:
            self._preview_timer.start()

    def _set_preview_status(self, s: str):
        show_text(self.preview_status, s)

    def remove_preview(self):
        remove_layers(self.viewer, self.preview_layers)
        self.preview_layers = {}
        self.preview = None
        self._set_preview_status("")

    def update_preview(self) -> CropPreview | None:
        """Update the preview layers on the current view: the vectors (AFT re-run on the crop)
        if *Live preview* is ticked, the window and neighborhood if *Show window to scale* is.
        Synchronous: the crop is at most ``preview_side`` px per side. Only
        problems are reported. Returns the AFT preview, or None without one."""
        if not self.previewing:
            return None
        t0 = time.perf_counter()
        inputs = self.shared.inputs
        lyr = inputs.image_layer
        if lyr is None:
            self._set_preview_status("Preview: choose an image layer.")
            return None
        try:
            # lazy: run_crop reads only the crop of a dask / multiscale image
            image, ch, labels = inputs.planes(copy=False, lazy=True)
            ps = self.shared.parameters.paramset()
            p = ps.params
            if p.step < 1:
                raise ValueError("grid step < 1 px")
            box = snap_box(image.shape, view_box(self.viewer, lyr), p)
            r0, r1, c0, c1 = box
            if min(r1 - r0, c1 - c0) < p.window_size:
                raise ValueError(
                    f"the view ({c1 - c0}×{r1 - r0} px in the image) is smaller "
                    f"than the window ({p.window_size} px)"
                )
            prev = None
            if self.live.value:
                prev = run_crop(image, labels, p, box, ps.exclude_border)
                box = prev.box
        except Exception as e:
            self._set_preview_status(f"Preview: {e}")
            return None
        if self._preview_stem != lyr.name:
            self.remove_preview()  # another image: start new layers
            self._preview_stem = lyr.name
        self.preview_layers = update_preview_layers(
            self.viewer,
            lyr,
            self.shared.metadata(p, ch),
            box,
            p,
            prev=prev,
            scale=self.param_preview.value,
            stem=lyr.name,
            vector_color=self.shared.vector_color,
            layers=self.preview_layers,
        )
        self.preview = prev
        self._set_preview_status("")
        lo, hi = PREVIEW_DEBOUNCE_MS
        ms = 2e3 * (time.perf_counter() - t0)
        self._preview_timer.setInterval(int(min(max(ms, lo), hi)))
        return prev
