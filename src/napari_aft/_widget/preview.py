"""Vector colour and live preview, in the AFT tab.

*Vector colour* colours every AFT vectors layer (runs and the preview) and recolours existing
ones. *Live preview*: AFT re-run on the current view (cut to its central ``PREVIEW_MAX_PX``
px) whenever a parameter, the input or the view changes, debounced; the crop sits on the full
image's window grid, so its vectors equal those of a full run (``core.run.run_crop``). The
preview runs on the GUI thread, so the debounce follows its duration: twice the last update,
within ``PREVIEW_DEBOUNCE_MS`` (fast previews follow at once, slow ones don't stall panning).
"""

from __future__ import annotations

import time

from magicgui.widgets import CheckBox, ComboBox
from qtpy.QtCore import QTimer

from .._layers import (
    VECTOR_COLOURS,
    preview_names,
    recolour_vectors,
    remove_layers,
    update_preview_layers,
)
from .._viewport import view_box
from ..core.run import PREVIEW_MAX_PX, CropPreview, run_crop, snap_box
from .form import info_label, show_text

PREVIEW_DEBOUNCE_MS = (40, 250)  # min, max


class PreviewSection:
    """*Vector colour* and *Live preview* rows of the AFT tab; holds the preview layers."""

    def __init__(self, shared):
        self.shared = shared
        self.viewer = shared.viewer
        self.preview: CropPreview | None = None
        self.preview_layers: dict = {}
        self._preview_timer = QTimer(shared)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(PREVIEW_DEBOUNCE_MS[0])
        self._preview_timer.timeout.connect(self.update_preview)
        self.vector_colour = ComboBox(
            choices=list(VECTOR_COLOURS),
            value=shared.vector_colour,
            tooltip="Colour of the AFT vectors (also recolours existing ones): "
            "orientation = cyclic angle colour (twilight, ±90° same); "
            "local order = local order parameter 0–1 (viridis), "
            "grey = undefined (grid edge / outside cells)",
        )
        self.live = CheckBox(
            text="Live preview",
            value=False,
            tooltip="Re-run AFT on the current view (debounced) whenever a parameter, "
            "the input or the view changes; adds *_AFT_preview vectors and "
            "*_AFT_scale, one window and one neighbourhood block to scale. Larger "
            f"views are cut to their central {PREVIEW_MAX_PX}×{PREVIEW_MAX_PX} px. "
            "The crop sits on the full image's window grid, so its vectors equal "
            "those of a full run.",
        )
        self.preview_status = info_label()
        shared.form.add_rows(
            "AFT",
            [
                ("Vector colour", self.vector_colour, None),
                ("", self.live, None),
                (None, self.preview_status, None),
            ],
        )
        self.vector_colour.changed.connect(self._on_vector_colour)
        self.live.changed.connect(self._on_live)
        shared.selection_changed.connect(self.schedule_preview)
        shared.params_changed.connect(self.schedule_preview)

    def stop(self):
        """Stop the preview (the widget is closing)."""
        self._preview_timer.stop()

    def _on_vector_colour(self, mode: str):
        """Recolour every AFT vectors layer in the viewer (no re-run)."""
        self.shared.vector_colour = mode
        recolour_vectors(self.viewer, mode)

    # -- live preview -------------------------------------------------------------------------
    def on_view(self, *_):
        self.schedule_preview()

    def _on_live(self, on: bool):
        if on:
            self.update_preview()
        else:
            self._preview_timer.stop()
            self.remove_preview()

    def schedule_preview(self, *_):
        """Debounced preview update (restarts the timer on every change)."""
        if self.live.value:
            self._preview_timer.start()

    def _set_preview_status(self, s: str):
        show_text(self.preview_status, s)

    def remove_preview(self):
        remove_layers(self.viewer, self.preview_layers)
        self.preview_layers = {}
        self.preview = None
        self._set_preview_status("")

    def update_preview(self) -> CropPreview | None:
        """Re-run AFT on the current view and update the preview layers. Synchronous: the
        crop is at most PREVIEW_MAX_PX per side (tens of ms). Only problems are reported."""
        if not self.live.value:
            return None
        t0 = time.perf_counter()
        inputs = self.shared.inputs
        lyr = inputs.image_layer
        if lyr is None:
            self._set_preview_status("Preview: choose an image layer.")
            return None
        try:
            image, ch = inputs.image_plane()
            labels = inputs.labels_plane(copy=False)
            if image.ndim != 2:
                raise ValueError(
                    "choose the channel axis / RGB channel of the image"
                )
            if labels is not None and labels.shape != image.shape:
                raise ValueError(
                    f"labels {labels.shape} != image plane {image.shape}"
                )
            ps = self.shared.parameters.paramset()
            p = ps.params
            if p.step < 1:
                raise ValueError("grid step < 1 px")
            box = view_box(self.viewer, lyr)
            r0, r1, c0, c1 = snap_box(image.shape, box, p)
            if min(r1 - r0, c1 - c0) < p.window_size:
                raise ValueError(
                    f"the view ({c1 - c0}×{r1 - r0} px in the image) is smaller "
                    f"than the window ({p.window_size} px)"
                )
            prev = run_crop(image, labels, p, box, ps.exclude_border)
        except Exception as e:
            self._set_preview_status(f"Preview: {e}")
            return None
        stem = lyr.name
        old = self.preview_layers.get("preview")
        if old is not None and old.name != preview_names(stem)["preview"]:
            self.remove_preview()  # another image: start new layers
        self.preview_layers = update_preview_layers(
            self.viewer,
            prev,
            lyr,
            self.shared.metadata(p, ch),
            stem=stem,
            vector_colour=self.shared.vector_colour,
            layers=self.preview_layers,
        )
        self.preview = prev
        self._set_preview_status("")
        lo, hi = PREVIEW_DEBOUNCE_MS
        ms = 2e3 * (time.perf_counter() - t0)
        self._preview_timer.setInterval(int(min(max(ms, lo), hi)))
        return prev
