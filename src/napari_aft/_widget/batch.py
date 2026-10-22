"""Batch tab: the current parameters over a folder of images, with their masks where found
(``core.batch``, reference ``AFT_batch.m``).

The folders are paired by name as soon as they change (``core.pairing``) and the table lists
every image with its mask (an image without one is analysed as a whole field) or the reason
it is skipped, then the unused masks, the ignored files and the files no installed bioio
reader reads; after a batch, each image's result. Masks are read as labels, or as one region
if they have a single non-zero value; pixel sizes come from each file's metadata. *Run
batch* writes the same files as *Export* for every image, in a background job. *Open in
viewer* adds the selected image (and its mask as labels) and selects them in *Input*, so
*Run AFT* gives that image's batch result.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
from magicgui.widgets import ComboBox, LineEdit, PushButton, SpinBox
from qtpy.QtCore import QUrl
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import QAbstractItemView, QFileDialog, QStyle

from ..core.batch import (
    OK,
    SUMMARY_NAME,
    check_output,
    default_output,
    iter_batch,
)
from ..core.pairing import (
    RULE_AUTO,
    RULE_CELLPOSE,
    RULE_NONE,
    RULE_REFERENCE,
    RULE_SAME,
    Pairing,
    pair_folder,
)
from ..core.reading import (
    open_image,
    pixel_size_of,
    read_mask,
    viewer_data,
)
from .form import (
    info_label,
    pair,
    progress_bar,
    show_text,
    tool_button,
)
from .tables import TABLE_H, Stretch, fill, make_table
from .tasks import BackgroundTask

# pairing rule choices (label, value)
BATCH_RULES = [
    ("auto", RULE_AUTO),
    ("mask_<name> (reference)", RULE_REFERENCE),
    ("<name>_cp_masks (Cellpose)", RULE_CELLPOSE),
    ("same name (mask folder)", RULE_SAME),
    ("none: whole field", RULE_NONE),
]
NO_MASK = "none: whole field"  # mask column of an image without a mask
MASK_TYPE = (
    "auto"  # labels, or one region if the mask has a single non-zero value
)


def _batch_result(r) -> str:
    """Result column of the batch table for a summary row."""
    if r.status != OK:
        return f"{r.status}: {r.error}"
    op = r.median_order_parameter
    txt = "OP –" if not np.isfinite(op) else f"OP {op:.3f}"
    return txt + (
        f", {int(r.n_cells)} cells" if np.isfinite(r.n_cells) else ""
    )


class BatchSection:
    """The *Batch* tab."""

    def __init__(self, shared):
        self.shared = shared
        self.viewer = shared.viewer
        self.batch_pairing: Pairing | None = None
        self.last_batch = None  # summary table of the last finished batch
        self._batch_ctx: dict = {}
        self.batch_dir = LineEdit(
            tooltip="Folder of images: every file (not its subfolders) that an installed "
            "bioio reader plugin reads (TIFF / OME-TIFF, PNG / JPG; more formats with more "
            "bioio plugins). Files named like masks or Cellpose side outputs are never "
            "analysed as images."
        )
        self.batch_dir_button = tool_button(
            "Choose…",
            "Choose the image folder",
            QStyle.StandardPixmap.SP_DirOpenIcon,
        )
        self.batch_mask_dir = LineEdit(
            tooltip="Folder of the masks; empty = the image folder"
        )
        self.batch_mask_dir_button = tool_button(
            "Choose…",
            "Choose the mask folder",
            QStyle.StandardPixmap.SP_DirOpenIcon,
        )
        self.batch_rule = ComboBox(
            choices=BATCH_RULES,
            value=RULE_AUTO,
            tooltip="How a mask is found for an image (by name; the mask may have "
            "another extension). An image without a mask is analysed as a whole "
            "field; 'none' ignores masks.",
        )
        self.batch_channel = SpinBox(
            min=0,
            max=1000,
            tooltip="Channel (0-based) along the file's C axis, or its RGB sample (0 R, "
            "1 G, 2 B); ignored for single-channel files. Files with a T or Z axis "
            "(stacks, time series) are reported, not analysed.",
        )
        self.batch_out = LineEdit(
            tooltip="Output folder; empty = <image folder>/output (as AFT_batch.m). "
            "Must not be the image or mask folder; earlier results of the same "
            "names are replaced."
        )
        self.batch_out_button = tool_button(
            "Choose…",
            "Choose the output folder",
            QStyle.StandardPixmap.SP_DirOpenIcon,
        )
        self.batch_table = make_table(
            [("Image", ""), ("Mask", ""), ("Result", "")],
            [Stretch] * 3,
            (TABLE_H * 2 // 3, TABLE_H),
            "Pairs found (unused masks and ignored files at the end); after a batch, "
            "the result of each image. Select a row and press Open in viewer.",
            selection=QAbstractItemView.SelectionMode.SingleSelection,
            rows=True,
        )
        self.batch_info = info_label(hidden=False)
        self.batch_button = PushButton(
            text="Run batch",
            enabled=False,
            tooltip="Run AFT with the parameters above on every listed image (in the "
            "background) and write <image>_AFT_cells.csv, _AFT_windows.csv, "
            f"_AFT_params.yaml per image and {SUMMARY_NAME}",
        )
        self.batch_cancel_button = PushButton(text="Cancel", enabled=False)
        self.batch_status = info_label()
        self.batch_progress = progress_bar()
        self.batch_open_button = PushButton(
            text="Open output folder",
            enabled=False,
            tooltip="Open the output folder of the last batch",
        )
        self.batch_load_button = PushButton(
            text="Open in viewer",
            enabled=False,
            tooltip="Add the selected image (and its mask as labels) to the viewer and "
            "select them in Input, with the batch's channel; Run AFT then gives that "
            "image's batch result",
        )
        self.batch_task = BackgroundTask(
            self.batch_button,
            self.batch_cancel_button,
            self.batch_progress,
            self._set_batch_status,
            f"Batch cancelled; {SUMMARY_NAME} lists the images done so far.",
            has_result=lambda: self.last_batch is not None,
            on_finished=self._on_batch_finished,
        )
        shared.form.add_page(
            "Batch",
            [
                ("Image folder", self.batch_dir, self.batch_dir_button),
                (
                    "Mask folder",
                    self.batch_mask_dir,
                    self.batch_mask_dir_button,
                ),
                ("Mask names", self.batch_rule, None),
                ("Channel", self.batch_channel, None),
                ("Output folder", self.batch_out, self.batch_out_button),
                (None, self.batch_table, None),
                (None, self.batch_info, None),
                (
                    None,
                    pair(self.batch_button, self.batch_cancel_button),
                    None,
                ),
                (None, self.batch_status, None),
                (None, self.batch_progress, None),
                (
                    None,
                    pair(self.batch_open_button, self.batch_load_button),
                    None,
                ),
            ],
        )
        for edit, button, title in (
            (self.batch_dir, self.batch_dir_button, "Image folder"),
            (self.batch_mask_dir, self.batch_mask_dir_button, "Mask folder"),
            (self.batch_out, self.batch_out_button, "Output folder"),
        ):
            button.clicked.connect(partial(self._choose_folder, edit, title))
        for w in (self.batch_dir, self.batch_mask_dir, self.batch_rule):
            w.changed.connect(self.refresh_batch)
        self.batch_button.changed.connect(self.run_batch)
        self.batch_open_button.changed.connect(self.open_batch_output)
        self.batch_load_button.changed.connect(lambda: self.load_batch_item())
        self.batch_table.itemSelectionChanged.connect(self._on_batch_select)
        shared.params_changed.connect(self._on_params)
        self.refresh_batch()

    def stop(self):
        self.batch_task.cancel()

    def _on_params(self, p):
        self.batch_button.enabled = (
            self.batch_task.idle
            and p.step >= 1
            and self.batch_pairing is not None
            and bool(self.batch_pairing.to_run)
        )

    def _choose_folder(self, edit, title: str, *_):
        path = QFileDialog.getExistingDirectory(
            self.shared.dialog_parent, title, edit.value
        )
        if path:
            edit.value = path

    def _set_batch_status(self, s: str):
        show_text(self.batch_status, s)

    # -- pairs --------------------------------------------------------------------------------
    def batch_output(self) -> Path | None:
        """The output folder: the field, else <image folder>/output (None without a folder)."""
        if out := self.batch_out.value.strip():
            return Path(out)
        if d := self.batch_dir.value.strip():
            return default_output(d)
        return None

    def refresh_batch(self, *_) -> Pairing | None:
        """Re-pair the folders and list the pairs."""
        rule = self.batch_rule.value
        self.batch_pairing = None
        folder = self.batch_dir.value.strip()
        out = self.batch_output()
        self.batch_out.native.setPlaceholderText(str(out) if out else "")
        if not folder:
            self.batch_info.setText("Choose an image folder.")
        else:
            try:
                self.batch_pairing = pair_folder(
                    folder, self.batch_mask_dir.value.strip() or None, rule
                )
            except Exception as e:
                self.batch_info.setText(f"Error: {e}")
            else:
                self.batch_info.setText(self.batch_pairing.describe())
        self._fill_batch_table()
        self.shared.refresh()
        return self.batch_pairing

    def _fill_batch_table(self, summary=None):
        """One row per image (mask or reason; with ``summary``, the result), then the unused
        masks and the ignored files."""
        pairing = self.batch_pairing
        rows = []
        if pairing is not None:
            done = (
                {}
                if summary is None
                else {
                    r.image: r
                    for r in summary.itertuples(index=False)
                    if r.image
                }
            )
            for it in pairing.items:
                if (r := done.get(it.image.name)) is not None:
                    note = _batch_result(r)
                elif it.skip:
                    note = f"skipped: {it.skip}"
                else:
                    note = ""
                rows.append(
                    (
                        it.image.name,
                        it.mask.name if it.mask else NO_MASK,
                        note,
                    )
                )
            rows += [
                ("", m.name, f"unused: {why}")
                for m, why in pairing.unused_masks
            ]
            rows += [
                (f.name, "", f"ignored: {why}") for f, why in pairing.ignored
            ]
            rows += [
                (f.name, "", f"not read: {why}")
                for f, why in pairing.unreadable
            ]
        fill(self.batch_table, rows, tooltips=True)
        self._on_batch_select()

    def _batch_row_item(self, row: int | None = None):
        """The BatchItem of a table row (default: the selected row), or None."""
        if row is None:
            rows = {i.row() for i in self.batch_table.selectedIndexes()}
            row = min(rows) if rows else None
        items = self.batch_pairing.items if self.batch_pairing else []
        return (
            items[row] if row is not None and 0 <= row < len(items) else None
        )

    def _on_batch_select(self, *_):
        self.batch_load_button.enabled = self._batch_row_item() is not None

    # -- run ----------------------------------------------------------------------------------
    def run_batch(self, *_):
        """Start the batch in a thread worker (progress + cancel). Returns the worker."""
        if not self.batch_task.idle:
            return None
        pairing = self.refresh_batch()
        try:
            if pairing is None:
                raise ValueError(
                    self.batch_info.text().removeprefix("Error: ")
                )
            if not pairing.to_run:
                raise ValueError("no image to analyse")
            out = check_output(self.batch_output(), pairing)
            ps = self.shared.parameters.paramset()
            if ps.params.step < 1:
                raise ValueError("grid step < 1 px")
        except Exception as e:
            self._set_batch_status(f"Error: {e}")
            return None
        kw = {"channel": int(self.batch_channel.value), "mask_type": MASK_TYPE}
        self._batch_ctx = {"pairing": pairing, "output": out, **kw}
        self.last_batch = None
        return self.batch_task.start(
            lambda: iter_batch(pairing, out, ps, **kw), self._on_batch_done
        )

    def cancel_batch(self, *_):
        self.batch_task.cancel()

    def _on_batch_finished(self):
        out = self._batch_ctx.get("output")
        self.batch_open_button.enabled = out is not None and out.is_dir()
        self.shared.refresh()

    def _on_batch_done(self, summary):
        self.last_batch = summary
        self._fill_batch_table(summary)

    def open_batch_output(self, *_) -> bool:
        out = self._batch_ctx.get("output")
        return out is not None and QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(out))
        )

    def load_batch_item(self, row: int | None = None):
        """Add the image of a batch row (default: the selected one) and its mask (as labels,
        binary masks as one region) to the viewer and select them in Input with the batch's
        channel, so Run AFT and Export give that image's batch files. A file with channels
        opens as a channel stack (C, Y, X), an RGB(A) file as an RGB layer. The file's pixel
        size becomes the layers' scale (µm). Returns the image layer."""
        item = self._batch_row_item(row)
        if item is None:
            return None
        channel = int(self.batch_channel.value)
        try:
            image = open_image(item.image)
            data, ax, rgb = viewer_data(image, channel)
            plane_shape = data.shape[-2:] if ax == "C" else data.shape[:2]
            labels = None
            if item.mask is not None:
                labels = read_mask(item.mask, plane_shape, MASK_TYPE)[0]
            size = pixel_size_of(image)
        except Exception as e:
            self._set_batch_status(f"Error: {e}")
            return None
        yx, kw = {}, {}
        if size.known:
            yx = kw = {"scale": (size.um, size.um), "units": ("µm", "µm")}
            if ax == "C":  # the channel axis stays in px
                kw = {
                    "scale": (1.0, size.um, size.um),
                    "units": ("pixel", "µm", "µm"),
                }
        self.viewer.add_image(data, name=item.image.stem, rgb=rgb, **kw)
        image = list(self.viewer.layers)[-1]
        inputs = self.shared.inputs
        inputs.select_batch_image(
            image,
            channel_axis=0 if ax == "C" else None,
            channel=channel if ax == "C" or rgb else None,
        )
        lab = None
        if labels is not None:
            self.viewer.add_labels(
                labels, name=item.mask.stem, opacity=0.3, **yx
            )
            lab = list(self.viewer.layers)[-1]
        inputs.select_labels(lab)
        self.viewer.layers.selection.active = image
        self._set_batch_status("")
        return image
