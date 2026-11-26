"""What the sections share, and the only way they reach each other.

Two sections provide the analysis inputs and the others consume them:

* ``inputs`` (``InputSection``): ``image_layer``, ``labels_layer``, ``planes()``,
  ``image_plane()``, ``labels_plane()``, ``pixel_size()``, and ``select_batch_image()`` /
  ``select_labels()`` for *Batch › Open in viewer*.
* ``parameters`` (``ParametersSection``, Preprocessing and the AFT tab's parameters):
  ``params()``, ``paramset()`` and ``update_info()``.

Signals (all emitted on the GUI thread, so a connected slot runs at once):

* ``params_changed(AFTParams)``: a parameter changed, or a job ended. Start buttons are
  enabled from it and the live preview is scheduled.
* ``selection_changed``: the image, its channel or the labels changed (live preview, the
  label-only preprocessing rows).
* ``pixel_size_changed``: the image's pixel size may have changed (µm presets, readouts).
* ``run_done``: *Run AFT*'s results came in (the previews are switched off).
* ``status(str)``: a message for the widget's status line (under *Run AFT*).

``vector_colour`` is the *Vector colour* mode of runs and the live preview.
"""

from __future__ import annotations

from qtpy.QtCore import QObject, Signal

from ..core.run import run_record


class Shared(QObject):
    params_changed = Signal(object)
    selection_changed = Signal()
    pixel_size_changed = Signal()
    run_done = Signal()
    status = Signal(str)

    def __init__(self, viewer, form, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.form = form
        self.inputs = None  # set once the Input section exists
        self.parameters = None  # set once the parameter sections exist
        self.vector_colour = "orientation"

    @property
    def dialog_parent(self):
        """The widget, as the parent of file dialogs."""
        return self.parent()

    @property
    def theme(self) -> str:
        return getattr(self.viewer, "theme", "dark")

    def refresh(self):
        """Re-evaluate everything that depends on the parameters (warnings, readouts, start
        buttons, the live preview)."""
        self.parameters.update_info()

    def metadata(self, p, channel: int | None) -> dict:
        """Layer metadata / export provenance of a run on the chosen inputs with ``p``:
        parameters, inputs and, with a pixel size, the pixel size, its source and the
        lengths in µm."""
        ps = self.parameters.paramset()
        image, labels = self.inputs.image_layer, self.inputs.labels_layer
        return run_record(
            p,
            self.inputs.pixel_size(),
            ps.lengths_um,
            image=image.name if image else None,
            channel=channel,
            labels=labels.name if labels else None,
            exclude_border=ps.exclude_border,
            n_null=ps.n_null,
        )
