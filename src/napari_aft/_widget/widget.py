"""``AFTWidget``: the dock widget. It builds the sections in order, owns what they share
(``Shared``: the viewer, the layout, signals, the vector colour) and wires them to the
viewer. The sections hold the controls and the behaviour.

Every connection to the viewer (layer list, layers, camera, dims, theme) is made here
through ``Connections`` and is dropped when the widget is closed, removed from its dock or
destroyed.

Scripts and tests address the controls and actions directly on the widget
(``widget.window_size``, ``widget.run()``, ``widget.load_batch_item(0)``): an attribute the
widget lacks is looked up on its sections, in section order.
"""

from __future__ import annotations

from functools import partial

from qtpy.QtCore import QEvent, Qt
from qtpy.QtWidgets import QFrame, QScrollArea, QVBoxLayout, QWidget

from .._layers import is_ours
from .._viewport import camera_canvas
from .batch import BatchSection
from .events import Connections
from .form import Form
from .input import InputSection, sort_labels_layers
from .parameters import DEFAULT, ParametersSection
from .preview import PreviewSection
from .run import RunSection
from .scan import ScanSection
from .shared import Shared

MIN_WIDTH = 340


class AFTWidget(QWidget):
    """Main AFT dock widget, scrollable, with one aligned grid row per control. Input and
    Preprocessing are on top. Below are the tabs AFT, the default (``ParametersSection``,
    ``PreviewSection``, ``RunSection``), Parameter search (``ScanSection``), Results
    (``RunSection``) and Batch (``BatchSection``)."""

    def __init__(self, napari_viewer, parent=None):
        super().__init__(parent)
        self.viewer = napari_viewer
        # viewer-level connections, dropped on close (see disconnect_viewer)
        self._connections = Connections()
        self._docked = False
        self.destroyed.connect(partial(Connections.disconnect_all, self._connections))

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(4, 4, 4, 4)
        self.scroll_area.setWidget(content)
        outer.addWidget(self.scroll_area)
        self.setMinimumWidth(MIN_WIDTH)
        content.installEventFilter(self)

        self.form = Form(layout, self)
        self.grids, self.rows = self.form.grids, self.form.rows
        self.shared = shared = Shared(self.viewer, self.form, self)
        self.input_section = shared.inputs = InputSection(shared)
        self.params_section = shared.parameters = ParametersSection(shared)
        self.preview_section = PreviewSection(shared)
        self.scan_section = ScanSection(shared)
        self.run_section = RunSection(shared)
        self.batch_section = BatchSection(shared)
        self._sections = (
            self.input_section,
            self.params_section,
            self.preview_section,
            self.scan_section,
            self.run_section,
            self.batch_section,
        )
        self.tabs = self.form.tabs
        self.tabs.setCurrentIndex(0)  # AFT
        layout.addStretch(1)
        self._align_columns()

        connect = self._connections.connect
        ev = self.viewer.layers.events
        connect(ev.inserted, self._on_layer_inserted)
        connect(ev.removed, self._refresh_choices)
        connect(ev.moved, self._refresh_choices)
        for lyr in self.viewer.layers:
            connect(lyr.events.name, self._refresh_choices)
            self._follow_vector_colour(lyr)
        camera, _ = camera_canvas(self.viewer)
        connect(camera.events.center, self.preview_section.on_view)
        connect(camera.events.zoom, self.preview_section.on_view)
        connect(
            self.viewer.dims.events.current_step,
            self.preview_section.schedule_preview,
        )
        connect(self.viewer.events.theme, self._on_theme)
        self._refresh_choices()
        if labs := sort_labels_layers(self.viewer.layers):
            self.input_section.select_labels(labs[0])
        self.params_section.apply_preset(DEFAULT)

    def __getattr__(self, name: str):
        # only called for names the widget itself lacks: the sections' controls / actions
        for section in self.__dict__.get("_sections", ()):
            if name in vars(section) or hasattr(type(section), name):
                return getattr(section, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    # -- viewer connections -------------------------------------------------------------------
    def disconnect_viewer(self):
        """Drop every connection to the viewer (layer list, layers, camera, dims, theme), stop
        the preview timer and cancel running workers. Idempotent. Called when the widget is
        closed, removed from its dock (napari un-parents it) or destroyed."""
        self._connections.disconnect_all()
        for section in self._sections:
            if hasattr(section, "stop"):
                section.stop()

    def closeEvent(self, event):
        self.disconnect_viewer()
        super().closeEvent(event)

    def event(self, event):
        # napari's remove_dock_widget un-parents the widget without closing it
        if event.type() == QEvent.Type.ParentChange:
            if self.parent() is not None:
                self._docked = True
            elif self._docked:
                self.disconnect_viewer()
        return super().event(event)

    def _on_theme(self, *_):
        self.scan_section.plot_scan()

    def _refresh_choices(self, *_):
        """The layer list changed: re-read it into the layer combos."""
        self.input_section.reset_choices()
        self.input_section.select_default()

    def _on_layer_inserted(self, event):
        lyr = event.value
        if is_ours(lyr):  # outputs are never inputs
            self._follow_vector_colour(lyr)
            return
        self._connections.connect(lyr.events.name, self._refresh_choices)
        had_labels = self.input_section.labels_layer
        self._refresh_choices()
        self.input_section.layer_added(lyr, had_labels)

    def _follow_vector_colour(self, lyr):
        if is_ours(lyr) and "vector_colour" in lyr.metadata:
            self._connections.connect(lyr.events.edge_color, self.preview_section.on_layer_colour)

    # -- layout -------------------------------------------------------------------------------
    def _align_columns(self):
        """Same label-column width in every section and one size for all leading icon buttons
        (re-run on show / style changes, because napari's stylesheet sets the font only once
        the widget is docked). The Cellpose icon follows the button text colour."""
        self.form.align_labels()
        self.input_section.update_icon()  # before the button sizes are measured
        self.form.align_fields()

    def eventFilter(self, obj, event):
        # the scroll area hides the content's minimum width from the dock, so pass it on
        # (with room for the vertical scroll bar) to widen the dock when rows appear
        if event.type() == QEvent.Type.LayoutRequest and obj is self.scroll_area.widget():
            sa = self.scroll_area
            chrome = sa.verticalScrollBar().sizeHint().width() + 2 * sa.frameWidth()
            self.setMinimumWidth(max(MIN_WIDTH, obj.minimumSizeHint().width() + chrome))
        return super().eventFilter(obj, event)

    def showEvent(self, event):
        self._align_columns()
        super().showEvent(event)

    def changeEvent(self, event):
        if event.type() in (
            QEvent.Type.StyleChange,
            QEvent.Type.FontChange,
        ) and self.__dict__.get("rows"):
            self._align_columns()
        super().changeEvent(event)
