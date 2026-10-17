"""AFT dock widget (milestone 0.1): sections Input / Preprocessing / AFT / Run.

A QWidget composed of magicgui widgets, one group box per section and one row per control
(explanations live in tooltips). Later sections (0.2 "Length scale": live preview + scan; 0.3
parameter search) slot in before Run via ``_add_section``. All maths is in ``napari_aft.core``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from magicgui.widgets import (
    CheckBox,
    ComboBox,
    FloatSpinBox,
    PushButton,
    SpinBox,
)
from qtpy.QtCore import QEvent, QRectF, Qt
from qtpy.QtGui import QIcon, QPainter, QPalette, QPixmap
from qtpy.QtSvg import QSvgRenderer
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QStyleOptionComboBox,
    QStylePainter,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from ._io import export_run, safe_stem
from ._layers import (
    VECTOR_COLOURS,
    add_run_layers,
    focus_cell,
    set_vector_colour,
)
from .core import params_yaml
from .core.aft import AFTParams
from .core.run import AFTRun, iter_run, params_record

COMPANION = "napari-cellposesam"
CP_MASKS = re.compile(r"_cp_masks_(\d+)$")
CP_OUTLINES = re.compile(r"_cp_outlines_\d+$")
NONE_LABELS = "(none: whole field)"
WARN_STYLE = "QAbstractSpinBox { color: #e6a000; border: 1px solid #e6a000; }"
HSPACE = (
    6  # grid column spacing (also between leading buttons and their field)
)
TABLE_H = 150
FIELD_MIN_W = 70
POPUP_MAX_W = 600  # combo popups widen to their longest item, up to this
MIN_WIDTH = 340
# dock table: column -> short header (full name in the header tooltip); the CSV keeps all columns
TABLE_COLS = {
    "label": "Cell",
    "order_parameter": "OP",
    "order_excess": "OP excess",
    "n_valid_windows": "Windows",
}


REFERENCE = "Reference AFT"
CUSTOM = "Custom"
NOT_REF = "Not in reference AFT."


def cellpose_companion() -> tuple[str, str] | None:
    """(plugin name, widget display name) of napari-cellposesam if npe2 discovers it. The
    plugin is never imported here."""
    try:
        from npe2 import PluginManager

        pm = PluginManager.instance()
        pm.discover()
        mf = pm.get_manifest(COMPANION)
    except Exception:
        return None
    widgets = getattr(mf.contributions, "widgets", None) or []
    return (COMPANION, widgets[0].display_name if widgets else "")


def _is_ours(layer) -> bool:
    return "napari_aft" in getattr(layer, "metadata", {})


def sort_labels_layers(layers) -> list:
    """Labels layers for the combo: newest ``*_cp_masks_NNN`` first (highest NNN, then most
    recently added), then the others in reverse layer order; ``*_cp_outlines_*`` and this
    plugin's own outputs are hidden."""
    from napari.layers import Labels

    labs = [
        (i, lyr)
        for i, lyr in enumerate(layers)
        if isinstance(lyr, Labels)
        and not CP_OUTLINES.search(lyr.name)
        and not _is_ours(lyr)
    ]
    cp = [
        (int(m.group(1)), i, lyr)
        for i, lyr in labs
        if (m := CP_MASKS.search(lyr.name))
    ]
    cp.sort(key=lambda t: (t[0], t[1]), reverse=True)
    other = [lyr for i, lyr in reversed(labs) if not CP_MASKS.search(lyr.name)]
    return [lyr for _, _, lyr in cp] + other


def _tool(text: str, tooltip: str, icon=None) -> QToolButton:
    b = (
        QToolButton()
    )  # icon-only once it has an icon; the text is the fallback
    b.setText(text)
    if icon is not None:
        b.setIcon(b.style().standardIcon(icon))
    b.setToolTip(tooltip)
    b.setAutoRaise(False)
    return b


def _svg_icon(name: str, color: str, px: int = 64, zoom: float = 1.4) -> QIcon:
    """A napari resource icon (``napari.resources.ICONS``) drawn in ``color``, zoomed past its
    padding so it matches the size of the standard icons."""
    from napari.resources import get_colorized_svg, get_icon_path

    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    m = px * (zoom - 1) / 2
    svg = QSvgRenderer(get_colorized_svg(get_icon_path(name), color).encode())
    svg.render(p, QRectF(-m, -m, px + 2 * m, px + 2 * m))
    p.end()
    return QIcon(pm)


def _paint_elided(cb: QComboBox):
    """QComboBox::paintEvent with the current text middle-elided to the edit field (Qt clips it)."""
    p = QStylePainter(cb)
    p.setPen(cb.palette().color(cb.foregroundRole()))
    opt = QStyleOptionComboBox()
    cb.initStyleOption(opt)
    p.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
    r = cb.style().subControlRect(
        QStyle.ComplexControl.CC_ComboBox,
        opt,
        QStyle.SubControl.SC_ComboBoxEditField,
        cb,
    )
    opt.currentText = cb.fontMetrics().elidedText(
        opt.currentText, Qt.TextElideMode.ElideMiddle, max(r.width() - 2, 0)
    )
    p.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, opt)
    p.end()


def _pair(*ws, spacing: int = 2) -> QWidget:
    """Several small widgets packed into one grid cell."""
    box = QWidget()
    h = QHBoxLayout(box)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(spacing)
    for w in ws:
        h.addWidget(w)
    return box


class AFTWidget(QWidget):
    """Main AFT dock widget (scrollable; one aligned grid row per control)."""

    def __init__(self, napari_viewer, parent=None):
        super().__init__(parent)
        self.viewer = napari_viewer
        self.last_run: AFTRun | None = None
        self._run_ctx: dict = {}
        self._worker = None
        self._applying = False
        self.output_layers: dict = {}
        self.presets: dict[str, dict] = {REFERENCE: params_yaml.REFERENCE_DICT}
        self.warnings: dict[str, bool] = {}
        self._tips: dict = {}
        self._combos: dict[
            int, tuple
        ] = {}  # id(QComboBox) -> (combo, base tooltip)
        self.grids: dict[str, QGridLayout] = {}
        self.rows: dict[
            str, list
        ] = {}  # section -> [(label, field, leading buttons or None)]
        self._row_of: dict[
            int, tuple
        ] = {}  # id(field) -> (label, grid cell widget)
        self._lead: list[
            QToolButton
        ] = []  # icon buttons in front of a field (one size)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        self._layout = QVBoxLayout(content)
        self._layout.setContentsMargins(4, 4, 4, 4)
        self.scroll_area.setWidget(content)
        outer.addWidget(self.scroll_area)
        self.setMinimumWidth(MIN_WIDTH)

        self._build_input()
        self._build_preprocessing()
        self._build_aft()
        self._build_run()
        self._layout.addStretch(1)
        self._align_columns()

        ev = self.viewer.layers.events
        ev.inserted.connect(self._on_layer_inserted)
        ev.removed.connect(self._refresh_choices)
        ev.moved.connect(self._refresh_choices)
        for lyr in self.viewer.layers:
            lyr.events.name.connect(self._refresh_choices)
        self._refresh_choices()
        if labs := sort_labels_layers(self.viewer.layers):
            self.labels_combo.value = labs[0]
        self.apply_preset(REFERENCE)

    # -- layout ------------------------------------------------------------------------------
    def _add_section(self, title: str, rows: list | None = None) -> QGroupBox:
        """Group box; ``rows`` = [(label, field, leading buttons or None)] laid out on a 2-column
        grid (label | field) whose label width is shared by all sections, so every field has the
        same left and right edge. Leading icon buttons sit in front of their field in its cell."""
        box = QGroupBox(title)
        self._layout.addWidget(box)
        if rows is None:
            v = QVBoxLayout(box)
            v.setContentsMargins(4, 8, 4, 4)
            return box
        g = QGridLayout(box)
        g.setContentsMargins(6, 8, 6, 4)
        g.setHorizontalSpacing(HSPACE)
        g.setColumnStretch(1, 1)
        self.grids[title], self.rows[title] = g, []
        for i, (label, field, lead) in enumerate(rows):
            fw = getattr(field, "native", field)
            fw.setAttribute(
                Qt.WidgetAttribute.WA_LayoutUsesWidgetRect
            )  # macOS: no style margins
            lab = QLabel(label)
            if isinstance(fw, QComboBox):
                self._setup_combo(fw)
            cell = fw
            if lead is not None:
                self._lead += (
                    [lead]
                    if isinstance(lead, QToolButton)
                    else lead.findChildren(QToolButton)
                )
                cell = _pair(lead, fw, spacing=HSPACE)
            g.addWidget(lab, i, 0)
            g.addWidget(cell, i, 1)
            self.rows[title].append((lab, fw, lead))
            self._row_of[id(fw)] = (lab, cell)
        return box

    def _align_columns(self):
        """Same label-column width in every section and one size for all leading icon buttons
        (re-run on show / style changes, because napari's stylesheet sets the font only once
        the widget is docked); the Cellpose icon follows the button text colour."""
        labs = [r[0] for rows in self.rows.values() for r in rows]
        lw = (
            max(
                lab.fontMetrics().horizontalAdvance(lab.text()) for lab in labs
            )
            + 6
        )
        for lab in labs:
            lab.setFixedWidth(lw)
        if self.cellpose_button is not None:
            self.cellpose_button.setIcon(
                _svg_icon(
                    "new_labels",
                    self.cellpose_button.palette()
                    .color(QPalette.ColorRole.ButtonText)
                    .name(),
                )
            )
        bw = max(b.sizeHint().width() for b in self._lead)
        for b in self._lead:
            b.setFixedWidth(bw)
        for rows in self.rows.values():
            for _, field, _lead in rows:
                if not isinstance(field, QCheckBox):
                    field.setMinimumWidth(
                        FIELD_MIN_W
                    )  # overrides wide spinbox size hints (±1e12)

    def _setup_combo(self, cb: QComboBox):
        """Long names: the combo fills its field cell without widening the dock, the text is
        elided (paint filter), the tooltip shows the full current text and the popup is as wide
        as the longest item."""
        cb.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        cb.setMinimumContentsLength(6)
        cb.setSizePolicy(
            QSizePolicy.Policy.Expanding, cb.sizePolicy().verticalPolicy()
        )
        cb.installEventFilter(self)
        self._combos[id(cb)] = (cb, cb.toolTip())
        m = cb.model()
        for sig in (
            cb.currentTextChanged,
            m.rowsInserted,
            m.rowsRemoved,
            m.modelReset,
            m.dataChanged,
        ):
            sig.connect(lambda *_, cb=cb: self._fit_combo(cb))
        self._fit_combo(cb)

    def _fit_combo(self, cb: QComboBox):
        base = self._combos[id(cb)][1]
        text = cb.currentText()
        cb.setToolTip("\n\n".join(t for t in (text, base) if t))
        fms = (
            cb.fontMetrics(),
            cb.view().fontMetrics(),
        )  # popup items use either, style-dependent
        w = max(
            (
                fm.horizontalAdvance(cb.itemText(i))
                for fm in fms
                for i in range(cb.count())
            ),
            default=0,
        )
        pad = (
            2 * fms[0].averageCharWidth()
            + cb.view().verticalScrollBar().sizeHint().width()
        )
        cb.view().setMinimumWidth(min(w + pad, POPUP_MAX_W))

    def _combo_tip(self, widget, base: str):
        """Set the explanation part of a combo tooltip (the full current text is prepended)."""
        cb = widget.native
        self._combos[id(cb)] = (cb, base)
        self._fit_combo(cb)

    def eventFilter(self, obj, event):
        if (
            event.type() == QEvent.Type.Paint
            and id(obj) in self._combos
            and not obj.isEditable()
        ):
            _paint_elided(obj)
            return True
        return super().eventFilter(obj, event)

    def showEvent(self, event):
        self._align_columns()
        super().showEvent(event)

    def changeEvent(self, event):
        if (
            event.type() in (QEvent.Type.StyleChange, QEvent.Type.FontChange)
            and self.rows
        ):
            self._align_columns()
        super().changeEvent(event)

    def _set_row_visible(self, widget, visible: bool):
        """Show/hide a whole grid row (label + field cell) of a magicgui or Qt widget."""
        for w in self._row_of[id(getattr(widget, "native", widget))]:
            if w is not None:
                w.setVisible(visible)

    def _build_input(self):
        self.image_combo = ComboBox(choices=self._image_choices, nullable=True)
        self.channel_axis = ComboBox(
            choices=[("current slice", -1)],
            tooltip="Axis holding the channels; other leading axes use the "
            "viewer's current slice",
        )
        self.channel = SpinBox(
            min=0,
            max=0,
            tooltip="Index along the channel axis (0-based); RGB: 0 R, 1 G, 2 B",
        )
        self.labels_combo = ComboBox(
            choices=self._labels_choices,
            tooltip="Optional cell labels (any Labels layer); without, the whole "
            "field is analysed. Prefers the newest *_cp_masks_NNN "
            "(napari-cellposesam); *_cp_outlines_* are hidden.",
        )
        self.companion = cellpose_companion()
        self.cellpose_button = None
        if self.companion:
            self.cellpose_button = _tool(
                "Cellpose…",
                "Open the Cellpose-SAM plugin (napari-cellposesam)",
            )
            self.cellpose_button.clicked.connect(self._open_cellpose)
        self._add_section(
            "Input",
            [
                ("Image", self.image_combo, None),
                ("Channel axis", self.channel_axis, None),
                ("Channel", self.channel, None),
                ("Labels", self.labels_combo, self.cellpose_button),
            ],
        )
        self._set_row_visible(self.channel_axis, False)
        self._set_row_visible(self.channel, False)
        self.image_combo.changed.connect(self._on_image_changed)
        self.channel_axis.changed.connect(self._on_channel_axis)

    def _build_preprocessing(self):
        self.sigma = FloatSpinBox(
            value=0.0,
            min=0.0,
            max=100.0,
            step=0.5,
            tooltip=f"Gaussian pre-blur σ in px; 0 = reference. {NOT_REF}",
        )
        self.erosion = SpinBox(
            value=0,
            min=0,
            max=500,
            tooltip="Per-label erosion (px) before windows are assigned to cells; "
            f"0 = reference. {NOT_REF}",
        )
        self.exclude_border = CheckBox(
            text="Exclude border cells",
            value=False,
            tooltip=f"Drop labels touching the image edge. {NOT_REF}",
        )
        self._add_section(
            "Preprocessing",
            [
                ("Pre-blur σ (px)", self.sigma, None),
                ("Label erosion (px)", self.erosion, None),
                ("", self.exclude_border, None),
            ],
        )
        for w in (self.sigma, self.erosion, self.exclude_border):
            w.changed.connect(self._on_param)

    def _build_aft(self):
        self.preset = ComboBox(choices=self._preset_choices, value=REFERENCE)
        self.import_button = _tool(
            "Import…",
            "Import a parameter preset (.yaml)",
            QStyle.StandardPixmap.SP_DialogOpenButton,
        )
        self.export_preset_button = _tool(
            "Export…",
            "Export the current parameters as a preset (.yaml)",
            QStyle.StandardPixmap.SP_DialogSaveButton,
        )
        self.window_size = SpinBox(
            value=33,
            min=5,
            max=2001,
            step=2,
            tooltip="AFT window (px); even values are made odd (reference)",
        )
        self.overlap = FloatSpinBox(
            value=0.5,
            min=0.05,
            max=1.0,
            step=0.05,
            tooltip="Grid step = int(window × overlap). Reference naming: a LARGER "
            "value means a LARGER step (less overlap).",
        )
        self.nrad = SpinBox(
            value=2,
            min=1,
            max=50,
            tooltip="Order-parameter neighbourhood in windows: (2n+1)² block",
        )
        self.ithr = FloatSpinBox(
            value=0.0,
            min=-1e12,
            max=1e12,
            step=1.0,
            tooltip="Window analysed iff mean(window) > this",
        )
        self.ethr = FloatSpinBox(
            value=0.0,
            min=0.0,
            max=1.0,
            step=0.05,
            tooltip="Windows with eccentricity < this are discarded (0 = off)",
        )
        self.n_null = SpinBox(
            value=20,
            min=0,
            max=1000,
            tooltip=f"Permutation null: order_null / order_excess columns; 0 = off. {NOT_REF}",
        )
        self._add_section(
            "AFT",
            [
                (
                    "Preset",
                    self.preset,
                    _pair(self.import_button, self.export_preset_button),
                ),
                ("Window size (px)", self.window_size, None),
                ("Overlap", self.overlap, None),
                ("Neighbourhood radius", self.nrad, None),
                ("Intensity threshold", self.ithr, None),
                ("Eccentricity threshold", self.ethr, None),
                ("Null permutations", self.n_null, None),
            ],
        )
        for w in (self.overlap, self.ethr, self.nrad, self.window_size):
            self._tips[id(w)] = w.tooltip
        self.preset.changed.connect(
            lambda v: (
                self.apply_preset(v)
                if v != CUSTOM and not self._applying
                else None
            )
        )
        self.import_button.clicked.connect(lambda: self.import_preset())
        self.export_preset_button.clicked.connect(lambda: self.export_preset())
        self.window_size.changed.connect(self._on_window)
        for w in (self.overlap, self.nrad, self.ithr, self.ethr, self.n_null):
            w.changed.connect(self._on_param)

    def _build_run(self):
        self.run_button = PushButton(text="Run AFT")
        self.cancel_button = PushButton(text="Cancel", enabled=False)
        self.export_button = PushButton(
            text="Export results…",
            enabled=False,
            tooltip="<image>_AFT_cells.csv (all columns), _AFT_windows.csv, "
            "_AFT_params.yaml",
        )
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setVisible(False)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.vector_colour = ComboBox(
            choices=list(VECTOR_COLOURS),
            value="orientation",
            tooltip="Colour of the AFT vectors (also recolours existing ones): "
            "orientation = cyclic angle colour (twilight, ±90° same); "
            "local order = local order parameter 0–1 (viridis), "
            "grey = undefined (grid edge / outside cells)",
        )
        self.run_box = self._add_section(
            "Run", [("Vector colour", self.vector_colour, None)]
        )
        g = self.grids["Run"]

        def full(w):  # full-width row below the grid rows
            g.addWidget(w, g.rowCount(), 0, 1, 2)

        full(_pair(self.run_button.native, self.cancel_button.native))
        full(self.status)
        full(self.progress)
        self.table = QTableWidget(0, len(TABLE_COLS))
        self._set_table_header()
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        hh.setMinimumSectionSize(36)
        self.table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.table.setMinimumHeight(TABLE_H)
        self.table.setMaximumHeight(2 * TABLE_H)
        self.table.setToolTip("Click a row to zoom to that cell")
        self.table.cellClicked.connect(self._on_table_click)
        full(self.table)
        full(self.export_button.native)
        self.vector_colour.changed.connect(self._on_vector_colour)
        self.run_button.changed.connect(self.run)
        self.cancel_button.changed.connect(self.cancel)
        self.export_button.changed.connect(lambda: self.export())

    def _set_table_header(self):
        for j, (col, short) in enumerate(TABLE_COLS.items()):
            it = QTableWidgetItem(short)
            it.setToolTip(col)
            self.table.setHorizontalHeaderItem(j, it)

    def _on_vector_colour(self, mode: str):
        """Recolour every AFT vectors layer in the viewer (no re-run)."""
        from napari.layers import Vectors

        for lyr in self.viewer.layers:
            if isinstance(lyr, Vectors) and _is_ours(lyr):
                set_vector_colour(lyr, mode)

    # -- choices -----------------------------------------------------------------------------
    def _image_choices(self, *_):
        from napari.layers import Image

        return [
            (lyr.name, lyr)
            for lyr in self.viewer.layers
            if isinstance(lyr, Image) and not _is_ours(lyr)
        ]

    def _labels_choices(self, *_):
        return [(NONE_LABELS, None)] + [
            (lyr.name, lyr) for lyr in sort_labels_layers(self.viewer.layers)
        ]

    def _refresh_choices(self, *_):
        self.image_combo.reset_choices()
        self.labels_combo.reset_choices()
        if self.image_combo.value is None and self.image_combo.choices:
            self.image_combo.value = self.image_combo.choices[-1]
        self._on_image_changed()

    def _on_layer_inserted(self, event):
        lyr = event.value
        lyr.events.name.connect(self._refresh_choices)
        had_labels = self.labels_combo.value
        self._refresh_choices()
        from napari.layers import Image, Labels

        if (
            isinstance(lyr, Labels)
            and not _is_ours(lyr)
            and (CP_MASKS.search(lyr.name) or had_labels is None)
        ):
            self.labels_combo.value = lyr  # newest cp_masks wins
        if (
            isinstance(lyr, Image)
            and not _is_ours(lyr)
            and self.image_combo.value is None
        ):
            self.image_combo.value = lyr

    # -- input -------------------------------------------------------------------------------
    @property
    def image_layer(self):
        return self.image_combo.value

    @property
    def labels_layer(self):
        return self.labels_combo.value

    def _leading_axes(self, layer) -> int:
        return layer.ndim - 2

    def _channel_axis_value(self) -> int:
        """Selected channel axis of the image layer, -1 = none (widget visibility not used, so
        this also works while the dock is hidden)."""
        lyr = self.image_layer
        if lyr is None or self._leading_axes(lyr) == 0:
            return -1
        v = self.channel_axis.value
        return -1 if v is None else int(v)

    def _channel_active(self) -> bool:
        lyr = self.image_layer
        return lyr is not None and (
            bool(getattr(lyr, "rgb", False)) or self._channel_axis_value() >= 0
        )

    def _on_image_changed(self, *_):
        lyr = self.image_layer
        lead = self._leading_axes(lyr) if lyr is not None else 0
        if lead > 0:
            shape = lyr.data.shape if not lyr.multiscale else lyr.data[0].shape
            choices = [("current slice", -1)] + [
                (f"axis {i} (n={shape[i]})", i) for i in range(lead)
            ]
            self.channel_axis.choices = choices
            small = [i for i in range(lead) if shape[i] <= 8]
            self.channel_axis.value = small[0] if small else -1
        self._set_row_visible(self.channel_axis, lead > 0)
        self._on_channel_axis()

    def _on_channel_axis(self, *_):
        lyr = self.image_layer
        ax = self._channel_axis_value()
        if lyr is not None and getattr(lyr, "rgb", False):
            self.channel.max = 2
        elif ax >= 0:
            shape = lyr.data.shape if not lyr.multiscale else lyr.data[0].shape
            self.channel.max = max(shape[ax] - 1, 0)
        self._set_row_visible(self.channel, self._channel_active())

    def _slice_index(self, layer) -> tuple:
        """Index tuple selecting the analysed 2D plane: channel axis -> channel, other leading
        axes -> the viewer's current step (napari's layer.ndim excludes an RGB axis)."""
        lead = layer.ndim - 2
        step = tuple(self.viewer.dims.current_step)
        off = len(step) - layer.ndim
        ax = self._channel_axis_value()
        idx = []
        for i in range(lead):
            if i == ax:
                idx.append(int(self.channel.value))
            else:
                k = off + i
                idx.append(int(step[k]) if 0 <= k < len(step) else 0)
        return tuple(idx)

    def image_plane(self) -> tuple[np.ndarray, int | None]:
        """(2D image, 1-based channel or None) of the chosen image layer."""
        lyr = self.image_layer
        data = lyr.data[0] if lyr.multiscale else lyr.data
        plane = np.asarray(data[self._slice_index(lyr)])
        ch = int(self.channel.value) + 1 if self._channel_active() else None
        if getattr(lyr, "rgb", False):
            plane = plane[..., int(self.channel.value)]
        return plane, ch

    def labels_plane(self) -> np.ndarray | None:
        lyr = self.labels_layer
        if lyr is None:
            return None
        data = lyr.data[0] if lyr.multiscale else lyr.data
        if data.ndim > 2:
            step = tuple(self.viewer.dims.current_step)
            off = len(step) - data.ndim
            data = data[
                tuple(
                    int(step[off + i]) if off + i >= 0 else 0
                    for i in range(data.ndim - 2)
                )
            ]
        return np.array(data)  # copy: painting must not reach a running worker

    def _open_cellpose(self, *_):
        name, widget = self.companion
        self.viewer.window.add_plugin_dock_widget(name, widget or None)

    # -- parameters --------------------------------------------------------------------------
    def params(self) -> AFTParams:
        return AFTParams(
            self.window_size.value,
            self.overlap.value,
            self.nrad.value,
            self.ithr.value,
            self.ethr.value,
            self.sigma.value,
            float(self.erosion.value),
        )

    def paramset(self, name: str | None = None) -> params_yaml.ParamSet:
        return params_yaml.ParamSet(
            name or self.preset.value,
            self.params(),
            int(self.n_null.value),
            bool(self.exclude_border.value),
        )

    def _preset_choices(self, *_):
        return [*self.presets, CUSTOM]

    def apply_preset(self, name: str):
        """Set all controls from a preset (px; erosion rounded to whole px)."""
        ps = params_yaml.from_dict(self.presets[name])
        p = ps.params
        self._applying = True
        try:
            self.window_size.value = p.window_size
            self.sigma.value = p.blur_sigma
            self.erosion.value = round(p.erosion_px)
            self.overlap.value = p.overlap
            self.nrad.value = p.neighbourhood_radius
            self.ithr.value = p.intensity_thresh
            self.ethr.value = p.eccentricity_thresh
            self.n_null.value = ps.n_null
            self.exclude_border.value = ps.exclude_border
            self.preset.value = name
        finally:
            self._applying = False
        self._combo_tip(
            self.preset,
            "Parameter preset; Import… / Export… read and write YAML",
        )
        self._update_info()

    def import_preset(self, path: str | None = None) -> str | None:
        """Add a YAML preset to the combo (by its ``name``) and apply it."""
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Import AFT preset", "", "YAML (*.yaml *.yml)"
            )
            if not path:
                return None
        try:
            d = params_yaml.load_dict(path)
        except Exception as e:
            self._set_status(f"Import failed: {e}")
            return None
        d = {k: v for k, v in d.items() if k != "provenance"}
        name = str(d.get("name") or Path(path).stem)
        if name in (REFERENCE, CUSTOM):
            name = f"{name} ({Path(path).stem})"
        self.presets[name] = d
        self.preset.reset_choices()
        self.apply_preset(name)
        self._set_status(f"Imported preset '{name}'.")
        return name

    def export_preset(
        self, path: str | None = None, name: str | None = None
    ) -> Path | None:
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Export AFT preset",
                "aft_preset.yaml",
                "YAML (*.yaml *.yml)",
            )
            if not path:
                return None
        if name is None:
            name = (
                self.preset.value
                if self.preset.value != CUSTOM
                else Path(path).stem
            )
        out = params_yaml.save(path, self.paramset(name))
        self._set_status(f"Exported preset '{name}' to {out.name}.")
        return out

    def _on_window(self, v):
        if v % 2 == 0:  # reference: even sizes are made odd
            self.window_size.value = v + 1
            return
        self._on_param()

    def _on_param(self, *_):
        if not self._applying and self.preset.value != CUSTOM:
            self._applying = True
            self.preset.value = CUSTOM
            self._combo_tip(
                self.preset, "Edited parameters (not a saved preset)"
            )
            self._applying = False
        self._update_info()

    def _flag(self, key: str, widget, active: bool, msg: str):
        """Warning indicator: coloured spinbox + the explanation in its tooltip."""
        self.warnings[key] = active
        widget.native.setStyleSheet(WARN_STYLE if active else "")
        base = self._tips.get(id(widget), "")
        widget.tooltip = f"⚠ {msg}\n\n{base}" if active else base

    def _update_info(self, *_):
        p = self.params()
        self._flag(
            "eccentricity",
            self.ethr,
            p.eccentricity_thresh >= 0.4,
            "Eccentricity threshold ≥ 0.4 inflates the order parameter by selecting aligned windows.",
        )
        self._flag(
            "radius",
            self.nrad,
            p.neighbourhood_radius == 1 and p.overlap < 1,
            "Radius 1: the order parameter is inflated by window overlap (neighbours share "
            "pixels with the centre window).",
        )
        self._flag(
            "step",
            self.overlap,
            p.step < 1,
            "Grid step int(window × overlap) < 1 px: increase it.",
        )
        self.run_button.enabled = self._worker is None and p.step >= 1

    # -- run ---------------------------------------------------------------------------------
    def metadata(self, p: AFTParams, channel: int | None) -> dict:
        return params_record(
            p,
            napari_aft_version=__version__,
            image=self.image_layer.name if self.image_layer else None,
            channel=channel,
            labels=self.labels_layer.name if self.labels_layer else None,
            exclude_border=bool(self.exclude_border.value),
            n_null=int(self.n_null.value),
            reference_exact=p.is_reference,
        )

    def run(self, *_):
        """Start a run in a thread worker (progress + cancel). Returns the worker."""
        from napari.qt.threading import thread_worker

        if self._worker is not None or self.image_layer is None:
            if self.image_layer is None:
                self._set_status("Choose an image layer.")
            return None
        try:
            image, ch = self.image_plane()
            labels = self.labels_plane()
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
        p = self.params()
        self._run_ctx = {
            "image_layer": self.image_layer,
            "channel": ch,
            "params": p,
            "paramset": self.paramset(),
            "metadata": self.metadata(p, ch),
        }
        kw = {
            "n_null": int(self.n_null.value),
            "exclude_border": bool(self.exclude_border.value),
        }

        @thread_worker(start_thread=False)
        def work():
            return (yield from iter_run(image, labels, p, **kw))

        w = work()
        w.yielded.connect(self._on_progress)
        w.returned.connect(self._on_done)
        w.errored.connect(self._on_error)
        w.aborted.connect(lambda: self._set_status("Cancelled."))
        w.finished.connect(self._on_finished)
        self._worker = w
        self.run_button.enabled = False
        self.cancel_button.enabled = True
        self.progress.setRange(0, 0)
        self._set_status(
            f"Running AFT on {image.shape[1]}×{image.shape[0]} px "
            f"({'per cell' if labels is not None else 'whole field'})…"
        )
        w.start()
        return w

    def cancel(self, *_):
        if self._worker is not None:
            self._worker.quit()

    def _set_status(self, s: str):
        self.status.setText(s)
        self.status.setVisible(bool(s))

    def _on_progress(self, v):
        done, total = v
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(done)

    def _on_error(self, e):
        self._set_status(f"Error: {e}")

    def _on_finished(self):
        self._worker = None
        self.cancel_button.enabled = False
        self.progress.setRange(0, 1)
        self.progress.setValue(1 if self.last_run is not None else 0)
        self._update_info()

    def _on_done(self, run: AFTRun):
        ctx = self._run_ctx
        run.info.update(ctx["metadata"])
        self.last_run = run
        lyr = ctx["image_layer"]
        if lyr in self.viewer.layers:
            self.output_layers = add_run_layers(
                self.viewer,
                run,
                lyr,
                ctx["metadata"],
                vector_colour=self.vector_colour.value,
            )
        self._fill_table(run)
        self.export_button.enabled = True
        r = run.result
        ops = run.cells["order_parameter"]
        self._set_status(
            f"Done in {r.runtime_s:.2f} s: {r.n_valid} valid of {r.in_mask.sum()} windows; "
            f"{len(run.cells)} {'cells' if run.per_cell else 'field'}, "
            f"median OP {np.nanmedian(ops) if ops.notna().any() else float('nan'):.3f}."
        )

    # -- results -----------------------------------------------------------------------------
    def _fill_table(self, run: AFTRun):
        """Compact view (4 columns, 3 decimals); missing columns (e.g. no null) stay blank."""
        df = run.cells
        self.table.setRowCount(len(df))
        for j, col in enumerate(TABLE_COLS):
            vals = (
                df[col].to_numpy() if col in df.columns else [None] * len(df)
            )
            for i, v in enumerate(vals):
                if v is None or (
                    isinstance(v, float | np.floating) and not np.isfinite(v)
                ):
                    txt = ""
                elif isinstance(v, float | np.floating):
                    txt = f"{v:.3f}"
                else:
                    txt = str(int(v))
                it = QTableWidgetItem(txt)
                it.setTextAlignment(
                    int(
                        Qt.AlignmentFlag.AlignRight
                        | Qt.AlignmentFlag.AlignVCenter
                    )
                )
                self.table.setItem(i, j, it)

    def _on_table_click(self, row: int, _col: int = 0):
        run = self.last_run
        if run is None or not run.per_cell:
            return
        label = int(run.cells["label"].iloc[row])
        focus_cell(self.viewer, run, label, self._run_ctx.get("image_layer"))

    def export(self, outdir: str | None = None) -> dict | None:
        """Write <image>_AFT_cells.csv, <image>_AFT_windows.csv, <image>_AFT_params.yaml (re-importable)."""
        run = self.last_run
        if run is None:
            return None
        if outdir is None:
            outdir = QFileDialog.getExistingDirectory(
                self, "Export AFT results to folder"
            )
            if not outdir:
                return None
        ctx = self._run_ctx
        stem = safe_stem(ctx["image_layer"].name)
        if ctx.get("channel") is not None:
            stem += f"_C{ctx['channel']}"
        paths = export_run(
            run,
            outdir,
            stem,
            ctx["paramset"],
            ctx["metadata"],
            file=ctx["image_layer"].name,
            channel=ctx.get("channel"),
        )
        self._set_status(
            "Exported: " + ", ".join(p.name for p in paths.values())
        )
        return paths
