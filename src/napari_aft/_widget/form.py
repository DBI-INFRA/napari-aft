"""The widget's layout: group boxes above a tab widget, one aligned grid row per control.

``Form.add_section`` adds a group box above the tabs and ``Form.add_page`` adds a tab.
``Form.add_rows`` appends rows to either. Rows sit on a two-column grid (label | field). All
sections and tabs share one label width (``Form.align_labels``), so every field has the same
left and right edge. Icon buttons in front of a field share one width (``Form.align_fields``).
A combo box with long items keeps its field width. It elides the text and its popup is as
wide as the longest item. A combo box or line edit that cuts its text off shows the full text
on hover. The module also has small factories for icon buttons, packed cells, µm readouts,
color legends and status lines.
"""

from __future__ import annotations

import numpy as np
from qtpy.QtCore import QEvent, QObject, QRectF, QSize, Qt
from qtpy.QtGui import QIcon, QImage, QPainter, QPixmap
from qtpy.QtSvg import QSvgRenderer
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QSizePolicy,
    QStyle,
    QStyleOptionComboBox,
    QStylePainter,
    QTabWidget,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

# grid column spacing (also between leading buttons and their field)
HSPACE = 6
FIELD_MIN_W = 70
POPUP_MAX_W = 600  # combo popups widen to their longest item, up to this


class Form(QObject):
    """Sections, tabs, grid rows and combo boxes of the widget. ``layout`` is the scroll area's
    vertical layout, which takes the group boxes and then the tab widget."""

    def __init__(self, layout: QVBoxLayout, parent: QObject):
        super().__init__(parent)
        self._layout = layout
        self.tabs: QTabWidget | None = None  # created with the first page
        self.grids: dict[str, QGridLayout] = {}
        # section -> [(label, field, leading buttons or None)]
        self.rows: dict[str, list] = {}
        self._n_rows: dict[str, int] = {}  # grid rows used per section
        # id(field) -> (label, grid cell widget)
        self._row_of: dict[int, tuple] = {}
        # icon buttons in front of a field (one size)
        self._lead: list[QToolButton] = []
        # id(QComboBox) -> combo
        self._combos: dict[int, QComboBox] = {}

    def add_section(self, title: str, rows: list) -> QGroupBox:
        """A group box above the tabs with ``rows`` (see ``add_rows``)."""
        box = QGroupBox(title)
        self._layout.addWidget(box)
        self._add_grid(title, box, (6, 8, 6, 4))
        self.add_rows(title, rows)
        return box

    def add_page(self, title: str, rows: list) -> QWidget:
        """A tab with ``rows`` (see ``add_rows``). The first page creates the tab widget below
        the group boxes and is the current tab."""
        if self.tabs is None:
            self.tabs = Tabs()
            self._layout.addWidget(self.tabs)
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        inner = QWidget()
        v.addWidget(inner)
        v.addStretch(1)
        self._add_grid(title, inner, (6, 8, 6, 4))
        self.tabs.addTab(page, title)
        self.add_rows(title, rows)
        return page

    def _add_grid(self, title: str, parent: QWidget, margins: tuple):
        g = QGridLayout(parent)
        g.setContentsMargins(*margins)
        g.setHorizontalSpacing(HSPACE)
        g.setColumnStretch(1, 1)
        self.grids[title], self.rows[title] = g, []
        self._n_rows[title] = 0

    def add_rows(self, title: str, rows: list):
        """Append ``rows`` = [(label, field, leading buttons or None[, trailing readout])] to
        section or tab ``title``. Leading icon buttons sit in front of the field in its cell,
        and a trailing readout (e.g. the µm value) sits behind it. A row whose label is None
        spans both columns (status lines, buttons, plots)."""
        g = self.grids[title]
        for label, field, lead, *trail in rows:
            i = self._n_rows[title]
            self._n_rows[title] += 1
            fw = getattr(field, "native", field)
            if label is None:
                g.addWidget(fw, i, 0, 1, 2)
                continue
            # macOS: no style margins
            fw.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)
            lab = QLabel(label)
            if isinstance(fw, QComboBox):
                self._setup_combo(fw)
            elif isinstance(fw, QLineEdit):
                fw.installEventFilter(self)
            cell = fw
            if lead is not None:
                self._lead += (
                    [lead] if isinstance(lead, QToolButton) else lead.findChildren(QToolButton)
                )
                cell = pair(lead, fw, spacing=HSPACE)
            if trail and trail[0] is not None:
                cell = pair(cell, trail[0], spacing=HSPACE)
            g.addWidget(lab, i, 0)
            g.addWidget(cell, i, 1)
            self.rows[title].append((lab, fw, lead))
            self._row_of[id(fw)] = (lab, cell)

    def set_row_visible(self, widget, visible: bool):
        """Show/hide a whole grid row (label + field cell) of a magicgui or Qt widget."""
        for w in self._row_of[id(getattr(widget, "native", widget))]:
            if w is not None:
                w.setVisible(visible)

    # -- alignment ----------------------------------------------------------------------------
    def align_labels(self):
        """Same label-column width in every section (re-run on show / style changes, because
        napari's stylesheet sets the font only once the widget is docked)."""
        labs = [r[0] for rows in self.rows.values() for r in rows]
        lw = max(lab.fontMetrics().horizontalAdvance(lab.text()) for lab in labs) + 6
        for lab in labs:
            lab.setFixedWidth(lw)

    def align_fields(self):
        """One size for all leading icon buttons and a minimum width for every field."""
        bw = max(b.sizeHint().width() for b in self._lead)
        for b in self._lead:
            b.setFixedWidth(bw)
        for rows in self.rows.values():
            for _, field, _lead in rows:
                if not isinstance(field, QCheckBox):
                    # overrides wide spinbox size hints (±1e12)
                    field.setMinimumWidth(FIELD_MIN_W)

    # -- combo boxes --------------------------------------------------------------------------
    def _setup_combo(self, cb: QComboBox):
        """Long names: the combo fills its field cell without widening the dock, the text is
        elided (paint filter) and the popup is as wide as the longest item."""
        cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        cb.setMinimumContentsLength(6)
        cb.setSizePolicy(QSizePolicy.Policy.Expanding, cb.sizePolicy().verticalPolicy())
        cb.installEventFilter(self)
        self._combos[id(cb)] = cb
        m = cb.model()
        for sig in (
            m.rowsInserted,
            m.rowsRemoved,
            m.modelReset,
            m.dataChanged,
        ):
            sig.connect(lambda *_, cb=cb: self._fit_combo(cb))
        self._fit_combo(cb)

    def _fit_combo(self, cb: QComboBox):
        # popup items use either, style-dependent
        fms = (cb.fontMetrics(), cb.view().fontMetrics())
        w = max(
            (fm.horizontalAdvance(cb.itemText(i)) for fm in fms for i in range(cb.count())),
            default=0,
        )
        pad = 2 * fms[0].averageCharWidth() + cb.view().verticalScrollBar().sizeHint().width()
        cb.view().setMinimumWidth(min(w + pad, POPUP_MAX_W))

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Paint and id(obj) in self._combos and not obj.isEditable():
            _paint_elided(obj)
            return True
        if event.type() == QEvent.Type.ToolTip:
            if cut_off(obj):
                QToolTip.showText(event.globalPos(), full_text(obj), obj)
            else:
                QToolTip.hideText()
            return True
        return super().eventFilter(obj, event)


class Tabs(QTabWidget):
    """A tab widget as tall as its current page, with scroll buttons if the tabs are wider than
    the dock. QTabWidget, and its stack for word-wrapped labels, take the height of the
    tallest page, which leaves empty space below short tabs."""

    def __init__(self):
        super().__init__()
        self.setUsesScrollButtons(True)
        self.setElideMode(Qt.TextElideMode.ElideNone)
        self.currentChanged.connect(lambda *_: self.updateGeometry())

    def _fit(self, size: QSize, hint) -> QSize:
        pages = [self.widget(i) for i in range(self.count())]
        if not pages:
            return size
        tallest = max(hint(p).height() for p in pages)
        current = hint(self.currentWidget()).height()
        return QSize(size.width(), size.height() - tallest + current)

    def sizeHint(self) -> QSize:
        return self._fit(super().sizeHint(), lambda p: p.sizeHint())

    def minimumSizeHint(self) -> QSize:
        return self._fit(super().minimumSizeHint(), lambda p: p.minimumSizeHint())

    def hasHeightForWidth(self) -> bool:
        page = self.currentWidget()
        return page is not None and page.hasHeightForWidth()

    def heightForWidth(self, width: int) -> int:
        # pages with word-wrapped labels: Qt asks the stack, which takes every page
        page = self.currentWidget()
        if page is None or not page.hasHeightForWidth():
            return super().heightForWidth(width)
        chrome = self.sizeHint().height() - page.sizeHint().height()
        return page.heightForWidth(width) + chrome


def _edit_field(cb: QComboBox, opt: QStyleOptionComboBox):
    return cb.style().subControlRect(
        QStyle.ComplexControl.CC_ComboBox, opt, QStyle.SubControl.SC_ComboBoxEditField, cb
    )


def full_text(w) -> str:
    """The text of a combo box or line edit (its placeholder while empty)."""
    if isinstance(w, QComboBox):
        return w.currentText()
    return w.text() or w.placeholderText()


def cut_off(w) -> bool:
    """The text of combo box or line edit ``w`` does not fit its field."""
    if isinstance(w, QComboBox):
        opt = QStyleOptionComboBox()
        w.initStyleOption(opt)
        room = _edit_field(w, opt).width() - 2
    else:
        frame = w.style().pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth)
        room = w.width() - 2 * frame - 4  # QLineEdit's own margin: 2 px a side
    return w.fontMetrics().horizontalAdvance(full_text(w)) > room


def _paint_elided(cb: QComboBox):
    """QComboBox::paintEvent with the current text middle-elided to the edit field (Qt clips
    it)."""
    p = QStylePainter(cb)
    p.setPen(cb.palette().color(cb.foregroundRole()))
    opt = QStyleOptionComboBox()
    cb.initStyleOption(opt)
    p.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
    r = _edit_field(cb, opt)
    opt.currentText = cb.fontMetrics().elidedText(
        opt.currentText, Qt.TextElideMode.ElideMiddle, max(r.width() - 2, 0)
    )
    p.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, opt)
    p.end()


# -- small pieces ---------------------------------------------------------------------------------
def tool_button(text: str, icon=None) -> QToolButton:
    """An icon button with a standard ``QStyle`` icon. The text is the fallback."""
    b = QToolButton()
    b.setText(text)
    if icon is not None:
        b.setIcon(b.style().standardIcon(icon))
    b.setAutoRaise(False)
    return b


def svg_icon(name: str, color: str, px: int = 64, zoom: float = 1.4) -> QIcon:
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


def pair(*ws, spacing: int = 2) -> QWidget:
    """Several small widgets packed into one grid cell (magicgui widgets by their native)."""
    box = QWidget()
    h = QHBoxLayout(box)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(spacing)
    for w in ws:
        h.addWidget(getattr(w, "native", w))
    return box


def readout() -> QLabel:
    """Trailing µm readout of a length field, hidden without a pixel size."""
    lab = QLabel("")
    lab.setVisible(False)
    return lab


def colorbar() -> QWidget:
    """A right-aligned color legend row: low value, gradient, high value. Set it with
    ``set_colorbar``."""
    box = pair(QLabel(), QLabel(), QLabel(), spacing=3)
    box.layout().insertStretch(0, 1)
    return box


def set_colorbar(box: QWidget, colors, lo: str, hi: str):
    """Show ``colors`` (N×4 RGBA floats in 0–1, low to high) between ``lo`` and ``hi``."""
    lo_lab, bar, hi_lab = box.findChildren(QLabel)
    lo_lab.setText(lo)
    hi_lab.setText(hi)
    rgba = (np.asarray(colors)[None] * 255).astype(np.uint8).copy()
    img = QImage(rgba.data, rgba.shape[1], 1, 4 * rgba.shape[1], QImage.Format.Format_RGBA8888)
    h = bar.fontMetrics().height() - 4
    bar.setPixmap(QPixmap.fromImage(img).scaled(80, h))


def info_label(text: str = "", hidden=True) -> QLabel:
    """A word-wrapped line under a control: a status line or a note (hidden while empty
    if ``hidden``)."""
    lab = QLabel(text)
    lab.setWordWrap(True)
    if hidden:
        lab.setVisible(False)
    return lab


def show_text(label: QLabel, text: str):
    """Set a status line. It is visible only while it has text."""
    label.setText(text)
    label.setVisible(bool(text))


def progress_bar() -> QProgressBar:
    """The progress bar of a background job (idle: 0 of 1)."""
    bar = QProgressBar()
    bar.setRange(0, 1)
    bar.setValue(0)
    return bar
