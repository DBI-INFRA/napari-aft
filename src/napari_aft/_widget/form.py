"""The widget's layout: group boxes above a tab widget, one aligned grid row per control.

``Form.add_section`` adds a group box (the inputs above the tabs), ``Form.add_page`` a tab;
``Form.add_rows`` appends rows to either later. Rows sit on a two-column grid (label | field)
whose label width is shared by all sections and tabs (``Form.align_labels``), so every field
has the same left and right edge; icon buttons in front of a field share one width
(``Form.align_fields``). Combo
boxes with long items keep their field width: the text is elided, the tooltip shows the full
current text (``Form.combo_tip`` sets the explanation after it) and the popup is as wide as the
longest item. Small factories for the recurring pieces (icon buttons, packed cells, µm
readouts, status lines) live here too, so a layout change is made in one place.
"""

from __future__ import annotations

from qtpy.QtCore import QEvent, QObject, QRectF, QSize, Qt
from qtpy.QtGui import QIcon, QPainter, QPixmap
from qtpy.QtSvg import QSvgRenderer
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QSizePolicy,
    QStyle,
    QStyleOptionComboBox,
    QStylePainter,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

# grid column spacing (also between leading buttons and their field)
HSPACE = 6
FIELD_MIN_W = 70
POPUP_MAX_W = 600  # combo popups widen to their longest item, up to this
NOT_STANDARD = "Not in standard AFT."
NOT_STANDARD_UM = (
    "µm values: not in standard AFT; the analysis itself runs in px."
)


class Form(QObject):
    """Sections, tabs, grid rows and combo boxes of the widget. ``layout``: the scroll area's
    vertical layout the group boxes and then the tab widget go into."""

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
        # id(QComboBox) -> (combo, base tooltip)
        self._combos: dict[int, tuple] = {}

    def add_section(self, title: str, rows: list) -> QGroupBox:
        """A group box above the tabs with ``rows`` (see ``add_rows``)."""
        box = QGroupBox(title)
        self._layout.addWidget(box)
        self._add_grid(title, box, (6, 8, 6, 4))
        self.add_rows(title, rows)
        return box

    def add_page(self, title: str, rows: list) -> QWidget:
        """A tab with ``rows`` (see ``add_rows``); the first page creates the tab widget below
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
        section or tab ``title``, on its 2-column grid (label | field) whose label width is
        shared by all sections, so every field has the same left and right edge. Leading icon
        buttons sit in front of their field in its cell, a trailing readout (e.g. the µm
        value) behind it. A row whose label is None spans both columns (status lines,
        buttons, plots)."""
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
            cell = fw
            if lead is not None:
                self._lead += (
                    [lead]
                    if isinstance(lead, QToolButton)
                    else lead.findChildren(QToolButton)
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
        lw = (
            max(
                lab.fontMetrics().horizontalAdvance(lab.text()) for lab in labs
            )
            + 6
        )
        for lab in labs:
            lab.setFixedWidth(lw)

    def align_fields(self):
        """One size for all leading icon buttons; a minimum width for every field."""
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
        text = cb.currentText() if base is not None else ""
        cb.setToolTip("\n\n".join(t for t in (text, base) if t))
        # popup items use either, style-dependent
        fms = (cb.fontMetrics(), cb.view().fontMetrics())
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

    def combo_tip(self, widget, base: str | None):
        """Set the explanation part of a combo tooltip (the full current text is prepended);
        None: no tooltip (short items)."""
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


class Tabs(QTabWidget):
    """A tab widget as tall as its current page (QTabWidget, and its stack for word-wrapped
    labels, take the tallest page, which would leave short tabs with empty space below);
    scroll buttons if the tabs are wider than the dock."""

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
        return self._fit(
            super().minimumSizeHint(), lambda p: p.minimumSizeHint()
        )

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


# -- small pieces ---------------------------------------------------------------------------------
def tool_button(text: str, tooltip: str, icon=None) -> QToolButton:
    """An icon button (a standard ``QStyle`` icon); the text is the fallback."""
    b = QToolButton()
    b.setText(text)
    if icon is not None:
        b.setIcon(b.style().standardIcon(icon))
    b.setToolTip(tooltip)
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
    """Trailing µm readout of a length field; hidden without a pixel size."""
    lab = QLabel("")
    lab.setToolTip(NOT_STANDARD_UM)
    lab.setVisible(False)
    return lab


def info_label(
    text: str = "", tooltip: str | None = None, hidden=True
) -> QLabel:
    """A word-wrapped line under a control: a status line or a note (hidden while empty
    if ``hidden``)."""
    lab = QLabel(text)
    lab.setWordWrap(True)
    if tooltip is not None:
        lab.setToolTip(tooltip)
    if hidden:
        lab.setVisible(False)
    return lab


def show_text(label: QLabel, text: str):
    """Set a status line; it is shown only while it has text."""
    label.setText(text)
    label.setVisible(bool(text))


def progress_bar() -> QProgressBar:
    """The progress bar of a background job (idle: 0 of 1)."""
    bar = QProgressBar()
    bar.setRange(0, 1)
    bar.setValue(0)
    return bar
