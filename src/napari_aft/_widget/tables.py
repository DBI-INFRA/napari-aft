"""Read-only tables of the widget (run results, batch pairs): one look (no vertical header,
no horizontal scroll bar, no editing, bounded height, hover shows a cell's text only while
its column cuts it off) and a helper to fill rows."""

from __future__ import annotations

from qtpy.QtCore import QEvent, Qt
from qtpy.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QToolTip,
)

Stretch = QHeaderView.ResizeMode.Stretch
ToContents = QHeaderView.ResizeMode.ResizeToContents
TABLE_H = 150  # px, table heights are multiples of it
RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


class _CutOffCells(QStyledItemDelegate):
    """Hover over a cell: its full text, only while the column cuts it off."""

    def helpEvent(self, event, view, option, index):
        if event.type() != QEvent.Type.ToolTip:
            return super().helpEvent(event, view, option, index)
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        style = view.style()
        rect = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, opt, view)
        margin = 1 + style.pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin, None, view)
        if opt.fontMetrics.horizontalAdvance(opt.text) > rect.width() - 2 * margin:
            QToolTip.showText(event.globalPos(), opt.text, view)
        else:
            QToolTip.hideText()
        return True


def make_table(
    header: list[str],
    resize: list,
    height: tuple[int, int],
    selection=None,
    rows: bool = False,
) -> QTableWidget:
    """A table with column titles ``header`` and a (min, max) ``height``. ``resize`` is a
    list with one resize mode per column, or one mode for all columns, including those added
    later. ``selection`` is a selection mode (None: Qt's default). ``rows`` selects whole
    rows."""
    t = QTableWidget(0, len(header))
    t.setHorizontalHeaderLabels(header)
    t.setItemDelegate(_CutOffCells(t))
    hh = t.horizontalHeader()
    if isinstance(resize, list):
        for j, mode in enumerate(resize):
            hh.setSectionResizeMode(j, mode)
    else:
        hh.setSectionResizeMode(resize)
    t.verticalHeader().setVisible(False)
    t.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    if rows:
        t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    if selection is not None:
        t.setSelectionMode(selection)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setMinimumHeight(height[0])
    t.setMaximumHeight(height[1])
    return t


def fill(table: QTableWidget, rows: list, align=None):
    """Replace the rows with text cells."""
    table.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, txt in enumerate(row):
            it = QTableWidgetItem(txt)
            if align is not None:
                it.setTextAlignment(int(align))
            table.setItem(i, j, it)
