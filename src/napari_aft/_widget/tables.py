"""Read-only tables of the widget (parameter-search groups, run results, batch pairs): one
look (no vertical header, no horizontal scroll bar, no editing, bounded height) and helpers
to set the header and fill rows."""

from __future__ import annotations

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
)

Stretch = QHeaderView.ResizeMode.Stretch
ToContents = QHeaderView.ResizeMode.ResizeToContents
TABLE_H = 150  # px; table heights are given in multiples of it
RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


def make_table(
    header: list[tuple[str, str]],
    resize: list,
    height: tuple[int, int],
    tooltip: str,
    selection=None,
    rows: bool = False,
) -> QTableWidget:
    """A table with ``header`` [(text, tooltip)], ``resize``: one resize mode per column
    (a list) or one for all columns, also those added later; (min, max) height, a
    ``selection`` mode (None = Qt's default) and, with ``rows``, whole-row selection."""
    t = QTableWidget(0, len(header))
    set_header(t, header)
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
    t.setToolTip(tooltip)
    return t


def set_header(table: QTableWidget, header: list[tuple[str, str]]):
    """Column count and header items [(text, tooltip)]."""
    table.setColumnCount(len(header))
    for j, (text, tip) in enumerate(header):
        it = QTableWidgetItem(text)
        it.setToolTip(tip)
        table.setHorizontalHeaderItem(j, it)


def fill(table: QTableWidget, rows: list, tooltips=False, align=None):
    """Replace the rows with text cells (each with itself as tooltip if ``tooltips``)."""
    table.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, txt in enumerate(row):
            it = QTableWidgetItem(txt)
            if tooltips:
                it.setToolTip(txt)
            if align is not None:
                it.setTextAlignment(int(align))
            table.setItem(i, j, it)
