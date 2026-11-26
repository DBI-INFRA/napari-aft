"""Helpers shared by the widget tests: the sample layers, a blocking run, layout edges."""

from qtpy.QtCore import QPoint

from napari_aft._sample_data import make_gratings_sample

# fields of different sections may differ this much (px): group box and tab pane frames
# differ by style (Fusion insets 3 vs 2 px, Windows 2 px on the right)
EDGE_TOL = 3


def _add_sample(viewer):
    for data, kw, kind in make_gratings_sample():
        getattr(viewer, f"add_{kind}")(data, **kw)


def _run(widget, qtbot):
    w = widget.run()
    assert w is not None
    with qtbot.waitSignal(w.finished, timeout=60000):
        pass
    assert widget.last_run is not None, widget.status.text()


def _x(wd, ref):
    return wd.mapTo(ref, QPoint(0, 0)).x()


def _edges(w) -> tuple[set, set]:
    """Left edges of the visible field cells (leading buttons included) and right edges of the
    fields."""
    lefts, rights = set(), set()
    for rows in w.rows.values():
        for _lab, field, lead in rows:
            if field.isVisible():
                lefts.add(_x(lead if lead is not None else field, w))
                rights.add(_x(field, w) + field.width())
    return lefts, rights


def _aligned(edges) -> bool:
    """Edges of fields in different sections line up (within ``EDGE_TOL``)."""
    return max(edges) - min(edges) <= EDGE_TOL


def _shown(label) -> bool:
    return not label.isHidden()
