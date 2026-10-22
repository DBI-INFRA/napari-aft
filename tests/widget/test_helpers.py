"""The widget's shared pieces: section names reachable from the widget, viewer
connections, following one layer's events, the read-only tables."""

import numpy as np

from napari_aft._widget import AFTWidget
from napari_aft._widget.events import Connections, LayerEvents
from napari_aft._widget.tables import Stretch, fill, make_table


def test_section_names_are_unique(make_napari_viewer_proxy, no_companion):
    """The widget forwards unknown attributes to its sections, so every public name must
    belong to exactly one section (and none may hide one of the widget's own)."""
    w = AFTWidget(make_napari_viewer_proxy())
    seen = {}
    for s in w._sections:
        names = {n for n in vars(s) if not n.startswith("_")} | {
            n for n in vars(type(s)) if not n.startswith("_")
        }
        names -= {"shared", "viewer", "stop"}
        for n in names:
            assert n not in seen, (n, seen.get(n), type(s).__name__)
            assert not hasattr(type(w), n), n
            seen[n] = type(s).__name__
    assert w.window_size is w.params_section.window_size
    assert w.run.__self__ is w.run_section


class _Emitter:
    def __init__(self):
        self.callbacks = []

    def connect(self, cb):
        self.callbacks.append(cb)

    def disconnect(self, cb):
        self.callbacks.remove(cb)


def test_connections_and_layer_events(make_napari_viewer_proxy):
    em, calls = _Emitter(), []
    c = Connections()
    c.connect(em, calls.append)
    assert len(c) == 1 and em.callbacks == [calls.append]
    c.disconnect_all()
    c.disconnect_all()  # idempotent
    assert not c and not em.callbacks
    v = make_napari_viewer_proxy()
    a = v.add_image(np.zeros((4, 4)))
    b = v.add_image(np.zeros((4, 4)))
    follow = LayerEvents(
        lambda *_: calls.append("x"), "scale", "no_such_event"
    )
    follow.follow(a)
    a.scale = (2, 2)
    follow.follow(b)
    a.scale = (3, 3)  # no longer followed
    b.scale = (2, 2)
    follow.follow(None)
    b.scale = (3, 3)
    assert calls == ["x", "x"] and follow.layer is None


def test_tables(qtbot):
    t = make_table(
        [("A", "a"), ("B", "")], [Stretch, Stretch], (10, 20), "tip"
    )
    qtbot.addWidget(t)
    fill(t, [("1", "2"), ("3", "4")], tooltips=True)
    assert t.rowCount() == 2 and t.item(1, 0).toolTip() == "3"
    assert t.horizontalHeaderItem(0).toolTip() == "a" and t.toolTip() == "tip"
    assert (t.minimumHeight(), t.maximumHeight()) == (10, 20)
