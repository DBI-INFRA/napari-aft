"""The widget as a whole: defaults, the sections above the tabs, the aligned grid of every
section and tab, long names in combo boxes, and disconnecting from the viewer when closed."""

import numpy as np
from qtpy.QtWidgets import QLabel, QScrollArea, QWidget

from napari_aft._widget import AFTWidget
from napari_aft._widget import form as form_module
from napari_aft._widget.scan import ScanSection

from .helpers import EDGE_TOL, _aligned, _edges, _x


def test_defaults_empty_viewer(make_napari_viewer_proxy, no_companion):
    v = make_napari_viewer_proxy()
    w = AFTWidget(v)
    assert w.preset.value == "Default" and list(w.presets) == ["Default"]
    p = w.params()
    assert (
        p.window_size,
        p.overlap,
        p.neighborhood_radius,
        p.intensity_thresh,
        p.eccentricity_thresh,
        p.blur_sigma,
        p.erosion_px,
    ) == (33, 0.5, 2, 0, 0, 0, 0)
    assert w.image_layer is None and w.labels_layer is None
    assert not hasattr(w, "px_size") and isinstance(w.erosion.value, int)
    assert w.run() is None and "image" in w.status.text()
    assert w.cellpose_button is None
    assert w.tabs.currentIndex() == 0 and w.tabs.tabText(0) == "AFT"


def test_layout_aligned_grid_and_scroll(make_napari_viewer_proxy, no_companion, qtbot):
    """Input and Preprocessing above the tabs AFT, Parameter search, Results, Batch. One
    2-column grid row per control (label | field). Every visible field (combo, spin box,
    checkbox) shares one left and one right edge across all sections and tabs, within a few
    px because group box and tab pane frames differ by style. The preset import / export icon
    buttons sit in front of the preset combo. There are no info rows, and the content scrolls
    vertically."""
    v = make_napari_viewer_proxy()
    v.add_image(np.zeros((64, 64), np.float32))
    w = AFTWidget(v)
    qtbot.addWidget(w)
    w.resize(380, 600)
    w.show()
    qtbot.waitExposed(w)
    assert list(w.grids) == [
        "Input",
        "Preprocessing",
        "AFT",
        "Parameter search",
        "Results",
        "Batch",
    ]
    tabs = [w.tabs.tabText(i) for i in range(w.tabs.count())]
    assert tabs == ["AFT", "Parameter search", "Results", "Batch"]
    assert {g.columnCount() for g in w.grids.values()} == {2}
    assert [r[0].text() for r in w.rows["AFT"]] == [
        "Preset",
        "Window size (px)",
        "Step (× window)",
        "Neighborhood radius",
        "Intensity threshold",
        "Eccentricity threshold",
        "Null permutations",
        "Vector color",
    ]
    assert [r[0].text() for r in w.rows["Input"]] == [
        "Image",
        "Channel axis",
        "Channel",
        "Labels",
    ]
    assert [r[0].text() for r in w.rows["Batch"]] == [
        "Image folder",
        "Mask folder",
        "Pair masks by",
        "Channel",
        "Output folder",
    ]
    assert not any(isinstance(r[1], QLabel) for rows in w.rows.values() for r in rows)
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        qtbot.wait(10)
        lefts, rights = _edges(w)
        assert _aligned(lefts) and _aligned(rights), (i, lefts, rights)
    w.tabs.setCurrentIndex(0)
    qtbot.wait(10)
    lefts, rights = _edges(w)
    preset, imp, exp = w.preset.native, w.import_button, w.export_preset_button
    assert w.rows["AFT"][0][2] is not None and all(r[2] is None for r in w.rows["AFT"][1:])
    # the tabs are as tall as the current one
    heights, shown = {}, {}
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        qtbot.wait(10)
        heights[i] = w.tabs.sizeHint().height()
        shown[i] = w.tabs.height()
    assert heights[1] < heights[0] < heights[3]
    # also with word-wrapped labels (Batch), whose height Qt takes from every page
    assert shown[1] < shown[0] < shown[3]
    w.tabs.setCurrentIndex(3)
    w.scan_section.plot_box.setMinimumHeight(1000)  # a tall plot elsewhere
    qtbot.wait(10)
    assert w.tabs.height() < 1000
    w.tabs.setCurrentIndex(0)
    qtbot.wait(10)
    assert _aligned(lefts | {_x(imp, w)})
    assert _x(imp, w) < _x(exp, w) < _x(preset, w)
    assert _x(exp, w) + exp.width() < _x(preset, w) and imp.width() == exp.width() <= 32
    # spin boxes stretch to the shared right edge
    assert _x(w.window_size.native, w) == _x(imp, w)
    assert (
        abs(w.window_size.native.width() - w.image_combo.native.width()) <= 2 * EDGE_TOL
        and preset.width() < w.window_size.native.width()
    )
    sa = w.findChild(QScrollArea)
    assert sa is w.scroll_area and sa.widgetResizable()
    # the dock can be shorter than its content, which then scrolls (size hints, not resize():
    # a tiling window manager, as on CI, keeps the window at screen size)
    assert w.minimumSizeHint().height() < 400 < sa.widget().minimumSizeHint().height()
    assert w.table.columnCount() == 4
    assert [w.table.horizontalHeaderItem(j).text() for j in range(4)] == [
        "Cell",
        "Order",
        "Order excess",
        "Windows",
    ]


def test_combo_long_name_cut_off_and_popup(make_napari_viewer_proxy, no_companion, qtbot):
    """Long layer names: the combo fills its field cell (dock not widened), hover shows the
    full name only while it is cut off, and the popup fits the longest item. No control has
    a tooltip of its own."""
    v = make_napari_viewer_proxy()
    long = "very_long_image_layer_name_from_a_microscope_export_series_001_channel_phalloidin"
    v.add_image(np.zeros((32, 32), np.float32), name="short")
    w = AFTWidget(v)
    qtbot.addWidget(w)
    w.resize(360, 600)
    w.show()
    qtbot.waitExposed(w)
    v.add_image(np.zeros((32, 32), np.float32), name=long)
    v.add_labels(np.zeros((32, 32), int), name=long + "_cp_masks_000")
    w.image_combo.value = v.layers[long]
    cb = w.image_combo.native
    assert w.width() <= 360 and form_module.cut_off(cb)
    assert form_module.full_text(w.labels_combo.native) == long + "_cp_masks_000"
    assert [x for x in w.findChildren(QWidget) if x.toolTip()] == []
    assert cb.view().minimumWidth() > cb.fontMetrics().horizontalAdvance(long) > cb.width()
    lw, pw = w.labels_combo.native.width(), w.preset.native.width()
    assert (
        cb.width() == lw > pw > form_module.FIELD_MIN_W
    )  # preset shares its cell with 2 icon buttons
    assert cb.width() >= 180  # 360 px dock: room for ~25 characters
    w.image_combo.value = v.layers["short"]
    assert not form_module.cut_off(cb)
    w.batch_dir.value = "/" + "/".join([long] * 2)
    assert form_module.cut_off(w.batch_dir.native)
    assert form_module.full_text(w.batch_mask_dir.native) == w.batch_dir.value
    cb.grab()  # elided paint path runs


def test_close_disconnects_viewer(make_napari_viewer_proxy, no_companion, qtbot, monkeypatch):
    """After the widget is closed (or removed from its dock), panning, zooming, changing the
    slice or the theme and adding layers neither raise nor reach the widget."""
    calls = []
    monkeypatch.setattr(ScanSection, "plot_scan", lambda self: calls.append("scan"))
    v = make_napari_viewer_proxy()
    v.add_image(np.random.default_rng(0).random((4, 96, 96)), name="stack")
    w = AFTWidget(v)
    w.live.value = True
    w._preview_timer.stop()
    v.theme = "light"
    assert calls == ["scan"]  # connected while open
    calls.clear()
    w.close()
    assert not w._connections
    cam = getattr(v, "scene", v).camera
    cam.center = (10.0, 20.0)
    cam.zoom = 3.0
    v.dims.current_step = (2, 0, 0)
    v.theme = "dark"
    v.add_image(np.zeros((8, 8)), name="late")
    assert not w._preview_timer.isActive() and calls == []
    assert w.image_combo.native.findText("late") == -1
    w.close()  # idempotent
    # removed from the dock (napari un-parents it), then deleted
    w2 = AFTWidget(v)
    v.window.add_dock_widget(w2)
    assert w2._docked and w2._connections
    v.window.remove_dock_widget(w2)
    assert not w2._connections
    w2.deleteLater()
    qtbot.wait(10)
    cam.center = (30.0, 30.0)
    v.theme = "light"
    v.add_image(np.zeros((8, 8)), name="later")
    assert calls == []


def test_dock_widens_to_fit_content(make_napari_viewer_proxy, no_companion, qtbot):
    """Rows that appear after docking (µm readouts, edge exclusion) widen the dock instead of
    being clipped on the right."""
    v = make_napari_viewer_proxy(show=True)
    w = AFTWidget(v)
    v.window.add_dock_widget(w)
    qtbot.wait(50)
    v.add_image(np.zeros((32, 32)), name="img", scale=(0.2, 0.2))
    v.add_labels(np.ones((32, 32), int), name="mask")
    content, viewport = w.scroll_area.widget(), w.scroll_area.viewport()
    qtbot.waitUntil(lambda: content.minimumSizeHint().width() <= viewport.width())
