"""Parameter search tab: the scan of window sizes × neighbourhood radii."""

import numpy as np

from napari_aft._widget import AFTWidget
from napari_aft.core import AFTParams

from .helpers import _add_sample


def _scan(widget, qtbot):
    worker = widget.scan()
    assert worker is not None, widget.scan_status.text()
    with qtbot.waitSignal(worker.finished, timeout=60000):
        pass
    assert widget.last_scan is not None, widget.scan_status.text()


def test_scan_per_cell_plot_and_cache(
    make_napari_viewer_proxy, no_companion, qtbot
):
    from napari_aft.core import per_cell_aft
    from napari_aft.core.scan import scan_summary

    v = make_napari_viewer_proxy()
    _add_sample(v)
    w = AFTWidget(v)
    w.scan_windows.value = "17, 33 65"
    w.scan_radii.value = "1,2"
    w.n_null.value = 3
    _scan(w, qtbot)
    df = w.last_scan
    assert len(df) == 3 * 2 * 4 and df.order_null.notna().all()
    assert list(w.scan_show.choices) == [None, 1, 2, 3, 4]
    assert w.scan_show.value is None and w.scan_status.text() == ""
    assert not w.scan_show.native.isHidden()  # the Plot row
    fig = w.canvas.figure
    assert len(fig.axes) == 2 and not w.plot_box.isHidden()
    top, bottom = fig.axes
    assert len(top.lines) == 2 * 2 + 1 and len(bottom.lines) == 2 + 1
    med = scan_summary(df)
    np.testing.assert_allclose(
        top.lines[0].get_ydata(),
        med[med.neighbourhood_radius == 1].order_parameter,
    )
    assert top.lines[1].get_linestyle() == "--"
    w.scan_show.value = 2  # one cell
    one = scan_summary(df, 2)
    np.testing.assert_allclose(
        fig.axes[0].lines[0].get_ydata(),
        one[one.neighbourhood_radius == 1].order_parameter,
    )
    ref = per_cell_aft(
        w.image_plane()[0], w.labels_plane(), AFTParams(33, 0.5, 2)
    ).set_index("label")["order_parameter"]
    got = df[(df.window_size == 33) & (df.neighbourhood_radius == 2)]
    np.testing.assert_array_equal(got.set_index("label").order_parameter, ref)
    # new radii reuse the cached θ grids; another overlap clears them
    cache = w._theta_cache
    grids = dict(cache._grids)
    w.scan_radii.value = "3"
    _scan(w, qtbot)
    assert cache._grids.keys() == grids.keys() and len(w.last_scan) == 3 * 4
    assert all(cache._grids[k] is grids[k] for k in grids)
    w.overlap.value = 0.75
    _scan(w, qtbot)
    assert cache._grids.keys() == grids.keys() and all(
        cache._grids[k] is not grids[k] for k in grids
    )
    w.n_null.value = 0  # no null: a single panel
    _scan(w, qtbot)
    assert len(w.canvas.figure.axes) == 1
    v.theme = "light"
    assert w.canvas.figure.get_facecolor()[0] > 0.5


def test_scan_whole_field_errors_and_cancel(
    make_napari_viewer_proxy, no_companion, qtbot
):
    v = make_napari_viewer_proxy()
    w = AFTWidget(v)
    assert w.plot_scan() is None  # nothing scanned yet
    assert w.scan_show.native.isHidden()  # no choice: no Plot row
    assert w.scan() is None and "image" in w.scan_status.text()
    _add_sample(v)
    w.labels_combo.value = None
    w.scan_windows.value = "17, abc"
    assert w.scan() is None and "integers" in w.scan_status.text()
    w.scan_windows.value = "17"
    w.scan_radii.value = "0"
    assert w.scan() is None and ">= 1" in w.scan_status.text()
    w.scan_radii.value = "1 2 3 4 5 6 7 8 9"
    assert w.scan() is None and "at most 8" in w.scan_status.text()
    w.scan_radii.value = "2"
    _scan(w, qtbot)
    assert list(w.last_scan.label) == [0]
    assert w.scan_show.choices == (0,)
    assert w.scan_show.native.isHidden()
    v.add_image(
        np.random.default_rng(0).random((1500, 1500)).astype(np.float32),
        name="big",
    )
    w.image_combo.value = v.layers["big"]
    w.scan_windows.value = "9, 11, 13, 15"
    worker = w.scan()
    with qtbot.waitSignal(worker.finished, timeout=60000):
        w.cancel_scan()
    assert w.scan_task.worker is None and "cancelled" in w.scan_status.text()
    assert w.scan_button.enabled
