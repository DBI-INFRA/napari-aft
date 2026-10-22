"""AFT tab: the live preview on the current view and the vector colour."""

import numpy as np

from napari_aft._widget import AFTWidget
from napari_aft._widget.preview import PREVIEW_DEBOUNCE_MS

from .helpers import _add_sample, _run


def _scale_rects(layer):
    """(side_y, side_x) of the rectangles of the scale overlay."""
    return [tuple(np.ptp(np.asarray(r), axis=0)) for r in layer.data]


def test_live_preview_view(make_napari_viewer_proxy, no_companion, qtbot):
    v = make_napari_viewer_proxy()
    _add_sample(v)
    img = v.layers["aft_gratings"]
    img.scale, img.translate = (2, 2), (10, 0)
    w = AFTWidget(v)
    w.labels_combo.value = None
    assert w.update_preview() is None  # off
    w.live.value = True  # first preview immediately: the current view
    prev = w.preview
    assert prev is not None and w.preview_status.text() == ""
    # the debounce follows the preview's duration, within bounds
    lo, hi = PREVIEW_DEBOUNCE_MS
    assert lo <= w._preview_timer.interval() <= hi
    vec = v.layers["aft_gratings_AFT_preview"]
    scale = v.layers["aft_gratings_AFT_scale"]
    assert w.preview_layers == {"preview": vec, "scale": scale}
    assert len(vec.data) == prev.result.n_valid
    np.testing.assert_allclose(vec.scale, [2, 2])
    # vectors in image px (the crop offset in the data), on the image's translate
    np.testing.assert_allclose(vec.translate, [10, 0])
    res = prev.result
    i, j = np.argwhere(np.isfinite(res.theta))[0]
    np.testing.assert_allclose(
        vec.data[0, 0] + vec.data[0, 1] / 2,
        prev.offset + np.array([res.rpos[i], res.cpos[j]]),
    )
    p = w.params()
    side = 2 * p.neighbourhood_radius * p.step + p.window_size
    assert _scale_rects(scale) == [(33.0, 33.0), (side, side)]
    assert scale.features["what"].iloc[0] == "window 33 px"
    # the preview equals a full run in the region
    _run(w, qtbot)
    full = w.last_run.result
    ri = np.searchsorted(full.rpos, prev.result.rpos + prev.box[0])
    ci = np.searchsorted(full.cpos, prev.result.cpos + prev.box[2])
    np.testing.assert_allclose(
        full.theta[np.ix_(ri, ci)], prev.result.theta, atol=1e-9
    )
    # zoomed in: the view in image px (scale 2, translate (10, 0))
    cam = getattr(v, "scene", v).camera
    cam.center, cam.zoom = (110.0, 100.0), 4.0
    prev = w.update_preview()
    assert prev.box[1] - prev.box[0] < 128
    assert [lyr.name for lyr in v.layers].count(
        "aft_gratings_AFT_preview"
    ) == 1
    # a parameter re-runs the preview, debounced
    w.window_size.value = 17
    qtbot.waitUntil(
        lambda: w.preview.result.params.window_size == 17, timeout=5000
    )
    assert _scale_rects(scale)[0] == (17.0, 17.0)
    assert len(vec.data) == w.preview.result.n_valid
    w.window_size.value = 99  # larger than the view
    assert w.update_preview() is None and "smaller" in w.preview_status.text()
    w.live.value = False
    assert "aft_gratings_AFT_preview" not in v.layers and not w.preview_layers


def test_live_preview_cells_and_recolour(
    make_napari_viewer_proxy, no_companion
):
    v = make_napari_viewer_proxy()
    _add_sample(v)
    w = AFTWidget(v)
    w.erosion.value = 10
    w.live.value = True
    prev = w.preview
    assert (
        prev is not None
        and prev.result.in_mask.sum() < prev.result.in_mask.size
    )
    vec = w.preview_layers["preview"]
    w.vector_colour.value = "local order"
    assert vec.metadata["vector_colour"] == "local order"
    v.layers.remove(vec)  # the user deletes the preview: it comes back
    w.update_preview()
    assert "aft_gratings_AFT_preview" in v.layers
    other = v.add_image(np.random.default_rng(1).random((128, 128)), name="b")
    w.labels_combo.value = None
    w.image_combo.value = other  # another image: its own preview layers
    w.update_preview()
    assert "b_AFT_preview" in v.layers
    assert "aft_gratings_AFT_preview" not in v.layers
