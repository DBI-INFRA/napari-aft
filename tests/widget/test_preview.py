"""AFT tab: the live and parameter previews on the current view and the vector colour."""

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
    w.live.value = True  # first preview immediately: the vectors on the current view
    prev = w.preview
    assert prev is not None and w.preview_status.text() == ""
    # the debounce follows the preview's duration, within bounds
    lo, hi = PREVIEW_DEBOUNCE_MS
    assert lo <= w._preview_timer.interval() <= hi
    vec = v.layers["aft_gratings_AFT_preview"]
    assert w.preview_layers == {"preview": vec}
    assert "aft_gratings_AFT_scale" not in v.layers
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
    w.param_preview.value = True  # one window and one neighbourhood to scale
    scale = v.layers["aft_gratings_AFT_scale"]
    assert w.preview_layers == {"preview": vec, "scale": scale}
    p = w.params()
    side = 2 * p.neighbourhood_radius * p.step + p.window_size
    assert _scale_rects(scale) == [(33.0, 33.0), (side, side)]
    assert list(scale.features["what"]) == ["window", "neighbourhood"]
    # the preview equals a full run in the region, coloured as its vectors (by angle: local
    # order is computed within the crop)
    w.vector_colour.value = "orientation"
    _run(w, qtbot)
    full = w.last_run.result
    ri = np.searchsorted(full.rpos, prev.result.rpos + prev.box[0])
    ci = np.searchsorted(full.cpos, prev.result.cpos + prev.box[2])
    np.testing.assert_allclose(full.theta[np.ix_(ri, ci)], prev.result.theta, atol=1e-9)
    run_vec = v.layers["aft_gratings_AFT_vectors"]
    at = {(r, c): k for k, (r, c) in enumerate(run_vec.features[["row", "col"]].to_numpy())}
    k = [at[ri[r], ci[c]] for r, c in vec.features[["row", "col"]].to_numpy()]
    np.testing.assert_allclose(vec.edge_color, run_vec.edge_color[k], atol=1e-6)
    # the run switched the previews off; on again
    assert not w.live.value and not w.preview_layers
    w.live.value = w.param_preview.value = True
    vec, scale = w.preview_layers["preview"], w.preview_layers["scale"]
    # zoomed in: the view in image px (scale 2, translate (10, 0))
    cam = getattr(v, "scene", v).camera
    cam.center, cam.zoom = (110.0, 100.0), 4.0
    prev = w.update_preview()
    assert prev.box[1] - prev.box[0] < 128
    assert [lyr.name for lyr in v.layers].count("aft_gratings_AFT_preview") == 1
    # a parameter re-runs the preview, debounced
    w.window_size.value = 17
    qtbot.waitUntil(lambda: w.preview.result.params.window_size == 17, timeout=5000)
    assert _scale_rects(scale)[0] == (17.0, 17.0)
    assert len(vec.data) == w.preview.result.n_valid
    w.window_size.value = 99  # larger than the view
    assert w.update_preview() is None and "smaller" in w.preview_status.text()
    w.window_size.value = 33
    w.live.value = False  # the parameter preview alone: no AFT run
    assert w.preview is None and w.preview_status.text() == ""
    assert "aft_gratings_AFT_preview" not in v.layers
    assert w.preview_layers == {"scale": scale}
    assert _scale_rects(scale)[0] == (33.0, 33.0)
    w.param_preview.value = False
    assert "aft_gratings_AFT_scale" not in v.layers and not w.preview_layers


def test_live_preview_cells_and_recolour(make_napari_viewer_proxy, no_companion):
    v = make_napari_viewer_proxy()
    _add_sample(v)
    w = AFTWidget(v)
    w.erosion.value = 10
    w.live.value = True
    prev = w.preview
    assert prev is not None and prev.result.in_mask.sum() < prev.result.in_mask.size
    vec = w.preview_layers["preview"]
    assert vec.metadata["vector_colour"] == "local order"
    w.vector_colour.value = "orientation"
    assert vec.metadata["vector_colour"] == "orientation"
    # no hover text on these two
    assert w.vector_colour.native.toolTip() == "" and not w.n_null.tooltip
    v.layers.remove(vec)  # the user deletes the preview: it comes back
    w.update_preview()
    assert "aft_gratings_AFT_preview" in v.layers
    other = v.add_image(np.random.default_rng(1).random((128, 128)), name="b")
    w.labels_combo.value = None
    w.image_combo.value = other  # another image: its own preview layers
    w.update_preview()
    assert "b_AFT_preview" in v.layers
    assert "aft_gratings_AFT_preview" not in v.layers


def test_run_ends_previews(make_napari_viewer_proxy, no_companion, qtbot):
    v = make_napari_viewer_proxy()
    _add_sample(v)
    w = AFTWidget(v)
    w.labels_combo.value = None
    w.live.value = w.param_preview.value = True
    assert set(w.preview_layers) == {"preview", "scale"}
    _run(w, qtbot)  # the results switch both previews off
    assert not w.live.value and not w.param_preview.value
    assert not w.preview_layers and not w._preview_timer.isActive()
    assert "aft_gratings_AFT_preview" not in v.layers
    assert "aft_gratings_AFT_scale" not in v.layers
    assert "aft_gratings_AFT_vectors" in v.layers
