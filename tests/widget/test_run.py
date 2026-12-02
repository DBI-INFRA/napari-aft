"""Run AFT (AFT tab) and the Results tab: output layers, results table, export, vector
color, cancel."""

import numpy as np
import pandas as pd
import yaml

from napari_aft._widget import AFTWidget
from napari_aft.core import params_yaml

from .helpers import _add_sample, _run


def test_run_sample_layers_table_export(make_napari_viewer_proxy, no_companion, qtbot, tmp_path):
    v = make_napari_viewer_proxy()
    _add_sample(v)
    w = AFTWidget(v)
    assert w.image_layer.name == "aft_gratings" and w.labels_layer.name == "aft_gratings_quadrants"
    w.erosion.value = 16
    _run(w, qtbot)
    assert w.status.text() == "" and w.export_button.enabled
    names = {lyr.name for lyr in v.layers}
    for suffix in ("vectors", "local_order", "eroded_labels", "cell_OP"):
        assert f"aft_gratings_AFT_{suffix}" in names
    vec = v.layers["aft_gratings_AFT_vectors"]
    lo = v.layers["aft_gratings_AFT_local_order"]
    p = w.last_run.params
    np.testing.assert_allclose(lo.scale, [p.step] * 2)
    np.testing.assert_allclose(lo.translate, [p.radius] * 2)
    np.testing.assert_allclose(vec.scale, [1, 1])
    md = vec.metadata["napari_aft"]
    assert md["params_px"]["erosion_px"] == 16 and md["napari_aft_version"]
    assert not {"px_um", "px_source", "params_um"} & set(md)
    assert len(vec.data) == w.last_run.result.n_valid
    cell = v.layers["aft_gratings_AFT_cell_OP"]
    assert list(cell.features["index"]) == [1, 2, 3, 4]
    # only the vectors are shown
    assert [lyr.name for lyr in v.layers if lyr.visible and "_AFT_" in lyr.name] == [vec.name]
    d = w.last_run.cells.set_index("label")
    assert d.loc[1, "order_parameter"] > 0.99 and d.loc[4, "order_parameter"] < 0.3
    assert w.table.rowCount() == 4 and w.table.columnCount() == 4
    assert w.table.item(0, 0).text() == "1" and w.table.item(0, 1).text() == "1.000"
    w._on_table_click(1)
    cam = getattr(v, "scene", v).camera
    cy, cx = w.last_run.cells.loc[1, ["centroid_y_px", "centroid_x_px"]]
    assert np.allclose(cam.center[-2:], (cy, cx), atol=1.0)
    w.image_layer.name = "renamed"  # the files keep the name at run time
    paths = w.export(str(tmp_path))
    assert w.export_status.text() == "Exported."
    cells = pd.read_csv(paths["cells"])
    assert paths["cells"].name == "aft_gratings_AFT_cells.csv"
    assert set(cells.file) == {"aft_gratings"}
    assert (
        list(cells.columns[:3]) == ["file", "channel", "label"]
        and cells.columns[-1] == "erosion_px"
    )
    assert "area_px" in cells and not {"px_um", "area_um2"} & set(cells.columns)
    assert len(pd.read_csv(paths["windows"])) == len(w.last_run.windows)
    assert paths["params"].name == "aft_gratings_AFT_params.yaml"
    rec = yaml.safe_load(paths["params"].read_text())
    assert rec["aft"]["window_size"] == 33 and rec["preprocessing"]["erosion"] == 16
    assert (
        rec["provenance"]["labels"] == "aft_gratings_quadrants"
        and rec["provenance"]["napari_aft_version"]
    )
    assert params_yaml.load(paths["params"]).params == w.last_run.params  # re-importable


def test_run_whole_field_and_rerun_replaces(make_napari_viewer_proxy, no_companion, qtbot):
    """Output layers inherit the image layer's display scale / translate (analysis stays in px)."""
    v = make_napari_viewer_proxy()
    _add_sample(v)
    img = v.layers["aft_gratings"]
    img.scale, img.translate = (2, 2), (5, 7)
    w = AFTWidget(v)
    w.labels_combo.value = None
    _run(w, qtbot)
    assert len(w.last_run.cells) == 1 and w.last_run.cells.label[0] == 0
    p = w.last_run.params
    lo = v.layers["aft_gratings_AFT_local_order"]
    np.testing.assert_allclose(v.layers["aft_gratings_AFT_vectors"].scale, [2, 2])
    np.testing.assert_allclose(lo.scale, [2 * p.step] * 2)
    np.testing.assert_allclose(lo.translate, np.array([5, 7]) + 2 * p.radius)
    n = len(v.layers)
    _run(w, qtbot)
    assert len(v.layers) == n


def test_rerun_keeps_user_layer_of_same_name(make_napari_viewer_proxy, no_companion, qtbot):
    v = make_napari_viewer_proxy()
    _add_sample(v)
    user = v.add_image(np.zeros((8, 8), np.float32), name="aft_gratings_AFT_local_order")
    w = AFTWidget(v)
    w.image_combo.value = v.layers["aft_gratings"]
    w.labels_combo.value = None
    _run(w, qtbot)
    assert user in v.layers and "napari_aft" not in user.metadata
    assert w.output_layers["local_order"] != user


def test_vector_color_live_and_new_runs(make_napari_viewer_proxy, no_companion, qtbot):
    from napari_aft._layers import NAN_RGBA

    v = make_napari_viewer_proxy()
    _add_sample(v)
    w = AFTWidget(v)
    _run(w, qtbot)
    vec = v.layers["aft_gratings_AFT_vectors"]
    assert vec.metadata["vector_color"] == "local order" and vec.edge_color_mode == "colormap"
    w.vector_color.value = "orientation"
    from qtpy.QtWidgets import QLabel

    assert [lab.text() for lab in w.legend.findChildren(QLabel)][::2] == ["−90°", "90°"]
    before = vec.edge_color.copy()
    lo = vec.features["local_order"].to_numpy()
    nan = ~np.isfinite(lo)
    assert nan.any() and (~nan).any()
    redraws = []
    vec.events.edge_color.connect(lambda e: redraws.append(vec.edge_color.copy()))
    w.vector_color.value = "local order"  # live update, no re-run
    np.testing.assert_allclose(redraws[-1], vec.edge_color)  # last redraw sees the final colors
    assert vec.metadata["vector_color"] == "local order"
    assert not np.allclose(vec.edge_color, before)
    np.testing.assert_allclose(vec.edge_color[nan], np.tile(NAN_RGBA, (nan.sum(), 1)))
    from napari.utils.colormaps import ensure_colormap

    np.testing.assert_allclose(
        vec.edge_color[~nan],
        ensure_colormap("viridis").map(np.clip(lo[~nan], 0, 1)),
        atol=1e-6,
    )
    w.vector_color.value = "orientation"
    np.testing.assert_allclose(vec.edge_color, before, atol=1e-6)
    vec.edge_color_mode = "cycle"  # user fiddled with the layer controls
    w.vector_color.value = "local order"
    np.testing.assert_allclose(vec.edge_color[nan], np.tile(NAN_RGBA, (nan.sum(), 1)))
    # a feature picked in napari's layer controls sets the plugin's mode (and its colormap)
    for feat, mode in (("theta_deg", "orientation"), ("local_order", "local order")):
        old_mode = vec.edge_color_mode
        vec.edge_color = feat  # what napari's color-feature combo does
        vec.edge_color_mode = old_mode
        assert w.vector_color.value == mode and vec.metadata["vector_color"] == mode
    np.testing.assert_allclose(
        vec.edge_color[~nan],
        ensure_colormap("viridis").map(np.clip(lo[~nan], 0, 1)),
        atol=1e-6,
    )
    _run(w, qtbot)  # new layers honor the setting
    vec = v.layers["aft_gratings_AFT_vectors"]
    assert vec.metadata["vector_color"] == "local order"
    nan = ~np.isfinite(vec.features["local_order"].to_numpy())
    np.testing.assert_allclose(vec.edge_color[nan], np.tile(NAN_RGBA, (nan.sum(), 1)))


def test_cancel(make_napari_viewer_proxy, no_companion, qtbot):
    v = make_napari_viewer_proxy()
    v.add_image(
        np.random.default_rng(0).random((1500, 1500)).astype(np.float32),
        name="big",
    )
    w = AFTWidget(v)
    w.window_size.value = 15
    worker = w.run()
    with qtbot.waitSignal(worker.finished, timeout=60000):
        w.cancel()
    assert w.last_run is None and w.run_task.worker is None


def test_eccentricity_layer(make_napari_viewer_proxy, no_companion, qtbot):
    """*_AFT_eccentricity: the per-window eccentricity on the window grid, placed like
    *_AFT_local_order (scale = step, translate = radius, on top of the image's transform)."""
    v = make_napari_viewer_proxy()
    _add_sample(v)
    img = v.layers["aft_gratings"]
    img.scale, img.translate = (2, 2), (5, 7)
    w = AFTWidget(v)
    _run(w, qtbot)
    p, res = w.last_run.params, w.last_run.result
    ecc = v.layers["aft_gratings_AFT_eccentricity"]
    lo = v.layers["aft_gratings_AFT_local_order"]
    assert w.output_layers["eccentricity"] == ecc
    np.testing.assert_array_equal(ecc.data, res.eccentricity)
    np.testing.assert_allclose(ecc.scale, lo.scale)
    np.testing.assert_allclose(ecc.translate, lo.translate)
    np.testing.assert_allclose(ecc.translate, np.array([5, 7]) + 2 * p.radius)
    assert tuple(ecc.contrast_limits) == (0, 1) and not ecc.visible
    assert "napari_aft" in ecc.metadata
    assert "eccentricity" in w.last_run.windows.columns  # windows CSV
    n = len(v.layers)
    _run(w, qtbot)  # a re-run replaces it
    assert len(v.layers) == n


def test_export_after_cancel_keeps_last_run(
    make_napari_viewer_proxy, no_companion, qtbot, tmp_path
):
    """A canceled run leaves the export of the last finished run as it was."""
    v = make_napari_viewer_proxy()
    _add_sample(v)
    big = v.add_image(
        np.random.default_rng(0).random((1500, 1500)).astype(np.float32),
        name="big",
    )
    w = AFTWidget(v)
    w.image_combo.value = v.layers["aft_gratings"]
    _run(w, qtbot)
    first = w.last_run
    w.image_combo.value = big
    w.labels_combo.value = None
    w.window_size.value = 15
    worker = w.run()
    with qtbot.waitSignal(worker.finished, timeout=60000):
        w.cancel()
    assert w.last_run is first
    paths = w.export(str(tmp_path))
    assert paths["cells"].name == "aft_gratings_AFT_cells.csv"
    assert set(pd.read_csv(paths["cells"]).file) == {"aft_gratings"}
    rec = yaml.safe_load(paths["params"].read_text())
    assert rec["aft"]["window_size"] == 33
    assert rec["provenance"]["labels"] == "aft_gratings_quadrants"


def test_cell_sample(make_napari_viewer_proxy, no_companion, qtbot):
    """The bundled cell: its mask is picked as labels and its pixel size comes from the file."""
    from napari_aft._sample_data import make_cell_sample

    v = make_napari_viewer_proxy()
    for data, kw, kind in make_cell_sample():
        getattr(v, f"add_{kind}")(data, **kw)
    w = AFTWidget(v)
    assert w.labels_layer.name == "actin_single_cell_mask"
    assert w.pixel_size().source == "layer"
    assert abs(w.pixel_size().um - 0.2306) < 1e-3
    _run(w, qtbot)
    cells = w.last_run.cells
    assert list(cells.label) == [1] and 0.3 < cells.order_parameter[0] < 1
