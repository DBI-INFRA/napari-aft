import numpy as np
import pandas as pd
import pytest
import yaml
from qtpy.QtCore import QPoint
from qtpy.QtWidgets import QLabel, QScrollArea

from napari_aft import _widget
from napari_aft._sample_data import make_gratings_sample
from napari_aft._widget import AFTWidget, sort_labels_layers
from napari_aft.core import AFTParams, params_yaml


@pytest.fixture
def no_companion(monkeypatch):
    monkeypatch.setattr(_widget, "cellpose_companion", lambda: None)


def _add_sample(viewer):
    for data, kw, kind in make_gratings_sample():
        getattr(viewer, f"add_{kind}")(data, **kw)


def _run(widget, qtbot):
    w = widget.run()
    assert w is not None
    with qtbot.waitSignal(w.finished, timeout=60000):
        pass
    assert widget.last_run is not None, widget.status.text()


FIB = params_yaml.ParamSet(
    "Fibroblast actin", AFTParams(49, 0.5, 2, 0, 0, 2.0, 8.0), n_null=20
)
# version-1 preset structure ({px, um} lengths), as the project's provisional fibroblast preset
V1 = {
    "napari_aft_params": 1,
    "name": "Fibroblast actin, 6 µm window (provisional)",
    "pixel_size_um": 0.12353,
    "preprocessing": {
        "blur_sigma": {"px": 2.0, "um": 0.24706},
        "erosion": {"px": 8.0, "um": 0.98824},
        "exclude_border": False,
    },
    "aft": {
        "window_size": {"px": 49, "um": 6.05297},
        "overlap": 0.5,
        "neighbourhood_radius": 2,
        "intensity_threshold": 0.0,
        "eccentricity_threshold": 0.0,
        "null_permutations": 20,
    },
}


def test_defaults_empty_viewer(make_napari_viewer_proxy, no_companion):
    v = make_napari_viewer_proxy()
    w = AFTWidget(v)
    assert w.preset.value == "Reference AFT" and list(w.presets) == [
        "Reference AFT"
    ]
    p = w.params()
    assert (
        p.window_size,
        p.overlap,
        p.neighbourhood_radius,
        p.intensity_thresh,
        p.eccentricity_thresh,
        p.blur_sigma,
        p.erosion_px,
    ) == (33, 0.5, 2, 0, 0, 0, 0)
    assert w.image_layer is None and w.labels_layer is None
    assert not hasattr(w, "px_size") and isinstance(w.erosion.value, int)
    assert w.run() is None and "image" in w.status.text()
    assert w.cellpose_button is None


def _x(wd, ref):
    return wd.mapTo(ref, QPoint(0, 0)).x()


def _edges(w) -> tuple[set, set]:
    """Left edges of the visible field cells (leading buttons included) and right edges of the fields."""
    lefts, rights = set(), set()
    for rows in w.rows.values():
        for _lab, field, lead in rows:
            if field.isVisible():
                lefts.add(_x(lead if lead is not None else field, w))
                rights.add(_x(field, w) + field.width())
    return lefts, rights


def test_layout_aligned_grid_and_scroll(
    make_napari_viewer_proxy, no_companion, qtbot
):
    """One 2-column grid row per control (label | field); every field (combo, spin box, checkbox)
    shares one left and one right edge across all sections; the preset import / export icon
    buttons sit in front of the preset combo; no info rows; the content scrolls vertically."""
    v = make_napari_viewer_proxy()
    v.add_image(np.zeros((64, 64), np.float32))
    w = AFTWidget(v)
    qtbot.addWidget(w)
    w.resize(380, 600)
    w.show()
    qtbot.waitExposed(w)
    assert list(w.grids) == ["Input", "Preprocessing", "AFT", "Run"]
    assert {g.columnCount() for g in w.grids.values()} == {2}
    assert [r[0].text() for r in w.rows["AFT"]] == [
        "Preset",
        "Window size (px)",
        "Overlap",
        "Neighbourhood radius",
        "Intensity threshold",
        "Eccentricity threshold",
        "Null permutations",
    ]
    assert [r[0].text() for r in w.rows["Input"]] == [
        "Image",
        "Channel axis",
        "Channel",
        "Labels",
    ]
    assert not any(
        isinstance(r[1], QLabel) for rows in w.rows.values() for r in rows
    )
    lefts, rights = _edges(w)
    assert len(lefts) == 1 and len(rights) == 1, (lefts, rights)
    preset, imp, exp = w.preset.native, w.import_button, w.export_preset_button
    assert w.rows["AFT"][0][2] is not None and all(
        r[2] is None for r in w.rows["AFT"][1:]
    )
    assert _x(imp, w) == min(lefts) and _x(imp, w) < _x(exp, w) < _x(preset, w)
    assert (
        _x(exp, w) + exp.width() < _x(preset, w)
        and imp.width() == exp.width() <= 32
    )
    assert _x(w.window_size.native, w) == min(
        lefts
    )  # spin boxes stretch to the shared right edge
    assert (
        w.window_size.native.width()
        == w.image_combo.native.width()
        > preset.width()
    )
    sa = w.findChild(QScrollArea)
    assert sa is w.scroll_area and sa.widgetResizable()
    assert sa.verticalScrollBar().maximum() > 0  # 600 px tall: content scrolls
    assert w.table.columnCount() == 4
    assert [w.table.horizontalHeaderItem(j).text() for j in range(4)] == [
        "Cell",
        "OP",
        "OP excess",
        "Windows",
    ]


def test_params_and_warnings(make_napari_viewer_proxy, no_companion):
    v = make_napari_viewer_proxy()
    w = AFTWidget(v)
    v.add_image(np.zeros((64, 64), np.float32))
    w.window_size.value = 48  # even -> odd
    assert w.window_size.value == 49 and w.preset.value == "Custom"
    w.erosion.value = 8
    w.sigma.value = 1.5
    assert w.params().erosion_px == 8.0 and w.params().blur_sigma == 1.5
    assert not any(w.warnings.values())
    w.ethr.value = 0.4
    w.nrad.value = 1
    assert w.warnings["eccentricity"] and w.warnings["radius"]
    assert "⚠" in w.ethr.tooltip and "e6a000" in w.ethr.native.styleSheet()
    w.ethr.value = 0.2
    assert not w.warnings["eccentricity"] and "⚠" not in w.ethr.tooltip
    w.apply_preset("Reference AFT")
    assert w.params().is_reference and w.window_size.value == 33


def test_preset_import_export(
    make_napari_viewer_proxy, no_companion, tmp_path
):
    v = make_napari_viewer_proxy()
    v.add_image(
        np.zeros((64, 64), np.float32), scale=(0.624, 0.624)
    )  # display scale is ignored
    w = AFTWidget(v)
    f = params_yaml.save(
        tmp_path / "fib.yaml", FIB, provenance={"image": "ignored"}
    )
    name = w.import_preset(str(f))
    assert (
        name == "Fibroblast actin"
        and name in w.preset.choices
        and w.preset.value == name
    )
    assert (w.window_size.value, w.sigma.value, w.erosion.value) == (
        49,
        2.0,
        8,
    )
    out = w.export_preset(str(tmp_path / "mine.yaml"))
    d = yaml.safe_load(out.read_text())
    assert (
        d["name"] == "Fibroblast actin"
        and d["aft"]["window_size"] == 49
        and d["preprocessing"]["erosion"] == 8
    )
    assert (
        "pixel_size_um" not in d
        and d["napari_aft_params"] == params_yaml.SCHEMA_VERSION
    )


def test_preset_import_version1(
    make_napari_viewer_proxy, no_companion, tmp_path
):
    """Old {px, um} presets import through the widget with their px values (µm ignored)."""
    v = make_napari_viewer_proxy()
    v.add_image(np.zeros((64, 64), np.float32), scale=(0.624, 0.624))
    w = AFTWidget(v)
    f = tmp_path / "fibroblast_actin_provisional.yaml"
    f.write_text(yaml.safe_dump(V1, sort_keys=False, allow_unicode=True))
    name = w.import_preset(str(f))
    assert (
        name == V1["name"]
        and w.preset.value == name
        and "Imported" in w.status.text()
    )
    assert (
        w.window_size.value,
        w.sigma.value,
        w.erosion.value,
        w.n_null.value,
    ) == (49, 2.0, 8, 20)
    frac = {
        **V1,
        "name": "frac",
        "preprocessing": {"erosion": {"px": 1.584, "um": 0.99}},
    }
    f.write_text(yaml.safe_dump(frac))
    w.import_preset(str(f))
    assert w.erosion.value == 2 and w.sigma.value == 0  # erosion: whole px


def test_labels_combo_prefers_newest_cp_masks(
    make_napari_viewer_proxy, no_companion
):
    v = make_napari_viewer_proxy()
    v.add_image(np.zeros((32, 32)), name="img")
    w = AFTWidget(v)
    v.add_labels(np.zeros((32, 32), int), name="other")
    v.add_labels(np.zeros((32, 32), int), name="img_cp_masks_000")
    v.add_labels(np.zeros((32, 32), int), name="img_cp_outlines_001")
    v.add_labels(np.zeros((32, 32), int), name="img_cp_masks_001")
    names = [lyr.name for lyr in sort_labels_layers(v.layers)]
    assert names == ["img_cp_masks_001", "img_cp_masks_000", "other"]
    assert w.labels_layer.name == "img_cp_masks_001"
    assert "img_cp_outlines_001" not in [
        c if isinstance(c, str) else getattr(c, "name", c)
        for c in w.labels_combo.choices
        if c is not None
    ]


def test_run_sample_layers_table_export(
    make_napari_viewer_proxy, no_companion, qtbot, tmp_path
):
    v = make_napari_viewer_proxy()
    _add_sample(v)
    w = AFTWidget(v)
    assert (
        w.image_layer.name == "aft_gratings"
        and w.labels_layer.name == "aft_gratings_quadrants"
    )
    w.erosion.value = 16
    _run(w, qtbot)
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
    d = w.last_run.cells.set_index("label")
    assert (
        d.loc[1, "order_parameter"] > 0.99
        and d.loc[4, "order_parameter"] < 0.3
    )
    assert w.table.rowCount() == 4 and w.table.columnCount() == 4
    assert (
        w.table.item(0, 0).text() == "1"
        and w.table.item(0, 1).text() == "1.000"
    )
    w._on_table_click(1)
    cam = getattr(v, "scene", v).camera
    cy, cx = w.last_run.cells.loc[1, ["centroid_y_px", "centroid_x_px"]]
    assert np.allclose(cam.center[-2:], (cy, cx), atol=1.0)
    paths = w.export(str(tmp_path))
    cells = pd.read_csv(paths["cells"])
    assert (
        list(cells.columns[:3]) == ["file", "channel", "label"]
        and cells.columns[-1] == "erosion_px"
    )
    assert "area_px" in cells and not {"px_um", "area_um2"} & set(
        cells.columns
    )
    assert len(pd.read_csv(paths["windows"])) == len(w.last_run.windows)
    assert paths["params"].name == "aft_gratings_AFT_params.yaml"
    rec = yaml.safe_load(paths["params"].read_text())
    assert (
        rec["aft"]["window_size"] == 33
        and rec["preprocessing"]["erosion"] == 16
    )
    assert (
        rec["provenance"]["labels"] == "aft_gratings_quadrants"
        and rec["provenance"]["napari_aft_version"]
    )
    assert (
        params_yaml.load(paths["params"]).params == w.last_run.params
    )  # re-importable


def test_run_whole_field_and_rerun_replaces(
    make_napari_viewer_proxy, no_companion, qtbot
):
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
    np.testing.assert_allclose(
        v.layers["aft_gratings_AFT_vectors"].scale, [2, 2]
    )
    np.testing.assert_allclose(lo.scale, [2 * p.step] * 2)
    np.testing.assert_allclose(lo.translate, np.array([5, 7]) + 2 * p.radius)
    n = len(v.layers)
    _run(w, qtbot)
    assert len(v.layers) == n


def test_labels_plane_is_a_copy(make_napari_viewer_proxy, no_companion):
    v = make_napari_viewer_proxy()
    _add_sample(v)
    w = AFTWidget(v)
    assert not np.shares_memory(
        w.labels_plane(), v.layers["aft_gratings_quadrants"].data
    )


def test_rerun_keeps_user_layer_of_same_name(
    make_napari_viewer_proxy, no_companion, qtbot
):
    v = make_napari_viewer_proxy()
    _add_sample(v)
    user = v.add_image(
        np.zeros((8, 8), np.float32), name="aft_gratings_AFT_local_order"
    )
    w = AFTWidget(v)
    w.image_combo.value = v.layers["aft_gratings"]
    w.labels_combo.value = None
    _run(w, qtbot)
    assert user in v.layers and "napari_aft" not in user.metadata
    assert w.output_layers["local_order"] != user


def test_combo_long_name_tooltip_and_popup(
    make_napari_viewer_proxy, no_companion, qtbot
):
    """Long layer names: the combo fills its field cell (dock not widened), its tooltip
    shows the full name (plus any explanation) and the popup fits the longest item."""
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
    assert w.width() <= 360 and cb.toolTip() == long
    assert w.labels_combo.native.toolTip().startswith(
        long + "_cp_masks_000\n\nOptional cell labels"
    )
    assert (
        cb.view().minimumWidth()
        > cb.fontMetrics().horizontalAdvance(long)
        > cb.width()
    )
    lw, pw = w.labels_combo.native.width(), w.preset.native.width()
    assert (
        cb.width() == lw > pw > _widget.FIELD_MIN_W
    )  # preset shares its cell with 2 icon buttons
    assert cb.width() >= 180  # 360 px dock: room for ~25 characters
    w.image_combo.value = v.layers["short"]
    assert cb.toolTip() == "short"
    v.layers[long].name = "renamed"
    w.image_combo.value = v.layers["renamed"]
    assert cb.toolTip() == "renamed"
    assert w.preset.tooltip.startswith("Reference AFT\n\n")
    w.nrad.value = 3
    assert w.preset.tooltip.startswith("Custom\n\n")
    cb.grab()  # elided paint path runs


def test_vector_colour_live_and_new_runs(
    make_napari_viewer_proxy, no_companion, qtbot
):
    from napari_aft._layers import NAN_RGBA

    v = make_napari_viewer_proxy()
    _add_sample(v)
    w = AFTWidget(v)
    _run(w, qtbot)
    vec = v.layers["aft_gratings_AFT_vectors"]
    assert (
        vec.metadata["vector_colour"] == "orientation"
        and vec.edge_color_mode == "colormap"
    )
    before = vec.edge_color.copy()
    lo = vec.features["local_order"].to_numpy()
    nan = ~np.isfinite(lo)
    assert nan.any() and (~nan).any()
    redraws = []
    vec.events.edge_color.connect(
        lambda e: redraws.append(vec.edge_color.copy())
    )
    w.vector_colour.value = "local order"  # live update, no re-run
    np.testing.assert_allclose(
        redraws[-1], vec.edge_color
    )  # last redraw sees the final colours
    assert vec.metadata["vector_colour"] == "local order"
    assert not np.allclose(vec.edge_color, before)
    np.testing.assert_allclose(
        vec.edge_color[nan], np.tile(NAN_RGBA, (nan.sum(), 1))
    )
    from napari.utils.colormaps import ensure_colormap

    np.testing.assert_allclose(
        vec.edge_color[~nan],
        ensure_colormap("viridis").map(np.clip(lo[~nan], 0, 1)),
        atol=1e-6,
    )
    w.vector_colour.value = "orientation"
    np.testing.assert_allclose(vec.edge_color, before, atol=1e-6)
    vec.edge_color_mode = "cycle"  # user fiddled with the layer controls
    w.vector_colour.value = "local order"
    np.testing.assert_allclose(
        vec.edge_color[nan], np.tile(NAN_RGBA, (nan.sum(), 1))
    )
    _run(w, qtbot)  # new layers honour the setting
    vec = v.layers["aft_gratings_AFT_vectors"]
    assert vec.metadata["vector_colour"] == "local order"
    nan = ~np.isfinite(vec.features["local_order"].to_numpy())
    np.testing.assert_allclose(
        vec.edge_color[nan], np.tile(NAN_RGBA, (nan.sum(), 1))
    )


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
    assert w.last_run is None and w._worker is None


def test_channel_axis_selection(make_napari_viewer_proxy, no_companion, qtbot):
    v = make_napari_viewer_proxy()
    from napari_aft._sample_data import make_sample

    im, _ = make_sample(256)
    stack = np.stack([np.zeros_like(im), im])
    v.add_image(stack, name="stack")
    w = AFTWidget(v)
    assert w._channel_axis_value() == 0 and w._channel_active()
    w.channel.value = 1
    plane, ch = w.image_plane()
    np.testing.assert_array_equal(plane, im)
    assert ch == 2


@pytest.mark.parametrize("installed", [True, False])
def test_cellpose_companion_detection(
    make_napari_viewer_proxy, monkeypatch, qtbot, installed
):
    calls = []
    monkeypatch.setattr(
        _widget,
        "cellpose_companion",
        lambda: ("napari-cellposesam", "cellpose") if installed else None,
    )
    v = make_napari_viewer_proxy()
    w = AFTWidget(v)
    qtbot.addWidget(w)
    w.resize(360, 600)
    w.show()
    qtbot.waitExposed(w)
    lefts, rights = _edges(w)
    assert len(lefts) == 1 and len(rights) == 1, (lefts, rights)
    img, lab = w.image_combo.native, w.labels_combo.native
    assert _x(lab, w) + lab.width() == _x(img, w) + img.width()
    if installed:
        btn = w.cellpose_button
        assert (
            btn is not None
            and w.rows["Input"][3][2] is btn
            and not btn.icon().isNull()
        )
        # an icon button in front of the labels combo, sized like the preset buttons
        assert (
            _x(btn, w) == _x(img, w) < _x(btn, w) + btn.width() < _x(lab, w)
            and lab.width() < img.width()
        )
        assert btn.width() == w.import_button.width()
        monkeypatch.setattr(
            v.window, "add_plugin_dock_widget", lambda *a, **k: calls.append(a)
        )
        w.cellpose_button.clicked.emit()
        assert calls == [("napari-cellposesam", "cellpose")]
    else:
        assert w.cellpose_button is None and w.rows["Input"][3][2] is None
        assert (
            _x(lab, w) == _x(img, w) and lab.width() == img.width()
        )  # no blank gap


def test_cellpose_companion_npe2(monkeypatch):
    """The real detector goes through npe2 only and never imports the plugin."""
    import sys

    import npe2

    class PM:
        def discover(self):
            pass

        def get_manifest(self, name):
            raise KeyError(name)

    monkeypatch.setattr(
        npe2.PluginManager, "instance", classmethod(lambda cls: PM())
    )
    assert _widget.cellpose_companion() is None
    assert "napari_cellposesam" not in sys.modules
