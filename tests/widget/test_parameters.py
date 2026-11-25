"""Preprocessing and the AFT tab's parameters: values and warnings, entry, the label-only
rows, presets (px, version 1, µm)."""

import numpy as np
import pandas as pd
import pytest
import yaml

from napari_aft._widget import AFTWidget
from napari_aft._widget import parameters as parameters_section
from napari_aft.core import AFTParams, params_yaml
from napari_aft.core.export import UM_CELL_COLS

from .helpers import _add_sample, _run, _shown


def _pixel_size(layer, um: float | None):
    """Give the image layer a pixel size (scale in µm), or none."""
    if um is None:
        layer.scale = (1, 1)
    else:
        layer.scale = (um, um)
        layer.units = ("µm", "µm")


FIB = params_yaml.ParamSet(
    "Fibroblast actin", AFTParams(49, 0.5, 2, 0, 0, 2.0, 8.0), n_null=20
)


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
    w.apply_preset("Default")
    assert w.params().is_standard and w.window_size.value == 33


def test_typed_values_apply_when_entry_is_finished(
    make_napari_viewer_proxy, no_companion, qtbot
):
    """Typing does not change values (no even → odd while typing); Enter applies them."""
    from qtpy.QtCore import Qt

    v = make_napari_viewer_proxy()
    w = AFTWidget(v)
    qtbot.addWidget(w)
    sb = w.window_size.native
    assert not any(x.native.keyboardTracking() for x in w._numbers)
    sb.lineEdit().selectAll()
    qtbot.keyClicks(sb, "48")
    assert w.window_size.value == 33 and sb.lineEdit().text() == "48"
    qtbot.keyClick(sb, Qt.Key.Key_Return)
    assert w.window_size.value == 49 and w.preset.value == "Custom"


def test_label_rows_only_with_labels(make_napari_viewer_proxy, no_companion):
    """Label erosion and Exclude border cells are shown only with a labels layer."""
    v = make_napari_viewer_proxy()
    v.add_image(np.zeros((64, 64), np.float32))
    w = AFTWidget(v)
    rows = {r[1]: r[0] for r in w.rows["Preprocessing"]}
    erosion = rows[w.erosion.native]
    border = rows[w.exclude_border.native]
    assert erosion.isHidden() and border.isHidden()
    v.add_labels(np.zeros((64, 64), int), name="cells")
    assert w.labels_layer is not None
    assert not erosion.isHidden() and not border.isHidden()
    w.labels_combo.value = None
    assert erosion.isHidden() and not w.erosion.native.isVisibleTo(w)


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
    assert name == V1["name"] and w.preset.value == name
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


UM_PRESET = params_yaml.ParamSet(
    "Fibroblast µm",
    AFTParams(),
    n_null=3,
    lengths_um={"window_size": 6.05, "blur_sigma": 0.25, "erosion": 1.0},
)


def test_um_preset_converted_per_pixel_size(
    make_napari_viewer_proxy, no_companion, qtbot, tmp_path
):
    v = make_napari_viewer_proxy()
    _add_sample(v)
    w = AFTWidget(v)
    f = params_yaml.save(tmp_path / "um.yaml", UM_PRESET)
    # no pixel size: imported, not applied
    name = w.import_preset(str(f))
    assert name == "Fibroblast µm" and w.preset.value == "Custom"
    assert "the image has no pixel size" in w.status.text()
    assert w.window_size.value == 33 and w.um_lengths() is None
    image = v.layers["aft_gratings"]
    _pixel_size(image, 0.124)
    w.preset.value = name
    assert (w.window_size.value, w.sigma.value, w.erosion.value) == (
        49,
        2.02,
        8,
    )
    assert not _shown(w.preset_info) and w.paramset().is_um
    # another pixel size: converted again, the preset stays selected
    _pixel_size(image, 0.624)
    assert (w.window_size.value, w.sigma.value, w.erosion.value) == (9, 0.4, 2)
    assert w.preset.value == name
    # no pixel size: the last px values are kept, with a warning
    _pixel_size(image, None)
    assert w.window_size.value == 9 and "not converted" in w.preset_info.text()
    assert _shown(w.preset_info) and not w.paramset().is_um
    _pixel_size(image, 0.124)
    assert w.window_size.value == 49 and not _shown(w.preset_info)
    # run + export: px analysis, µm columns, the µm preset in the params file
    _run(w, qtbot)
    md = v.layers["aft_gratings_AFT_vectors"].metadata["napari_aft"]
    assert md["pixel_size"]["um_per_px"] == 0.124
    assert md["pixel_size"]["source"] == "layer"
    assert md["params_px"]["window_size"] == 49
    assert md["preset_lengths_um"]["window_size"] == 6.05
    paths = w.export(str(tmp_path / "out"))
    cells = pd.read_csv(paths["cells"])
    assert list(cells.columns[-len(UM_CELL_COLS) :]) == UM_CELL_COLS
    assert cells.window_size_um.iloc[0] == pytest.approx(49 * 0.124)
    assert "x_um" in pd.read_csv(paths["windows"])
    y = yaml.safe_load(paths["params"].read_text())
    assert y["length_unit"] == "um" and y["aft"]["window_size"] == 6.05
    assert y["provenance"]["pixel_size"]["um_per_px"] == 0.124
    # editing a length: px from now on (Custom)
    w.window_size.value = 51
    assert w.preset.value == "Custom" and w.um_lengths() is None
    assert not _shown(w.preset_info)
    _pixel_size(image, 0.624)
    assert w.window_size.value == 51
    out = w.export_preset(str(tmp_path / "mine_um.yaml"), units="um")
    d = yaml.safe_load(out.read_text())
    assert d["napari_aft_params"] == 3 and d["aft"][
        "window_size"
    ] == pytest.approx(51 * 0.624)
    out = w.export_preset(str(tmp_path / "mine_px.yaml"))
    assert yaml.safe_load(out.read_text())["aft"]["window_size"] == 51
    _pixel_size(image, None)
    assert w.export_preset(str(tmp_path / "x.yaml"), units="um") is None
    assert "Export in µm: the image has no pixel size" in w.status.text()


def test_export_preset_dialog_offers_um(
    make_napari_viewer_proxy, no_companion, tmp_path, monkeypatch
):
    seen = []

    class FakeDialog:
        @staticmethod
        def getSaveFileName(parent, title, start, filters, selected):
            seen.append((filters.split(";;"), selected))
            return str(tmp_path / f"p{len(seen)}.yaml"), filters.split(";;")[
                -1
            ]

    monkeypatch.setattr(parameters_section, "QFileDialog", FakeDialog)
    v = make_napari_viewer_proxy()
    image = v.add_image(np.zeros((64, 64), np.float32))
    w = AFTWidget(v)
    out = w.export_preset()  # no pixel size: px only
    assert seen[-1] == (
        [parameters_section.PRESET_FILTERS["px"]],
        parameters_section.PRESET_FILTERS["px"],
    )
    assert yaml.safe_load(out.read_text())["napari_aft_params"] == 2
    _pixel_size(image, 0.2)
    out = w.export_preset()  # the µm filter is chosen
    assert seen[-1][0] == list(parameters_section.PRESET_FILTERS.values())
    d = yaml.safe_load(out.read_text())
    assert d["length_unit"] == "um" and d["aft"]["window_size"] == 6.6


def test_preset_out_of_range_not_applied(
    make_napari_viewer_proxy, no_companion, tmp_path
):
    """A preset with a value outside a control's range sets nothing and is not added."""
    v = make_napari_viewer_proxy()
    v.add_image(np.zeros((64, 64), np.float32))
    w = AFTWidget(v)
    before = (w.params(), w.n_null.value, w.preset.choices)
    f = params_yaml.save(
        tmp_path / "bad.yaml", params_yaml.ParamSet("Bad", FIB.params, 5000)
    )
    assert w.import_preset(str(f)) is None
    assert (w.params(), w.n_null.value, w.preset.choices) == before
    assert w.preset.value == "Default" and "Bad" not in w.preset.choices
    assert "null permutations 5000 is outside" in w.status.text()
