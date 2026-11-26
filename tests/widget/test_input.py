"""Input section: labels combo, analysed planes, channel axis, the Cellpose companion, and
the detected pixel size with its readouts."""

import numpy as np
import pytest
import tifffile

from napari_aft._widget import AFTWidget
from napari_aft._widget import input as input_section
from napari_aft._widget.input import sort_labels_layers

from .helpers import _add_sample, _aligned, _edges, _shown, _x


def test_labels_combo_prefers_newest_cp_masks(make_napari_viewer_proxy, no_companion):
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


def test_labels_plane_is_a_copy(make_napari_viewer_proxy, no_companion):
    v = make_napari_viewer_proxy()
    _add_sample(v)
    w = AFTWidget(v)
    assert not np.shares_memory(w.labels_plane(), v.layers["aft_gratings_quadrants"].data)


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


def test_current_slice_follows_layer_scale(make_napari_viewer_proxy, no_companion):
    """Layers with different z scales: each gives the plane displayed at the viewer's
    current z, not the slider index."""
    v = make_napari_viewer_proxy()
    planes = np.arange(8.0)[:, None, None] * np.ones((8, 32, 32))
    v.add_image(planes[:4], name="img", scale=(2, 1, 1))
    v.add_labels(planes.astype(int), name="lab")
    w = AFTWidget(v)
    w.channel_axis.value = -1
    v.dims.set_point(0, 4.0)
    image, _ch, labels = w.planes()
    assert image[0, 0] == 2 and labels[0, 0] == 4


@pytest.mark.parametrize("installed", [True, False])
def test_cellpose_companion_detection(make_napari_viewer_proxy, monkeypatch, qtbot, installed):
    calls = []
    monkeypatch.setattr(
        input_section,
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
    assert _aligned(lefts) and _aligned(rights), (lefts, rights)
    img, lab = w.image_combo.native, w.labels_combo.native
    assert _x(lab, w) + lab.width() == _x(img, w) + img.width()
    if installed:
        btn = w.cellpose_button
        assert btn is not None and w.rows["Input"][3][2] is btn and not btn.icon().isNull()
        # an icon button in front of the labels combo, sized like the preset buttons
        assert (
            _x(btn, w) == _x(img, w) < _x(btn, w) + btn.width() < _x(lab, w)
            and lab.width() < img.width()
        )
        assert btn.width() == w.import_button.width()
        monkeypatch.setattr(v.window, "add_plugin_dock_widget", lambda *a, **k: calls.append(a))
        w.cellpose_button.clicked.emit()
        assert calls == [("napari-cellposesam", "cellpose")]
    else:
        assert w.cellpose_button is None and w.rows["Input"][3][2] is None
        assert _x(lab, w) == _x(img, w) and lab.width() == img.width()  # no blank gap


def test_cellpose_companion_npe2(monkeypatch):
    """The real detector goes through npe2 only and never imports the plugin."""
    import sys

    import npe2

    class PM:
        def discover(self):
            pass

        def get_manifest(self, name):
            raise KeyError(name)

    monkeypatch.setattr(npe2.PluginManager, "instance", classmethod(lambda cls: PM()))
    assert input_section.cellpose_companion() is None
    assert "napari_cellposesam" not in sys.modules


def test_pixel_size_detected_and_readouts(make_napari_viewer_proxy, no_companion):
    """No pixel size: px only (no readouts, the fields fill their row). Layer scale + length
    units: µm readouts beside σ, erosion and window, followed while the layer is chosen."""
    v = make_napari_viewer_proxy()
    lyr = v.add_image(np.zeros((64, 64), np.float32), scale=(0.124, 0.124))
    v.add_labels(np.zeros((64, 64), int), name="cells")
    w = AFTWidget(v)
    assert not w.pixel_size().known
    assert not any(_shown(r) for r in w.readouts.values())
    assert not _shown(w.preset_info)
    assert not hasattr(w, "pixel_size_edit") and not hasattr(w, "length_info")
    lyr.units = ("µm", "µm")  # followed while the layer is chosen
    assert w.pixel_size().source == "layer"
    assert all(_shown(r) for r in w.readouts.values())
    assert w.readouts["window"].text() == "4.09 µm"  # 33 px
    assert w.readouts["sigma"].text() == "0 µm"
    w.erosion.value = 8
    assert w.readouts["erosion"].text() == "0.99 µm"
    lyr.scale = (1, 1)
    assert not w.pixel_size().known and not _shown(w.readouts["window"])


def test_pixel_size_from_the_opened_file(make_napari_viewer_proxy, no_companion, tmp_path):
    """An ImageJ TIFF opened with napari's reader: the pixel size of the file (bioio)."""
    f = tmp_path / "cal.tif"
    tifffile.imwrite(
        f,
        np.zeros((64, 64), np.uint16),
        imagej=True,
        resolution=(1 / 0.624, 1 / 0.624),
        metadata={"unit": "um"},
    )
    v = make_napari_viewer_proxy()
    v.open(str(f), plugin="napari")
    w = AFTWidget(v)
    s = w.pixel_size()
    assert s.um == pytest.approx(0.624) and s.source == "file metadata"
    assert w.readouts["window"].text() == "20.6 µm"  # 33 px
