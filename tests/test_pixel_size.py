"""Pixel size: detection from layer scale + units, reader metadata and files (bioio; synthetic
ImageJ / OME-TIFF / PNG files in ``tmp_path``), manual precedence, and the µm -> px rules."""

from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from skimage.io import imsave

from napari_aft.core import pixel_size as px
from napari_aft.core.aft import AFTParams
from napari_aft.core.reading import open_image, pixel_size_of


def L(scale=(1, 1), units=None, metadata=None, path=None):
    """Duck-typed layer: scale, units, metadata and source.path."""
    return SimpleNamespace(
        scale=scale,
        units=units,
        metadata=metadata or {},
        source=SimpleNamespace(path=path),
    )


def _imagej(path, um, unit="um", data=None):
    data = np.zeros((16, 20), np.uint16) if data is None else data
    tifffile.imwrite(
        path,
        data,
        imagej=True,
        resolution=(1 / um, 1 / um),
        metadata={"unit": unit},
    )
    return path


def _ome(path, um, unit="µm"):
    tifffile.imwrite(
        path,
        np.zeros((16, 20), np.uint16),
        ome=True,
        metadata={
            "axes": "YX",
            "PhysicalSizeX": um,
            "PhysicalSizeY": um,
            "PhysicalSizeXUnit": unit,
            "PhysicalSizeYUnit": unit,
        },
    )
    return path


# -- layer ------------------------------------------------------------------------------------
def test_layer_scale_and_length_units():
    s = px.from_layer(L((1, 0.124, 0.124), ("um", "um", "um")))
    assert s.um == pytest.approx(0.124) and s.source == px.LAYER
    assert px.from_layer(L((124, 124), "nm")).um == pytest.approx(0.124)
    assert px.from_layer(L((2e-7, 2e-7), ("meter",) * 2)).um == pytest.approx(
        0.2
    )
    aniso = px.from_layer(L((0.2, 0.1), ("µm", "µm")))
    assert aniso.um == pytest.approx(0.15) and "anisotropic" in aniso.detail


def test_layer_without_length_units_is_not_a_pixel_size():
    # napari's default unit is "pixel"; a scale without a length unit is not µm
    s = px.from_layer(L((0.624, 0.624), ("pixel", "pixel")))
    assert not s.known and s.source == px.NONE and "no length unit" in s.detail
    assert px.from_layer(L((1, 1), ("µm", "µm"))) == px.NO_PIXEL_SIZE
    assert px.from_layer(L()) == px.NO_PIXEL_SIZE
    assert px.from_layer(L((0.5, 0.5))).detail  # no units attribute value


def test_napari_layer():
    from napari.layers import Image

    lyr = Image(np.zeros((8, 8)), scale=(0.124, 0.124), units="µm")
    s = px.from_layer(lyr)
    assert s.um == pytest.approx(0.124) and s.source == px.LAYER
    assert s.describe() == "0.124 µm/px (layer: scale in micrometer)"
    assert not px.from_layer(Image(np.zeros((8, 8)))).known
    assert not px.from_layer(Image(np.zeros((8, 8)), scale=(0.5, 0.5))).known


def test_layer_metadata_reader_and_source_file(tmp_path):
    f = _ome(tmp_path / "a.ome.tif", 0.624)
    s = px.from_layer(L(metadata={"bioimage": open_image(f)}))
    assert s.um == pytest.approx(0.624) and s.source == px.FILE
    assert "layer metadata 'bioimage'" in s.detail
    s = px.from_layer(L(path=str(f)))  # the file the layer was opened from
    assert s.um == pytest.approx(0.624) and s.detail == "a.ome.tif"
    # layer units come first
    s = px.from_layer(L((0.2, 0.2), ("µm", "µm"), path=str(f)))
    assert s.um == pytest.approx(0.2) and s.source == px.LAYER
    s = px.from_layer(L(path=str(tmp_path / "gone.tif")))
    assert not s.known and "gone.tif" in s.detail


# -- files (bioio) ----------------------------------------------------------------------------
def test_file_metadata_imagej_ome_and_uncalibrated(tmp_path):
    cases = {
        _imagej(tmp_path / "ij.tif", 0.124): 0.124,
        _imagej(tmp_path / "ij_nm.tif", 124.0, "nm"): 0.124,
        _imagej(tmp_path / "ij_micron.tif", 0.624, "micron"): 0.624,
        _ome(tmp_path / "ome.ome.tif", 0.624): 0.624,
        _ome(tmp_path / "ome_nm.tif", 124.0, "nm"): 0.124,
    }
    for f, um in cases.items():
        s = px.from_file(f)
        assert s.um == pytest.approx(um), f.name
        assert s.source == px.FILE and s.detail == f.name
        assert pixel_size_of(open_image(f)).um == pytest.approx(um)
    # uncalibrated: plain TIFF (bioio-tifffile reports its default resolution as µm),
    # 72 dpi, centimetre tags without ImageJ metadata, ImageJ without a unit, PNG
    tifffile.imwrite(tmp_path / "plain.tif", np.zeros((8, 8), np.uint8))
    tifffile.imwrite(
        tmp_path / "dpi.tif",
        np.zeros((8, 8), np.uint8),
        resolution=(72, 72),
        resolutionunit="INCH",
    )
    tifffile.imwrite(
        tmp_path / "cm.tif",
        np.zeros((8, 8), np.uint8),
        resolution=(2e4, 2e4),
        resolutionunit="CENTIMETER",
    )
    tifffile.imwrite(
        tmp_path / "ij_px.tif", np.zeros((8, 8), np.uint8), imagej=True
    )
    imsave(
        tmp_path / "a.png", np.zeros((8, 8), np.uint8), check_contrast=False
    )
    for name in ("plain.tif", "dpi.tif", "cm.tif", "ij_px.tif", "a.png"):
        s = px.from_file(tmp_path / name)
        assert not s.known and s.detail == f"{name} has no pixel size", name
        assert pixel_size_of(open_image(tmp_path / name)) == px.NO_PIXEL_SIZE
    (tmp_path / "x.xyz").write_text("x")
    assert "does not support" in px.from_file(tmp_path / "x.xyz").detail


def test_manual_precedence(tmp_path):
    f = _imagej(tmp_path / "ij.tif", 0.124)
    detected = px.from_file(f)
    s = px.resolve(0.2, detected)
    assert (s.um, s.source) == (0.2, px.MANUAL)
    assert s.describe() == "0.2 µm/px (manual)"
    assert px.resolve(None, detected) == detected
    assert pixel_size_of(open_image(f), 0.5) == px.manual(0.5)
    assert px.NO_PIXEL_SIZE.describe() == "none: lengths in px only"
    assert px.NO_PIXEL_SIZE.record()["source"] == "none"


# -- µm -> px ---------------------------------------------------------------------------------
def test_um_to_px_rules():
    # the same µm window gives different px at the project's two pixel sizes
    assert px.window_px(6.05, 0.124) == 49  # 48.8 -> nearest odd
    assert px.window_px(6.05, 0.624) == 9  # 9.7 -> nearest odd
    assert [px.window_px(x, 1.0) for x in (47.0, 48.0, 48.99, 50.0)] == [
        47,
        49,
        49,
        51,
    ]
    assert px.window_px(1.0, 0.624) == px.MIN_WINDOW  # 1.6 px -> at least 5
    assert (
        px.window_px(1.0, 1.0, minimum=6) == 7
    )  # an even minimum is made odd
    assert px.erosion_px(1.0, 0.124) == 8 and px.erosion_px(1.0, 0.624) == 2
    assert px.erosion_px(2.5, 1.0) == 3 and px.erosion_px(0.0, 0.3) == 0
    assert px.sigma_px(0.25, 0.124) == 2.02 and px.sigma_px(0.25, 0.624) == 0.4
    um = px.lengths_um(
        AFTParams(49, 0.5, 2, blur_sigma=2.0, erosion_px=8.0), 0.1
    )
    assert um["window_size_um"] == pytest.approx(4.9)
    assert um["step_um"] == pytest.approx(2.4)
    assert um["neighbourhood_extent_um"] == pytest.approx(5 * 2.4)
    assert um["erosion_um"] == pytest.approx(0.8)
    assert [px.fmt_um(v) for v in (0.248, 6.076, 17.856, 152.4)] == [
        "0.25 µm",
        "6.08 µm",
        "17.9 µm",
        "152 µm",
    ]


def test_preview_scale_labels_in_um():
    from napari_aft._layers import scale_shapes
    from napari_aft._sample_data import make_sample
    from napari_aft.core.run import run_crop

    prev = run_crop(make_sample(192)[0], None, AFTParams(33), (0, 128, 0, 128))
    assert scale_shapes(prev)[1] == [
        "window 33 px",
        "neighbourhood 5×5 windows (97 px)",
    ]
    assert scale_shapes(prev, 0.124)[1] == [
        "window 33 px = 4.09 µm",
        "neighbourhood 5×5 windows (97 px = 12 µm)",
    ]
