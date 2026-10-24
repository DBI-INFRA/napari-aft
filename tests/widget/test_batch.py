"""Batch tab: pairing preview (images without a mask analysed as a whole field), run,
results table, open folder / in viewer (and the identity with Run + Export), the files'
pixel size, cancel."""

from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml

from napari_aft._widget import AFTWidget
from napari_aft._widget import batch as batch_section

from .helpers import _run


def _batch_folder(folder: Path) -> Path:
    """Two-channel image + labels mask (mask_<name>), an image without a mask, an unused
    mask, a Cellpose side output and an unreadable file."""
    from napari_aft._sample_data import make_sample

    im, lab = make_sample(192)
    folder.mkdir()
    tifffile.imwrite(  # channels named in OME metadata (bioio reads C)
        folder / "two.tif",
        np.stack([np.zeros_like(im), im]),
        ome=True,
        metadata={"axes": "CYX"},
    )
    tifffile.imwrite(folder / "mask_two.tif", lab)
    tifffile.imwrite(folder / "lone.tif", im)
    tifffile.imwrite(folder / "mask_orphan.tif", lab)
    tifffile.imwrite(folder / "two_cp_outlines_000.tif", lab)
    (folder / "broken.tif").write_bytes(b"not a tiff")
    tifffile.imwrite(folder / "mask_broken.tif", lab)
    return folder


def _batch_rows(w) -> list[tuple]:
    t = w.batch_table
    return [
        tuple(t.item(i, j).text() for j in range(3))
        for i in range(t.rowCount())
    ]


def _run_batch(w, qtbot):
    worker = w.run_batch()
    assert worker is not None, w.batch_status.text()
    with qtbot.waitSignal(worker.finished, timeout=60000):
        pass
    assert w.last_batch is not None, w.batch_status.text()


def test_batch_pairing_preview(
    make_napari_viewer_proxy, no_companion, tmp_path, monkeypatch
):
    v = make_napari_viewer_proxy()
    w = AFTWidget(v)
    assert w.batch_info.text() == "Choose an image folder."
    assert not w.batch_button.enabled and w.run_batch() is None
    assert "Error" in w.batch_status.text()
    assert not hasattr(w, "batch_rule_note")
    assert not hasattr(w, "batch_mask_type")
    d = _batch_folder(tmp_path / "in")
    chosen = iter([str(d), ""])

    class FakeDialog:
        @staticmethod
        def getExistingDirectory(parent, title, start):
            return next(chosen)

    monkeypatch.setattr(batch_section, "QFileDialog", FakeDialog)
    w.batch_dir_button.click()
    assert w.batch_dir.value == str(d)
    w.batch_out_button.click()  # dialog cancelled: unchanged
    assert w.batch_out.value == ""
    assert _batch_rows(w) == [
        ("broken.tif", "mask_broken.tif", ""),
        ("lone.tif", "none: whole field", ""),
        ("two.tif", "mask_two.tif", ""),
        ("", "mask_orphan.tif", "unused: no image of that name"),
        ("two_cp_outlines_000.tif", "", "ignored: Cellpose side output"),
    ]
    assert w.batch_info.text().startswith("3 images: 3 to analyse")
    assert w.batch_button.enabled
    assert w.batch_out.native.placeholderText() == str(d / "output")
    w.batch_rule.value = "none"
    assert [r[1] for r in _batch_rows(w)[:3]] == ["none: whole field"] * 3
    w.batch_rule.value = "same"
    assert "separate mask folder" in w.batch_info.text()
    assert w.batch_table.rowCount() == 0 and not w.batch_button.enabled
    w.batch_rule.value = "auto"
    w.batch_dir.value = str(tmp_path / "missing")
    assert w.batch_info.text().startswith("Error: not a folder")
    w.batch_dir.value = str(d)
    w.batch_out.value = str(d)  # inputs are never overwritten
    assert w.run_batch() is None
    assert "other than the image" in w.batch_status.text()
    w.overlap.value = 0.05
    w.window_size.value = 5
    assert not w.batch_button.enabled  # grid step < 1 px
    w.batch_out.value = ""
    assert w.run_batch() is None and "grid step" in w.batch_status.text()
    w.batch_rule.value = "auto"
    assert w.load_batch_item() is None  # nothing selected
    w.batch_table.selectRow(1)
    assert w.batch_load_button.enabled
    w.batch_table.selectRow(3)  # an unused mask: nothing to open
    assert not w.batch_load_button.enabled


def test_batch_run_load_and_equivalence(
    make_napari_viewer_proxy, no_companion, qtbot, tmp_path, monkeypatch
):
    """The batch writes per-image files and a summary; opening a row in the viewer and
    running + exporting it in the widget gives the same files."""
    opened = []

    class FakeServices:
        @staticmethod
        def openUrl(url):
            opened.append(url.toLocalFile())
            return True

    monkeypatch.setattr(batch_section, "QDesktopServices", FakeServices)
    v = make_napari_viewer_proxy()
    w = AFTWidget(v)
    d = _batch_folder(tmp_path / "in")
    w.batch_dir.value = str(d)
    w.erosion.value = 4
    w.n_null.value = 3
    w.batch_channel.value = 1
    assert not w.batch_open_button.enabled
    _run_batch(w, qtbot)
    out = d / "output"
    s = w.last_batch.set_index("image")
    assert s.loc["two.tif", "status"] == "ok"
    assert s.loc["two.tif", "output_stem"] == "two_C2"
    assert s.loc["broken.tif", "status"] == "error"
    assert s.loc["lone.tif", "status"] == "ok"  # no mask: whole field
    assert s.loc["lone.tif", "mask"] == ""
    rows = _batch_rows(w)
    assert rows[2][2].startswith("OP ") and rows[2][2].endswith(", 4 cells")
    assert rows[1][2].startswith("OP ") and "cells" not in rows[1][2]
    assert rows[0][2].startswith("error: ")
    assert w.batch_status.text() == ""  # the progress bar shows the end
    assert w.batch_progress.value() == 1
    assert (out / "AFT_batch_summary.csv").is_file()
    assert w.batch_open_button.enabled and w.open_batch_output()
    assert [Path(p) for p in opened] == [out]  # Windows: '/' in URLs
    assert w.load_batch_item(0) is None  # unreadable
    assert w.batch_status.text().startswith("Error: ")
    image = w.load_batch_item(2)
    assert image.name == "two" and w.image_layer.name == "two"
    assert w.labels_layer.name == "mask_two"
    assert w._channel_axis_value() == 0 and w.channel.value == 1
    _run(w, qtbot)
    single = w.export(str(tmp_path / "single"))
    for kind in ("cells", "windows"):
        got = out / single[kind].name
        assert got.read_text() == single[kind].read_text(), kind
    ya, yb = (
        yaml.safe_load(f.read_text())
        for f in (out / single["params"].name, single["params"])
    )
    assert ya["provenance"].pop("batch")["mask_file"] == "mask_two.tif"
    assert ya == yb
    # rgb file, opened as an RGB layer with the batch's channel
    rgb = np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8)
    d2 = tmp_path / "rgb"
    d2.mkdir()
    tifffile.imwrite(d2 / "c.tif", rgb)
    w.batch_dir.value = str(d2)
    w.batch_rule.value = "none"
    w.batch_channel.value = 2
    image = w.load_batch_item(0)
    assert image.rgb and w.labels_layer is None
    np.testing.assert_array_equal(w.image_plane()[0], rgb[..., 2])
    w.batch_channel.value = 3
    assert w.load_batch_item(0) is None
    assert "out of range" in w.batch_status.text()
    # a Z stack is reported, not opened
    tifffile.imwrite(
        d2 / "c.tif",
        np.zeros((3, 64, 64), np.uint8),
        imagej=True,
        metadata={"axes": "ZYX"},
    )
    assert w.load_batch_item(0) is None
    assert "stack/time series" in w.batch_status.text()


def test_batch_cancel(make_napari_viewer_proxy, no_companion, qtbot, tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    big = np.random.default_rng(0).random((1500, 1500)).astype(np.float32)
    for n in ("a", "b"):
        tifffile.imwrite(d / f"{n}.tif", big)
    v = make_napari_viewer_proxy()
    w = AFTWidget(v)
    w.window_size.value = 15
    w.batch_rule.value = "none"
    w.batch_dir.value = str(d)
    worker = w.run_batch()
    assert w.run_batch() is None  # one at a time
    with qtbot.waitSignal(worker.finished, timeout=60000):
        w.cancel_batch()
    assert w.batch_task.worker is None and w.last_batch is None
    assert "cancelled" in w.batch_status.text()
    assert w.batch_button.enabled


def test_batch_file_pixel_size_and_open_calibrated(
    make_napari_viewer_proxy, no_companion, qtbot, tmp_path
):
    from napari_aft._sample_data import make_sample

    im, lab = make_sample(192)
    d = tmp_path / "in"
    d.mkdir()
    tifffile.imwrite(
        d / "a.tif",
        im,
        imagej=True,
        resolution=(1 / 0.124, 1 / 0.124),
        metadata={"unit": "um"},
    )
    tifffile.imwrite(d / "mask_a.tif", lab.astype(np.uint16))
    (d / "notes.txt").write_text("x")
    v = make_napari_viewer_proxy()
    w = AFTWidget(v)
    w.batch_dir.value = str(d)
    assert _batch_rows(w)[-1] == (
        "notes.txt",
        "",
        "not read: no installed bioio reader for .txt files",
    )
    assert not hasattr(w, "batch_pixel_size")
    _run_batch(w, qtbot)
    row = w.last_batch.iloc[0]
    assert row.pixel_size_um == pytest.approx(0.124)
    assert row.pixel_size_source == "file metadata"
    # opened in the viewer: the file's pixel size becomes the layers' scale
    image = w.load_batch_item(0)
    np.testing.assert_allclose(image.scale, [0.124, 0.124])
    np.testing.assert_allclose(w.labels_layer.scale, [0.124, 0.124])
    assert w.pixel_size().um == pytest.approx(0.124)
    assert w.pixel_size().source == "layer"
