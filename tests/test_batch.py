"""Batch over a folder of image / mask pairs: pairing rules, discovery through the installed
bioio readers, reading planes and masks (bioio dims), pixel sizes and µm presets per image,
the equivalence with a single run + export, and per-image error reporting. Synthetic images
only, written to ``tmp_path``."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
import yaml
from skimage.io import imsave

from napari_aft._sample_data import make_sample
from napari_aft.core import AFTParams, field_aft, params_yaml
from napari_aft.core.aft import order_parameter
from napari_aft.core.batch import (
    ERROR,
    OK,
    SKIPPED,
    SUMMARY_COLS,
    SUMMARY_COLS_COORIENT,
    SUMMARY_NAME,
    UNUSED,
    batch,
    check_output,
    default_output,
    iter_batch,
    output_stem,
    provenance,
)
from napari_aft.core.coorient import CELL_COLS, NULL_COLS
from napari_aft.core.export import UM_CELL_COLS, UM_WINDOW_COLS, export_run
from napari_aft.core.pairing import natural_key, pair_folder
from napari_aft.core.reading import (
    MASK_BINARY,
    MASK_LABELS,
    image_extensions,
    image_plane,
    mask_labels,
    open_image,
    plane_selection,
    read_mask,
)
from napari_aft.core.run import run

PS = params_yaml.ParamSet("Batch test", AFTParams(33), n_null=3)


def _touch(folder: Path, *names: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        tifffile.imwrite(folder / n, np.zeros((4, 4), np.uint8))
    return folder


def _ome(path: Path, data, axes: str, um: float | None = None, unit="µm"):
    """An OME-TIFF with named axes (and a pixel size), as microscopes write them."""
    md = {"axes": axes}
    if um is not None:
        md.update(
            PhysicalSizeX=um,
            PhysicalSizeY=um,
            PhysicalSizeXUnit=unit,
            PhysicalSizeYUnit=unit,
        )
    tifffile.imwrite(path, data, ome=True, metadata=md)
    return path


def _imagej(path: Path, data, axes: str = "YX", um=None, unit="um"):
    """An ImageJ TIFF, calibrated if ``um`` is given."""
    kw = {}
    md = {"axes": axes}
    if um is not None:
        kw["resolution"] = (1 / um, 1 / um)
        md["unit"] = unit
    tifffile.imwrite(path, data, imagej=True, metadata=md, **kw)
    return path


def _names(pairing):
    return [
        (it.image.name, it.mask.name if it.mask else None, it.skip)
        for it in pairing.items
    ]


@pytest.fixture(scope="module")
def sample():
    im, lab = make_sample(192)
    return im, lab.astype(np.int32)


# -- pairing --------------------------------------------------------------------------------
def test_pair_prefix_same_folder(tmp_path):
    d = _touch(tmp_path, "a.tif", "mask_a.tif", "b.tif", "mask_c.tif")
    (d / "notes.txt").write_text("x")
    (d / ".hidden.tif").write_bytes(b"")
    p = pair_folder(d, rule="prefix")
    assert _names(p) == [
        ("a.tif", "mask_a.tif", ""),
        ("b.tif", None, ""),  # no mask: whole field
    ]
    assert [it.rule for it in p.items] == ["prefix", ""]
    assert [it.image.name for it in p.to_run] == ["a.tif", "b.tif"]
    assert [(m.name, why) for m, why in p.unused_masks] == [
        ("mask_c.tif", "no image of that name")
    ]
    assert p.ignored == []
    assert p.describe() == (
        "2 images: 2 to analyse (1 with a mask, 1 without: whole field); "
        "1 unused masks."
    )
    assert pair_folder(d, rule="none").describe() == (
        "2 images: 2 to analyse (whole field); 2 files ignored."
    )


def test_pair_cellpose_newest_and_side_outputs(tmp_path):
    d = _touch(
        tmp_path,
        "x.tif",
        "x_cp_masks_000.tif",
        "x_cp_masks_002.tif",
        "x_cp_outlines_002.tif",
        "x_flows.tif",
        "y.tif",
        "y_cp_masks.tif",
    )
    p = pair_folder(d, rule="cellpose")
    assert _names(p) == [
        ("x.tif", "x_cp_masks_002.tif", ""),
        ("y.tif", "y_cp_masks.tif", ""),
    ]
    assert [(m.name, why) for m, why in p.unused_masks] == [
        ("x_cp_masks_000.tif", "superseded by a higher _cp_masks_NNN")
    ]
    assert sorted(f.name for f, _ in p.ignored) == [
        "x_cp_outlines_002.tif",
        "x_flows.tif",
    ]


def test_pair_auto_precedence_and_ambiguity(tmp_path):
    d = _touch(
        tmp_path,
        "y.tif",
        "mask_y.tif",
        "y_cp_masks.png",
        "z.tif",
        "mask_z.tif",
        "mask_z.png",
        "w.tif",
        "w.png",
        "mask_w.tif",
        "v.tif",
        "v_cp_masks_001.tif",
    )
    p = pair_folder(d)  # auto
    got = {it.image.name: (it.mask, it.rule, it.skip) for it in p.items}
    assert got["y.tif"][:2] == (d / "mask_y.tif", "prefix")
    assert got["v.tif"][:2] == (d / "v_cp_masks_001.tif", "cellpose")
    assert got["z.tif"][2] == "several masks: mask_z.png, mask_z.tif"
    assert (
        got["w.tif"][2]
        == got["w.png"][2]
        == "several images named w.png, w.tif"
    )
    assert {m.name: why for m, why in p.unused_masks} == {
        "y_cp_masks.png": "another mask of y.tif is used",
        "mask_w.tif": "another mask of w.png is used",
    }


def test_pair_separate_folder_same_name_and_none(tmp_path):
    imgs = _touch(
        tmp_path / "images", "img2.tif", "img10.tif", "mask_img2.tif"
    )
    masks = _touch(tmp_path / "masks", "img2.tif", "img10.png", "img3.tif")
    p = pair_folder(imgs, masks, "same")
    assert _names(p) == [
        ("img2.tif", "img2.tif", ""),
        ("img10.tif", "img10.png", ""),
    ]  # natural order
    assert [it.mask.parent for it in p.items] == [masks, masks]
    assert [(f.name, why) for f, why in p.ignored] == [
        ("mask_img2.tif", "named like a mask")
    ]
    assert [m.name for m, _ in p.unused_masks] == ["img3.tif"]
    # auto in a separate folder: same name is the last resort
    assert _names(pair_folder(imgs, masks)) == _names(p)
    # none: every image whole field, masks never analysed as images
    q = pair_folder(imgs, rule="none")
    assert _names(q) == [("img2.tif", None, ""), ("img10.tif", None, "")]
    assert q.describe().startswith("2 images: 2 to analyse (whole field)")
    assert [f.name for f, _ in q.ignored] == ["mask_img2.tif"]
    with pytest.raises(ValueError, match="separate mask folder"):
        pair_folder(imgs, imgs, "same")
    with pytest.raises(ValueError, match="unknown pairing rule"):
        pair_folder(imgs, rule="sorted")
    with pytest.raises(ValueError, match="not a folder"):
        pair_folder(tmp_path / "missing")


def test_pair_ome_tif_names(tmp_path):
    d = _touch(
        tmp_path / "one",
        "a.ome.tif",
        "mask_a.tif",
        "b.tif",
        "mask_b.tif",
        "c.ome.tif",
        "mask_c.ome.tif",
        "e.tif",
        "mask_e.ome.tif",
        "f.ome.tif",
        "f.ome_cp_masks.png",
    )
    p = pair_folder(d)
    assert _names(p) == [
        ("a.ome.tif", "mask_a.tif", ""),
        ("b.tif", "mask_b.tif", ""),
        ("c.ome.tif", "mask_c.ome.tif", ""),
        ("e.tif", "mask_e.ome.tif", ""),
        ("f.ome.tif", "f.ome_cp_masks.png", ""),
    ]
    assert p.unused_masks == []
    # masks found under both names of one image are ambiguous
    g = _touch(tmp_path / "two", "g.ome.tif", "mask_g.tif", "mask_g.ome.png")
    assert _names(pair_folder(g)) == [
        ("g.ome.tif", None, "several masks: mask_g.tif, mask_g.ome.png")
    ]
    imgs = _touch(
        tmp_path / "images", "a.ome.tif", "b.tif", "c.tif", "c.ome.tif"
    )
    masks = _touch(tmp_path / "masks", "a.tif", "b.ome.tif", "c.tif")
    q = pair_folder(imgs, masks, "same")
    assert _names(q) == [
        ("a.ome.tif", "a.tif", ""),
        ("b.tif", "b.ome.tif", ""),
        ("c.ome.tif", None, "several images named c.ome.tif, c.tif"),
        ("c.tif", None, "several images named c.ome.tif, c.tif"),
    ]


def test_natural_key():
    names = ["img10.tif", "img2.tif", "Img1.tif"]
    assert sorted(names, key=natural_key) == [
        "Img1.tif",
        "img2.tif",
        "img10.tif",
    ]


def test_output_folder_rules(tmp_path):
    d = _touch(tmp_path / "in", "a.tif")
    p = pair_folder(d, rule="none")
    assert default_output(d) == d / "output"
    assert check_output(default_output(d), p) == d / "output"
    with pytest.raises(ValueError, match="other than the image"):
        check_output(d, p)
    with pytest.raises(ValueError, match="other than the image"):
        batch(p, d, PS)


# -- reading --------------------------------------------------------------------------------
def test_plane_selection_bioio_dims(tmp_path):
    """One 2D plane per file from bioio's dims: C or RGB samples select the channel; T or
    Z > 1 (stacks, time series) is an error, as is a channel out of range."""
    z = np.zeros((3, 16, 20), np.uint8)
    for axes, msg in [
        ("ZYX", "stack/time series not supported (Z=3"),
        ("TYX", "stack/time series not supported (T=3"),
    ]:
        f = _imagej(tmp_path / f"{axes}.tif", z, axes)
        with pytest.raises(ValueError, match=re.escape(msg)):
            plane_selection(open_image(f))
    f = _ome(tmp_path / "czyx.tif", np.zeros((2, 2, 16, 20), np.uint8), "CZYX")
    with pytest.raises(ValueError, match="Z=2"):
        image_plane(open_image(f))
    f = _imagej(tmp_path / "cyx.tif", z, "CYX")
    sel, ch, ax = plane_selection(open_image(f), 2)
    assert (ch, ax, sel["C"], sel["T"], sel["Z"]) == (3, "C", 2, 0, 0)
    with pytest.raises(ValueError, match="channel 3 out of range: 3 channels"):
        plane_selection(open_image(f), 3)
    imsave(
        tmp_path / "rgb.png",
        np.zeros((16, 20, 3), np.uint8),
        check_contrast=False,
    )
    sel, ch, ax = plane_selection(open_image(tmp_path / "rgb.png"), 1)
    assert (ch, ax, sel["S"]) == (2, "S", 1)
    with pytest.raises(ValueError, match="RGB samples"):
        plane_selection(open_image(tmp_path / "rgb.png"), 3)


def test_image_plane(tmp_path):
    rng = np.random.default_rng(0)
    im = rng.integers(0, 255, (2, 40, 50), dtype=np.uint8)
    _ome(tmp_path / "c.tif", im, "CYX")
    plane, ch = image_plane(open_image(tmp_path / "c.tif"), channel=1)
    np.testing.assert_array_equal(plane, im[1])
    assert ch == 2 and plane.dtype == np.uint8
    rgb = rng.integers(0, 255, (40, 50, 3), dtype=np.uint8)
    imsave(tmp_path / "rgb.png", rgb, check_contrast=False)
    plane, ch = image_plane(open_image(tmp_path / "rgb.png"), channel=2)
    np.testing.assert_array_equal(plane, rgb[..., 2])
    assert ch == 3
    tifffile.imwrite(tmp_path / "g.tif", im[0])
    plane, ch = image_plane(
        open_image(tmp_path / "g.tif"), channel=5
    )  # ignored for 2D
    assert ch is None and plane.shape == (40, 50)
    with pytest.raises(ValueError, match="out of range"):
        image_plane(open_image(tmp_path / "c.tif"), channel=2)
    imsave(tmp_path / "g.png", im[1], check_contrast=False)
    np.testing.assert_array_equal(
        image_plane(open_image(tmp_path / "g.png"))[0], im[1]
    )
    (tmp_path / "notes.xyz").write_text("x")
    with pytest.raises(Exception, match="does not support the image"):
        image_plane(
            open_image(tmp_path / "notes.xyz")
        )  # bioio's message: no reader


def test_read_mask_binary_labels_and_errors(tmp_path):
    lab = np.zeros((20, 30), np.uint16)
    lab[2:8, 2:8], lab[10:18, 10:20] = 3, 7
    tifffile.imwrite(tmp_path / "lab.tif", lab)
    m, kind = read_mask(tmp_path / "lab.tif", (20, 30))
    assert kind == MASK_LABELS and m.dtype == np.int32
    np.testing.assert_array_equal(m, lab)
    m, kind = read_mask(tmp_path / "lab.tif", (20, 30), "binary")
    assert kind == MASK_BINARY and set(np.unique(m)) == {0, 1}
    # one non-zero value (0/255 logical mask): one region, label 1
    imsave(tmp_path / "bin.png", (lab > 0).astype(np.uint8) * 255)
    m, kind = read_mask(tmp_path / "bin.png", (20, 30))
    assert kind == MASK_BINARY
    np.testing.assert_array_equal(m, (lab > 0).astype(np.int32))
    one = (lab == 7).astype(np.uint16) * 7
    tifffile.imwrite(tmp_path / "one.tif", one[None])  # singleton axis dropped
    m, kind = read_mask(tmp_path / "one.tif", (20, 30), "labels")
    assert kind == MASK_LABELS and set(np.unique(m)) == {0, 7}
    tifffile.imwrite(tmp_path / "f.tif", lab.astype(np.float32))
    assert read_mask(tmp_path / "f.tif", (20, 30))[1] == MASK_LABELS
    for name, data, msg in [
        ("frac.tif", lab.astype(np.float32) / 2, "non-integer"),
        ("neg.tif", -lab.astype(np.int16), "negative"),
        ("empty.tif", np.zeros((20, 30), np.uint8), "empty"),
        ("rgb.tif", np.zeros((20, 30, 3), np.uint8), "not a 2D image"),
    ]:
        tifffile.imwrite(tmp_path / name, data)
        with pytest.raises(ValueError, match=msg):
            read_mask(tmp_path / name, (20, 30))
    with pytest.raises(ValueError, match=r"!= image plane \(20, 31\)"):
        read_mask(tmp_path / "lab.tif", (20, 31))
    big = np.zeros((20, 30), np.uint32)
    big[:5], big[5:10] = 1, 2**31 + 5
    tifffile.imwrite(tmp_path / "big.tif", big)
    with pytest.raises(ValueError, match="exceed int32"):
        read_mask(tmp_path / "big.tif", (20, 30))
    m, kind = mask_labels(lab > 0, (20, 30))  # bool pixel data
    assert (
        kind == MASK_BINARY
        and m.dtype == np.int32
        and m.sum() == (lab > 0).sum()
    )
    with pytest.raises(ValueError, match="mask type"):
        read_mask(tmp_path / "lab.tif", (20, 30), "cells")
    with pytest.raises(ValueError, match="mask type"):
        mask_labels(lab, (20, 30), "cells")
    _imagej(tmp_path / "z.tif", np.stack([lab, lab]).astype(np.uint16), "ZYX")
    with pytest.raises(ValueError, match="not a 2D image"):
        read_mask(tmp_path / "z.tif", (20, 30))


# -- running ----------------------------------------------------------------------------------
def _single(image, labels, folder: Path, name: str, mask, channel, ps=PS):
    """A single run + export as the widget does it for a layer named after the file."""
    r = run(
        image,
        labels,
        ps.params,
        n_null=ps.n_null,
        exclude_border=ps.exclude_border,
    )
    stem = Path(name).stem
    return r, export_run(
        r,
        folder,
        output_stem(name, channel),
        ps,
        provenance(ps, name, mask, channel),
        file=stem,
        channel=channel,
    )


def _same_files(a: dict, b: dict):
    for kind in ("cells", "windows"):
        assert a[kind].name == b[kind].name
        assert a[kind].read_text() == b[kind].read_text(), kind
    ya, yb = (yaml.safe_load(x["params"].read_text()) for x in (a, b))
    batch_info = ya["provenance"].pop("batch")
    yb["provenance"].pop("batch")
    assert ya == yb
    return batch_info


def test_batch_equals_single_run_and_export(tmp_path, sample):
    """Every image's three files are those of a single run + export with the same
    parameters (only the provenance adds the batch's file names); the summary holds the
    image OP and the median cell OP."""
    im, lab = sample
    d = tmp_path / "in"
    d.mkdir()
    tifffile.imwrite(d / "cells.tif", im)
    tifffile.imwrite(d / "mask_cells.tif", lab.astype(np.uint16))
    two = np.stack([np.zeros_like(im), im]).astype(np.float32)
    _ome(d / "two.tif", two, "CYX")
    tifffile.imwrite(d / "mask_two.tif", lab.astype(np.uint16))
    ps = params_yaml.ParamSet(
        "Batch test", AFTParams(33, erosion_px=4.0), n_null=3
    )
    out = default_output(d)
    summary = batch(pair_folder(d), out, ps, channel=1)
    assert list(summary.columns) == SUMMARY_COLS
    assert list(summary.status) == [OK, OK] and list(summary.image) == [
        "cells.tif",
        "two.tif",
    ]
    ref = tmp_path / "single"
    for name, stem, ch in [
        ("cells.tif", "cells", None),
        ("two.tif", "two_C2", 2),
    ]:
        r, single = _single(im, lab, ref, name, d / f"mask_{name}", ch, ps)
        got = {
            k: out / f"{stem}_AFT_{k}.{'yaml' if k == 'params' else 'csv'}"
            for k in single
        }
        info = _same_files(got, single)
        assert info == {
            "image_file": name,
            "mask_file": f"mask_{name}",
            "mask_type": MASK_LABELS,
            "pairing": "prefix",
        }
        row = summary.set_index("image").loc[name]
        assert row.output_stem == stem and row.mask_type == MASK_LABELS
        assert row.n_cells == 4 and row.n_windows == r.result.in_mask.sum()
        assert row.n_valid_windows == r.result.n_valid
        assert (
            row.median_order_parameter == order_parameter(r.result.theta, 2)[0]
        )
        assert row.median_cell_order_parameter == np.nanmedian(
            r.cells.order_parameter
        )
    assert (pd.isna(summary.channel.iloc[0])) and summary.channel.iloc[1] == 2
    pd.testing.assert_frame_equal(
        pd.read_csv(out / SUMMARY_NAME).fillna({"error": ""}),
        summary,
        check_dtype=False,
    )


def test_batch_whole_field_and_binary_mask(tmp_path, sample):
    """No masks: whole field, image OP = the field OP. A binary mask is one region, and the
    image OP is that of a whole-field run with the mask (``field_aft(..., mask)``)."""
    im, lab = sample
    d = tmp_path / "in"
    d.mkdir()
    tifffile.imwrite(d / "a.tif", im)
    imsave(d / "mask_a.png", (lab > 0).astype(np.uint8) * 255)
    whole = batch(pair_folder(d, rule="none"), tmp_path / "whole", PS)
    row = whole.iloc[0]
    op, res = field_aft(im, PS.params)
    assert (
        row.status == OK and row.mask_type == "none" and pd.isna(row.n_cells)
    )
    assert row.median_order_parameter == row.median_cell_order_parameter == op
    assert row.n_windows == res.theta.size
    cells = pd.read_csv(tmp_path / "whole" / "a_AFT_cells.csv")
    assert list(cells.label) == [0] and cells.file.iloc[0] == "a"

    masked = batch(pair_folder(d), tmp_path / "masked", PS)
    row = masked.iloc[0]
    op, res = field_aft(im, PS.params, mask=lab > 0)
    assert row.mask_type == MASK_BINARY and row.n_cells == 1
    assert row.median_order_parameter == op
    assert row.median_cell_order_parameter == op  # one region = the whole mask
    cells = pd.read_csv(tmp_path / "masked" / "a_AFT_cells.csv")
    assert list(cells.label) == [1]
    _, single = _single(
        im,
        (lab > 0).astype(np.int32),
        tmp_path / "s",
        "a.tif",
        d / "mask_a.png",
        None,
    )
    assert (tmp_path / "masked" / "a_AFT_cells.csv").read_text() == single[
        "cells"
    ].read_text()


def test_batch_errors_reported_per_image(tmp_path, sample):
    im, lab = sample
    d = tmp_path / "in"
    d.mkdir()
    tifffile.imwrite(d / "a.tif", im)
    tifffile.imwrite(d / "mask_a.tif", lab.astype(np.uint16))
    (d / "broken.tif").write_bytes(b"not a tiff")
    tifffile.imwrite(d / "c.tif", im)
    tifffile.imwrite(d / "mask_c.tif", lab[:-1].astype(np.uint16))
    tifffile.imwrite(d / "stack.tif", np.zeros((3, 2, 64, 64), np.float32))
    tifffile.imwrite(d / "e.tif", im)  # no mask
    tifffile.imwrite(d / "e b.tif", im)  # same output stem as "e_b"
    tifffile.imwrite(d / "e_b.tif", im)
    tifffile.imwrite(d / "mask_orphan.tif", lab.astype(np.uint16))
    s = batch(pair_folder(d, rule="prefix"), tmp_path / "out", PS)
    by = s.set_index("image")
    assert by.loc["a.tif", "status"] == OK
    assert by.loc["c.tif", "status"] == ERROR
    assert "!= image plane" in by.loc["c.tif", "error"]
    # an image without a mask is analysed as a whole field, not skipped
    e = by.loc["e.tif"]
    assert e.status == OK and e.error == "" and e["mask"] == ""
    assert e.mask_type == "none" and pd.isna(e.n_cells)
    assert (by.status == SKIPPED).sum() == 0
    unused = s[s.status == UNUSED]
    assert list(unused["mask"]) == ["mask_orphan.tif"]
    # without masks, the unreadable file and the stack are errors, the others run
    s = batch(pair_folder(d, rule="none"), tmp_path / "none", PS)
    by = s.set_index("image")
    assert by.loc["broken.tif", "status"] == ERROR
    assert by.loc["broken.tif", "error"]
    assert "stack/time series not supported" in by.loc["stack.tif", "error"]
    assert "does not support the image" in by.loc["broken.tif", "error"]
    assert by.loc["e b.tif", "status"] == OK
    assert by.loc["e_b.tif", "status"] == ERROR
    assert "already used by e b.tif" in by.loc["e_b.tif", "error"]
    assert (tmp_path / "none" / "e_b_AFT_cells.csv").exists()
    # the mask rule's whole-field run of e.tif = the one without masks
    assert (tmp_path / "out" / "e_AFT_cells.csv").read_text() == (
        tmp_path / "none" / "e_AFT_cells.csv"
    ).read_text()
    assert (s.status == OK).sum() == 4  # a, c, e, "e b"
    assert not (tmp_path / "none" / "broken_AFT_cells.csv").exists()
    tiny = params_yaml.ParamSet("tiny", AFTParams(5, overlap=0.05))
    s = batch(pair_folder(d, rule="none"), tmp_path / "tiny", tiny)
    assert s.loc[s.image == "a.tif", "error"].item() == (
        "step = int(window_size*overlap) = 0; increase overlap"
    )
    for f in ("a.tif", "mask_a.tif", "broken.tif"):
        assert (d / f).exists()  # inputs untouched


def test_batch_progress_and_partial_summary(tmp_path, sample):
    im, _ = sample
    d = tmp_path / "in"
    d.mkdir()
    for n in ("a", "b", "c"):
        tifffile.imwrite(d / f"{n}.tif", im)
    p = pair_folder(d, rule="none")
    out = tmp_path / "out"
    gen = iter_batch(p, out, PS)
    seen = []
    while len(seen) < 2 or seen[-1][0] < 1000:  # through the first image
        seen.append(next(gen))
    gen.close()  # cancelled
    assert all(t == 3000 for _, t in seen)
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)
    partial = pd.read_csv(out / SUMMARY_NAME)
    assert list(partial.image) == ["a.tif"] and list(partial.status) == [OK]
    assert not (out / "b_AFT_cells.csv").exists()


# -- discovery through the installed bioio readers --------------------------------------------
def test_discovery_asks_bioio_not_a_fixed_list(tmp_path, monkeypatch):
    """Images are the files an installed bioio reader takes (bioio picks readers by
    extension); other files are listed as not read, with the reason. A reader plugin
    installed later (here: a fake one for .xyz) is picked up without a code change."""
    d = _touch(tmp_path, "a.tif", "mask_a.tif")
    (d / "b.xyz").write_text("x")
    (d / "mask_b.xyz").write_text("x")
    (d / "notes.txt").write_text("x")
    (d / "README").write_text("x")
    assert ".tif" in image_extensions() and ".png" in image_extensions()
    p = pair_folder(d)
    assert [it.image.name for it in p.items] == ["a.tif"]
    assert [(f.name, why) for f, why in p.unreadable] == [
        ("b.xyz", "no installed bioio reader for .xyz files"),
        ("mask_b.xyz", "no installed bioio reader for .xyz files"),
        ("notes.txt", "no installed bioio reader for .txt files"),
        ("README", "no installed bioio reader for (no extension) files"),
    ]
    import bioio.plugins

    real = bioio.plugins.get_plugins
    monkeypatch.setattr(
        bioio.plugins,
        "get_plugins",
        lambda use_cache: {**real(use_cache), ".xyz": []},
    )
    p = pair_folder(d)
    assert _names(p) == [
        ("a.tif", "mask_a.tif", ""),
        ("b.xyz", "mask_b.xyz", ""),
    ]
    assert [f.name for f, _ in p.unreadable] == ["notes.txt", "README"]


# -- pixel size and µm ------------------------------------------------------------------------
UM_PS = params_yaml.ParamSet(
    "µm preset",
    AFTParams(overlap=0.5),
    n_null=2,
    lengths_um={"window_size": 6.05, "blur_sigma": 0.0, "erosion": 1.0},
)


def test_export_um_columns(tmp_path, sample):
    """A pixel size appends µm columns; every existing column stays as it is."""
    im, lab = sample
    r = run(im, lab, AFTParams(33, erosion_px=4.0))
    px_only = export_run(r, tmp_path / "px", "s", PS)
    um = export_run(r, tmp_path / "um", "s", PS, um_per_px=0.124)
    a, b = (pd.read_csv(x["cells"]) for x in (px_only, um))
    assert list(b.columns) == [*a.columns, *UM_CELL_COLS]
    pd.testing.assert_frame_equal(b[a.columns], a)
    assert (b.pixel_size_um == 0.124).all()
    np.testing.assert_allclose(b.area_um2, a.area_px * 0.124**2)
    np.testing.assert_allclose(b.area_eroded_um2, a.area_eroded_px * 0.124**2)
    np.testing.assert_allclose(b.centroid_x_um, a.centroid_x_px * 0.124)
    np.testing.assert_allclose(b.centroid_y_um, a.centroid_y_px * 0.124)
    assert b.window_size_um.iloc[0] == pytest.approx(33 * 0.124)
    assert b.step_um.iloc[0] == pytest.approx(16 * 0.124)
    assert b.neighbourhood_extent_um.iloc[0] == pytest.approx(5 * 16 * 0.124)
    assert b.erosion_um.iloc[0] == pytest.approx(4 * 0.124)
    wa, wb = (pd.read_csv(x["windows"]) for x in (px_only, um))
    assert list(wb.columns) == [*wa.columns, *UM_WINDOW_COLS]
    np.testing.assert_allclose(wb.x_um, wa.x * 0.124)
    np.testing.assert_allclose(wb.y_um, wa.y * 0.124)
    # whole field: the shape columns are NaN in µm too
    f = export_run(
        run(im, None, AFTParams(33)), tmp_path / "f", "f", PS, um_per_px=0.5
    )
    c = pd.read_csv(f["cells"])
    assert c.area_um2.isna().all() and c.window_size_um.iloc[0] == 16.5


def test_batch_pixel_size_per_image_and_um_preset(tmp_path, sample):
    """Each image's pixel size comes from its file (ImageJ 0.124, OME 0.624 µm/px, none for a
    plain TIFF); the µm preset gives each image its own px; an image without a pixel size
    is an error with a µm preset; a manual pixel size applies to every image."""
    im, _ = sample
    d = tmp_path / "in"
    d.mkdir()
    _imagej(d / "hi.tif", im, um=0.124)
    _ome(d / "lo.tif", im, "YX", um=0.624)
    tifffile.imwrite(d / "plain.tif", im)
    s = batch(pair_folder(d, rule="none"), tmp_path / "out", UM_PS)
    by = s.set_index("image")
    assert list(by.status) == [OK, OK, ERROR]
    assert "no pixel size" in by.loc["plain.tif", "error"]
    assert by.loc["hi.tif", "pixel_size_um"] == pytest.approx(0.124)
    assert by.loc["lo.tif", "pixel_size_um"] == pytest.approx(0.624)
    assert set(by.pixel_size_source.iloc[:2]) == {"file metadata"}
    for name, um, window, erosion in [
        ("hi", 0.124, 49, 8),
        ("lo", 0.624, 9, 2),
    ]:
        y = yaml.safe_load(
            (tmp_path / "out" / f"{name}_AFT_params.yaml").read_text()
        )
        assert y["napari_aft_params"] == 3 and y["length_unit"] == "um"
        assert y["aft"]["window_size"] == 6.05  # the preset, re-importable
        prov = y["provenance"]
        assert prov["params_px"]["window_size"] == window
        assert prov["params_px"]["erosion_px"] == erosion
        assert prov["pixel_size"]["um_per_px"] == pytest.approx(um)
        assert prov["pixel_size"]["source"] == "file metadata"
        assert prov["preset_lengths_um"] == UM_PS.lengths_um
        assert prov["params_um"]["window_size_um"] == pytest.approx(
            window * um
        )
        cells = pd.read_csv(tmp_path / "out" / f"{name}_AFT_cells.csv")
        assert cells.window_size.iloc[0] == window
        assert cells.pixel_size_um.iloc[0] == pytest.approx(um)
        # the run equals a px run with the converted parameters
        r = run(im, None, UM_PS.to_px(um).params, n_null=2)
        assert cells.order_parameter.iloc[0] == pytest.approx(
            r.cells.order_parameter.iloc[0], rel=1e-12
        )  # (CSV round-trip)
    # manual pixel size for all images: one px conversion everywhere
    s = batch(
        pair_folder(d, rule="none"), tmp_path / "man", UM_PS, um_per_px=0.31
    )
    assert list(s.status) == [OK, OK, OK]
    assert set(s.pixel_size_source) == {"manual"} and set(s.pixel_size_um) == {
        0.31
    }
    y = yaml.safe_load(
        (tmp_path / "man" / "plain_AFT_params.yaml").read_text()
    )
    assert y["provenance"]["params_px"]["window_size"] == 19  # 19.5 -> 19
    # a px preset with pixel sizes: px results unchanged, µm columns added
    s = batch(pair_folder(d, rule="none"), tmp_path / "px", PS)
    assert list(s.status) == [OK, OK, OK]
    assert list(s.pixel_size_source) == [
        "file metadata",
        "file metadata",
        "none",
    ]
    plain = pd.read_csv(tmp_path / "px" / "plain_AFT_cells.csv")
    hi = pd.read_csv(tmp_path / "px" / "hi_AFT_cells.csv")
    assert list(hi.columns) == [*plain.columns, *UM_CELL_COLS]
    y = yaml.safe_load((tmp_path / "px" / "plain_AFT_params.yaml").read_text())
    assert y["napari_aft_params"] == 2 and "pixel_size" not in y["provenance"]


def test_batch_coorientation(tmp_path, sample):
    """A co-orientation channel: every image's files are those of a two-channel run + export
    (provenance names the channel); the summary adds the second channel and the median cell
    agreement. Images without that channel are errors; without it, the summary and files
    are those of a single-channel batch."""
    im, lab = sample
    d = tmp_path / "in"
    d.mkdir()
    b = im + np.random.default_rng(3).normal(0, 30, im.shape).astype(
        np.float32
    )
    _ome(d / "two.tif", np.stack([b, im]).astype(np.float32), "CYX")
    tifffile.imwrite(d / "mask_two.tif", lab.astype(np.uint16))
    tifffile.imwrite(d / "one.tif", im)
    tifffile.imwrite(d / "mask_one.tif", lab.astype(np.uint16))
    rgb = np.random.default_rng(0).integers(0, 255, (*im.shape, 3), np.uint8)
    imsave(d / "rgb.png", rgb)
    tifffile.imwrite(d / "mask_rgb.tif", lab.astype(np.uint16))
    s = batch(pair_folder(d), tmp_path / "co", PS, channel=1, channel_b=0)
    assert list(s.columns) == SUMMARY_COLS + SUMMARY_COLS_COORIENT
    by = s.set_index("image")
    assert by.loc["one.tif", "status"] == ERROR
    assert by.loc["one.tif", "error"] == (
        "co-orientation channel 0: the file has a single channel"
    )
    assert (
        by.loc["rgb.png", "status"] == OK
        and by.loc["rgb.png", "channel_b"] == 1
    )
    row = by.loc["two.tif"]
    assert row.status == OK and row.channel == 2 and row.channel_b == 1
    cells = pd.read_csv(tmp_path / "co" / "two_C2_AFT_cells.csv")
    assert row.median_cell_agreement_cos2d == pytest.approx(
        np.nanmedian(cells.agreement_cos2d), rel=1e-12
    )
    r = run(im, lab, PS.params, n_null=PS.n_null, image_b=b)
    single = export_run(
        r,
        tmp_path / "single",
        "two_C2",
        PS,
        provenance(PS, "two.tif", d / "mask_two.tif", 2, channel_b=1),
        file="two",
        channel=2,
    )
    got = {
        k: tmp_path
        / "co"
        / f"two_C2_AFT_{k}.{'yaml' if k == 'params' else 'csv'}"
        for k in single
    }
    _same_files(got, single)
    prov = yaml.safe_load(got["params"].read_text())["provenance"]
    assert prov["coorientation"] == {"image": "two", "channel": 1}
    assert list(cells.columns[-5:]) == [*CELL_COLS, *NULL_COLS]
    assert row.median_cell_agreement_cos2d == pytest.approx(
        np.nanmedian(r.cells.agreement_cos2d)
    )
    # channel out of range, or the analysed channel itself: errors per image
    s = batch(pair_folder(d), tmp_path / "bad", PS, channel=1, channel_b=5)
    assert (
        s.set_index("image")
        .loc["two.tif", "error"]
        .startswith("co-orientation channel 5 out of range: 2 channels")
    )
    s = batch(pair_folder(d), tmp_path / "same", PS, channel=1, channel_b=1)
    assert s.set_index("image").loc["two.tif", "error"] == (
        "co-orientation channel 1 is the analysed channel"
    )
    # off: single-channel summary columns, files without the co-orientation columns
    s = batch(pair_folder(d), tmp_path / "off", PS, channel=1)
    assert list(s.columns) == SUMMARY_COLS and (s.status == OK).sum() == 3
    off = pd.read_csv(tmp_path / "off" / "two_C2_AFT_cells.csv")
    assert list(cells.columns) == [*off.columns, *CELL_COLS, *NULL_COLS]
    y = yaml.safe_load(
        (tmp_path / "off" / "two_C2_AFT_params.yaml").read_text()
    )
    assert "coorientation" not in y["provenance"]


def test_batch_passes_workers(tmp_path, sample, monkeypatch):
    """``workers`` reaches the FFTs of every image (default -1 = all cores)."""
    from napari_aft.core import aft

    im, lab = sample
    d = tmp_path / "in"
    d.mkdir()
    tifffile.imwrite(d / "a.tif", im)
    tifffile.imwrite(d / "mask_a.tif", lab.astype(np.uint16))
    seen = []
    batch_orientation = aft._batch_orientation

    def spy(win, workers):
        seen.append(workers)
        return batch_orientation(win, workers)

    monkeypatch.setattr(aft, "_batch_orientation", spy)
    for w, out in [(1, "one"), (None, "default")]:
        seen.clear()
        kw = {} if w is None else {"workers": w}
        s = batch(pair_folder(d), tmp_path / out, PS, **kw)
        assert list(s.status) == [OK]
        assert seen and set(seen) == {-1 if w is None else w}
