"""Regression against fixtures produced by the UNMODIFIED reference AFT_tools.py
(``fixtures/make_fixtures.py``). Angles are compared axially (mod 180°)."""

from pathlib import Path

import numpy as np
import pytest

from napari_aft.core.aft import (
    AFTParams,
    _disk_window_mask,
    aft_local_order,
    order_parameter,
)
from napari_aft.core.cells import per_cell_aft

FIX = Path(__file__).parent / "fixtures"
CASES = ["grating30", "lines_ws35", "noise_ws34", "mask_ws41"]
# Round-off level: with the DC term kept the moments are ill-conditioned, and changing the
# float32 fixtures by one ulp moves the reference's own theta by 2e-6 to 1e-5 deg and its
# eccentricity by ~3e-8. The bounds sit below that.
TOL_DEG, TOL_ECC, TOL_OP = 2e-6, 1e-8, 1e-9


def _load(name):
    return dict(np.load(FIX / f"ref_{name}.npz"))


def _params(d):
    return AFTParams(
        int(d["window_size"]),
        float(d["overlap"]),
        int(d["neighbourhood_radius"]),
        float(d["intensity_thresh"]),
        float(d["eccentricity_thresh"]),
    )


def axial_deg(a, b):
    return np.degrees(np.abs(np.angle(np.exp(2j * (a - b)))) / 2)


@pytest.mark.parametrize("name", CASES)
def test_windows_and_order_parameter(name):
    d = _load(name)
    p = _params(d)
    res = aft_local_order(d["image"], p, mask=d.get("mask"))
    X, Y = np.meshgrid(res.cpos, res.rpos)
    np.testing.assert_array_equal(X.ravel(), d["x"])
    np.testing.assert_array_equal(Y.ravel(), d["y"])
    nan_ref = np.isnan(d["theta"])
    np.testing.assert_array_equal(np.isnan(res.theta), nan_ref)
    assert (~nan_ref).any()
    assert axial_deg(res.theta[~nan_ref], d["theta"][~nan_ref]).max() < TOL_DEG
    np.testing.assert_allclose(
        res.eccentricity[~nan_ref], d["ecc"][~nan_ref], rtol=0, atol=TOL_ECC
    )
    op = order_parameter(res.theta, p.neighbourhood_radius)[0]
    assert abs(op - float(d["order_parameter"])) < TOL_OP


def test_per_cell_matches_reference_per_label_masks():
    """per_cell_aft (one run on the union, erosion 0) == reference with im_mask = labels == L,
    including NaN for cells whose windows are all within n of the grid edge."""
    d = _load("mask_ws41")
    df = per_cell_aft(d["image"], d["labels"], _params(d))
    got = (
        df.set_index("label").loc[d["label_ids"], "order_parameter"].to_numpy()
    )
    ref = d["label_order_parameter"]
    np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
    ok = np.isfinite(ref)
    assert np.abs(got[ok] - ref[ok]).max() < TOL_OP


def test_disk_masks():
    d = np.load(FIX / "ref_disk_masks.npz")
    for k in d.files:
        np.testing.assert_array_equal(
            _disk_window_mask(int(k[2:])), d[k], err_msg=k
        )


def test_max_deviation_report(capsys):
    """Not an assertion beyond the others: prints the max deviations (pytest -s)."""
    dth, dop = 0.0, 0.0
    for name in CASES:
        d = _load(name)
        p = _params(d)
        res = aft_local_order(d["image"], p, mask=d.get("mask"))
        ok = np.isfinite(d["theta"])
        dth = max(dth, axial_deg(res.theta[ok], d["theta"][ok]).max())
        dop = max(
            dop,
            abs(
                order_parameter(res.theta, p.neighbourhood_radius)[0]
                - float(d["order_parameter"])
            ),
        )
    print(f"max |dtheta| {dth:.3g} deg, max |dOP| {dop:.3g}")
    assert dth < TOL_DEG and dop < TOL_OP
