"""Co-orientation of two channels (not in reference AFT): agreement on known inputs, NaN
handling, the permutation null, parity with a transliteration of the project's
``cross_channel_agreement.py``, and single-channel outputs unchanged. Synthetic data only."""

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter

from napari_aft._sample_data import grating, make_sample
from napari_aft.core import AFTParams, agreement, angle_difference
from napari_aft.core.aft import aft_local_order
from napari_aft.core.cells import prepare_labels
from napari_aft.core.coorient import (
    CELL_COLS,
    NULL_COLS,
    WINDOW_COLS,
    agreement_null,
    check_same_grid,
    coorientation_table,
)
from napari_aft.core.export import cells_frame, windows_frame
from napari_aft.core.progress import drain as _drain
from napari_aft.core.run import iter_run, run


def _noise(shape, seed, sigma=1.5):
    rng = np.random.default_rng(seed)
    return (100 + 300 * gaussian_filter(rng.normal(size=shape), sigma)).astype(
        np.float32
    )


@pytest.fixture(scope="module")
def two_channels():
    """Quadrant sample (A) and the same fibres with independent noise (B), plus labels."""
    im, lab = make_sample(256)
    b = im + np.random.default_rng(7).normal(0, 40, im.shape).astype(
        np.float32
    )
    return im, b, lab


def test_identical_channels_agree_exactly(two_channels):
    im, _, lab = two_channels
    r = run(im, lab, AFTParams(33, erosion_px=4), n_null=3, image_b=im)
    c = r.cells
    assert (c.agreement_cos2d == 1).all() and (
        c.median_abs_diff_deg == 0
    ).all()
    assert list(c.n_coorient_windows) == list(c.n_valid_windows)
    assert (r.windows.angle_diff_deg == 0).all()
    assert (r.windows.cos2_angle_diff == 1).all()
    np.testing.assert_array_equal(r.windows.theta_b_rad, r.windows.theta_rad)
    f = run(im, None, AFTParams(33), image_b=im).cells
    assert list(f.label) == [0] and f.agreement_cos2d.item() == 1
    assert f.n_coorient_windows.item() == f.n_valid_windows.item()


def test_orthogonal_gratings():
    """0° vs 90° fibres: cos 2Δθ = −1 and |Δθ| = 90° in every window (90° may come out as
    ±90°; the axial difference is 90° either way)."""
    a, b = grating((256, 256), 0), grating((256, 256), 90)
    r = run(a, None, AFTParams(33), image_b=b)
    row = r.cells.iloc[0]
    assert row.n_coorient_windows == r.result.theta.size
    assert row.agreement_cos2d == pytest.approx(-1, abs=1e-9)
    assert row.median_abs_diff_deg == pytest.approx(90, abs=1e-6)
    np.testing.assert_allclose(np.abs(r.windows.angle_diff_deg), 90, atol=1e-6)
    np.testing.assert_allclose(r.coorientation, -1, atol=1e-9)
    # 0° vs 45° (both read exactly): cos 90° = 0, |Δθ| = 45°
    r = run(a, None, AFTParams(33), image_b=grating((256, 256), 45))
    assert r.cells.agreement_cos2d.item() == pytest.approx(0, abs=1e-6)
    assert r.cells.median_abs_diff_deg.item() == pytest.approx(45, abs=1e-4)


def test_independent_noise_is_unrelated():
    """Two independent isotropic noise fields: agreement ~ 0, median |Δθ| ~ 45°."""
    shape = (512, 512)
    r = run(_noise(shape, 1), None, AFTParams(33), image_b=_noise(shape, 2))
    row = r.cells.iloc[0]
    assert row.n_coorient_windows == 30 * 30
    assert abs(row.agreement_cos2d) < 0.1
    assert row.median_abs_diff_deg == pytest.approx(45, abs=6)


def test_nan_handling():
    a = np.radians([10.0, 20.0, np.nan, 40.0, -80.0])
    b = np.radians([10.0, np.nan, 30.0, 40.0, 80.0])
    n, cos2d, med = agreement(a, b)
    d = np.radians([0.0, 0.0, -160.0])  # -80 vs 80 is 20° apart axially
    assert n == 3
    assert cos2d == pytest.approx(np.mean(np.cos(2 * d)))
    assert med == pytest.approx(0.0)
    assert np.degrees(angle_difference(a, b))[4] == pytest.approx(20)
    assert np.isnan(angle_difference(a, b)[[1, 2]]).all()
    assert agreement([np.nan], [0.1])[0] == 0
    assert np.isnan(agreement([np.nan], [0.1])[1:]).all()
    assert agreement([], [])[0] == 0
    assert np.isnan(agreement_null([0.1], [0.2], 10))  # one window
    assert np.isnan(agreement_null(a, b, 0))


def test_nan_windows_and_empty_cells(two_channels):
    """Windows rejected in either channel (eccentricity threshold, intensity threshold) are
    left out; a cell without windows gets n 0 and NaN."""
    im, b, lab = two_channels
    lab = lab.astype(np.int32)
    lab[100:104, 100:104] = 9  # smaller than a window: no window centre in it
    b = b.copy()
    b[:140, :140] = (
        0  # B's windows of cell 1 are below the intensity threshold
    )
    p = AFTParams(33, intensity_thresh=1.0, eccentricity_thresh=0.05)
    r = run(im, lab, p, n_null=3, image_b=b)
    c = r.cells.set_index("label")
    both = np.isfinite(r.result.theta) & np.isfinite(r.result_b.theta)
    assert c.n_coorient_windows.sum() == both.sum()
    assert np.isfinite(r.result.theta).sum() > both.sum()
    assert c.loc[1, "n_coorient_windows"] == 0
    assert np.isnan(c.loc[1, ["agreement_cos2d", "median_abs_diff_deg"]]).all()
    assert np.isnan(c.loc[1, NULL_COLS]).all()
    assert c.loc[9, "n_windows"] == c.loc[9, "n_coorient_windows"] == 0
    assert np.isfinite(c.loc[[2, 3, 4], "agreement_cos2d"]).all()
    w = r.windows
    nan_b = w.theta_b_rad.isna()
    assert nan_b.any() and w.angle_diff_deg[nan_b].isna().all()
    assert w.cos2_angle_diff[nan_b].isna().all()


def _script_rows(rpos, cpos, th, thB, labE, ws, b):
    """Transliteration of ``cross_channel_agreement.py`` (its loop over one grid of
    ``_grids.npy``; the CSV written there is this list of rows)."""
    rows = []
    wl = labE[np.ix_(rpos, cpos)]
    for L in np.unique(wl):
        if L == 0:
            continue
        m = (wl == L) & ~np.isnan(th) & ~np.isnan(thB)
        d = th[m] - thB[m]
        ad = np.degrees(np.abs(np.angle(np.exp(2j * d))) / 2)
        rows.append(
            {
                "window_size": ws,
                "blur_sigma": b,
                "label": int(L),
                "n": int(m.sum()),
                "agreement_cos2d": float(np.mean(np.cos(2 * d)))
                if m.any()
                else np.nan,
                "median_abs_diff_deg": float(np.median(ad))
                if m.any()
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    "params",
    [
        AFTParams(33, erosion_px=4),
        AFTParams(25, blur_sigma=1.0, erosion_px=6, eccentricity_thresh=0.05),
    ],
)
def test_parity_with_project_script(two_channels, params):
    """The project script on the θ grids of both channels (AFT on the union of the eroded
    labels, as aft_param_scan.py) gives exactly the per-cell values of a two-channel run."""
    im, b, lab = two_channels
    _, _, labE = prepare_labels(lab, params)
    ra = aft_local_order(im, params, mask=labE > 0)
    rb = aft_local_order(b, params, mask=labE > 0)
    ref = _script_rows(
        ra.rpos,
        ra.cpos,
        ra.theta,
        rb.theta,
        labE,
        params.window_size,
        params.blur_sigma,
    )
    assert len(ref) == 4
    got = run(im, lab, params, image_b=b).cells.set_index("label")
    ref = ref.set_index("label")
    np.testing.assert_array_equal(
        got.loc[ref.index, "n_coorient_windows"], ref.n
    )
    for k in ("agreement_cos2d", "median_abs_diff_deg"):
        np.testing.assert_array_equal(got.loc[ref.index, k], ref[k])
    co = coorientation_table(ra, rb, labE, ref.index.to_numpy())
    np.testing.assert_array_equal(co.agreement_cos2d, ref.agreement_cos2d)
    # per window: |angle_diff_deg| is the script's ad
    w = run(im, lab, params, image_b=b).windows
    th, thb = w.theta_rad.to_numpy(), w.theta_b_rad.to_numpy()
    ad = np.degrees(np.abs(np.angle(np.exp(2j * (th - thb)))) / 2)
    np.testing.assert_allclose(np.abs(w.angle_diff_deg), ad, atol=1e-12)
    np.testing.assert_array_equal(w.cos2_angle_diff, np.cos(2 * (th - thb)))


def test_permutation_null(two_channels):
    """The null is the agreement of the two angle distributions without window-by-window
    correspondence: close to Re(z̄_A conj z̄_B) (z̄ = mean exp(2iθ)), so a cell whose fibres
    are aligned in both channels has a null near its agreement and an excess near 0; in the
    noise quadrant the excess is large (only window-level co-variation)."""
    im, b, lab = two_channels
    r = run(im, lab, AFTParams(33, erosion_px=4), n_null=50, image_b=b)
    c = r.cells.set_index("label")
    wl = r.eroded[np.ix_(r.result.rpos, r.result.cpos)]
    for L in (1, 2, 3, 4):
        m = (
            (wl == L)
            & np.isfinite(r.result.theta)
            & np.isfinite(r.result_b.theta)
        )
        za = np.mean(np.exp(2j * r.result.theta[m]))
        zb = np.mean(np.exp(2j * r.result_b.theta[m]))
        assert c.loc[L, "agreement_null"] == pytest.approx(
            np.real(za * np.conj(zb)), abs=0.05
        )
    assert c.loc[1, "agreement_excess"] < 0.05
    assert c.loc[4, "agreement_excess"] > 0.3
    np.testing.assert_allclose(
        c.agreement_excess, c.agreement_cos2d - c.agreement_null
    )
    again = run(im, lab, AFTParams(33, erosion_px=4), n_null=50, image_b=b)
    pd.testing.assert_frame_equal(again.cells, r.cells)  # seeded


def test_single_channel_outputs_unchanged(two_channels, tmp_path):
    """A second channel only appends columns: the single-channel columns (incl. the order
    null, which has its own random stream) are identical, and dropping the appended columns
    gives the single-channel files byte for byte (with and without µm columns)."""
    im, b, lab = two_channels
    p = AFTParams(33, erosion_px=4)
    for labels in (lab, None):
        one = run(im, labels, p, n_null=5)
        two = run(im, labels, p, n_null=5, image_b=b)
        assert one.result_b is None and one.coorientation is None
        assert list(two.cells.columns) == [
            *one.cells.columns,
            *CELL_COLS,
            *NULL_COLS,
        ]
        assert list(two.windows.columns) == [
            *one.windows.columns,
            *WINDOW_COLS,
        ]
        for um in (None, 0.5):
            for frame, cols in (
                (cells_frame, CELL_COLS + NULL_COLS),
                (windows_frame, WINDOW_COLS),
            ):
                assert (
                    frame(two, um_per_px=um).drop(columns=cols).to_csv()
                    == frame(one, um_per_px=um).to_csv()
                )
    no_null = run(im, lab, p, image_b=b)
    assert not set(NULL_COLS) & set(no_null.cells.columns)


def test_progress_errors_and_grid_check(two_channels):
    im, b, lab = two_channels
    p = AFTParams(33)
    seen = []
    gen = iter_run(im, lab, p, image_b=b)
    r = _drain(gen, lambda d, t: seen.append((d, t)))
    n = int(r.result.in_mask.sum())
    assert {t for _, t in seen} == {2 * n}
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)
    assert seen[-1] == (2 * n, 2 * n) and (n, 2 * n) in seen
    with pytest.raises(ValueError, match="second channel"):
        run(im, lab, p, image_b=b[:-1])
    ra = aft_local_order(im, p)
    with pytest.raises(ValueError, match="same window grid"):
        check_same_grid(ra, aft_local_order(im, AFTParams(25)))
    with pytest.raises(ValueError, match="same window grid"):
        check_same_grid(ra, aft_local_order(im, p, mask=lab > 0))
