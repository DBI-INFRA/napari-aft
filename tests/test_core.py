import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import distance_transform_edt

from napari_aft._sample_data import QUADRANT_ANGLES, grating, make_sample
from napari_aft.core import (
    AFTParams,
    aft,
    erode_labels,
    field_aft,
    local_order_grid,
    order_parameter,
    per_cell_aft,
    windows_table,
)
from napari_aft.core.aft import AFTCancelled, aft_local_order, order_null
from napari_aft.core.cells import label_shape
from napari_aft.core.run import (
    PREVIEW_MAX_PX,
    params_record,
    preview_side,
    run,
    run_crop,
    snap_box,
)
from napari_aft.core.vectors import vectors_data


def _axial_diff(a, b):
    """a - b in degrees for axial angles (180° periodic), in [-90, 90)."""
    return (np.asarray(a) - b + 90) % 180 - 90


@pytest.mark.parametrize(
    ("angle", "expected", "tol"),
    [
        (0, 0, 1e-6),
        (45, 45, 1e-6),
        (90, 90, 1e-6),
        (-45, -45, 1e-6),
        (30, 28.5, 0.15),
        (-30, -28.5, 0.15),
        (60, 61.5, 0.15),
    ],
)
def test_grating_angle_convention(angle, expected, tol):
    """README "Validation": +30° -> ~+28.5° (bias toward the axes), 0/45/90 exact. y is UP
    (a +30° grating must not come out as -30°). 90° sits on the (-90, 90] wrap, where
    platform round-off picks either side, so angles are compared axially."""
    _, res = field_aft(grating((256, 256), angle), AFTParams(33))
    got = np.degrees(res.theta[np.isfinite(res.theta)])
    assert got.size == res.theta.size
    assert np.all((got > -90) & (got <= 90))
    d = _axial_diff(got, expected)
    assert abs(np.median(d)) < tol
    assert np.abs(d).max() < max(tol, 1.0)


def test_flat_windows_are_rejected():
    """A saturated patch has only the DC term: no angle, so it must not count as aligned."""
    im = np.random.default_rng(1).normal(100, 10, (200, 200))
    im[50:150, 50:150] = 255.0
    res = aft_local_order(im, AFTParams())
    inside = np.ix_((res.rpos > 70) & (res.rpos < 130), (res.cpos > 70) & (res.cpos < 130))
    assert np.isnan(res.theta[inside]).all()
    assert np.isfinite(res.window_mean[inside]).all()


def test_even_window_made_odd():
    p = AFTParams(window_size=34)
    assert p.window_size == 35 and p.radius == 17 and p.step == 17


def test_erosion_vs_edt():
    _, lab = make_sample(256)
    lab[100:140, 120:136] = 7  # touching neighbour labels
    for r in (0.5, 3, 8.0):
        ref = np.zeros_like(lab)
        for L in np.unique(lab[lab > 0]):
            m = lab == L
            ref[m & (distance_transform_edt(m) > r)] = L
        np.testing.assert_array_equal(erode_labels(lab, r), ref)
    np.testing.assert_array_equal(erode_labels(lab, 0), lab)


def test_erosion_image_edge_does_not_erode():
    lab = np.ones((40, 40), np.int32)
    lab[:, 30:] = 2
    e = erode_labels(lab, 3)
    assert e[0, 0] == 1 and e[39, 0] == 1 and e[0, 26] == 1 and e[0, 27] == 0


def test_order_parameter_grid_edge_nan():
    """Centres within n of the GRID edge never contribute, so a grid with <= 2n rows
    has no centres. Windows at the edge still count as neighbours."""
    th = np.zeros((7, 9))
    med, _, nc, loc = order_parameter(th, 2, return_map=True)
    assert nc == 3 * 5 and med == 1.0
    assert np.isnan(loc[:2]).all() and np.isnan(loc[-2:]).all()
    assert np.isnan(loc[:, :2]).all() and np.isnan(loc[:, -2:]).all()
    assert np.isfinite(loc[2:-2, 2:-2]).all()
    assert order_parameter(np.zeros((4, 9)), 2)[2] == 0
    assert np.isnan(order_parameter(np.zeros((4, 9)), 2)[0])
    # a NaN centre is skipped; a centre with only NaN neighbours is skipped
    th = np.full((5, 5), np.nan)
    th[2, 2] = 0.3
    assert order_parameter(th, 1)[2] == 0
    th[2, 3] = 0.3
    assert order_parameter(th, 1)[2] == 2


def _pairwise_local_order(theta, n):
    """The local order by its definition, neighbour by neighbour (the block sums must equal
    it)."""
    nr, nc = theta.shape
    out = np.full(theta.shape, np.nan)
    for r in range(n, nr - n):
        for c in range(n, nc - n):
            nb = theta[r - n : r + n + 1, c - n : c + n + 1].copy()
            nb[n, n] = np.nan
            v = np.cos(nb - theta[r, c]) ** 2 - 0.5
            if np.isfinite(theta[r, c]) and np.isfinite(v).any():
                out[r, c] = 2 * np.nanmean(v)
    return out


@pytest.mark.parametrize("n", [1, 2, 3])
def test_order_parameter_and_null_match_pairwise(n, monkeypatch):
    rng = np.random.default_rng(n)
    th = rng.uniform(-np.pi / 2, np.pi / 2, (23, 17))
    th[rng.random(th.shape) < 0.4] = np.nan
    th[:9, :9] = 0.2 + rng.normal(0, 0.1, (9, 9))  # an aligned patch
    want = _pairwise_local_order(th, n)
    med, mean, nc, loc = order_parameter(th, n, return_map=True)
    np.testing.assert_array_equal(np.isnan(loc), np.isnan(want))
    np.testing.assert_allclose(loc, want, rtol=0, atol=1e-12)
    v = want[np.isfinite(want)]
    assert nc == v.size
    assert med == pytest.approx(np.median(v), abs=1e-12)
    assert mean == pytest.approx(np.mean(v), abs=1e-12)
    # the null is one permutation per repeat (same generator calls), whatever the batching
    nulls, g = [], np.random.default_rng(7)
    vi = np.nonzero(np.isfinite(th))
    for _ in range(9):
        ts = th.copy()
        ts[vi] = g.permutation(th[vi])
        nulls.append(np.nanmedian(_pairwise_local_order(ts, n)))
    for chunk in (th.size, 4 * th.size, 100 * th.size):
        monkeypatch.setattr(aft, "NULL_CHUNK", chunk)
        got = order_null(th, n, 9, np.random.default_rng(7))
        assert got == pytest.approx(np.median(nulls), abs=1e-12)


def test_cell_at_grid_edge_is_nan():
    im = grating((200, 200), 0)
    lab = np.zeros((200, 200), np.int32)
    lab[:30, :] = 1  # only first grid row -> no OP centre
    lab[60:140, 60:140] = 2
    df = per_cell_aft(im, lab, AFTParams(33, 0.5, 2)).set_index("label")
    assert df.loc[1, "n_windows"] > 0 and np.isnan(df.loc[1, "order_parameter"])
    assert df.loc[2, "order_parameter"] > 0.99


def test_per_cell_columns_and_values():
    im, lab = make_sample()
    df, res, labE = per_cell_aft(
        im, lab, AFTParams(33, erosion_px=16), n_null=5, return_result=True
    )
    cols = [
        "label",
        "n_windows",
        "n_valid_windows",
        "n_order_centres",
        "order_parameter",
        "order_parameter_mean",
        "order_null",
        "order_excess",
        "director_angle_deg",
        "director_coherence_R",
        "circular_spread_deg",
        "mean_eccentricity",
        "area_px",
        "area_eroded_px",
        "touches_border",
        "centroid_x_px",
        "centroid_y_px",
        "cell_long_axis_deg",
        "cell_aspect_ratio",
        "director_vs_long_axis_cos2dtheta",
        "mean_window_vs_long_axis_cos2dtheta",
        "window_size",
        "overlap",
        "neighbourhood_radius",
        "intensity_thresh",
        "eccentricity_thresh",
        "blur_sigma",
        "erosion_px",
    ]
    assert list(df.columns) == cols
    d = df.set_index("label")
    for L, a in QUADRANT_ANGLES.items():
        assert abs(d.loc[L, "director_angle_deg"] - (28.5 if a == 30 else a)) < 0.5
        assert d.loc[L, "order_parameter"] > 0.99
    # a uniform grating is unchanged by permutation: null ~ OP, excess ~ 0
    assert np.allclose(d.order_excess, d.order_parameter - d.order_null)
    assert d.loc[4, "order_parameter"] < 0.2
    assert d.loc[1, "area_px"] == 244 * 244
    w = windows_table(res, labE)
    assert set(w.label) == {1, 2, 3, 4} and list(w.columns[:5]) == [
        "label",
        "row",
        "col",
        "x",
        "y",
    ]
    loc = local_order_grid(res, labE, 2)
    for L in (1, 2, 3):
        inc = labE[np.ix_(res.rpos, res.cpos)] == L
        assert np.isclose(np.nanmedian(loc[inc]), d.loc[L, "order_parameter"])


def test_order_null_isotropic():
    rng = np.random.default_rng(1)
    th = rng.uniform(-np.pi / 2, np.pi / 2, (12, 12))
    assert abs(order_null(th, 2, 20, rng)) < 0.1
    assert np.isnan(order_null(np.full((5, 5), np.nan), 1, 5))


@pytest.mark.parametrize("per_cell", [True, False])
def test_scan_null_equals_run_null(per_cell):
    """A cell's null depends on the seed and its label only: the scan (several radii) gives
    the run's value, and excluding other cells does not change it."""
    from napari_aft.core.scan import scan

    im, lab = make_sample(256)
    lab = lab if per_cell else None
    p = AFTParams(33, neighbourhood_radius=2)
    ref = run(im, lab, p, n_null=10).cells.set_index("label").order_null
    df = scan(im, lab, p, window_sizes=[33], radii=[1, 2], n_null=10)
    got = df[df.neighbourhood_radius == 2].set_index("label").order_null
    np.testing.assert_allclose(got.loc[ref.index], ref, rtol=0, atol=1e-12)
    if per_cell:
        # fewer windows per FFT batch: theta differs by round-off only
        one = run(im, np.where(lab == 2, 2, 0), p, n_null=10).cells
        assert abs(one.order_null.item() - ref.loc[2]) < 1e-12


def test_exclude_border_and_shape():
    lab = np.zeros((100, 100), np.int32)
    lab[0:20, 10:30] = 1
    lab[40:60, 30:80] = 2
    s = label_shape(lab).set_index("label")
    assert s.loc[1, "touches_border"] == 1 and s.loc[2, "touches_border"] == 0
    assert abs(s.loc[2, "cell_long_axis_deg"]) < 1e-9 and s.loc[2, "cell_aspect_ratio"] > 2
    df = per_cell_aft(
        np.random.default_rng(0).random((100, 100)),
        lab,
        AFTParams(15),
        exclude_border=True,
    )
    assert list(df.label) == [2]


@pytest.mark.parametrize("n_null", [0, 5])
def test_all_cells_excluded_keeps_columns(n_null):
    im = np.random.default_rng(0).random((100, 100))
    lab = np.zeros((100, 100), np.int32)
    lab[0:20, 10:30] = 1  # touches the border
    full = per_cell_aft(im, lab, AFTParams(15), n_null=n_null)
    empty = per_cell_aft(im, lab, AFTParams(15), n_null=n_null, exclude_border=True)
    assert empty.empty and list(empty.columns) == list(full.columns)
    assert run(im, lab, AFTParams(15), exclude_border=True).cells.empty


def test_progress_and_cancel():
    im = grating((300, 300), 10)
    calls = []
    aft_local_order(im, AFTParams(21), batch=50, progress=lambda d, t: calls.append((d, t)))
    assert len(calls) > 1 and calls[-1][0] == calls[-1][1]

    def stop(d, t):
        raise AFTCancelled

    with pytest.raises(AFTCancelled):
        aft_local_order(im, AFTParams(21), batch=50, progress=stop)


def test_run_field_and_cells():
    im, lab = make_sample(256)
    r = run(im, None, AFTParams(33))
    assert r.cells.shape[0] == 1 and r.cells.label[0] == 0 and not r.per_cell
    assert np.isclose(r.cells.order_parameter[0], order_parameter(r.result.theta, 2)[0])
    r2 = run(im, lab, AFTParams(33))
    assert r2.per_cell and len(r2.cells) == 4
    rec = params_record(r2.params, image="test")
    assert rec["params_px"]["step_px"] == 16 and rec["params_px"]["neighbourhood_extent_px"] == 80
    assert rec["image"] == "test" and set(rec) == {"params_px", "image"}


def test_preview_crop_side():
    """The preview crop: PREVIEW_MAX_PX per side, less for a dense grid; on the image's
    grid (origin a multiple of the step)."""
    p = AFTParams(33)
    assert preview_side(p) == PREVIEW_MAX_PX == 1024
    dense = AFTParams(17, 0.25)
    assert preview_side(dense) == 128 * 4 + 17
    r0, r1, c0, c1 = snap_box((3000, 3000), (0, 3000, 100, 400), p)
    assert r1 - r0 <= PREVIEW_MAX_PX + p.step and r0 % p.step == 0
    assert (r0 + r1) / 2 == pytest.approx(1500, abs=p.step)
    assert (c0, c1) == (96, 400)
    r0, r1, _, _ = snap_box((3000, 3000), (0, 3000, 0, 3000), dense)
    assert r1 - r0 <= preview_side(dense) + dense.step


def test_run_crop_reads_only_the_crop():
    """A dask plane gives the numpy result, and only crops of the plane are converted."""
    da = pytest.importorskip("dask.array")
    im, lab = make_sample(256)
    p = AFTParams(21, blur_sigma=1.5, erosion_px=2.0)
    box = (60, 180, 50, 170)
    ref = run_crop(im, lab, p, box, exclude_border=True)

    class CropOnly:
        def __init__(self, a):
            self.a, self.shape, self.ndim = a, a.shape, a.ndim

        def __getitem__(self, k):
            return self.a[k]

        def __array__(self, *_, **__):
            raise AssertionError("whole plane converted")

    for wrap in (lambda a: da.from_array(a, chunks=64), CropOnly):
        out = run_crop(wrap(im), wrap(lab), p, box, exclude_border=True)
        assert out.box == ref.box
        np.testing.assert_array_equal(out.result.theta, ref.result.theta)
        np.testing.assert_array_equal(out.local_order, ref.local_order)


def test_preprocess_sigma0_is_identity():
    im = grating((100, 100), 20).astype(np.uint16)
    from napari_aft.core import preprocess

    assert preprocess(im, 0) is im


def test_theta_cache_keeps_latest_blur_only():
    from napari_aft.core.scan import ThetaCache

    cache = ThetaCache(grating((64, 64), 10))
    first = cache.get(17, 1.0)
    cache.get(17, 2.0)
    assert list(cache._pre) == [2.0]
    assert cache.get(17, 1.0) is first


def test_workers_reach_fft_and_keep_results(monkeypatch):
    """``workers`` goes from every entry point down to the FFTs; 1 thread and all cores give
    the same results (to rounding: threaded FFTs need not be bit-identical)."""
    im, lab = make_sample(128)
    p = AFTParams(21, erosion_px=2.0)
    seen = []
    batch_orientation = aft._batch_orientation

    def spy(win, workers):
        seen.append(workers)
        return batch_orientation(win, workers)

    monkeypatch.setattr(aft, "_batch_orientation", spy)

    def same(x, y):
        np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-12)

    def same_frame(x, y):
        pd.testing.assert_frame_equal(x, y, rtol=1e-9, atol=1e-12)

    calls = {
        "run": lambda w: run(im, lab, p, n_null=3, image_b=im.T, workers=w),
        "per_cell_aft": lambda w: per_cell_aft(im, lab, p, workers=w),
        "field_aft": lambda w: field_aft(im, p, workers=w),
        "run_crop": lambda w: run_crop(im, lab, p, (0, 64, 0, 64), workers=w),
    }
    for name, call in calls.items():
        out = {}
        for w in (1, -1):
            seen.clear()
            out[w] = call(w)
            assert seen and set(seen) == {w}, name
        a, b = out[1], out[-1]
        if name == "run":
            same_frame(a.cells, b.cells)
            same_frame(a.windows, b.windows)
            same(a.result_b.theta, b.result_b.theta)
        elif name == "per_cell_aft":
            same_frame(a, b)
        elif name == "field_aft":
            same(a[0], b[0])
            same(a[1].theta, b[1].theta)
        else:
            same(a.result.theta, b.result.theta)


def test_vectors_data():
    """Centred segments of line_frac * step along θ (napari Vectors: start, projection);
    the GUI module re-exports the core function."""
    from napari_aft import _layers

    assert _layers.vectors_data is vectors_data
    p = AFTParams(21)
    r = run(grating((120, 120), 30), None, p)
    data, feats = vectors_data(r, line_frac=0.5)
    ok = np.isfinite(r.result.theta)
    assert data.shape == (ok.sum(), 2, 2) and len(feats) == ok.sum()
    assert list(feats.columns) == [
        "theta_deg",
        "eccentricity",
        "local_order",
        "row",
        "col",
    ]
    assert np.allclose(np.linalg.norm(data[:, 1], axis=1), 0.5 * p.step)
    centre = data[:, 0] + data[:, 1] / 2
    rows, cols = feats["row"].to_numpy(), feats["col"].to_numpy()
    assert np.allclose(centre[:, 0], r.result.rpos[rows])
    assert np.allclose(centre[:, 1], r.result.cpos[cols])
    th = np.radians(feats["theta_deg"].to_numpy())
    assert np.allclose(data[:, 1, 0], -np.sin(th) * 0.5 * p.step)
    assert np.allclose(data[:, 1, 1], np.cos(th) * 0.5 * p.step)


def test_core_imports_no_gui():
    """``napari_aft.core`` (with run, batch, export, vectors) never imports napari / Qt /
    magicgui (fresh interpreter: the test session has them loaded)."""
    code = (
        "import sys\n"
        "import napari_aft.core\n"
        "import napari_aft.core.batch, napari_aft.core.export\n"
        "import napari_aft.core.run, napari_aft.core.scan\n"
        "import napari_aft.core.vectors\n"
        "gui = ('napari', 'qtpy', 'magicgui', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6')\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in gui))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "[]", out.stdout
