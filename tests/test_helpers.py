"""Small core helpers: progress generators, the NaN-ignoring median and output stems."""

import numpy as np

from napari_aft.core.aft import nan_median
from napari_aft.core.export import run_stem
from napari_aft.core.progress import drain, scaled


def _steps(n, result):
    for k in range(n):
        yield k + 1, n
    return result


def test_drain_and_scaled():
    seen = []
    assert drain(_steps(3, "r"), lambda d, t: seen.append((d, t))) == "r"
    assert seen == [(1, 3), (2, 3), (3, 3)]

    def outer():
        res = yield from scaled(_steps(4, "x"), 1000, 999, 2000)
        return res

    gen, steps = outer(), []
    assert drain(gen, lambda d, t: steps.append((d, t))) == "x"
    assert steps == [(1000 + 999 * k // 4, 2000) for k in (1, 2, 3, 4)]


def test_nan_median():
    assert nan_median([1.0, np.nan, 3.0]) == 2.0
    assert np.isnan(nan_median([np.nan, np.nan])) and np.isnan(nan_median([]))


def test_run_stem():
    assert run_stem("my image.tif", None) == "my_image.tif"
    assert run_stem("a/b", 2) == "a_b_C2"
