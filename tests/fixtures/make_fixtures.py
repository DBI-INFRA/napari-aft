#!/usr/bin/env python
"""Generate the reference fixtures (``*.npz``) from the UNMODIFIED reference ``AFT_tools.py``.

Run once, in an environment with the reference's dependencies (cv2, scikit-image, scipy,
matplotlib, pandas)::

    python tests/fixtures/make_fixtures.py /path/to/AFT-Alignment_by_Fourier_Transform/Python_implementation

The reference is https://github.com/OakesLab/AFT-Alignment_by_Fourier_Transform (MIT). The
tests only read the ``.npz`` files, so cv2 is not needed at test time.

Cases (small synthetic crops, generated here from fixed seeds):

* ``grating30``      : +30° cosine grating, ws 33, overlap 0.5, nrad 2 (sign / convention).
* ``lines_ws35``     : blurred line segments + noise as uint16, ws 35 (even-sized disk kernel,
                       half-pixel offset), overlap 0.75, intensity thresh 75, ecc thresh 0.8.
* ``noise_ws34``     : smoothed isotropic noise, EVEN ws 34 (made odd -> 35), nrad 1.
* ``mask_ws41``      : half 0° / half 60° grating, a 3-label image; whole-image run with the
                       union mask and one reference run per label (im_mask = labels == L),
                       ws 41, nrad 2, intensity thresh 90 (a dim corner
                       fails it).
* ``disk_masks``     : the reference's cv2-filtered window mask for window sizes 5..69.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
import AFT_tools as ref  # the unmodified reference
import cv2
from scipy.ndimage import gaussian_filter
from skimage.morphology import disk

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(2021)


def grating(shape, a_deg, period=8.0):
    a = np.radians(a_deg)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
    return 100 + 50 * np.cos(
        2 * np.pi * (xx * np.sin(a) + yy * np.cos(a)) / period
    )


def lines(shape, a_deg, n=120, length=40, sigma=1.2, noise=5.0):
    a = np.radians(a_deg)
    im = np.zeros(shape)
    d = np.array([np.cos(a), -np.sin(a)])
    for _ in range(n):
        c = rng.uniform(0, shape[1], 2)
        for t in np.linspace(-length / 2, length / 2, int(length * 2)):
            x, y = c + t * d
            if 0 <= x < shape[1] and 0 <= y < shape[0]:
                im[int(y), int(x)] = 1
    return gaussian_filter(im, sigma) * 400 + 20 + rng.normal(0, noise, shape)


def run(
    name, im, ws, overlap, nrad, ithr=0.0, ethr=0.0, mask=None, labels=None
):
    x, y, _, _, theta, ecc = ref.image_local_order(
        im,
        window_size=ws,
        overlap=overlap,
        im_mask=mask,
        intensity_thresh=ithr,
        eccentricity_thresh=ethr,
    )
    op = ref.calculate_order_parameter(theta, nrad)
    out = {
        "image": im,
        "window_size": ws,
        "overlap": overlap,
        "neighbourhood_radius": nrad,
        "intensity_thresh": ithr,
        "eccentricity_thresh": ethr,
        "x": np.asarray(x),
        "y": np.asarray(y),
        "theta": theta,
        "ecc": ecc,
        "order_parameter": op,
    }
    if mask is not None:
        out["mask"] = mask
    if labels is not None:
        out["labels"] = labels
        ids = np.unique(labels[labels > 0])
        out["label_ids"] = ids
        out["label_order_parameter"] = np.array(
            [
                ref.calculate_order_parameter(
                    ref.image_local_order(
                        im,
                        window_size=ws,
                        overlap=overlap,
                        im_mask=labels == L,
                        intensity_thresh=ithr,
                        eccentricity_thresh=ethr,
                    )[4],
                    nrad,
                )
                for L in ids
            ]
        )
    np.savez_compressed(OUT / f"ref_{name}.npz", **out)
    print(
        f"{name:12s} grid {theta.shape} valid {np.isfinite(theta).sum():4d} OP {op:.6f}"
    )


run("grating30", grating((160, 160), 30).astype(np.float32), 33, 0.5, 2)
run(
    "lines_ws35",
    np.clip(lines((180, 180), 25), 0, 65535).astype(np.uint16),
    35,
    0.75,
    2,
    ithr=75,
    ethr=0.8,
)
run(
    "noise_ws34",
    (100 + 300 * gaussian_filter(rng.normal(size=(150, 150)), 1.5)).astype(
        np.float32
    ),
    34,
    0.5,
    1,
)
half = grating((200, 200), 0)
half[:, 100:] = grating((200, 200), 60)[:, 100:]
half[140:, :70] *= 0.5  # dim corner: fails the intensity threshold
half += rng.normal(0, 3, half.shape)
lab = np.zeros((200, 200), np.uint16)
lab[10:95, 10:190] = 1
lab[105:190, 10:95] = 2
yy, xx = np.mgrid[0:200, 0:200]
lab[(yy - 148) ** 2 + (xx - 148) ** 2 < 42**2] = 3
run(
    "mask_ws41",
    half.astype(np.float32),
    41,
    0.5,
    2,
    ithr=90,
    mask=lab > 0,
    labels=lab,
)

masks = {}
for ws in range(5, 70, 2):
    r = ws // 2
    d = np.zeros((ws, ws))
    d[r, r] = 1
    masks[f"ws{ws}"] = np.rint(cv2.filter2D(d, -1, disk(r * 0.5))) == 1
np.savez_compressed(OUT / "ref_disk_masks.npz", **masks)
print("disk masks", len(masks), "->", OUT)
