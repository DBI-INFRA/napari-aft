"""Synthetic sample: four quadrants with known fibre angles plus isotropic noise.

Angles use the AFT convention (degrees counter-clockwise from +x, y UP on screen). Generated
locally (no download), plain px (no scale or units). Expected AFT output with the reference
parameters (33 px window): the 0° and -45° quadrants are exact, +30° reads about +28.5° (the
estimator's known bias toward the image axes), the noise quadrant has an order parameter near 0.
"""

from __future__ import annotations

import numpy as np

QUADRANT_ANGLES = {
    1: 0.0,
    2: 30.0,
    3: -45.0,
}  # label -> fibre angle (deg); label 4 = noise


def grating(
    shape: tuple[int, int], angle_deg: float, period: float = 8.0
) -> np.ndarray:
    """Cosine grating whose stripes (fibres) run at ``angle_deg`` (AFT convention): along
    (cos a, -sin a) in (x, y-down) image coordinates; intensity varies along the normal."""
    a = np.radians(angle_deg)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
    return 100 + 50 * np.cos(
        2 * np.pi * (xx * np.sin(a) + yy * np.cos(a)) / period
    )


def make_sample(n: int = 512, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(image float32 (n, n), labels uint16): quadrants 1-3 gratings, 4 smoothed noise; labels
    are the quadrants with a 12 px gap (not touching each other)."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    h = n // 2
    im = np.zeros((n, n))
    quads = {
        1: (slice(0, h), slice(0, h)),
        2: (slice(0, h), slice(h, n)),
        3: (slice(h, n), slice(0, h)),
        4: (slice(h, n), slice(h, n)),
    }
    for L, a in QUADRANT_ANGLES.items():
        im[quads[L]] = grating((n, n), a)[quads[L]]
    im[quads[4]] = (
        100 + 300 * gaussian_filter(rng.normal(size=(n, n)), 1.5)[quads[4]]
    )
    im += rng.normal(0, 2, im.shape)
    lab = np.zeros((n, n), np.uint16)
    g = 6
    for L, (r, c) in quads.items():
        lab[r.start + g : r.stop - g, c.start + g : c.stop - g] = L
    return im.astype(np.float32), lab


def make_gratings_sample():
    """napari sample-data contribution: image + quadrant labels (plain px, no scale)."""
    im, lab = make_sample()
    return [
        (im, {"name": "aft_gratings", "colormap": "gray"}, "image"),
        (lab, {"name": "aft_gratings_quadrants", "opacity": 0.3}, "labels"),
    ]
