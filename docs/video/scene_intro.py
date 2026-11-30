"""Opening scene: two cells and their order parameters, then the sample cell alone and a zoom
into one window."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import (
    CELL_VIEW,
    IM,
    MASK,
    PX,
    START,
    TITLE_SIZE,
    VMAX,
    WIDE,
    WINDOW,
    YELLOW,
    AFTParams,
    H,
    aft_local_order,
    captions,
    ease,
    panel,
    slot,
    with_holds,
)
from matplotlib.patches import Rectangle
from scipy.ndimage import binary_fill_holes, gaussian_filter, label
from skimage.filters import threshold_otsu

from napari_aft.core.aft import order_parameter

# A live fibroblast with less aligned fibres: frame 90 of fig8/actin_live.tiff from the paper's
# data (doi:10.6084/m9.figshare.15326472, CC BY 4.0), minus its minimum so it fits in 8 bits.
OTHER = Path(__file__).parent / "actin_live_frame90.png"

SCORES = (3.5, 4.3)  # the two order parameters appear
FADE = (9.3, 9.9)  # the second cell and the scores fade out
MOVE = (9.9, 10.9)  # the sample cell moves to the centre
BOX_IN = 11.1  # the window box appears on the cell
ZOOM = (12.1, 15.1)  # the view closes in on the window and moves to the window's slot
DURATION = 16.6
CAPTIONS = [
    (0.0, "How aligned are the actin fibers in these cells?"),
    (3.0, "AFT, introduced by Marcotti et al. in 2021, quantifies fiber alignment."),
    (6.5, "1 means all fibers run parallel. 0 means they share no direction."),
    (BOX_IN, "AFT looks at one small window of the image at a time."),
]
HOLDS = [(2.9, 1.2), (6.4, 2.2), (9.2, 1.5)]


def pair(i, side=640):
    """Figure rectangle of cell ``i`` (0 left, 1 right) of the side-by-side pair."""
    w, h = side / PX[0], side / PX[1]
    return [0.27 + 0.46 * i - w / 2, 0.62 - h / 2, w, h]


def cell_mask(im):
    """Otsu threshold of the smoothed image, holes filled, largest object kept."""
    s = gaussian_filter(im, 3)
    lab, _ = label(binary_fill_holes(s > threshold_otsu(s)))
    return lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1


def score(im, mask):
    """Order parameter with the plugin defaults, as in scene_grid."""
    p = AFTParams()
    return order_parameter(aft_local_order(im, p, mask=mask).theta, p.neighbourhood_radius)[0]


def view(mask, pad=20):
    """Axes limits of a square around ``mask``."""
    r, c = np.nonzero(mask)
    half = max(np.ptp(r), np.ptp(c)) / 2 + pad
    y, x = (r.min() + r.max()) / 2, (c.min() + c.max()) / 2
    return {"xlim": (x - half, x + half), "ylim": (y + half, y - half)}


def add_score(fig, i, op):
    """The order parameter under cell ``i``. Returns its two texts."""
    x = pair(i)[0] + pair(i)[2] / 2
    kw = {"ha": "center", "va": "center", "color": "white", "alpha": 0}
    return [
        fig.text(x, 0.295, "order parameter", fontsize=TITLE_SIZE, **kw),
        fig.text(x, 0.235, f"{op:.2f}", fontsize=48, **kw),
    ]


def add_cells(fig):
    """The two cells side by side with their order parameters, which start hidden. Returns
    the sample cell's axes, the other cell's image and the score texts."""
    other = plt.imread(OTHER).astype(np.float64)
    other_mask = cell_mask(other)
    ax2 = panel(fig, pair(1))
    vmin = np.percentile(other[~other_mask], 99)  # camera background shows as black
    im2 = ax2.imshow(other, cmap="gray", vmin=vmin, vmax=np.percentile(other[other_mask], 99.5))
    ax2.set(**view(other_mask))
    texts = add_score(fig, 0, score(IM, MASK)) + add_score(fig, 1, score(other, other_mask))

    ax = panel(fig, pair(0))
    ax.imshow(IM, cmap="gray", vmin=0, vmax=VMAX)
    ax.set(**CELL_VIEW)
    return ax, im2, texts


def build(fig):
    ax, im2, texts = add_cells(fig)
    r, c = START
    box = Rectangle((c - H - 0.5, r - H - 0.5), WINDOW, WINDOW, fill=False, ec=YELLOW, lw=2.5)
    ax.add_patch(box)
    show_caption = captions(fig, CAPTIONS)
    # view centre and half width, from the cell's bounding box to the window
    (x0, x1), (y1, y0) = CELL_VIEW["xlim"], CELL_VIEW["ylim"]
    wide = np.array([(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2])
    close = np.array([c, r, WINDOW / 2])

    def draw(t):
        f, m, a = ease(t, FADE), ease(t, MOVE), ease(t, ZOOM)
        im2.set_alpha(1 - f)
        for text in texts:
            text.set_alpha(ease(t, SCORES) * (1 - f))
        # the half width shrinks geometrically, so the zoom has an even pace
        cx, cy = wide[:2] + a * (close[:2] - wide[:2])
        half = wide[2] * (close[2] / wide[2]) ** a
        ax.set(xlim=(cx - half, cx + half), ylim=(cy + half, cy - half))
        rect = np.array(pair(0)) + m * (np.array(WIDE) - pair(0))
        ax.set_position(rect + a * (np.array(slot(0)) - rect))
        ax.title.set_text("Window" if a == 1 else "")
        box.set_visible(t >= BOX_IN)
        show_caption(t)

    return with_holds(HOLDS, DURATION, draw)
