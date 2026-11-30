"""The window grid: the window shrinks to the plugin default and the grid of overlapping
windows covers the cell with one direction line each."""

from types import SimpleNamespace

import numpy as np
from common import (
    CELL_VIEW,
    IM,
    MASK,
    START,
    VMAX,
    WIDE,
    WINDOW,
    YELLOW,
    AFTParams,
    aft_local_order,
    captions,
    crop,
    direction,
    ease,
    panel,
    with_holds,
)
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import Polygon, Rectangle

from napari_aft.core.aft import order_parameter
from napari_aft.core.vectors import vectors_data

ZOOM_IN = (3.5, 5.0)  # the view closes in on the window
SHRINK = (5.2, 6.4)  # the window shrinks to the plugin default
STEP0, STEP_DT, N_STEPS = 6.8, 0.4, 4  # the window steps along its row
SPREAD = (9.5, 12.5)  # the view opens to the cell while lines fill the grid
DURATION = 13.5
CAPTIONS = [
    (0.0, "AFT finds a direction like this for every window."),
    (2.5, "Depending on fiber size, windows can be smaller and can overlap."),
    (8.5, "Each window adds one line to the map of fiber directions."),
]
HOLDS = [(2.4, 1.8)]

# the plugin's default run on the sample, shared with scene_order
PARAMS = AFTParams()
RES = aft_local_order(IM, PARAMS, mask=MASK)
OP, _, _, LOCAL = order_parameter(RES.theta, PARAMS.neighborhood_radius, return_map=True)
_data, FEATS = vectors_data(SimpleNamespace(result=RES, local_order=LOCAL))
SEGS = np.stack([_data[:, 0], _data[:, 0] + _data[:, 1]], axis=1)[..., ::-1]  # (N, 2, (x, y))
CENTERS = SEGS.mean(axis=1)
# end view (x, y, half width): in the whole cell the lines are too short to read
MID = np.array([600.0, 570.0, 260.0])
GRID_IJ = FEATS[["row", "col"]].to_numpy()


def segment_index(i, j):
    """Index in SEGS of the window at grid row ``i``, column ``j``."""
    return int(np.flatnonzero((GRID_IJ[:, 0] == i) & (GRID_IJ[:, 1] == j))[0])


def square(x, y, side):
    """Corners of an axis-aligned square of ``side`` px centered on (x, y)."""
    h = side / 2
    return [(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]


def build(fig):
    ax = panel(fig, WIDE)
    ax.imshow(IM, cmap="gray", vmin=0, vmax=VMAX)
    show_caption = captions(fig, CAPTIONS)

    step, ws = PARAMS.step, PARAMS.window_size
    i0 = int(np.argmin(abs(RES.rpos - START[0])))
    j0 = int(np.argmin(abs(RES.cpos - START[1])))
    path = [segment_index(i0, j0 + k) for k in range(N_STEPS)]  # the windows the box visits
    x0, y0 = CENTERS[path[0]]
    theta_big, _ = direction(crop(START))
    theta_small = RES.theta[i0, j0]
    half_small = np.hypot(*(SEGS[path[0], 1] - SEGS[path[0], 0])) / 2

    lines = LineCollection(SEGS, colors="none", capstyle="round")
    ax.add_collection(lines)
    yellow = np.array(to_rgba(YELLOW))
    rgba = np.tile(yellow, (len(SEGS), 1))
    # the wave of new lines spreads from the first window
    dist = np.hypot(*(CENTERS - (x0, y0)).T)
    reach = dist.max() + 3 * step

    one = ax.plot([], [], color=YELLOW, solid_capstyle="round")[0]
    box = Polygon(square(*START[::-1], WINDOW), closed=True, fill=False, ec=YELLOW, lw=2.5)
    ax.add_patch(box)
    ghosts = [
        Polygon(square(*CENTERS[k], ws), closed=True, fill=False, ec=YELLOW, lw=1.5) for k in path
    ]
    for g in ghosts:
        ax.add_patch(g)
    # the strip shared by the first two windows
    overlap = Rectangle((x0 + step - ws / 2, y0 - ws / 2), ws - step, ws, fc="#4cc9f0", alpha=0.35)
    ax.add_patch(overlap)

    (cx0, cx1), (cy1, cy0) = CELL_VIEW["xlim"], CELL_VIEW["ylim"]
    wide = np.array([(cx0 + cx1) / 2, (cy0 + cy1) / 2, (cx1 - cx0) / 2])
    close = np.array([x0 + 1.5 * step, y0, 75.0])

    def draw(t):
        z, b = ease(t, ZOOM_IN), ease(t, SPREAD)
        start, end = (wide, close) if b == 0 else (close, MID)
        a = z if b == 0 else b
        cx, cy = start[:2] + a * (end[:2] - start[:2])
        half = start[2] * (end[2] / start[2]) ** a
        ax.set(xlim=(cx - half, cx + half), ylim=(cy + half, cy - half))
        lw = 3 + 2.5 * (z - b)

        # the box and its line shrink from the teaching window to the default window
        s = ease(t, SHRINK)
        bx = START[1] + s * (x0 - START[1])
        by = START[0] + s * (y0 - START[0])
        th = theta_big + s * (theta_small - theta_big)
        hl = 0.4 * WINDOW + s * (half_small - 0.4 * WINDOW)
        k = int(np.clip((t - STEP0) // STEP_DT, 0, N_STEPS - 1))
        stepping = t >= STEP0
        if stepping:
            bx, by = CENTERS[path[k]]
        box.set_xy(square(bx, by, WINDOW + s * (ws - WINDOW)))
        box.set_visible(t < STEP0 + N_STEPS * STEP_DT)
        one.set_data(
            [bx - hl * np.cos(th), bx + hl * np.cos(th)],
            [by + hl * np.sin(th), by - hl * np.sin(th)],
        )
        one.set_visible(not stepping)
        one.set_linewidth(lw)

        # each visited window leaves its line and an outline that fades
        for n, g in enumerate(ghosts):
            age = t - (STEP0 + (n + 1) * STEP_DT)
            g.set_visible(0 <= age < 1.6)
            g.set_alpha(np.clip(1 - age / 1.6, 0, 1) * 0.8)
        overlap.set_visible(STEP0 + STEP_DT <= t < STEP0 + 3 * STEP_DT)

        shown = np.zeros(len(SEGS))
        shown[path[: k + 1]] = stepping
        r = ease(t, SPREAD) * reach
        shown = np.maximum(shown, np.clip((r - dist) / (3 * step), 0, 1))
        rgba[:, 3] = shown
        lines.set_color(rgba)
        lines.set_linewidth(lw)
        show_caption(t)

    return with_holds(HOLDS, DURATION, draw)
