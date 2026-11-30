"""From directions to one number: each window's local order from its 5 x 5 neighbourhood, the
local order of every window, and their median, the order parameter."""

import numpy as np
from common import (
    CELL_VIEW,
    IM,
    PX,
    TITLE_SIZE,
    VMAX,
    WIDE,
    YELLOW,
    captions,
    ease,
    panel,
    with_holds,
)
from matplotlib import colormaps
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import Polygon
from scene_grid import GRID_IJ, LOCAL, MID, OP, PARAMS, RES, SEGS, segment_index, square

MOVE = (1.0, 2.2)  # the cell moves left and the neighbourhood detail appears
SCORE = (4.0, 5.0)  # the neighbours take the colour of their agreement with the centre
MEAN = 7.5  # the local order of the first neighbourhood
PAN = (8.5, 11.5)  # the highlight glides to the second neighbourhood
ALL = (15.0, 16.0)  # every line takes the colour of its local order
OUT = (18.5, 20.0)  # the view opens to the whole cell and the marker finds the median
DURATION = 21.5
CAPTIONS = [
    (0.0, "Next, AFT compares each window with its neighbors."),
    (3.0, "AFT scores each neighbor by how well its direction agrees with the center."),
    (6.5, "Their average score is the window's local order."),
    (11.0, "Where fibers cross, neighbors disagree and the local order is lower."),
    (14.0, "Every window gets a local order, shown here in color."),
    (17.5, "The median over all windows is the cell's order parameter."),
]
HOLDS = [(2.9, 1.3), (3.9, 0.9), (6.4, 1.5), (13.9, 2.5), (17.4, 1.0), (21.4, 0.9)]

N = PARAMS.neighbourhood_radius
HOODS = [(34, 27), (37, 46)]  # grid (row, col): the first window of the video, crossing fibres
CYAN = "#4cc9f0"
VIRIDIS = colormaps["viridis"]
GREY = (0.5, 0.5, 0.5, 1.0)  # the plugin's colour for windows without a local order

SIDE = 740  # px, the two panels side by side
LEFT = [60 / PX[0], 0.57 - SIDE / 2 / PX[1], SIDE / PX[0], SIDE / PX[1]]
RIGHT = [860 / PX[0], LEFT[1], LEFT[2], LEFT[3]]


def hood(i, j):
    """Segment indices of the window at grid (i, j) and of its neighbours, and the neighbours'
    agreement with it, cos 2(theta_nb - theta_c). Checks that their mean is the local order."""
    near = (abs(GRID_IJ[:, 0] - i) <= N) & (abs(GRID_IJ[:, 1] - j) <= N)
    centre = segment_index(i, j)
    nbs = np.flatnonzero(near & (np.arange(len(SEGS)) != centre))
    score = np.cos(2 * (RES.theta[tuple(GRID_IJ[nbs].T)] - RES.theta[i, j]))
    assert len(nbs) == (2 * N + 1) ** 2 - 1 and np.isclose(score.mean(), LOCAL[i, j])
    return centre, nbs, score


def on_path(p):
    """Grid (row, col) of the window nearest the block centre at fraction ``p`` of the pan."""
    (i0, j0), (i1, j1) = HOODS
    return round(i0 + p * (i1 - i0)), round(j0 + p * (j1 - j0))


def view(ax, x, y, half):
    ax.set(xlim=(x - half, x + half), ylim=(y + half, y - half))


def fade(artists, a):
    for art in artists:
        art.set_alpha(a)
        art.set_visible(a > 0)


def build(fig):
    show_caption = captions(fig, CAPTIONS)
    step = PARAMS.step
    yellow, cyan = np.array(to_rgba(YELLOW)), np.array(to_rgba(CYAN))

    cell = panel(fig, WIDE)
    cell.imshow(IM, cmap="gray", vmin=0, vmax=VMAX)
    lines = LineCollection(SEGS, colors=YELLOW, capstyle="round", lw=3)
    cell.add_collection(lines)
    local = np.array(
        [GREY if np.isnan(v) else VIRIDIS(v) for v in np.clip(LOCAL[tuple(GRID_IJ.T)], 0, 1)]
    )
    block = Polygon(square(0, 0, 1), closed=True, fill=False, ec=CYAN, lw=3)
    cell.add_patch(block)

    detail = panel(fig, RIGHT, "Center (white) and its 24 neighbors")
    shade = detail.imshow(IM, cmap="gray", vmin=0, vmax=VMAX)
    nb_lines = LineCollection([], capstyle="round", lw=8)
    centre_line = LineCollection([], colors="white", capstyle="round", lw=10)
    detail.add_collection(nb_lines)
    detail.add_collection(centre_line)
    detail_block = Polygon(square(0, 0, 1), closed=True, fill=False, ec=CYAN, lw=3)
    detail.add_patch(detail_block)
    # every window the block passes, so hood() checks each one is complete
    hoods = {ij: hood(*ij) for ij in map(on_path, np.linspace(0, 1, 401))}
    centres = [SEGS[hoods[ij][0]].mean(axis=0) for ij in HOODS]

    # legend of the neighbour colours
    legend = fig.add_axes([1640 / PX[0], 0.37, 30 / PX[0], 0.4])
    legend.set_axis_off()
    bar = np.linspace(0, 1, 256)[:, None]
    legend_art = [
        legend.imshow(bar, cmap=VIRIDIS, aspect="auto", origin="lower", extent=(0, 1, 0, 1)),
        legend.text(1.5, 1, "parallel", va="top", color="white", fontsize=22),
        legend.text(1.5, 0, "45° or more", va="bottom", color="white", fontsize=22),
    ]

    # the order parameter scale, which is also the legend of the local order colours
    scale = fig.add_axes([1300 / PX[0], 0.25, 40 / PX[0], 0.6])
    scale.set_axis_off()
    scale.set_ylim(0, 1)
    scale.set_xlim(0, 1)
    scale_art = [
        scale.imshow(bar, cmap=VIRIDIS, aspect="auto", origin="lower", extent=(0, 1, 0, 1)),
        scale.text(1.4, 1, "1: all parallel", va="center", color="white", fontsize=24),
        scale.text(1.4, 0, "0: no common direction", va="center", color="white", fontsize=24),
        scale.text(0.5, 1.06, "Local order", ha="center", color="white", fontsize=TITLE_SIZE),
    ]
    marker = scale.plot([-0.4], [OP], marker=">", ms=24, color="white", clip_on=False)[0]
    value = scale.text(-1.2, OP, f"{OP:.2f}", ha="right", va="center", color="white", fontsize=40)
    name = scale.text(-1.2, OP - 0.07, "order parameter", ha="right", va="top", color="white")
    name.set_fontsize(24)

    (cx0, cx1), (cy1, cy0) = CELL_VIEW["xlim"], CELL_VIEW["ylim"]
    whole = np.array([(cx0 + cx1) / 2, (cy0 + cy1) / 2, (cx1 - cx0) / 2])

    def draw(t):
        m, p, s = ease(t, MOVE), ease(t, PAN), ease(t, SCORE)
        cell.set_position(np.array(WIDE) + m * (np.array(LEFT) - WIDE))
        o = ease(t, OUT)
        x, y = MID[:2] + o * (whole[:2] - MID[:2])
        view(cell, x, y, MID[2] * (whole[2] / MID[2]) ** o)

        # the neighbourhood, in the cell and large in the detail
        # the detail is gone before the scale appears in its place
        a = ease(t, (MOVE[1] - 0.6, MOVE[1] + 0.2)) - ease(t, (ALL[0], ALL[0] + 0.5))
        bx, by = centres[0] + p * (centres[1] - centres[0])
        for poly in (block, detail_block):
            poly.set_xy(square(bx, by, (2 * N + 1) * step))
        view(detail, bx, by, (N + 0.5) * step + 6)
        fade([block, detail_block], a)
        fade([shade], 0.7 * a)
        detail.title.set_alpha(a)
        ij = on_path(p)
        centre, nbs, score = hoods[ij]
        nb_rgba = (1 - s) * cyan + s * VIRIDIS(np.clip(score, 0, 1))
        nb_lines.set_segments(SEGS[nbs])
        nb_lines.set_color(nb_rgba)
        centre_line.set_segments(SEGS[[centre]])
        fade([nb_lines, centre_line], a)
        fade(legend_art, s * a)
        title = "Center (white) and its 24 neighbors"
        if t >= MEAN:
            title = f"Local order {LOCAL[ij]:.2f}"
        detail.title.set_text(title)

        # every line coloured by its local order, then the median
        c = ease(t, ALL)
        lines.set_color((1 - c) * yellow + c * local)
        lines.set_linewidth(3 - o)
        fade(scale_art, ease(t, (ALL[0] + 0.5, ALL[1] + 0.3)))
        fade([marker, value, name], ease(t, OUT))
        show_caption(t)

    return with_holds(HOLDS, DURATION, draw)
