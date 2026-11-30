"""From the Fourier map to one direction: AFT fits an ellipse to the map, and its long axis,
turned by 90°, is the fiber direction. Then a diffuse window and a window with crossing fibers."""

import numpy as np
from common import (
    BLOB,
    CROSS,
    START,
    VMAX,
    WINDOW,
    YELLOW,
    H,
    K,
    add_cell,
    add_map,
    box_corners,
    captions,
    crop,
    direction,
    ease,
    line,
    panel,
    slot,
    spectrum,
    with_holds,
)
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.patheffects import withStroke

AXIS_IN = (4.5, 5.0)  # the long axis grows along the streak
TURN = (5.5, 6.5)  # the axis turns by 90°
HANDOVER = (6.7, 7.3)  # the line moves from the map to the window
# (time, window): the box jumps, and the ellipse is fitted again
JUMPS = [(0.0, START), (9.0, BLOB), (12.5, CROSS), (16.0, START)]
FIT = 1.0  # the first ellipse grows from here
GROW = 0.6  # s for an ellipse to grow
LINE_DELAY = 0.9  # s from a jump to the direction line on the window
DURATION = 18.5
CAPTIONS = [
    (0.0, "AFT fits an ellipse to the bright part of the map."),
    (3.5, "Its long axis, turned by 90°, is the fiber direction."),
    (8.0, "A nearly round ellipse means no clear direction."),
    (11.5, "In a window with two fiber directions, AFT finds their average."),
    (15.0, "So each window gives one direction."),
]
HOLDS = [(3.4, 0.8), (7.9, 0.6), (11.4, 0.8), (14.9, 1.7)]
CYAN = "#4cc9f0"
SEMI = 0.8 * K  # semi-major axis of the drawn ellipse, in map pixels


def build(fig):
    ax_win = panel(fig, slot(0), "Window")
    ax_win.add_patch(Rectangle((-0.5, -0.5), WINDOW, WINDOW, fill=False, ec=YELLOW, lw=2.5))
    ax_cell = panel(fig, slot(1), "Cell")
    ax_map = panel(fig, slot(2), "Fourier map")
    win_im = ax_win.imshow(crop(START), cmap="gray", vmin=0, vmax=VMAX)
    box = add_cell(ax_cell)
    map_im = add_map(ax_map)
    ellipse = Ellipse((K, K), 0, 0, fill=False, ec=CYAN, lw=4)
    ax_map.add_patch(ellipse)
    (ghost,) = ax_map.plot([], [], color=YELLOW, lw=5, ls=(0, (2, 1.5)))
    (axis,) = ax_map.plot([], [], color=YELLOW, lw=5, solid_capstyle="round")
    (fiber,) = ax_win.plot([], [], color=YELLOW, lw=5, solid_capstyle="round")
    show_caption = captions(fig, CAPTIONS)

    windows = {}
    for center in (START, BLOB, CROSS):
        win = crop(center)
        theta, ecc = direction(win)
        windows[center] = (win, spectrum(win), theta, np.sqrt(1 - ecc**2))

    def fade(artist, alpha):
        # the dark outline keeps the yellow lines visible on the bright streak and fibers. Its
        # stroke ignores the line's alpha, so it gets its own.
        artist.set_alpha(alpha)
        artist.set_path_effects([withStroke(linewidth=9, foreground="k", alpha=alpha)])
        artist.set_visible(alpha > 0)

    fade(ghost, 0.6)

    def draw(t):
        jump, center = next(j for j in reversed(JUMPS) if j[0] <= t)
        win, spec, theta, ratio = windows[center]
        win_im.set_data(win)
        map_im.set_data(spec)
        box.set_xy(box_corners(center))

        grow = ease(t, (FIT, FIT + GROW)) if jump == 0 else ease(t, (jump, jump + GROW))
        ellipse.set(width=2 * SEMI * grow, height=2 * SEMI * ratio * grow)
        ellipse.set_angle(-np.degrees(theta + np.pi / 2))
        ellipse.set_visible(grow > 0)

        # only the first window shows the long axis on the map and its turn
        a = ease(t, AXIS_IN) if jump == 0 else 0.0
        axis.set_data(*line(theta + np.pi / 2 * (1 - ease(t, TURN)), SEMI * a, K))
        fade(axis, (a > 0) * (1 - ease(t, HANDOVER)))
        # a dashed copy stays on the long axis while the line turns, so the right angle shows
        ghost.set_data(*line(theta + np.pi / 2, SEMI, K))
        ghost.set_visible(jump == 0 and TURN[0] <= t < HANDOVER[1])

        if jump == 0:
            shown = ease(t, HANDOVER)
        elif center == BLOB:
            shown = 0.0
        else:
            shown = ease(t, (jump + LINE_DELAY, jump + LINE_DELAY + 0.4))
        fiber.set_data(*line(theta, 0.4 * (2 * H + 1), H))
        fade(fiber, shown)
        show_caption(t)

    return with_holds(HOLDS, DURATION, draw)
