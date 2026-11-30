"""Fourier scene: the window as a sum of stripe patterns, the Fourier map as the list of how
well each pattern matches the window, and how fibres in one direction give a streak at right
angles."""

import numpy as np
from common import (
    BLOB,
    PX,
    START,
    TITLE_SIZE,
    VMAX,
    WINDOW,
    YELLOW,
    YX,
    H,
    K,
    add_cell,
    add_map,
    box_corners,
    captions,
    crop,
    direction,
    ease,
    fourier,
    keep_only,
    line,
    panel,
    periodic,
    slot,
    spectrum,
    stripes,
    with_holds,
)
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

BLUE = "#4cc9f0"
KEEP = 400  # patterns in the full sum

# timeline in s
ADD = (3.0, 5.4, 6.8, 8.2)  # the full sum, then the first patterns join a new sum one by one
FAST = (10.6, 12.8)  # the sum grows from len(ADD) to KEEP patterns
MAP_IN = 14.0
REPLAY = (15.5, 16.5, 18.0)  # the first patterns light their points
ZOOM = ((14.8, 15.3), (18.8, 19.5))  # in to the map centre for the first points, then out
ROAM = (20.5, 22.5, 25.0)  # a point goes half way round the centre, then outwards
SCORE = ((26.5, 29.0), (32.5, 35.0))  # stripes along, then across the fibres
FILL = (36.5, 39.5)
STREAK = (41.5, 42.5, 43.5)  # three streak points show their stripes in turn
LINES_IN = 45.5
CELL_IN, TURN_BOX = 47.5, (48.5, 52.5)
BLOB_IN, BACK = 53.5, 57.0  # back at START for the first frame of the next scene
DURATION = 57.8
CAPTIONS = [
    (0.0, f"You can rebuild this window from {KEEP} stripe patterns."),
    (ADD[0], "Start with one stripe pattern and keep adding more."),
    (6.0, "The best-matching patterns go in first. Their stripes run along the fibers."),
    (9.6, "With enough patterns, the sum looks like the window."),
    (MAP_IN, "The Fourier map shows how well each pattern matches the window."),
    (17.0, "Each point is one pattern. Its stripes lie across the line."),
    (19.5, "Around the center, the stripes turn. Further out, they get finer."),
    (25.5, "How well does a pattern match? Slide its stripes over the window."),
    (SCORE[0][1], "The best match sets how bright the point is."),
    (31.5, "Stripes across the fibers never match, so this point stays dark."),
    (35.5, "Do this for every pattern, and you have the Fourier map."),
    (40.5, "The bright points form a streak. Their stripes run along the fibers."),
    (44.5, "Fibers in one direction give a streak at right angles to them."),
    (CELL_IN, "Turn the window, and the streak turns with the fibers."),
    (BLOB_IN, "Where fibers are faint and mixed, the streak is weak and short."),
    (BACK, ""),
]
HOLDS = [
    (2.9, 1.5),
    (5.3, 1.3),
    (9.5, 2.2),
    (14.7, 2.0),
    (17.9, 1.2),
    (18.7, 1.2),
    (26.4, 1.8),
    (31.4, 1.4),
    (32.4, 1.3),
    (42.4, 0.5),
    (43.4, 0.5),
    (44.4, 0.5),
    (47.4, 2.1),
    (56.9, 1.7),
]
RING = 7  # distance from the centre of the scored points (14 px stripe spacing)


def pick(amp, theta, r, on):
    """(row, col) offset of a spectrum point on ring ``r``: the brightest within 20° of the
    streak, or the one whose stripes cut most squarely across the fibres."""
    dy, dx = YX
    away = lambda a: np.abs(np.angle(np.exp(2j * (np.arctan2(-dy, dx) - a)))) / 2  # noqa: E731
    ring = np.round(np.hypot(dy, dx)) == r
    score = (
        np.where(ring & (away(theta + np.pi / 2) < np.radians(20)), amp, -1)
        if on
        else -away(theta)
    )
    i = np.unravel_index(np.where(ring, score, -np.inf).argmax(), amp.shape)
    return int(i[0] - H), int(i[1] - H)


def bands(dy, dx, phase=0.0):
    """Translucent yellow bands on the crests of the stripe pattern of (dy, dx)."""
    rgba = np.zeros((WINDOW, WINDOW, 4))
    rgba[..., :3] = to_rgb(YELLOW)
    rgba[..., 3] = 0.45 * np.clip(stripes(dy, dx, phase), 0, 1)
    return rgba


def through(dy, dx, half, c):
    """x and y data of a segment of half length ``half`` through (c, c) and the point at
    offset (dy, dx) from it."""
    u = np.array([dx, dy]) * half / np.hypot(dy, dx)
    return [c - u[0], c + u[0]], [c - u[1], c + u[1]]


def build(fig):
    win = crop(START)
    theta = direction(win)[0]
    fs = fourier(win)
    amp = np.abs(fs)
    spec = spectrum(win)
    dy, dx = YX

    def phase_of(p, q):
        """Phase at which ``stripes(p, q, phase)`` matches the window best."""
        return -np.angle(fs[H + p, H + q]) - 2 * np.pi * (p + q) * H / WINDOW

    # one pattern is a mirror pair of points, so count each pair once and leave out the centre
    half = (dy > 0) | ((dy == 0) & (dx > 0))
    order = np.argsort(-np.where(half, amp, -1), axis=None)[:KEEP]
    pairs = [(int(dy.flat[i]), int(dx.flat[i])) for i in order]
    sums = [np.full(win.shape, fs[H, H].real / win.size)]
    patterns = []
    for p, q in pairs:
        mask = np.zeros(fs.shape, bool)
        mask[H + p, H + q] = mask[H - p, H - q] = True
        part = keep_only(fs, mask)
        sums.append(sums[-1] + part)
        patterns.append(part / np.abs(part).max())

    on, off = (pick(amp, theta, RING, x) for x in (True, False))
    w0 = periodic(win) - win.mean()  # the image the map is the transform of
    full = amp[H + on[0], H + on[1]]  # the best match of the pattern along the fibres
    streak = [pick(amp, theta, r, True) for r in (4, RING, 11)]
    map_r = np.hypot(*np.mgrid[-K : K + 1, -K : K + 1])
    # (time, point) at which each point lights up before the map fills in
    events = [(t, pairs[i]) for i, t in enumerate(REPLAY)]
    events += [(SCORE[0][1], on), (SCORE[1][1], off)]

    ax0 = panel(fig, slot(0), "Window")
    win_im = ax0.imshow(win, cmap="gray", vmin=0, vmax=VMAX)
    ax0.add_patch(Rectangle((-0.5, -0.5), WINDOW, WINDOW, fill=False, ec=YELLOW, lw=2.5))
    (fibre0,) = ax0.plot([], [], color=BLUE, lw=3)

    ax1 = panel(fig, slot(1))
    work = ax1.imshow(stripes(0, 0), cmap="gray", vmin=-1, vmax=1)
    band_im = ax1.imshow(bands(0, 0))
    (arm1,) = ax1.plot([], [], color=YELLOW, lw=3)
    ax_cell = panel(fig, slot(1), "Cell")
    box = add_cell(ax_cell)

    ax_add = panel(fig, slot(2))
    add_im = ax_add.imshow(patterns[0], cmap="gray", vmin=-1, vmax=1)
    ax_map = panel(fig, slot(2), "Fourier map")
    map_im = add_map(ax_map)
    twin_im = ax_map.imshow(
        np.full_like(spec, np.nan), cmap="magma", clim=map_im.get_clim(), alpha=0.4
    )
    (centre,) = ax_map.plot([K], [K], "+", color="0.7", ms=16, mew=2.5)
    (arm2,) = ax_map.plot([], [], color=YELLOW, lw=3)
    (fibre2,) = ax_map.plot([], [], color=BLUE, lw=3, ls="--")
    (streak2,) = ax_map.plot([], [], color=YELLOW, lw=3)
    (corner,) = ax_map.plot([], [], color="white", lw=2.5)
    marks = ax_map.plot([], [], "o", mfc="none", mec=YELLOW, mew=3, ms=18)[0]
    twin_mark = ax_map.plot([], [], "o", mfc="none", mec=YELLOW, mew=2, ms=18, alpha=0.45)[0]

    l, b, w, _ = slot(1)
    bar_kw = {"transform": fig.transFigure, "clip_on": False}
    bar_y, bar_h = b - 0.075, 0.03
    frame = fig.add_artist(
        Rectangle((l + 0.25 * w, bar_y), 0.7 * w, bar_h, fill=False, ec="white", lw=2, **bar_kw)
    )
    bar = fig.add_artist(Rectangle((l + 0.25 * w, bar_y), 0, bar_h, fc=YELLOW, **bar_kw))
    tick = fig.add_artist(Line2D([], [], color="white", lw=4, **bar_kw))
    label = fig.text(
        l + 0.22 * w,
        bar_y + bar_h / 2,
        "Match",
        ha="right",
        va="center",
        color="white",
        fontsize=TITLE_SIZE,
    )
    meter = (frame, bar, tick, label)
    show_caption = captions(fig, CAPTIONS)

    def show_pattern(img, title):
        work.set_data(img)
        work.set_clim(-1, 1)
        ax1.title.set_text(title)

    def zoom(z):
        """Show the map out to ``z`` points from the centre, with markers a little larger
        than one point."""
        ax_map.set(xlim=(K - z, K + z), ylim=(K + z, K - z))
        size = max(18, 1.2 * slot(2)[2] * PX[0] * 0.72 / (2 * z))
        marks.set_markersize(size)
        twin_mark.set_markersize(size)

    def show_point(p, q, arm_on_pattern=True):
        marks.set_data([K + q], [K + p])
        twin_mark.set_data([K - q], [K - p])
        arm2.set_data(*through(p, q, 0.95 * K, K))
        if arm_on_pattern:
            arm1.set_data(*through(p, q, 0.45 * WINDOW, H))

    def overlay(p, q, phase=0.0):
        work.set_data(win)
        work.set_clim(0, VMAX)
        band_im.set_data(bands(p, q, phase))
        band_im.set_visible(True)
        ax1.title.set_text("Stripes on the window")

    def show_lines(th):
        fibre0.set_data(*line(th, 0.42 * WINDOW, H))
        fibre2.set_data(*line(th, 0.95 * K, K))
        streak2.set_data(*line(th + np.pi / 2, 0.95 * K, K))
        u = 3.5 * np.array([np.cos(th), -np.sin(th)])
        v = 3.5 * np.array([np.cos(th + np.pi / 2), -np.sin(th + np.pi / 2)])
        pts = np.array([K + u, K + u + v, K + v])
        corner.set_data(pts[:, 0], pts[:, 1])

    def draw(t):
        show_caption(t)
        for a in (arm1, arm2, fibre0, fibre2, streak2, corner, marks, twin_mark):
            a.set_data([], [])
        band_im.set_visible(False)
        ax1.set_visible(t < CELL_IN)
        ax_cell.set_visible(t >= CELL_IN)
        ax_add.set_visible(ADD[1] <= t < FAST[0])
        ax_map.set_visible(t >= MAP_IN)
        centre.set_visible(t < SCORE[0][0])
        zoom(K + 0.5 - (K + 0.5 - 8) * (ease(t, ZOOM[0]) - ease(t, ZOOM[1])))
        for m in meter:
            m.set_visible(SCORE[0][0] - 1 <= t < FILL[0])
        win_now = win

        # map: the lit points, then the fill from the centre, then the full map
        if MAP_IN <= t < FILL[1]:
            lit = np.zeros(spec.shape, bool)
            twin = np.zeros(spec.shape, bool)
            for s, (p, q) in events:
                lit[K + p, K + q] |= t >= s
                twin[K - p, K - q] |= t >= s
            lit |= map_r <= ease(t, FILL) * 1.5 * K if t >= FILL[0] else False
            map_im.set_data(np.where(lit, spec, np.nan))
            twin_im.set_data(np.where(twin & ~lit, spec, np.nan))
        elif t >= FILL[1]:
            map_im.set_data(spec)
            twin_im.set_data(np.full_like(spec, np.nan))

        if t < MAP_IN:  # the full sum, then the running sum: first patterns one by one, then many
            work.set_alpha(min(t / 0.5, 1))
            ax1.title.set_alpha(min(t / 0.5, 1))
            n, blend = KEEP, 1.0
            for i, s in enumerate(ADD):
                if t >= s:  # the first pattern replaces the full sum in one cut
                    n, blend = i + 1, ease(t, (s + 0.3, s + 0.9)) if i else 1.0
            if t >= FAST[0]:
                n, blend = round(len(ADD) * (KEEP / len(ADD)) ** ease(t, FAST)), 1.0
            img = sums[n - 1] + blend * (sums[n] - sums[n - 1])
            work.set_data(img)
            # the first patterns are faint next to the mean, so the grey range opens with the sum
            mean = sums[0][0, 0]
            spread = max(1.2 * np.abs(img - mean).max(), 8)
            work.set_clim(max(mean - spread, 0), min(mean + spread, VMAX))
            done = n if blend > 0.5 else n - 1
            ax1.title.set_text(f"Sum of {done} patterns" if done > 1 else "Pattern 1")
            add_im.set_data(patterns[n - 1])
            ax_add.title.set_text(f"Adding pattern {n}")
        elif t < SCORE[0][0] - 1:  # each pattern lights its point, then one point roams
            i = sum(t >= s for s in REPLAY) - 1
            if t < ROAM[0]:
                if i < 0:
                    show_pattern(patterns[0], "Pattern 1")
                else:
                    show_pattern(patterns[i], f"Pattern {i + 1}")
                    show_point(*pairs[i])
            else:  # start from the last replayed pattern, with its phase
                p0, q0 = pairs[len(REPLAY) - 1]
                a = np.arctan2(-p0, q0) - np.pi * ease(t, ROAM[:2])
                r = np.hypot(p0, q0) + 8 * ease(t, ROAM[1:])
                p, q = -r * np.sin(a), r * np.cos(a)
                show_pattern(stripes(p, q, phase_of(p0, q0)), "Stripe pattern")
                show_point(p, q)
        elif t < FILL[0]:  # slide the stripes over the window and keep the best match
            span, (p, q) = (SCORE[0], on) if t < SCORE[1][0] - 1 else (SCORE[1], off)
            # one and a half periods, from the worst fit through the best and back to it
            slide = 3 * np.pi * np.clip((t - span[0]) / (span[1] - span[0]), 0, 1)
            overlay(p, q, phase_of(p, q) - 3 * np.pi + slide)
            show_point(p, q, arm_on_pattern=False)
            match = [
                np.sum(w0 * stripes(p, q, phase_of(p, q) - 3 * np.pi + f)) / full
                for f in np.linspace(0, slide, 40)
            ]
            bar.set_width(0.7 * w * max(match[-1], 0))
            best = l + 0.25 * w + 0.7 * w * max(max(match), 0)
            tick.set_data([best, best], [bar_y - 0.008, bar_y + bar_h + 0.008])
        elif t < STREAK[0]:  # every pattern: a point on the fill front, spinning outwards
            r = min(ease(t, FILL) * 1.5 * K, K)
            a = 6 * np.pi * ease(t, FILL)
            p, q = -r * np.sin(a), r * np.cos(a)
            if t >= FILL[1]:
                work.set_data(win)
                work.set_clim(0, VMAX)
                ax1.title.set_text("")
            elif r > 0.5:
                overlay(p, q)
                marks.set_data([K + q], [K + p])
        elif t < CELL_IN:  # the streak: three points, their stripes, then the right angle
            i = min(sum(t >= s for s in STREAK), 3) - 1
            pts = streak[: i + 1]
            overlay(*streak[i])
            marks.set_data([K + q for _, q in pts], [K + p for p, _ in pts])
            if t >= LINES_IN:
                show_lines(theta)
        else:  # turn the box on the cell, then a window without a clear direction
            ang = np.pi / 2 * ease(t, TURN_BOX) if t < BLOB_IN else 0.0
            centre_now = BLOB if BLOB_IN <= t < BACK else START
            win_now = crop(centre_now, ang)
            box.set_xy(box_corners(centre_now, ang))
            map_im.set_data(spectrum(win_now))
            if t < BLOB_IN:
                show_lines(direction(win_now)[0])
        win_im.set_data(win_now)

    return with_holds(HOLDS, DURATION, draw)
