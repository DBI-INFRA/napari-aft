"""Canvas, sample data and helpers shared by the scenes of the AFT explainer video.

A scene module has a ``build(fig)`` function. It adds its artists to the empty figure and
returns ``(duration, draw)``: the scene length in s and a function that draws the frame at
``t`` s from the scene start. Its ``HOLDS`` list pauses the scene where a caption needs more
time than the motion under it (see ``with_holds``).

Panels sit in fixed slots, so the eye finds them again after a cut. In a row of three, the
window is in slot 0 and its Fourier map in slot 2. Slot 1 holds what the scene works with (a
stripe pattern, a sum of patterns, the cell with the window box).
"""

import numpy as np
from matplotlib.patches import Circle, Polygon
from scipy.ndimage import map_coordinates

from napari_aft._sample_data import make_cell_sample
from napari_aft.core import AFTParams, aft_local_order

FPS = 30
PX = (1920, 1080)
DPI = 100
YELLOW = "#ffd23f"
TITLE_SIZE, CAPTION_SIZE = 24, 32

WINDOW = 97  # px, larger than the plugin default so the Fourier map is easy to read
H, K = WINDOW // 2, WINDOW // 4  # window half width, radius of the map disk AFT reads
START = (560, 450)  # window center (row, col): fibers in one direction
BLOB = (564, 888)  # diffuse actin, no clear direction
CROSS = (528, 768)  # two crossing fiber families
CELL_VIEW = {"xlim": (100, 1020), "ylim": (1000, 80)}  # a square around the cell

(_image, _kw, _), (_mask, _, _) = make_cell_sample()
IM = _image.astype(np.float64)
MASK = _mask > 0
VMAX = _kw["contrast_limits"][1]
YX = np.mgrid[-H : H + 1, -H : H + 1]  # row and column offsets from the window center
WIDE = [0.5 - 0.36 * 9 / 16, 0.21, 0.72 * 9 / 16, 0.72]  # one large square, centered


def slot(i, n=3):
    """Figure rectangle [left, bottom, width, height] of square panel ``i`` in a row of ``n``."""
    pitch = 0.94 * PX[0] / n
    side = min(pitch - 40, 740)
    left = 0.03 * PX[0] + pitch * i + (pitch - side) / 2
    return [left / PX[0], 0.57 - side / 2 / PX[1], side / PX[0], side / PX[1]]


def panel(fig, rect, title=""):
    """Axes without ticks at ``rect``, with a title above it. Change the title later with
    ``ax.title.set_text``, which keeps its size and color."""
    ax = fig.add_axes(rect)
    ax.set_axis_off()
    ax.set_title(title, fontsize=TITLE_SIZE, color="white", pad=12)
    return ax


def captions(fig, items):
    """Caption line in the lower band. ``items`` is a list of (start in s, text). Returns a
    function that shows the caption of time ``t``."""
    text = fig.text(0.5, 0.13, "", ha="center", va="center", fontsize=CAPTION_SIZE, color="white")

    def show(t):
        text.set_text(next((c for s, c in reversed(items) if s <= t), ""))

    return show


def with_holds(holds, duration, draw):
    """Pause a scene so its captions can be read. ``holds`` is a list of (scene time, pause),
    both in s and in time order. Returns the longer duration and a draw function of the time
    with the pauses in. Every other time in a scene module counts without them."""

    def scene_time(t):
        for at, pause in holds:
            if t <= at:
                break
            t = max(at, t - pause)
        return t

    return duration + sum(pause for _, pause in holds), lambda t: draw(scene_time(t))


def ease(t, span):
    """Smoothstep from 0 to 1 as ``t`` crosses ``span``."""
    a = np.clip((t - span[0]) / (span[1] - span[0]), 0, 1)
    return a * a * (3 - 2 * a)


def crop(center, angle=0.0):
    """The window at ``center`` (row, col), with its box turned by ``angle`` (radians,
    counter-clockwise on screen) about the center. The fibers in the returned window turn the
    other way, so its AFT angle drops by ``angle``."""
    r, c = center
    if not angle:
        return IM[r - H : r + H + 1, c - H : c + H + 1]
    dy, dx = YX
    cos, sin = np.cos(angle), np.sin(angle)
    return map_coordinates(IM, [r + dy * cos - dx * sin, c + dy * sin + dx * cos], order=1)


def box_corners(center, angle=0.0):
    """(x, y) corners of the window box of ``crop(center, angle)`` on the image."""
    r, c = center
    cos, sin = np.cos(angle), np.sin(angle)
    return [
        (c + dy * sin + dx * cos, r + dy * cos - dx * sin)
        for dy, dx in ((-H, -H), (-H, H), (H, H), (H, -H))
    ]


def direction(win):
    """AFT angle (radians, counter-clockwise from +x with y up) and eccentricity of a window."""
    res = aft_local_order(win, AFTParams(win.shape[0]))
    return float(res.theta[0, 0]), float(res.eccentricity[0, 0])


def line(theta, r, c):
    """x and y data of a segment of half length ``r`` through (c, c) at AFT angle ``theta``.
    AFT angles have y up and image rows run down."""
    dx, dy = r * np.cos(theta), -r * np.sin(theta)
    return [c - dx, c + dx], [c - dy, c + dy]


def periodic(u):
    """Periodic component of ``u`` (Moisan 2011), which AFT transforms instead of the raw
    window, so the window's edges add no cross to the spectrum."""
    m, n = u.shape
    v = np.zeros_like(u)
    v[0] = u[-1] - u[0]
    v[-1] = -v[0]
    v[:, 0] += u[:, -1] - u[:, 0]
    v[:, -1] -= u[:, -1] - u[:, 0]
    den = 2 * np.cos(2 * np.pi * np.arange(m) / m)[:, None]
    den = den + 2 * np.cos(2 * np.pi * np.arange(n) / n) - 4
    den[0, 0] = 1
    s = np.fft.fft2(v) / den
    s[0, 0] = 0
    return u - np.fft.ifft2(s).real


def fourier(win):
    """Centered spectrum of the window's periodic component."""
    return np.fft.fftshift(np.fft.fft2(periodic(win)))


def spectrum(win):
    """Log magnitude of the centered spectrum, cropped to the square around the disk AFT reads
    (radius ws/4). The center is at index (K, K)."""
    return np.log1p(np.abs(fourier(win))[H - K : H + K + 1, H - K : H + K + 1])


def stripes(dy, dx, phase=0.0):
    """Stripe pattern of the spectrum point at offset (dy, dx) from the center, which fits dy
    periods down the window and dx periods across it."""
    return np.cos(2 * np.pi * (dy * YX[0] + dx * YX[1]) / WINDOW - phase)


def keep_only(fs, mask):
    """Inverse transform of the centered spectrum ``fs`` with everything outside ``mask`` zeroed."""
    return np.fft.ifft2(np.fft.ifftshift(fs * mask)).real


MAP_LIM = tuple(np.percentile(spectrum(crop(START)), [30, 99.8]))  # color limits of the map


def add_map(ax):
    """Empty Fourier map on ``ax`` with the outline of the disk AFT reads. Returns the image,
    which takes ``spectrum(win)`` and shares its color limits between windows."""
    ax.add_patch(Circle((K, K), K + 0.5, fill=False, ec="0.4", lw=1.5))
    empty = np.full((2 * K + 1, 2 * K + 1), np.nan)
    return ax.imshow(empty, cmap="magma", vmin=MAP_LIM[0], vmax=MAP_LIM[1])


def add_cell(ax, center=START):
    """The cell on ``ax`` with the window box at ``center``. Returns the box, a polygon that
    moves with ``box.set_xy(box_corners(center, angle))``."""
    ax.imshow(IM, cmap="gray", vmin=0, vmax=VMAX)
    ax.set(**CELL_VIEW)
    box = Polygon(box_corners(center), closed=True, fill=False, ec=YELLOW, lw=2.5)
    ax.add_patch(box)
    return box
