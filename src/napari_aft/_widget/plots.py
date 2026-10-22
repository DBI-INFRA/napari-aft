"""The plot of the widget (the scan, in the Parameter search tab) and how it looks.

``PlotArea`` is a matplotlib canvas (``FigureCanvasQTAgg`` with a ``Figure``, no pyplot)
below a section's controls; it is created on the first plot (matplotlib is imported then)
and stays hidden until then. Colours come from the napari theme (``plot_theme``); the
``draw_*`` functions draw on a cleared figure.
"""

from __future__ import annotations

import numpy as np
from qtpy.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

PLOT_H = 360
# one colour per series (scan radius), categorical slots in fixed order (never
# cycled), light / dark
SERIES = {
    "light": [
        "#2a78d6",
        "#eb6834",
        "#1baf7a",
        "#eda100",
        "#e87ba4",
        "#008300",
        "#6250d6",
        "#e34948",
    ],
    "dark": [
        "#3987e5",
        "#d95926",
        "#199e70",
        "#c98500",
        "#d55181",
        "#008300",
        "#9085e9",
        "#e66767",
    ],
}


def plot_theme(theme_name: str) -> dict:
    """Colours of the plots from the napari theme (dark unless the theme is light)."""
    try:
        from napari.utils.theme import get_theme

        t = get_theme(theme_name)
        bg, ink, grid = (
            t.background.as_hex(),
            t.text.as_hex(),
            t.secondary.as_hex(),
        )
    except Exception:
        bg, ink, grid = "#23242b", "#f0f1f2", "#565f6c"
    rgb = np.array([int(bg[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    mode = "light" if rgb @ [0.299, 0.587, 0.114] > 0.5 else "dark"
    return {"bg": bg, "ink": ink, "grid": grid, "series": SERIES[mode]}


class PlotArea:
    """``box``: the widget to put in a section (hidden until the first plot); ``canvas``:
    None until then. ``on_click(event)`` receives matplotlib button-press events."""

    def __init__(self, height: int, on_click=None):
        self.height, self.on_click = height, on_click
        self.box = QWidget()
        QVBoxLayout(self.box).setContentsMargins(0, 0, 0, 0)
        self.box.setVisible(False)
        self.canvas = None

    def figure(self, theme_name: str):
        """(cleared figure coloured for the theme, theme colours); shows the box."""
        if self.canvas is None:  # matplotlib is imported on the first plot
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.figure import Figure

            self.canvas = FigureCanvasQTAgg(Figure(layout="constrained"))
            self.canvas.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
            )
            self.canvas.setFixedHeight(self.height)
            if self.on_click is not None:
                self.canvas.mpl_connect("button_press_event", self.on_click)
            self.box.layout().addWidget(self.canvas)
        self.box.setVisible(True)
        th = plot_theme(theme_name)
        fig = self.canvas.figure
        fig.clear()
        fig.set_facecolor(th["bg"])
        return fig, th

    def draw(self):
        self.canvas.draw_idle()


def _style(ax, th: dict, open_frame: bool):
    """Axes background, tick colours and spines (only left / bottom if ``open_frame``)."""
    ax.set_facecolor(th["bg"])
    ax.tick_params(colors=th["ink"], labelsize=7)
    for side, sp in ax.spines.items():
        if open_frame:
            sp.set_visible(side in ("left", "bottom"))
        sp.set_color(th["grid"])


def _grid(ax, th: dict, **kw):
    ax.grid(True, color=th["grid"], lw=0.5, alpha=0.6, **kw)


def draw_scan(fig, th: dict, d):
    """The scan (``scan_summary`` table ``d``): OP vs window (solid, one line per radius)
    with the permutation null (dashed, same colour), and order_excess vs window below."""
    has_null = d["order_null"].notna().any()
    axs = fig.subplots(2 if has_null else 1, 1, sharex=True, squeeze=False)
    axs = axs[:, 0]
    windows = sorted(d["window_size"].unique())
    for k, (n, g) in enumerate(d.groupby("neighbourhood_radius")):
        c = th["series"][k]
        axs[0].plot(
            g["window_size"],
            g["order_parameter"],
            color=c,
            lw=2,
            marker="o",
            ms=4,
            label=f"radius {n}",
        )
        if has_null:
            axs[0].plot(
                g["window_size"], g["order_null"], color=c, lw=1.2, ls="--"
            )
            axs[1].plot(
                g["window_size"],
                g["order_excess"],
                color=c,
                lw=2,
                marker="o",
                ms=4,
            )
    if has_null:
        axs[0].plot([], [], color=th["ink"], lw=1.2, ls="--", label="null")
        axs[1].axhline(0, color=th["grid"], lw=1)
        axs[1].set_ylabel("OP excess", color=th["ink"])
    axs[0].set_ylabel("order parameter", color=th["ink"])
    axs[-1].set_xlabel("window (px)", color=th["ink"])
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xticks(windows, [str(w) for w in windows])
        ax.minorticks_off()
        _grid(ax, th)
        _style(ax, th, open_frame=True)
    leg = axs[0].legend(
        fontsize=7, frameon=False, ncols=2, labelcolor=th["ink"]
    )
    leg.set_in_layout(True)
