"""Make the README screenshots ``docs/img/overview.png`` and ``docs/img/scan.png``.

Opens napari with the fibroblast sample, runs AFT with the default settings and a parameter
search, and saves the window. The canvas shows the bare cell above the anti-diagonal and the
vectors below it. The window is small and the shot is scaled to 1600 px wide, so the text stays
legible in the README.

Run it from the repository root: ``python docs/make_screenshots.py [output_dir]``.
"""

import sys
import time
from pathlib import Path

import napari
import numpy as np
from PIL import Image
from qtpy.QtCore import QPoint
from qtpy.QtWidgets import QApplication

from napari_aft._widget import AFTWidget

WIDTH = 1600  # width of the saved images (px)


def wait(worker):
    done = []
    worker.finished.connect(lambda: done.append(1))
    while not done:
        QApplication.processEvents()
        time.sleep(0.02)


def settle():
    for _ in range(50):
        QApplication.processEvents()


def composite(viewer, vectors, path):
    """Save a window shot whose canvas shows the vectors below the anti-diagonal only."""
    vectors.visible = False
    settle()
    bare = viewer.screenshot(canvas_only=False)
    vectors.visible = True
    settle()
    img = viewer.screenshot(canvas_only=False)

    win = viewer.window._qt_window
    canvas = viewer.window._qt_viewer.canvas.native
    s = img.shape[1] / win.width()  # screenshot pixels per window pixel
    p = canvas.mapTo(win, QPoint(0, 0))
    x0, y0 = round(p.x() * s), round(p.y() * s)
    cw, ch = round(canvas.width() * s), round(canvas.height() * s)
    yy, xx = np.mgrid[0:ch, 0:cw]
    d = xx / cw + yy / ch - 1  # 0 on the anti-diagonal, negative above it
    sub = img[y0 : y0 + ch, x0 : x0 + cw]
    sub[d < 0] = bare[y0 : y0 + ch, x0 : x0 + cw][d < 0]
    sub[np.abs(d) < 2 * s / min(cw, ch)] = (200, 200, 200, 255)  # dividing line

    out = Image.fromarray(img).convert("RGB")
    out = out.resize((WIDTH, out.height * WIDTH // out.width), Image.LANCZOS)
    out.save(path, optimize=True)


def main(out: Path):
    viewer = napari.Viewer()
    viewer.open_sample("napari-aft", "cell")
    widget = AFTWidget(viewer)
    viewer.window.add_dock_widget(widget, name="AFT (napari-aft)", area="right")
    viewer.window._qt_window.resize(1280, 840)
    viewer.window._qt_window.show()

    wait(widget.run())
    for layer in viewer.layers:
        layer.visible = layer.name == "actin_single_cell" or layer.name.endswith("AFT_vectors")
    vectors = next(la for la in viewer.layers if la.name.endswith("AFT_vectors"))
    vectors.edge_width *= 2  # the bare half shows the fibres, so the vectors can be bold
    viewer.layers.selection.active = viewer.layers["actin_single_cell"]
    viewer.reset_view()
    viewer.scene.camera.zoom *= 1.1
    composite(viewer, vectors, out / "overview.png")

    widget.tabs.setCurrentIndex(1)  # Parameter search
    widget.scan_windows.value = "17, 25, 33, 49, 65, 97"
    widget.scan_radii.value = "1, 2, 3"
    wait(widget.scan())
    composite(viewer, vectors, out / "scan.png")
    viewer.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "img")
