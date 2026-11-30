"""Render the plugin walkthrough video.

The script drives the real plugin in napari and records the window frame by frame. The
screenplay (``screenplay``) moves a drawn cursor, sends Qt clicks and key presses where it
points and sets the captions. Computation (previews, runs, scans, the batch) plays sped up.

Run it from the repository root with the path to ``fig8/actin_live.tiff`` from the paper's
data (doi:10.6084/m9.figshare.15326472, ``images.zip``, CC BY 4.0)::

    python docs/video/walkthrough.py path/to/actin_live.tiff [-o docs/img/plugin_walkthrough.mp4]

It writes three files: the video with the captions drawn in, the same video with a caption
track that the player can switch off (``*_cc.mp4``) and the captions as WebVTT (``*.vtt``).
The napari window opens on screen while it records, and the script moves the mouse pointer.
Do not use the mouse until it ends.

The batch scene reads six frames of the live-cell movie, each with an Otsu mask, from
``DEMO``. The file dialogs open there, so the video shows no home folder.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont
from qtpy.QtCore import QPoint, QRect, Qt, QTimer, QUrl
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QAbstractItemView, QApplication, QPushButton

FPS = 30
WIN = (1280, 800)  # napari window, logical px
BAND = 96  # caption band below the window, px
SPEED = 8  # computation plays this many times faster than it runs
DEMO = Path("/tmp/napari-aft-demo")
FRAMES = (0, 18, 36, 54, 72, 90)  # frames of the live-cell movie in the batch folder
FONT = ImageFont.truetype(
    __import__("matplotlib.font_manager").font_manager.findfont("DejaVu Sans"), 28
)
CURSOR = [(0, 0), (0, 21), (5, 16), (9, 25), (13, 23), (9, 15), (16, 15)]


def make_demo(live: Path):
    """Write six frames of the live-cell movie with their masks to ``DEMO/batch``."""
    from scene_intro import cell_mask

    batch = DEMO / "batch"
    batch.mkdir(parents=True, exist_ok=True)
    stack = tifffile.imread(live)
    for t in FRAMES:
        name = f"actin_live_t{t:02d}.tif"
        tifffile.imwrite(batch / name, stack[t])
        tifffile.imwrite(
            batch / f"mask_{name}", cell_mask(stack[t].astype(float)).astype(np.uint8)
        )


def ease(x):
    return x * x * (3 - 2 * x)


class Recorder:
    """Records the napari window with the cursor and the caption band into two ffmpeg pipes
    (captions drawn in, and none) and collects the caption cues."""

    def __init__(self, win, out: Path):
        self.win, self.out = win, out
        self.app = QApplication.instance()
        self.cursor = np.array([WIN[0] * 0.5, WIN[1] * 0.5])
        self.n = 0  # frames written
        self.clicks: list[tuple[int, np.ndarray]] = []
        self.caption, self.cues = "", []  # cues: [start frame, end frame, text]
        self.t_next = 0.0
        self.size = (WIN[0], WIN[1] + BAND)
        self.pipes = [self._ffmpeg(out), self._ffmpeg(self._plain)]

    @property
    def _plain(self) -> Path:
        return self.out.with_name(self.out.stem + "_plain.mp4")

    def _ffmpeg(self, path):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
        cmd += ["-s", f"{self.size[0]}x{self.size[1]}", "-r", str(FPS), "-i", "-"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # -- frames ---------------------------------------------------------------------------------
    def grab(self) -> Image.Image:
        """The window with its open popups and dialogs at their places."""
        from napari._qt.utils import QImg2array

        def pil(w):
            img = Image.fromarray(QImg2array(w.grab().toImage())).convert("RGB")
            return img.resize((w.width(), w.height())) if img.width != w.width() else img

        frame = pil(self.win)
        origin = self.win.mapToGlobal(QPoint(0, 0))
        tops = [
            w
            for w in self.app.topLevelWidgets()
            if w is not self.win
            and w.isVisible()
            and w.windowType() in (Qt.WindowType.Dialog, Qt.WindowType.Popup)
        ]
        for w in sorted(tops, key=lambda w: w.windowType() == Qt.WindowType.Popup):
            p = w.mapToGlobal(QPoint(0, 0)) - origin
            frame.paste(pil(w), (p.x(), p.y()))
            if w.windowType() == Qt.WindowType.Dialog:  # the grab has no window frame
                box = (p.x() - 1, p.y() - 1, p.x() + w.width(), p.y() + w.height())
                ImageDraw.Draw(frame).rectangle(box, outline=(120, 120, 120))
        return frame

    def frame(self):
        # real time, except where a step blocked: then the debt is dropped
        now = time.perf_counter()
        if self.t_next > now:
            time.sleep(self.t_next - now)
        self.t_next = max(self.t_next, time.perf_counter() - 1 / FPS) + 1 / FPS
        img = Image.new("RGB", self.size)
        img.paste(self.grab(), (0, 0))
        over = Image.new("RGBA", self.size)
        d = ImageDraw.Draw(over)
        for f, (x, y) in self.clicks:
            a = (self.n - f) / (0.45 * FPS)
            if 0 <= a < 1:
                r = 8 + 20 * a
                d.ellipse(
                    (x - r, y - r, x + r, y + r),
                    outline=(255, 210, 63, int(255 * (1 - a))),
                    width=3,
                )
        x, y = self.cursor
        d.polygon(
            [(x + 1.1 * u, y + 1.1 * v) for u, v in CURSOR], fill="white", outline="black", width=2
        )
        img.paste(over, (0, 0), over)
        self.pipes[1].stdin.write(img.tobytes())
        if self.caption:
            self._draw_caption(ImageDraw.Draw(img), self.caption)
        self.pipes[0].stdin.write(img.tobytes())
        self.n += 1

    def _draw_caption(self, d, text):
        lines, line = [], ""
        for word in text.split():
            if line and FONT.getlength(f"{line} {word}") > self.size[0] - 80:
                lines.append(line)
                line = word
            else:
                line = f"{line} {word}".strip()
        lines.append(line)
        h = 36
        y = WIN[1] + (BAND - h * len(lines)) / 2
        for i, s in enumerate(lines):
            d.text((self.size[0] / 2, y + h * i), s, font=FONT, fill="white", anchor="mt")

    def finish(self):
        self.say("")
        for p in self.pipes:
            p.stdin.close()
            p.wait()
        vtt = self.out.with_suffix(".vtt")

        def ts(f):
            s = f / FPS
            return f"{int(s // 3600):02d}:{int(s // 60 % 60):02d}:{s % 60:06.3f}"

        cues = [f"{ts(a)} --> {ts(b)}\n{text}\n" for a, b, text in self.cues]
        vtt.write_text("WEBVTT\n\n" + "\n".join(cues))
        cc = self.out.with_name(self.out.stem + "_cc.mp4")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(self._plain), "-i", str(vtt)]
        cmd += ["-c:v", "copy", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng", str(cc)]
        subprocess.run(cmd, check=True)
        self._plain.unlink()

    # -- screenplay verbs (generators: each yielded True is one frame) --------------------------
    def say(self, text: str):
        if self.cues and self.cues[-1][1] is None:
            self.cues[-1][1] = self.n
        if text:
            self.cues.append([self.n, None, text])
        self.caption = text

    def hold(self, secs: float):
        for _ in range(round(secs * FPS)):
            yield True

    def at(self, w, spot=None) -> np.ndarray:
        """Window position of ``spot`` (a QPoint, a QRect's center or by default the center)
        in ``w`` (a QWidget or a magicgui widget)."""
        w = getattr(w, "native", w)
        if spot is None:
            spot = w.rect()
        if isinstance(spot, QRect):
            spot = spot.center()
        p = w.mapToGlobal(spot) - self.win.mapToGlobal(QPoint(0, 0))
        return np.array([p.x(), p.y()], float)

    def move(self, w, spot=None, secs=0.6):
        a, b = self.cursor.copy(), self.at(w, spot)
        n = max(1, round(secs * FPS))
        for i in range(1, n + 1):
            self.cursor = a + (b - a) * ease(i / n)
            self._hover()
            yield True

    def _hover(self):
        # QTest.mouseMove also moves the real pointer, so it stays on the drawn cursor and
        # hover effects (menus, lists, buttons) match it
        target, pos = self._under()
        if target is not None:
            QTest.mouseMove(target, pos)

    def _under(self):
        g = self.win.mapToGlobal(QPoint(*map(round, self.cursor)))
        target = self.app.widgetAt(g)
        return target, (target.mapFromGlobal(g) if target else None)

    def click(self, w=None, spot=None, secs=0.6):
        """Move to ``w`` and click there. The click is a Qt event on the widget under the
        cursor, sent from a timer so that a dialog it opens does not stop the screenplay."""
        if w is not None:
            yield from self.move(w, spot, secs)
        yield from self.hold(0.15)
        target, pos = self._under()
        self.clicks.append((self.n, self.cursor.copy()))
        QTimer.singleShot(0, lambda: QTest.mouseClick(target, Qt.MouseButton.LeftButton, pos=pos))
        yield from self.hold(0.35)

    def type(self, w, text: str, secs=0.6):
        """Click into ``w``, select its text and type ``text``."""
        yield from self.click(w, secs=secs)
        native = getattr(w, "native", w)
        QTest.keyClick(native, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        for ch in text:
            QTest.keyClick(native, ch)
            yield from self.hold(0.12)
        QTest.keyClick(native, Qt.Key.Key_Return)
        yield True

    def wait(self, done):
        """Frames at ``SPEED`` times real time until ``done()`` is true."""
        last = time.perf_counter()
        while not done():
            if time.perf_counter() - last >= SPEED / FPS:
                last = time.perf_counter()
                yield True
            else:
                yield False
        for _ in range(5):  # let the viewer draw the new layers
            yield False

    def scroll(self, area, value, secs=0.6):
        bar = area.verticalScrollBar()
        a, n = bar.value(), max(1, round(secs * FPS))
        for i in range(1, n + 1):
            bar.setValue(round(a + (min(value, bar.maximum()) - a) * ease(i / n)))
            yield True

    def zoom(self, viewer, factor, secs=1.5):
        z0, n = viewer.camera.zoom, round(secs * FPS)
        for i in range(1, n + 1):
            viewer.camera.zoom = z0 * factor ** ease(i / n)
            yield True

    def card(self, lines, secs):
        """A full frame of centered text lines (text, size) for ``secs``."""
        img = Image.new("RGB", self.size, (38, 41, 48))
        d = ImageDraw.Draw(img)
        y = self.size[1] / 2 - 40 * len(lines)
        for text, size in lines:
            font = FONT.font_variant(size=size)
            d.text((self.size[0] / 2, y), text, font=font, fill="white", anchor="mt")
            y += size * 2
        for _ in range(round(secs * FPS)):
            for p in self.pipes:
                p.stdin.write(img.tobytes())
            self.n += 1
            yield False

    def play(self, screenplay):
        """Run the screenplay from a timer in napari's event loop. Returns the error, if any."""
        error = []

        def tick():
            try:
                if next(screenplay):
                    self.frame()
            except StopIteration:
                stop()
            except BaseException as e:  # noqa: BLE001
                error.append(e)
                stop()

        def stop():
            timer.stop()
            self.finish()
            self.app.quit()

        timer = QTimer()
        timer.timeout.connect(tick)
        timer.start(0)
        self.app.exec()
        return error[0] if error else None


# -- helpers that find things on screen ----------------------------------------------------------
def menu_action(menu, text: str):
    return next(a for a in menu.actions() if a.text().replace("&", "").startswith(text))


def eye(viewer, name: str):
    """(layer list viewport, position of the eye icon of layer ``name``)."""
    view = viewer.window._qt_viewer.layers
    row = list(reversed(viewer.layers)).index(viewer.layers[name])
    rect = view.visualRect(view.model().index(row, 0))
    return view.viewport(), QPoint(rect.left() + 46, rect.center().y())


def dialog_item(dialog, name: str):
    """(view, rect) of entry ``name`` in the open file dialog, once the folder is listed."""
    for v in dialog.findChildren(QAbstractItemView):
        if v.isVisible() and v.objectName() in ("listView", "treeView"):
            m, root = v.model(), v.rootIndex()
            for r in range(m.rowCount(root)):
                idx = m.index(r, 0, root)
                if idx.data() == name:
                    return v.viewport(), v.visualRect(idx)
    return None


def choose_in_dialog(rec, folder: str):
    """In the open folder dialog: click ``folder`` and Choose."""
    yield from rec.wait(lambda: rec.app.activeModalWidget() is not None)
    d = rec.app.activeModalWidget()
    d.setSidebarUrls([QUrl.fromLocalFile(str(DEMO))])
    d.setHistory([])
    yield from rec.wait(lambda: dialog_item(d, folder) is not None)
    yield from rec.hold(0.4)
    yield from rec.click(*dialog_item(d, folder))
    choose = next(b for b in d.findChildren(QPushButton) if b.text().replace("&", "") == "Choose")
    yield from rec.click(choose)


# -- the screenplay ------------------------------------------------------------------------------
def screenplay(rec, viewer):
    from napari_aft._widget import AFTWidget

    win = rec.win
    say, hold, move, click, type_, wait = (
        rec.say,
        rec.hold,
        rec.move,
        rec.click,
        rec.type,
        rec.wait,
    )
    bar = win.menuBar()

    # 1. Open the sample and the plugin
    say("Open the sample cell: File, Open Sample, napari-aft.")
    yield from hold(1.0)
    yield from click(bar, bar.actionGeometry(menu_action(bar, "File")))
    file_menu = menu_action(bar, "File").menu()
    sample = menu_action(file_menu, "Open Sample")
    yield from click(file_menu, file_menu.actionGeometry(sample))
    sub = sample.menu()
    plugin = menu_action(sub, "napari-aft")
    yield from click(sub, sub.actionGeometry(plugin))
    yield from click(
        plugin.menu(), plugin.menu().actionGeometry(menu_action(plugin.menu(), "Actin"))
    )
    yield from wait(lambda: len(viewer.layers) == 2)
    yield from hold(1.0)
    say("Then open the plugin: Plugins, AFT.")
    yield from click(bar, bar.actionGeometry(menu_action(bar, "Plugins")))
    plugins = menu_action(bar, "Plugins").menu()
    aft = menu_action(plugins, "AFT")
    yield from click(plugins, plugins.actionGeometry(aft))
    if aft.menu() is not None:
        yield from click(aft.menu(), aft.menu().actionGeometry(aft.menu().actions()[0]))
    yield from wait(lambda: win.findChildren(AFTWidget))
    widget = win.findChildren(AFTWidget)[0]
    yield from hold(1.4)

    # 2. Input
    say("Image is the actin channel. Labels is the cell mask.")
    yield from move(widget.image_combo)
    yield from hold(0.8)
    yield from move(widget.labels_combo)
    yield from hold(2.3)
    say("The mask limits the analysis to the cell.")
    yield from click(*eye(viewer, "actin_single_cell_mask"))
    yield from hold(1.0)
    yield from click(*eye(viewer, "actin_single_cell_mask"))
    yield from hold(1.0)

    # 3. Live preview
    say("Live preview runs AFT on the view after every change.")
    yield from click(widget.live, QPoint(9, widget.live.native.height() // 2))
    yield from wait(lambda: not widget.preview_section._preview_timer.isActive())
    yield from hold(3.5)
    say("Show window to scale draws one window and its neighborhood.")
    yield from click(widget.param_preview, QPoint(9, widget.param_preview.native.height() // 2))
    yield from hold(3.1)
    say("Larger windows give fewer, smoother vectors.")
    yield from type_(widget.window_size, "65")
    yield from hold(2.3)
    say("Smaller windows follow finer detail.")
    yield from type_(widget.window_size, "25")
    yield from hold(2.0)
    say("The neighborhood radius sets how far the order parameter looks.")
    yield from type_(widget.nrad, "3")
    yield from hold(3.1)
    say("Zoom in: the preview follows the view.")
    yield from move(viewer.window._qt_viewer.canvas.native, secs=0.8)
    yield from rec.zoom(viewer, 2.5)
    yield from wait(lambda: not widget.preview_section._preview_timer.isActive())
    yield from hold(1.5)

    # 4. Vector color
    say("Vector color: local order, orientation or eccentricity.")
    yield from click(widget.vector_color)
    view = widget.vector_color.native.view()
    yield from click(view.viewport(), view.visualRect(view.model().index(1, 0)))
    yield from hold(2.0)
    yield from click(widget.vector_color)
    yield from click(view.viewport(), view.visualRect(view.model().index(0, 0)))
    yield from hold(1.0)

    # 5. Edges and warnings
    say("Label erosion keeps windows off the cell edge.")
    yield from type_(widget.erosion, "8")
    yield from hold(2.5)
    say("Settings that inflate the order parameter turn orange.")
    yield from type_(widget.ethr, "0.4")
    yield from hold(2.5)
    yield from type_(widget.ethr, "0")
    yield from hold(0.5)

    # 6. Run
    say("Run AFT analyzes the whole image.")
    yield from rec.zoom(viewer, 1 / 2.5, secs=1.0)
    yield from click(widget.run_button)
    yield from wait(lambda: widget.run_task.idle)
    yield from hold(1.5)
    local = next(la.name for la in viewer.layers if la.name.endswith("_AFT_local_order"))
    say("The local order layer shows how well each window agrees with its neighbors.")
    yield from click(*eye(viewer, local))
    yield from hold(2.5)
    yield from click(*eye(viewer, local))
    yield from hold(1.0)

    # 7. Results
    say("Results lists the order parameter of each cell.")
    tabs = widget.tabs.tabBar()
    yield from click(tabs, tabs.tabRect(2))
    yield from hold(2.4)
    say("Export results writes two tables and the parameters.")
    yield from click(widget.export_button)
    yield from choose_in_dialog(rec, "results")
    yield from hold(2.5)

    # 8. Parameter search
    say("Parameter search runs AFT over several window sizes.")
    yield from click(tabs, tabs.tabRect(1))
    yield from type_(widget.scan_windows, "17, 25, 33, 49, 65")
    yield from type_(widget.scan_radii, "1, 2, 3")
    say("Scan plots the order parameter against window size, one line per radius.")
    yield from click(widget.scan_button)
    yield from wait(lambda: widget.scan_task.idle)
    yield from rec.scroll(widget.scroll_area, 10_000)
    yield from hold(3.3)
    yield from rec.scroll(widget.scroll_area, 0)

    # 9. Batch
    say("Batch runs the same settings on every image in a folder.")
    yield from click(tabs, tabs.tabRect(3))
    yield from click(widget.batch_dir_button)
    yield from choose_in_dialog(rec, "batch")
    yield from hold(0.5)
    say("Each image is paired with its mask by file name.")
    yield from move(widget.batch_table)
    yield from hold(3.0)
    say("Run batch writes the results of each image to the output folder.")
    yield from click(widget.batch_button)
    yield from wait(lambda: widget.batch_task.idle)
    yield from hold(3.6)

    # 10. Closing
    say("")
    yield from rec.card(
        [
            ("napari-aft", 44),
            ("pip install git+https://github.com/DBI-INFRA/napari-aft", 26),
            ("AFT: Marcotti et al. (2021), Front. Comput. Sci. 3:745831", 22),
        ],
        5.0,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("live", type=Path, help="fig8/actin_live.tiff of the paper's data")
    ap.add_argument("-o", "--out", type=Path, default=Path("docs/img/plugin_walkthrough.mp4"))
    args = ap.parse_args()
    out = args.out.resolve()
    for d in (DEMO / "results", DEMO / "batch" / "output"):
        shutil.rmtree(d, ignore_errors=True)
    make_demo(args.live)
    (DEMO / "results").mkdir()
    os.chdir(DEMO)  # the file dialogs open here

    # Qt's own menu bar and file dialogs, so the window grab shows them
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeMenuBar)
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs)
    import napari

    viewer = napari.Viewer()
    win = viewer.window._qt_window
    win.resize(*WIN)
    # napari restores its last position, which can leave part of the window off screen
    win.move(win.screen().availableGeometry().topLeft())
    win.show()
    rec = Recorder(win, out)
    error = rec.play(screenplay(rec, viewer))
    if error is not None:
        raise error
    print(f"{rec.n / FPS:.1f} s: {out}")


if __name__ == "__main__":
    sys.exit(main())
