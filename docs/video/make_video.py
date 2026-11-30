"""Make ``docs/img/aft_explained.mp4``: how AFT measures fiber alignment, for biologists.

Run it from the repository root::

    python docs/video/make_video.py                       # the whole video
    python docs/video/make_video.py fourier -o f.mp4      # only the named scenes
    python docs/video/make_video.py fourier --still 12.5  # one frame of a scene, as PNG
    python docs/video/make_video.py --scale 0.5           # half size, for a quick look

The scenes are the ``scene_<name>.py`` modules next to this file, in the order of ``SCENES``.
"""

import argparse
import importlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import DPI, FPS, PX
from matplotlib.animation import FFMpegWriter

SCENES = ["intro", "fourier", "direction", "grid", "order", "closing"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scenes", nargs="*", default=SCENES, help="scenes to render, in order")
    parser.add_argument("-o", "--output", type=Path, help="output file")
    parser.add_argument("--still", type=float, help="save the frame at this time (s) of one scene")
    parser.add_argument("--scale", type=float, default=1.0, help="output size factor")
    args = parser.parse_args()

    builds = [importlib.import_module(f"scene_{name}").build for name in args.scenes]
    fig = plt.figure(figsize=(PX[0] / DPI, PX[1] / DPI), facecolor="black")
    dpi = DPI * args.scale
    if args.still is not None:
        if len(builds) != 1:
            parser.error("--still needs exactly one scene")
        _, draw = builds[0](fig)
        draw(args.still)
        out = args.output or Path(f"{args.scenes[0]}_{args.still:g}.png")
        fig.savefig(out, dpi=dpi, facecolor="black")
        return
    out = args.output or Path("docs/img/aft_explained.mp4")
    writer = FFMpegWriter(fps=FPS, codec="h264", extra_args=["-crf", "20"])
    with writer.saving(fig, out, dpi=dpi):
        for build in builds:
            fig.clear()
            duration, draw = build(fig)
            for i in range(round(duration * FPS)):
                draw(i / FPS)
                writer.grab_frame(facecolor="black")


if __name__ == "__main__":
    main()
