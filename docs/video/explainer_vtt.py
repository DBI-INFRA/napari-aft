"""Write the explainer's captions as a .vtt in video time (scene offsets and holds included).

Run with the environment that renders the video::

    python docs/video/explainer_vtt.py docs/img/aft_explained.vtt
"""

import importlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import FPS
from make_video import SCENES


def stamp(t):
    h, rest = divmod(t, 3600)
    m, s = divmod(rest, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def video_time(s, holds):
    """Inverse of with_holds' scene_time: a hold at ``at`` delays everything after it."""
    return s + sum(pause for at, pause in holds if at < s)


cues, offset = [], 0.0
for name in SCENES:
    mod = importlib.import_module(f"scene_{name}")
    duration, _ = mod.build(plt.figure())
    plt.close("all")
    holds = getattr(mod, "HOLDS", [])
    items = getattr(mod, "CAPTIONS", [])
    for k, (s, text) in enumerate(items):
        end = video_time(items[k + 1][0], holds) if k + 1 < len(items) else duration
        if text:
            cues.append((offset + video_time(s, holds), offset + end, text))
    offset += round(duration * FPS) / FPS
    print(f"{name}: {duration:.1f} s", file=sys.stderr)

lines = ["WEBVTT", ""]
for a, b, text in cues:
    lines += [f"{stamp(a)} --> {stamp(b)}", text, ""]
Path(sys.argv[1]).write_text("\n".join(lines))
