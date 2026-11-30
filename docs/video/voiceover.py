"""Add a spoken voiceover to a rendered video, one clip per caption.

Kokoro needs its own environment (``pip install kokoro soundfile``). Run::

    python docs/video/voiceover.py <captions.vtt> <video.mp4> <out_dir> [voice] [speed]

The walkthrough writes its .vtt next to the video. For the explainer, ``explainer_vtt.py``
writes it. The output folder gets one wav per caption, track.wav (each clip at its caption
start, or right after the previous clip if that one is still speaking), voiced.mp4 (the
video with that track) and report.txt (timing and phonemes per caption). A caption needs
a hold long enough for its clip, or the voice falls behind the picture.
"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro import KPipeline

RATE = 24000
GAP = 0.15  # s of silence kept between two clips that would otherwise touch
# Spoken form only. Misaki reads [word](/phonemes/) as a fixed pronunciation.
SAY = [
    (r"napari-aft", "napari AFT"),
    (r"\bnapari\b", "[napari](/nəpˈɑɹi/)"),
    (r"\bAFT\b", "[AFT](/ˌAˌɛftˈi/)"),
    (r"°", " degrees"),
    (r"\bFourier\b", "[Fourier](/fˈʊɹiˌA/)"),
]


def seconds(stamp):
    h, m, s = stamp.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def captions(vtt):
    pattern = r"(\S+) --> (\S+)\n(.+)"
    return [
        (seconds(a), seconds(b), text.strip())
        for a, b, text in re.findall(pattern, Path(vtt).read_text())
    ]


def spoken(text):
    for pattern, repl in SAY:
        text = re.sub(pattern, repl, text)
    return text


def main(vtt, video, out_dir, voice="af_heart", speed="1"):
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
    length = float(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                video,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    track = np.zeros(int(length * RATE) + 1, dtype=np.float32)
    free_at, report = 0.0, []
    for i, (start, end, text) in enumerate(captions(vtt), 1):
        parts = list(pipe(spoken(text), voice=voice, speed=float(speed)))
        clip = np.concatenate([p.audio.numpy() for p in parts])
        sf.write(out_dir / f"{i:02d}.wav", clip, RATE)
        at = max(start, free_at)
        n = min(len(clip), len(track) - int(at * RATE))
        if n > 0:
            track[int(at * RATE) : int(at * RATE) + n] = clip[:n]
        if n < len(clip):
            report.append(f"   clip {i:02d} runs past the end of the video and is cut")
        free_at = at + len(clip) / RATE + GAP
        dur, slot = len(clip) / RATE, end - start
        notes = []
        if dur > slot:
            notes.append(f"over its slot by {dur - slot:.1f} s")
        if at > start:
            notes.append(f"starts {at - start:.1f} s late")
        report.append(
            f"{i:02d}  slot {slot:4.1f}  audio {dur:4.1f}  {', '.join(notes)}\n"
            f"    {text}\n    {' '.join(p.phonemes for p in parts)}"
        )
        print(report[-1], flush=True)
    sf.write(out_dir / "track.wav", track, RATE)
    (out_dir / "report.txt").write_text("\n".join(report) + "\n")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            video,
            "-i",
            out_dir / "track.wav",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            out_dir / "voiced.mp4",
        ],
        check=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
