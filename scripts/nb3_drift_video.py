"""Stream a film or frame folder one frame at a time and flag technical faults."""

from __future__ import annotations

import subprocess
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

IMAGES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def image_files(folder):
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGES)
    if not files:
        raise ValueError("No images found in %s" % folder)
    return files


def frames(source):
    """Yield RGB uint8 arrays. Only the current frame is held."""
    source = Path(source)
    if source.is_dir():
        size = None
        for path in image_files(source):
            with Image.open(path) as image:
                size = size or image.size
                if image.size != size:
                    raise ValueError("Frame %s is %dx%d, the frames before it are %dx%d"
                                     % (path, *image.size, *size))
                yield np.array(image.convert("RGB"))
        return
    if not source.is_file():
        raise ValueError("Missing film: %s" % source)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0:s=x", str(source)],
        capture_output=True, text=True,
    )
    try:
        width, height = [int(v) for v in probe.stdout.strip().split("x")[:2]]
    except ValueError:
        raise ValueError("ffprobe found no video stream in %s" % source)
    args = ["ffmpeg", "-v", "error", "-nostdin", "-noautorotate", "-i", str(source), "-map",
            "0:v:0", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    size = width * height * 3
    proc = subprocess.Popen(args, stdout=subprocess.PIPE)
    try:
        while True:
            data = proc.stdout.read(size)
            if len(data) < size:
                break
            yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
        if proc.wait():
            raise ValueError("ffmpeg could not decode %s" % source)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()


def thumbnail(frame):
    """Block means on a grid of at most about 96 by 96."""
    h, w = frame.shape[:2]
    by, bx = max(1, h // 72), max(1, w // 96)
    cut = frame[: h // by * by, : w // bx * bx].astype(np.float32)
    return cut.reshape(h // by, by, w // bx, bx, 3).mean(axis=(1, 3))


class Technical:
    """Black, frozen, flash and jump detection from consecutive thumbnails.

    cuts: frame numbers where a new shot starts, so a change there is expected.
    """

    def __init__(self, cuts=None, freeze=12):
        self.cuts, self.freeze = cuts, max(2, freeze)
        self.events = []
        self.count = 0
        self.before = self.last = None
        self.recent = deque(maxlen=24)
        self.still = self.black = 0
        self.pending = None

    def add(self, kind, frame, score, reason, length=1):
        self.events.append({"kind": kind, "frame": frame, "frames": length,
                            "score": round(float(score), 2), "reason": reason})

    def _close(self, kind):
        run = self.still if kind == "frozen" else self.black
        first = self.count - run
        if kind == "black" and run:
            self.add("black", first, 10, "black for %d frame(s)" % run, run)
        if kind == "frozen" and run + 1 >= self.freeze:
            self.add("frozen", first - 1, 3 + run / 100.0,
                     "picture held unchanged for %d frames (fine if intended)" % (run + 1), run + 1)

    def push(self, frame):
        small = thumbnail(frame)
        n = self.count
        dark = small.mean() < 8 and np.percentile(small, 99) < 24
        same = self.last is not None and np.abs(small - self.last).max() < 3.0
        if same and not dark:
            self.still += 1
        else:
            self._close("frozen")
            self.still = 0
        if dark:
            self.black += 1
        else:
            self._close("black")
            self.black = 0
        delta = 0.0 if self.last is None else float(np.abs(small - self.last).mean())
        cut = self.cuts is not None and n in self.cuts
        if self.pending:
            # A jump that returns at once was a single-frame flash.
            at, size = self.pending
            if float(np.abs(small - self.before).mean()) < 0.35 * size:
                self.add("flash", at, 8, "single frame unlike both neighbours")
            elif delta > 0.5 * size:
                pass  # the picture keeps changing: fast motion, not a jump
            elif not (self.cuts is not None and at in self.cuts):
                self.add("jump", at, 5 + size / 100.0, "sudden change inside a shot"
                         if self.cuts is not None else "cut or sudden jump")
            self.pending = None
        if self.last is not None and not dark:
            usual = float(np.median(self.recent)) if self.recent else 0.0
            back = self.before is not None and float(np.abs(small - self.before).mean()) < 0.35 * delta
            if delta > max(9.0, 5 * usual) and not (back and not cut):
                self.pending = (n, delta)
            if not cut and not back:
                self.recent.append(delta)
        if cut:
            self.recent.clear()
        self.before, self.last = self.last, small
        self.count += 1

    def finish(self):
        self._close("frozen")
        self._close("black")
        if self.pending and not (self.cuts is not None and self.pending[0] in self.cuts):
            self.add("jump", self.pending[0], 5, "sudden change on the last frame")
        self.pending = None
        return self.events
