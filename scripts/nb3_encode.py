"""Stream frames to and from ffmpeg one at a time, publishing only complete encodes."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Iterator, List, Sequence

from PIL import Image

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# ffmpeg reads looped still images at 25 fps, so `stitch --crossfade` is timed in these ticks.
TICK_RATE = 25


class FrameWriter:
    """Pipe RGB frames into ffmpeg; `output` appears only if every frame encodes.

    `args` are the ffmpeg arguments that follow the frame input (extra inputs and codec
    options). ffmpeg starts on the first frame, which fixes the frame size. A failed encode
    prints `label` with ffmpeg's log and exits with its code, leaving `output` untouched.
    """

    def __init__(
        self,
        output: Path,
        fps: object,
        args: Sequence[str],
        pix_fmt: str = "rgb24",
        label: str = "FFmpeg error",
    ) -> None:
        self.output, self.fps, self.args = output, str(fps), list(args)
        self.pix_fmt, self.label = pix_fmt, label
        self.count = 0
        self.size = None
        self.proc = None

    def __enter__(self) -> "FrameWriter":
        # Beside the output, with the same name, so ffmpeg picks the same container
        # and the final rename stays on one filesystem.
        self.tmp = tempfile.TemporaryDirectory(prefix=".nb3_", dir=self.output.parent)
        self.partial = Path(self.tmp.name) / self.output.name
        self.log = tempfile.TemporaryFile()
        return self

    def write(self, frame: Image.Image) -> None:
        if self.proc is None:
            self.size = frame.size
            self.proc = subprocess.Popen(
                [
                    "ffmpeg", "-y",
                    "-f", "rawvideo", "-pix_fmt", self.pix_fmt,
                    "-s", f"{frame.width}x{frame.height}",
                    "-framerate", self.fps, "-i", "pipe:0",
                    *self.args, str(self.partial),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self.log,
            )
        if frame.size != self.size:
            frame = frame.resize(self.size, Image.Resampling.BICUBIC)
        if self.pix_fmt == "gbrp":
            r, g, b = frame.split()
            data = g.tobytes() + b.tobytes() + r.tobytes()
        else:
            data = frame.tobytes()
        try:
            self.proc.stdin.write(data)
        except BrokenPipeError:
            self._finish()
            raise SystemExit(f"{self.label}: ffmpeg stopped after {self.count} frames, before the last one") from None
        self.count += 1

    def _finish(self) -> None:
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        code = self.proc.wait()
        if code:
            self.log.seek(0)
            log = self.log.read().decode("utf-8", "replace")
            print(f"{self.label}:\n" + log, file=sys.stderr)
            sys.exit(code)

    def __exit__(self, kind, value, traceback) -> None:
        try:
            if kind is None:
                if self.proc is None:
                    raise ValueError(f"No frames to encode for {self.output}")
                self._finish()
                os.replace(self.partial, self.output)
        finally:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
            if self.proc is not None and not self.proc.stdin.closed:
                try:
                    self.proc.stdin.close()
                except BrokenPipeError:
                    pass
            self.log.close()
            self.tmp.cleanup()


def decode_frames(video: Path) -> Iterator[Image.Image]:
    """Yield a video's frames as RGB images.

    Frames travel as PNG, so pixel format conversion and frame timing match an
    `ffmpeg -i video f_%05d.png` extraction.
    """
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(video),
           "-f", "image2pipe", "-c:v", "png", "pipe:1"]
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log)
        try:
            while True:
                data = _read_png(proc.stdout)
                if data is None:
                    break
                yield Image.open(io.BytesIO(data)).convert("RGB")
            if proc.wait():
                log.seek(0)
                raise subprocess.CalledProcessError(proc.returncode, cmd, stderr=log.read())
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()


def _read_png(stream) -> bytes | None:
    """Read one PNG from a concatenated stream; None at the end or on a truncated file."""
    parts = [stream.read(8)]
    if parts[0] != PNG_SIGNATURE:
        return None
    while True:
        head = stream.read(8)
        if len(head) < 8:
            return None
        length = int.from_bytes(head[:4], "big") + 4  # data and CRC
        body = stream.read(length)
        if len(body) < length:
            return None
        parts += [head, body]
        if head[4:] == b"IEND":
            return b"".join(parts)


def _ticks(seconds: str) -> int:
    """A four-decimal ffmpeg time in ticks, rounded half up as ffmpeg does."""
    return (round(float(seconds) * 10000) * TICK_RATE + 5000) // 10000


def crossfade_timing(count: int, frame_dur: float, xf: float) -> tuple[int, int, List[int]]:
    """(ticks per still, ticks per fade, start tick of each fade) of the old xfade chain."""
    offsets = []
    offset = frame_dur - xf
    for _ in range(1, count):
        offsets.append(_ticks(f"{offset:.4f}"))
        offset += frame_dur - xf
    return _ticks(f"{frame_dur:.4f}"), _ticks(f"{xf:.4f}"), offsets


def crossfade_frames(
    stills: Iterable[Image.Image], hold: int, fade: int, offsets: Sequence[int]
) -> Iterator[Image.Image]:
    """Reproduce a chain of ffmpeg `xfade=fade` filters over held stills, at TICK_RATE.

    Only the frames from the next fade's start onward can still change, at most `hold`.
    """
    stills = iter(stills)
    pending = [next(stills)] * hold
    start = 0  # tick of pending[0]
    for still, offset in zip(stills, offsets):
        ready = offset - start
        yield from pending[:ready]
        yield from [pending[-1]] * (ready - len(pending))
        pending = pending[ready:]
        start = offset
        mixed = [still] * hold
        for i in range(min(fade, hold, len(pending))):
            mixed[i] = _mix(pending[i], still, i, fade)
        pending = mixed
    yield from pending


def _mix(old: Image.Image, new: Image.Image, step: int, fade: int) -> Image.Image:
    """xfade's blend `step` ticks into a fade of `fade` ticks, in its float32 arithmetic."""
    try:
        import numpy as np
    except ImportError:  # optional, as in nb3_video; at most one level apart
        return Image.blend(old, new, step / fade)
    w = np.float32(1.0) - np.float32(step) / np.float32(fade)  # the old picture's share
    rest = np.asarray(new, np.float32) * (np.float32(1.0) - w)
    # One fused multiply-add, as ffmpeg built for arm64 does it, so the pixels match exactly.
    mixed = (np.asarray(old, np.float64) * float(w) + rest).astype(np.float32)
    return Image.fromarray(mixed.astype(np.uint8), "RGB")
