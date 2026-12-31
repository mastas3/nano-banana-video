"""Join encoded parts into one movie without encoding the picture again."""

from __future__ import annotations

import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path

from nb3_shots import REORDER


def join(parts, output, fps, workspace, audio=None, start=0):
    """Write (file, frames) parts to output, with audio cut or padded to the picture.

    `start` is the film frame where the first part begins, so a single shot keeps
    its own stretch of the soundtrack.
    """
    count = sum(n for _, n in parts)
    at, lines = 0, ["ffconcat version 1.0"]
    for file, n in parts:
        # Lengths are differences of rounded positions, so rounding never adds up.
        length = round(Fraction(at + n, fps) * 1000000) - round(Fraction(at, fps) * 1000000)
        name = str(Path(file).resolve()).replace("'", "'\\''")
        lines += [f"file '{name}'", f"duration {length}us"]
        at += n
    listing, movie = Path(workspace) / "parts.txt", Path(workspace) / "movie.mp4"
    listing.write_text("\n".join(lines) + "\n", encoding="utf8")
    call = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing)]
    if audio:
        a, b = Fraction(start, fps), Fraction(start + count, fps)
        call += ["-protocol_whitelist", "file", "-i", str(audio), "-map", "0:v", "-map", "1:a:0", "-af",
                 "aresample=48000:async=1:first_pts=0,apad,"
                 f"atrim=start_sample={round(a * 48000)}:end_sample={round(b * 48000)},asetpts=N/SR/TB",
                 "-ar", "48000", "-c:a", "aac", "-b:a", "256k"]
    # Snap pictures to whole frames and count decoding times through the joins. Parts of
    # one or two frames have no reordering delay, so their own decoding times would clash.
    unit = f"({fps}*TB)"
    snap = f"setts=pts=round(PTS*TB*{fps})/{unit}:dts=(N-{REORDER})/{unit}:duration=1/{unit}"
    call += ["-c:v", "copy", "-bsf:v", snap, "-video_track_timescale", str(fps * 256),
             "-movflags", "+faststart", str(movie)]
    done = subprocess.run(call, check=False, capture_output=True, text=True)
    if done.returncode:
        raise ValueError(f"ffmpeg could not join the shots: {done.stderr.strip()}")
    check(movie, count, fps)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # The cache may be on another disk, so the last step is a rename beside the output.
    draft = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    try:
        copy(movie, draft)
        os.replace(draft, output)
    finally:
        if draft.exists():
            draft.unlink()


def copy(source, target):
    try:
        os.replace(source, target)
    except OSError:
        with source.open("rb") as a, target.open("wb") as b:
            for block in iter(lambda: a.read(1 << 20), b""):
                b.write(block)


def check(movie, count, fps):
    """Read every packet: the right number, one per frame period, none missing or doubled.

    Each part was decoded when it was made. This proves that joining kept them all.
    """
    found = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=time_base:packet=pts,dts", "-of", "json", str(movie)],
        check=False, capture_output=True, text=True)
    data = json.loads(found.stdout or "{}")
    if found.returncode or not data.get("streams"):
        raise ValueError(f"cannot read the joined film: {found.stderr.strip()}")
    base = Fraction(data["streams"][0]["time_base"]) * fps
    rows = [(int(p.get("pts", -1)) * base, int(p.get("dts", 0)) * base) for p in data["packets"]]
    times = sorted(pts for pts, _ in rows)
    if times != list(range(count)):
        wrong = next((i for i, t in enumerate(times) if t != i), len(times))
        raise ValueError(f"joined film has {len(times)} of {count} frames, first wrong timestamp at frame {wrong}")
    if any(dts != i - REORDER or pts < dts for i, (pts, dts) in enumerate(rows)):
        raise ValueError("joined film has pictures out of decoding order")
