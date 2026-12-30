"""Moving binaural sources using a local copy of MIT's compact KEMAR HRIR archive."""

from __future__ import annotations

import io
import json
import math
import re
import zipfile

import numpy as np
from scipy import signal
from scipy.io import wavfile

RATE = 48000


def read_pcm(source):
    rate, data = wavfile.read(source)
    if data.dtype.kind == "u":
        data = (data.astype(float) - 128) / 128
    elif data.dtype.kind == "i":
        data = data.astype(float) / (-np.iinfo(data.dtype).min)
    if not np.isfinite(data).all() or len(data) == 0:
        raise ValueError("Provide finite nonempty WAV audio")
    if rate != RATE:
        gcd = math.gcd(RATE, rate)
        data = signal.resample_poly(data, RATE // gcd, rate // gcd, axis=0)
    return data.astype(float)


class Ears:
    """Positive azimuth is to the right. Mirror the compact hemisphere for the left."""

    def __init__(self, path):
        angles, self.filters = [], []
        with zipfile.ZipFile(path) as z:
            for key in sorted(z.namelist()):
                m = re.search(r"/H(-?\d+)e(\d+)a\.wav$", key)
                if not m:
                    continue
                el, az = map(int, m.groups())
                h = read_pcm(io.BytesIO(z.read(key)))
                if h.ndim != 2 or h.shape[1] != 2:
                    raise ValueError("Expected stereo ear measurements")
                for sign in [1, -1] if 0 < az < 180 else [1]:
                    angles.append((sign * az, el))
                    self.filters.append(h[:, ::sign])
        if len(angles) < 3:
            raise ValueError("Expected MIT KEMAR compact.zip")
        self.filters = np.stack(self.filters)
        a, e = np.deg2rad(angles).T
        self.axes = np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)]).T

    def response(self, xyz):
        # Nearest three measurements on the sphere, continuous at +/-180 degrees.
        unit = xyz / np.linalg.norm(xyz)
        distances = np.maximum(1e-9, 1 - self.axes @ unit)
        nearest = np.argpartition(distances, 2)[:3]
        return np.average(self.filters[nearest], axis=0, weights=1 / distances[nearest])


def moving(mono, path, ears):
    """Distance delay and attenuation followed by windowed overlap-add HRIR filtering."""
    p = np.asarray(path, dtype=float)
    if p.ndim != 2 or p.shape[1] != 4 or len(p) == 0 or not np.isfinite(p).all():
        raise ValueError("Use path rows [seconds, right, forward, up]")
    if p[0, 0] != 0 or np.any(np.diff(p[:, 0]) <= 0):
        raise ValueError("Path must start at zero and times must increase")
    # Coordinate samples are in metres, relative to the listener.
    t = np.arange(len(mono)) / RATE
    xyz = np.column_stack([np.interp(t, p[:, 0], axis) for axis in p[:, 1:].T])
    distance = np.linalg.norm(xyz, axis=1)
    if np.min(distance) < 0.05:
        raise ValueError("Keep a source at least 5 cm from the listener")
    arrival = np.arange(len(mono)) + distance * (RATE / 343)
    if np.any(np.diff(arrival) <= 0):
        raise ValueError("Path approaches faster than sound")
    clock = np.arange(int(np.ceil(arrival[-1])) + 1)
    wet = np.interp(clock, arrival, mono / np.maximum(0.5, distance), left=0.0, right=0.0)
    hop = 512
    window = np.hanning(2 * hop + 1)[:-1]
    result = np.zeros((len(wet) + 2 * hop + ears.filters.shape[1], 2))
    for center in range(0, len(wet) + hop, hop):
        lo, hi = max(0, center - hop), min(len(wet), center + hop)
        if lo >= hi:
            continue
        i = min(len(xyz) - 1, int(np.searchsorted(arrival, center)))
        block = wet[lo:hi] * window[lo - center + hop : hi - center + hop]
        pair = signal.fftconvolve(block[:, None], ears.response(xyz[i]), axes=0)
        result[lo : lo + len(pair)] += pair
    return result[: len(wet) + ears.filters.shape[1] - 1]


def mix(plan, archive, output):
    config = json.loads(plan.read_text(encoding="utf8"))
    count = round(float(config["seconds"]) * RATE)
    if count <= 0 or not config["sources"]:
        raise ValueError("Need a positive duration and sources")
    ears = Ears(archive)
    audio = np.zeros((count, 2))
    if output.resolve() in {archive.resolve(), plan.resolve()}:
        raise ValueError("Use a new output path")
    for cue in config["sources"]:
        src = (plan.parent / cue["file"]).resolve()
        if src == output.resolve():
            raise ValueError("Refusing to overwrite an input")
        part = read_pcm(src)
        if "path" in cue:
            part = moving(part if part.ndim == 1 else part.mean(axis=1), cue["path"], ears)
        elif part.ndim == 1:
            part = part[:, None]
        elif part.shape[1] != 2:
            raise ValueError("Bed must be mono or stereo")
        start = round(float(cue.get("at", 0)) * RATE)
        if start < 0 or start >= count:
            raise ValueError("Cue starts outside the mix")
        n = min(count - start, len(part))
        audio[start : start + n] += part[:n] * 10 ** (float(cue.get("db", 0)) / 20)
    if not np.isfinite(audio).all():
        raise ValueError("Invalid gain")
    # One stereo-linked gain reduction keeps relative ear levels intact.
    audio *= 0.86 / max(0.86, float(np.max(np.abs(audio))))
    output.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(output, RATE, audio.astype(np.float32))


def command(args):
    try:
        mix(args.plan, args.hrir, args.output)
    except (
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
        AttributeError,
        OSError,
        zipfile.BadZipFile,
    ) as err:
        raise SystemExit(f"Spatial mix error: {err}") from err
    print(f"Saved 48 kHz stereo WAV: {args.output}")
