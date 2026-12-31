"""Frame-indexed drawn animation with transform hierarchies and continuous action."""

from __future__ import annotations

import bisect
import functools
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageChops, ImageStat


def integer(n, low=0):
    if type(n) is not int or n < low:
        raise ValueError(f"Expected an integer >= {low}, got {n!r}")
    return n


def number(n):
    if type(n) not in (int, float) or not math.isfinite(n):
        raise ValueError(f"Expected a finite number, got {n!r}")
    return n


def curve(keys, name, default, ease):
    """Sparse per-property monotone Hermite spline with flat holds at reversals."""
    points = [(k["f"], number(k[name])) for k in keys if name in k]
    if not points:
        return lambda _: default
    times, values = zip(*points)
    slopes = [(b - a) / (j - i) for (i, a), (j, b) in zip(points, points[1:])]  # noqa: RUF007 (Python 3.9)
    tangents = [0.0]
    for a, b in zip(slopes, slopes[1:]):  # noqa: RUF007 (Python 3.9)
        tangents.append(2 * a * b / (a + b) if a * b > 0 else 0.0)
    tangents.append(0.0)

    def at(frame):
        i = bisect.bisect_right(times, frame) - 1
        if i < 0:
            return default if name == "pose" else values[0]
        if i == len(times) - 1 or ease == "hold":
            return values[i]
        h = times[i + 1] - times[i]
        t = (frame - times[i]) / h
        a, b = values[i : i + 2]
        if ease == "linear":
            return a + (b - a) * t
        return (
            a
            + (b - a) * t * t * (3 - 2 * t)
            + h * t * (1 - t) * ((1 - t) * tangents[i] - t * tangents[i + 1])
        )

    return at


def cel_offsets(row, files, keys, select, start, end, fps):
    """Return corrections in local drawing pixels for an explicitly timed layer."""
    if "register" not in row:
        return None
    from nb3_anchors import register_cels

    spec = row["register"]
    if not isinstance(spec, dict) or set(spec) - {"marks", "pins", "window"}:
        raise ValueError("register expects marks and optional pins and window")
    if "poses" not in row or row.get("cycle") is not None or row.get("ik") is not None:
        raise ValueError("register needs explicit poses without cycle or IK on this layer")
    marks = spec.get("marks")
    if not isinstance(marks, list) or len(marks) != len(files):
        raise ValueError("register needs one [x, y] per source pose")
    size = None
    for file, point in zip(files, marks):
        with Image.open(file) as img:
            if size is not None and img.size != size:
                raise ValueError("registered cels must have the same pixel dimensions")
            size = img.size
        if (not isinstance(point, list) or len(point) != 2
                or any(not 0 <= number(x) < n for x, n in zip(point, size))):
            raise ValueError("register marks must be pixel coordinates on each cel")
    starts = [0] + [k["f"] - start for k in keys if "pose" in k and start < k["f"] < end]
    anchors = [marks[select(start + offset)] for offset in starts]
    pins = spec.get("pins", [])
    if not isinstance(pins, list):
        raise TypeError("register pins must be a list of drawing indices")
    window = number(spec.get("window", .12))
    _, shifts = register_cels(starts, anchors, end - start, fps=fps, window=window, pins=pins)
    return shifts


def load_plan(path, mode):
    return parse_plan(json.loads(path.read_text(encoding="utf8")), path.parent, mode)


def parse_plan(data, base, mode):
    """Join sections on an integer timeline. Keys can cross section boundaries."""
    width, height = (integer(data[k], 2) for k in ("width", "height"))
    if width % 2 or height % 2:
        raise ValueError("H.264 needs even width and height")
    fps = integer(data.get("fps", 24), 1)
    sections = data.get("sections", [])
    if mode == "continuous" and len(sections) < 2:
        raise ValueError("continuous requires at least two sections")
    boundaries = {}
    total = 0
    for s in sections:
        if (
            not isinstance(s["name"], str)
            or not s["name"]
            or "+" in s["name"]
            or s["name"] in boundaries
        ):
            raise ValueError("Use unique, nonempty section names without +")
        boundaries[s["name"]] = total
        total += integer(s["frames"], 1)
    frames = integer(data.get("frames", total), 1)
    if sections and total != frames:
        raise ValueError("Section lengths must sum to frames")

    def time(f):
        if isinstance(f, str):
            section, _, offset = f.partition("+")
            return boundaries[section] + integer(int(offset or 0))
        return integer(f)

    tracks, names, media = [], set(), set()
    for row in data["layers"]:
        ident = row["id"]
        if not isinstance(ident, str) or not ident or ident in names:
            raise ValueError(f"Missing or repeated layer id: {ident!r}")
        if "parent" in row and row["parent"] not in names:
            raise ValueError(f"{ident}: parent must be declared earlier")
        ik = row.get("ik")
        if ik is not None:
            # A target is an earlier layer, so a rig cannot depend on itself.
            if not isinstance(ik, dict) or ik.get("target") not in names:
                raise ValueError(f"{ident}: declare the IK target before the joint")
            upper, lower = map(number, ik["lengths"])
            bend = number(ik.get("bend", 1))
            if min(upper, lower) <= 0 or bend not in (-1, 1):
                raise ValueError("Use two positive lengths and bend 1 or -1")
            if any("angle" in k for k in row.get("keys", [])):
                raise ValueError(f"{ident}: IK controls this joint's angle")
            nodes = {ident + ".elbow", ident + ".tip"}
            if nodes & names:
                raise ValueError(f"{ident}: reserved IK node name already used")
            names.update(nodes)
        names.add(ident)
        start, end = time(row.get("in", 0)), time(row.get("out", frames))
        if not (start < end <= frames):
            raise ValueError(f"{ident}: invalid in/out")
        keys = [dict(k, f=time(k["f"])) for k in row.get("keys", [])]
        prev = -1
        for k in keys:
            if not prev < k["f"] <= frames:
                raise ValueError(f"{ident}: keys must increase within timeline")
            prev = k["f"]
            unknown = set(k) - {"f", "x", "y", "scale", "angle", "opacity", "pose"}
            if unknown:
                raise ValueError(f"{ident}: unknown keys {sorted(unknown)}")
            if number(k.get("scale", 1)) <= 0 or not 0 <= number(k.get("opacity", 1)) <= 1:
                raise ValueError(f"{ident}: positive scale and opacity in [0,1] required")
        sources = set(row) & {"image", "poses", "video"}
        if len(sources) > 1:
            raise ValueError(f"{ident}: choose one source")
        if "video" in row and mode != "hybrid":
            raise ValueError("Video inputs require hybrid mode")
        files = row.get("poses", [row.get("image", row.get("video"))] if sources else [])
        if not isinstance(files, list) or (sources and not files):
            raise ValueError(f"{ident}: expected a nonempty list of poses")
        files = [(base / p).resolve() for p in files]
        for file in files:
            if not file.is_file():
                raise ValueError(f"Missing input {file}")
            media.add(file)
        loop = row.get("cycle")
        if loop is not None:
            integer(loop, 1)
            if "poses" not in row or any("pose" in k for k in keys):
                raise ValueError("cycle selects poses automatically, remove explicit pose keys")
        for k in keys:
            if "pose" in k and ("poses" not in row or integer(k["pose"]) >= len(files)):
                raise ValueError(f"{ident}: pose outside list")
        x, y = row.get("anchor", [0.5, 0.5])
        ease = row.get("ease", "smooth")
        if ease not in ("smooth", "hold", "linear"):
            raise ValueError("ease must be smooth, hold or linear")
        parent = row.get("parent")
        defaults = {
            "x": 0 if parent else width / 2,
            "y": 0 if parent else height / 2,
            "scale": 1,
            "angle": 0,
            "opacity": 1,
            "pose": 0,
        }
        funcs = [curve(keys, n, d, "hold" if n == "pose" else ease) for n, d in defaults.items()]
        tracks.append(
            {
                "id": ident,
                "parent": parent,
                "start": start,
                "end": end,
                "files": files,
                "anchor": (number(x), number(y)),
                "cycle": loop,
                "keys": keys,
                "curves": funcs,
                "shifts": cel_offsets(row, files, keys, funcs[-1], start, end, fps),
                "ik": ik,
                "video": "video" in row,
                "trim": integer(row.get("trim", 0)),
            }
        )
    if not media:
        raise ValueError("At least one visible layer is required")
    return (width, height), fps, frames, data.get("background", "#000000"), tracks, boundaries


def solve_reach(origin, basis, target, lengths, bend):
    """Solve two rigid segments in the joint's local plane. Never stretch a limb."""
    a, b = lengths
    delta = (target - origin) / basis
    axis = delta / abs(delta) if delta else 1
    radius = min(a + b, max(abs(a - b), abs(delta)))
    # Law of cosines projected onto the ray to the goal. Equal, folded links
    # have a free elbow at radius zero. Choose the limit along the local x axis.
    parallel = (radius * radius + a * a - b * b) / (2 * radius) if radius else 0
    perp = math.sqrt(max(0, a * a - parallel * parallel))
    link = axis * complex(parallel, bend * perp)
    end = axis * radius
    return basis * link / a, origin + basis * link, basis * (end - link) / b, origin + basis * end


def world(layer, t, transforms):
    x, y, scale, angle, alpha, pose = (fn(t) for fn in layer["curves"])
    pos = complex(x, y)
    rot = scale * complex(math.cos(math.radians(angle)), math.sin(math.radians(angle)))
    if layer["parent"]:
        origin, basis, inherited = transforms[layer["parent"]]
        pos, rot, alpha = origin + pos * basis, rot * basis, alpha * inherited
    if not layer["start"] <= t < layer["end"]:
        alpha = 0
    elif layer.get("shifts") is not None:
        # Apply registration before projection. Children inherit the same motion.
        dx, dy = layer["shifts"][t - layer["start"]]
        pos += complex(dx, dy) * rot
    ik = layer["ik"]
    if ik is not None:
        target = transforms[ik["target"]][0]
        rot, hinge, lower, tip = solve_reach(pos, rot, target, ik["lengths"], ik.get("bend", 1))
        transforms[layer["id"] + ".elbow"] = hinge, lower, alpha
        transforms[layer["id"] + ".tip"] = tip, lower, alpha
    if layer["cycle"]:
        pose = ((t - layer["start"]) // layer["cycle"]) % len(layer["files"])
    transforms[layer["id"]] = pos, rot, alpha
    return pos, rot, alpha, pose


def paint(canvas, src, pos, rot, anchor, opacity):
    """Inverse-map only the visible rectangle. Premultiply before resampling edges."""
    w, h = src.size
    origin = pos - rot * complex(w * anchor[0], h * anchor[1])
    points = [origin + rot * p for p in (0, w, h * 1j, complex(w, h))]
    xs, ys = [p.real for p in points], [p.imag for p in points]
    x, y = max(0, math.floor(min(xs))), max(0, math.floor(min(ys)))
    rw = min(canvas.width, math.ceil(max(xs))) - x
    rh = min(canvas.height, math.ceil(max(ys))) - y
    if min(rw, rh) <= 0:
        return False
    offset, inv = (complex(x, y) - origin) / rot, 1 / rot
    if inv == 1 and offset == 0:
        patch = src
    else:
        matrix = (inv.real, -inv.imag, offset.real, inv.imag, inv.real, offset.imag)
        patch = src.transform((rw, rh), Image.Transform.AFFINE, matrix, Image.Resampling.BICUBIC)
    mask = patch.getchannel("A")
    if opacity < 1:
        mask = mask.point(lambda a: round(a * opacity))
    canvas.paste(patch, (x, y), mask)
    return True


@functools.lru_cache(maxsize=12)
def picture(file):
    with Image.open(file) as src:
        return src.convert("RGBA")


def clip(file, fps, trim, count):
    """Decode one local stream at output fps, retaining only the current frame."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-protocol_whitelist",
        "file",
        "-i",
        str(file),
        "-an",
        "-vf",
        f"fps={fps},trim=start_frame={trim}",
        "-frames:v",
        str(count),
        "-f",
        "image2pipe",
        "-vcodec",
        "pam",
        "-pix_fmt",
        "rgba",
        "-",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            for i in range(count):
                if proc.stdout.readline() != b"P7\n":
                    raise ValueError(f"Clip {file.name} ended at output frame {i} of {count}")
                head = {}
                while True:
                    line = proc.stdout.readline()
                    if line == b"ENDHDR\n":
                        break
                    k, v = line.split()
                    head[k] = v
                w, h = int(head[b"WIDTH"]), int(head[b"HEIGHT"])
                yield Image.frombytes("RGBA", (w, h), proc.stdout.read(w * h * 4))
            if proc.wait():
                raise ValueError(f"Cannot decode {file.name}")
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()


def compose(layers, t, size, bg, movies=None, qa=None):
    """Draw one frame. Without movie layers it depends on the frame number alone."""
    canvas = Image.new("RGB", size, bg)
    transforms = {}
    for layer in layers:
        ident = layer["id"]
        pos, rot, alpha, pose = world(layer, t, transforms)
        if not layer["start"] <= t < layer["end"]:
            continue
        if qa is not None and alpha and layer["ik"]:
            goal = transforms[layer["ik"]["target"]][0]
            if abs(transforms[ident + ".tip"][0] - goal) > 0.01:
                misses = qa["unreachable"]
                misses[ident] = misses.get(ident, 0) + 1
        # A hidden movie still advances, so occlusion cannot desync playback.
        src = next(movies[ident]) if layer["video"] else None
        if not alpha or not layer["files"]:
            continue
        if src is None:
            src = picture(layer["files"][pose])
        if not paint(canvas, src, pos, rot, layer["anchor"], alpha) and qa is not None:
            missing = qa["offscreen"]
            missing[ident] = missing.get(ident, 0) + 1
    return canvas


def play(layers, size, fps, bg, start, stop, qa=None):
    """Yield the canvases of frames start to stop - 1. Any range gives the same pixels.

    Movie layers decode from their beginning and drop the frames before the range,
    because skipping by time is not exact to the frame for every file.
    """
    movies, last = {}, {}
    for layer in layers:
        a, b = max(start, layer["start"]), min(stop, layer["end"])
        if layer["video"] and a < b:
            skip = layer["trim"] + a - layer["start"]
            movies[layer["id"]] = clip(layer["files"][0], fps, skip, b - a)
            last[layer["id"]] = b - 1
    try:
        for t in range(start, stop):
            canvas = compose(layers, t, size, bg, movies, qa)
            for ident, stream in movies.items():
                if last[ident] == t:
                    # Finish the decoder and check its exit code, even for
                    # a clip that ends at the final frame of the movie.
                    next(stream, None)
            yield canvas
    finally:
        for stream in movies.values():
            stream.close()


def render(plan, mode, output, report=None, audio=None):
    """Stream independent cels and nested joints, publishing only a complete encode."""
    size, fps, count, bg, layers, boundaries = load_plan(plan, mode)
    inputs = {path for layer in layers for path in layer["files"]} | {plan.resolve()}
    if audio:
        if not audio.is_file():
            raise ValueError(f"Missing soundtrack: {audio}")
        inputs.add(audio.resolve())
    if output.resolve() in inputs or (report and report.resolve() in inputs | {output.resolve()}):
        raise ValueError("Choose separate input, movie and report paths")
    output.parent.mkdir(parents=True, exist_ok=True)
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    qa = {
        "frames": count,
        "fps": fps,
        "sections": boundaries,
        "changes": [],
        "holds": [],
        "offscreen": {},
        "unreachable": {},
    }
    previous, still = None, 0
    shown = play(layers, size, fps, bg, 0, count, qa)
    try:
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            result = Path(tmp) / "movie.mp4"
            args = [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "pipe:0",
            ]
            if audio:
                args += [
                    "-i",
                    str(audio),
                    "-map",
                    "0:v",
                    "-map",
                    "1:a:0",
                    "-af",
                    f"apad,atrim=duration={count / fps:.9f}",
                    "-ar",
                    "48000",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "256k",
                ]
            args += [
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(result),
            ]
            with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
                for t, canvas in enumerate(shown):
                    if report:
                        sample = canvas.resize((48, 48), Image.Resampling.BOX)
                        if previous is not None:
                            delta = (
                                sum(ImageStat.Stat(ImageChops.difference(sample, previous)).mean)
                                / 3
                            )
                            if delta > 35 or t in boundaries.values():
                                qa["changes"].append({"frame": t, "rgb_delta": round(delta, 2)})
                            if delta < 0.05:
                                still += 1
                            else:
                                if still >= fps:
                                    qa["holds"].append([t - still - 1, t - 1])
                                still = 0
                        previous = sample
                    proc.stdin.write(canvas.tobytes())
                proc.stdin.close()
                if proc.wait():
                    raise ValueError("ffmpeg failed to encode movie")
            if still >= fps:
                qa["holds"].append([count - still - 1, count - 1])
            if report:
                report.write_text(json.dumps(qa, indent=2) + "\n", encoding="utf8")
            os.replace(result, output)
    finally:
        shown.close()
        picture.cache_clear()
    return qa


def command(args):
    try:
        qa = render(Path(args.plan).resolve(), args.cmd, Path(args.output), args.report, args.audio)
    except (ValueError, KeyError, TypeError, OSError, AttributeError, OverflowError) as err:
        raise SystemExit(f"Motion input or render error: {err}") from err
    print(f"Rendered {qa['frames']} frames at {qa['fps']} fps to {args.output}")
