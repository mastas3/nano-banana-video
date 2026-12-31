"""Body command: bake performance, draw an orthographic preview and export 3D tracks."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from nb3_body import bake, controls
from nb3_motion import integer, number, paint
from PIL import Image, ImageColor, ImageDraw, ImageOps


def project(points, origin, ppm, yaw):
    """Orthographic view of one joint or a complete simulated patch."""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return origin + np.asarray(points) @ np.array([[c, 0], [0, -1], [-s, 0]]) * ppm


def draw(canvas, actor, frame, view, ppm, head):
    joints, panels, _ = frame
    points = {name: view(xyz) for name, xyz in joints.items()}
    d = ImageDraw.Draw(canvas)
    size = ppm * actor.get("scale", 1)
    color = actor.get("color", "#83a7be")
    edge = "#0a121e"
    trim = actor.get("trim", "#ffd482")
    hair = actor.get("hair_color", "#e9ecff")
    shadow = "#354e64"

    def path(a, b, width, tone):
        d.line([tuple(a), tuple(b)], fill=tone, width=max(1, round(size * width)))

    def bead(a, r, tone):
        v = max(1, r * size)
        d.ellipse([tuple(a - v), tuple(a + v)], fill=tone)

    def bone(a, b, u, v, tone):
        start, end = points[a], points[b]
        direction = end - start
        n = (
            np.array([-direction[1], direction[0]])
            * size
            / max(0.01, np.linalg.norm(direction))
        )
        poly = [start - u * n, end - v * n, end + v * n, start + u * n]
        d.polygon([tuple(z) for z in poly], fill=tone, outline=edge)
        d.polygon(
            [
                tuple(z)
                for z in (
                    start - 0.84 * u * n,
                    end - 0.45 * v * n,
                    start + 0.34 * u * n,
                )
            ],
            fill=shadow,
        )
        bead(end, v * 0.92, tone)

    def cloth(front):
        for spec, mesh in zip(actor.get("pieces", []), panels):
            if bool(spec.get("front", False)) != front:
                continue
            grid = view(mesh)
            if spec["type"] == "hair":
                for i, (a, b) in enumerate(zip(grid, grid[1:])):  # noqa: RUF007 (Python 3.9)
                    path(
                        a[0], b[0], 0.045 * (1 - i / len(grid)), spec.get("color", hair)
                    )
            else:
                fill = spec.get("color", "#e45539")
                for a, b in zip(grid, grid[1:]):  # noqa: RUF007 (Python 3.9)
                    for j in range(len(a) - 1):
                        tile = [tuple(q) for q in (a[j], a[j + 1], b[j + 1], b[j])]
                        d.polygon(
                            tile,
                            fill=fill if j % 2 == 0 else spec.get("shade", "#912534"),
                        )
                    path(a[0], b[0], 0.008, trim)
                path(grid[-1, 0], grid[-1, -1], 0.012, trim)

    def arm(side, tone):
        bone("shoulder" + side, "elbow" + side, 0.085, 0.05, tone)
        bone("elbow" + side, "wrist" + side, 0.066, 0.04, tone)
        bead(points["wrist" + side], 0.063, trim)

    cloth(False)
    far, near = (
        ("_r", "_l")
        if joints["shoulder_l"][2] > joints["shoulder_r"][2]
        else ("_l", "_r")
    )
    for side, tone in [(far, shadow), (near, color)]:
        bone("hip" + side, "knee" + side, 0.115, 0.071, tone)
        bone("knee" + side, "ankle" + side, 0.09, 0.046, tone)
        bone("ankle" + side, "toe" + side, 0.059, 0.026, trim)
    arm(far, shadow)
    bone("pelvis", "chest", 0.139, 0.188, color)
    bone("chest", "neck", 0.143, 0.063, color)
    c = points["head"]
    gaze = points["gaze"] - c
    if head is None:
        bead(c, 0.141, edge)
        bead(c, 0.124, hair)
        path(c - 0.44 * gaze, c + 0.98 * gaze, 0.078, shadow)
        bead(c + 0.69 * gaze, 0.022, trim)
    else:
        flip = gaze[0] < 0
        img = ImageOps.mirror(head) if flip else head
        angle = math.atan2(gaze[1], abs(gaze[0])) * (-1 if flip else 1)
        basis = (
            complex(math.cos(angle), math.sin(angle))
            * size
            * actor.get("head_width", 0.36)
            / img.width
        )
        paint(canvas, img, complex(*c), basis, (0.5, 0.5), 1)
    arm(near, color)
    cloth(True)
    if actor.get("sword"):
        path(points["wrist_l"], points["sword"], 0.046, trim)
        path(points["wrist_l"], points["sword"], 0.018, "#fff4de")


def scene(doc, base):
    """Read everything that shapes the picture of a performance, but not the movement."""
    fps, count = integer(doc.get("fps", 60), 1), integer(doc["frames"], 1)
    w, h = integer(doc["width"], 2), integer(doc["height"], 2)
    if w % 2 or h % 2 or not doc["actors"]:
        raise ValueError("expected even output dimensions and at least one actor")
    ppm = number(doc.get("pixels_per_metre", h / 2.7))
    origin = np.asarray(doc.get("origin", [w * 0.5, h * 0.87]), float)
    yaw = number(doc.get("camera_yaw", 12))
    if ppm <= 0 or origin.shape != (2,) or not np.isfinite(origin).all():
        raise ValueError("invalid camera origin or scale")
    inputs = set()

    def still(name, mode):
        file = (base / name).resolve()
        inputs.add(file)
        with Image.open(file) as src:
            return src.convert(mode)

    if doc.get("plate"):
        bg = ImageOps.fit(still(doc["plate"], "RGB"), (w, h))
    else:
        bg = Image.new(
            "RGB", (w, h), ImageColor.getrgb(doc.get("background", "#142033"))
        )
        ImageDraw.Draw(bg).line([(0, origin[1]), (w, origin[1])], "#516477", width=2)
    cast, names = [], set()
    for actor in doc["actors"]:
        name = actor["id"]
        if not isinstance(name, str) or not name.isidentifier() or name in names:
            raise ValueError("each actor needs a unique identifier")
        names.add(name)
        if number(actor.get("head_width", 0.36)) <= 0:
            raise ValueError("positive head_width required")
        cast.append((actor, still(actor["head"], "RGBA") if actor.get("head") else None))
    return SimpleNamespace(
        size=(w, h),
        fps=fps,
        count=count,
        bg=bg,
        ppm=ppm,
        view=lambda points: project(points, origin, ppm, yaw),
        cast=cast,
        inputs=inputs,
    )


def perform(doc):
    """Check every actor, then simulate them together in order from the first frame.

    Each step gives one (joints, panels, checks) per actor. Hair and cloth carry
    their motion from frame to frame, so this can never start in the middle.
    """
    fps, count = integer(doc.get("fps", 60), 1), integer(doc["frames"], 1)
    moves = []
    for actor in doc["actors"]:
        options = actor.get("physics", {})
        if not isinstance(options, dict) or options.keys() - {
            "ground",
            "clearance",
            "substeps",
            "iterations",
            "material",
            "preroll",
        }:
            raise ValueError("unexpected physics settings")
        moves.append(
            bake(
                controls(actor["keys"], count),
                fps,
                actor.get("pieces", []),
                number(actor.get("scale", 1)),
                strict=not actor.get("allow_miss", False),
                **options,
            )
        )
    return zip(*moves)


def picture(shot, frames):
    """Draw one frame of the whole cast. It depends only on that frame's tracks."""
    canvas = shot.bg.copy()
    for (actor, head), frame in zip(shot.cast, frames):
        draw(canvas, actor, frame, shot.view, shot.ppm, head)
    return canvas


def record(stats, name, i, qa):
    """Keep the worst reach, attachment and strain of one actor."""
    rec = stats.setdefault(
        name,
        {
            "max_miss_m": 0.0,
            "max_pin_error_m": 0.0,
            "peak_strain": 0.0,
            "peak_frame": 0,
        },
    )
    rec["max_miss_m"] = max([rec["max_miss_m"], *qa["misses"].values()])
    rec["max_pin_error_m"] = max(rec["max_pin_error_m"], qa["pin_error"])
    if qa["peak_strain"] > rec["peak_strain"]:
        rec.update(peak_strain=qa["peak_strain"], peak_frame=i)


def render(plan, output, report=None, tracks=None):
    doc = json.loads(plan.read_text(encoding="utf8"))
    shot, moves = scene(doc, plan.parent), perform(doc)
    (w, h), fps, count = shot.size, shot.fps, shot.count
    inputs, stats, log = {plan.resolve()} | shot.inputs, {}, {}
    paths = [p.resolve() for p in (output, tracks, report) if p is not None]
    if set(paths) & inputs or len(set(paths)) != len(paths):
        raise ValueError("use distinct input and output paths")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        movie = Path(temp) / "movie.mp4"
        command = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-r",
            str(fps),
            "-s",
            f"{w}x{h}",
            "-pix_fmt",
            "rgb24",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(movie),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            for i, frames in enumerate(moves):
                for (actor, _), (joints, panels, qa) in zip(shot.cast, frames):
                    name = actor["id"]
                    record(stats, name, i, qa)
                    if tracks:
                        for part, pos in joints.items():
                            log.setdefault(name + "." + part, []).append(pos)
                        for j, panel in enumerate(panels):
                            log.setdefault(f"{name}.piece_{j}", []).append(panel)
                proc.stdin.write(picture(shot, frames).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("body preview encoding failed")
        os.replace(movie, output)
    if tracks:
        with tracks.open("wb") as stream:
            np.savez_compressed(stream, fps=fps, **log)
    result = {"frames": count, "fps": fps, "actors": stats}
    if report:
        report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    return result


def command(args):
    print(
        json.dumps(render(args.plan, args.output, args.report, args.tracks), indent=2)
    )
