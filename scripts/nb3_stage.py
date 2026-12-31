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


def draw(canvas, actor, frame, view, ppm, head, perform_drawing=None):
    """Paint one actor. perform_drawing(joints) replaces the mannequin between the cloth layers."""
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

    def blade():
        if actor.get("sword"):
            path(points["wrist_l"], points["sword"], 0.046, trim)
            path(points["wrist_l"], points["sword"], 0.018, "#fff4de")

    cloth(False)
    if perform_drawing:
        perform_drawing(joints)
        cloth(True)
        blade()
        return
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
    blade()


def check_keys(doc):
    for actor in doc["actors"]:
        if "keys" not in actor and "moves" in actor:
            raise ValueError(f"{actor.get('id')} is written as moves. Run moves expand on the file and use its result")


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
    check_keys(doc)
    camera = doc.get("camera")
    if camera is not None and camera != "auto" and not isinstance(camera, dict):
        raise ValueError('camera must be "auto", an object of options, or null for the fixed view')
    inputs, plate = set(), None
    # What the fixed view shows of the world: left, bottom, right, top in metres.
    area = [-origin[0] / ppm, (origin[1] - h) / ppm, (w - origin[0]) / ppm, origin[1] / ppm]

    def still(name, mode):
        file = (base / name).resolve()
        inputs.add(file)
        with Image.open(file) as src:
            return src.convert(mode)

    if doc.get("plate"):
        plate = still(doc["plate"], "RGB")
        bg = ImageOps.fit(plate, (w, h))
        if camera is not None and camera != "auto" and camera.get("bounds") is not None:
            area = camera["bounds"]
        elif camera is not None:
            # Keep the plate's own resolution, so moving closer does not blur it.
            k = min(plate.width / w, plate.height / h)
            plate = ImageOps.fit(plate, (max(1, round(w * k)), max(1, round(h * k))))
    else:
        bg = Image.new(
            "RGB", (w, h), ImageColor.getrgb(doc.get("background", "#142033"))
        )
        ImageDraw.Draw(bg).line([(0, origin[1]), (w, origin[1])], "#516477", width=2)
    cast, names, drawn = [], set(), {}
    for actor in doc["actors"]:
        name = actor["id"]
        if not isinstance(name, str) or not name.isidentifier() or name in names:
            raise ValueError("each actor needs a unique identifier")
        names.add(name)
        if number(actor.get("head_width", 0.36)) <= 0:
            raise ValueError("positive head_width required")
        cast.append((actor, still(actor["head"], "RGBA") if actor.get("head") else None))
        if actor.get("drawings") is not None:
            from nb3_drawn import load_drawings

            sheet = (base / actor["drawings"]).resolve()
            drawn[name] = load_drawings(sheet, ppm)
            if drawn[name].frames != count:
                raise ValueError(f"{name}: the pose sheet covers {drawn[name].frames} frames, the scene {count}")
            inputs.update([sheet, *(f.resolve() for f in drawn[name].files)])
    return SimpleNamespace(
        size=(w, h),
        fps=fps,
        count=count,
        bg=bg,
        ppm=ppm,
        yaw=yaw,
        view=lambda points: project(points, origin, ppm, yaw),
        plate=plate,
        area=area,
        ground=None if plate else doc.get("background", "#142033"),
        lens=None,
        drawn=drawn,
        bent={name: [] for name in drawn},
        cast=cast,
        inputs=inputs,
    )


def log_frame(log, name, joints, panels):
    """Append one frame of an actor under the names of the --tracks export."""
    for part, pos in joints.items():
        log.setdefault(name + "." + part, []).append(pos)
    for j, panel in enumerate(panels):
        log.setdefault(f"{name}.piece_{j}", []).append(panel)


def aim(doc, shot, tracks, first=0, last=None):
    """Solve the automatic camera of one shot, frames first to last included.

    tracks holds the whole performance. Each side of a cut is solved on its own, so
    the view never prepares for something that happens after the cut.
    """
    from nb3_camera import plan_camera, plate_boxes, stage_view

    camera = plan_camera(doc, tracks, first, last)
    origin, ppm = stage_view(camera, *shot.size)
    boxes = plate_boxes(camera, shot.area, shot.plate.size) if shot.plate else None
    shot.lens = SimpleNamespace(first=first, origin=origin, ppm=ppm, boxes=boxes, report=camera.report)


def movement(actor, count, fps, notes):
    """The samples of one actor, corrected for weight if the plan asks for it."""
    if actor.get("dynamics") is None:
        return controls(actor["keys"], count)
    from nb3_dynamics import perform as correct

    try:
        samples, notes[actor["id"]] = correct(actor, count, fps)
    except ValueError as err:
        raise ValueError(f"{actor['id']}: {err}") from err
    return samples


def perform(doc, notes=None):
    """Check every actor, then simulate them together in order from the first frame.

    A dict given as notes receives the dynamics report of each corrected actor.

    Each step gives one (joints, panels, checks) per actor. Hair and cloth carry
    their motion from frame to frame, so this can never start in the middle.
    """
    fps, count = integer(doc.get("fps", 60), 1), integer(doc["frames"], 1)
    moves, notes = [], {} if notes is None else notes
    check_keys(doc)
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
                movement(actor, count, fps, notes),
                fps,
                actor.get("pieces", []),
                number(actor.get("scale", 1)),
                strict=not actor.get("allow_miss", False),
                **options,
            )
        )
    return zip(*moves)


def picture(shot, frames, t=0):
    """Draw frame t of the whole cast. It depends only on that frame's tracks and view."""
    lens = shot.lens
    if lens is None:
        canvas, view, ppm = shot.bg.copy(), shot.view, shot.ppm
    else:
        i = t - lens.first
        origin, ppm = lens.origin[i], lens.ppm[i]

        def view(points):
            return project(points, origin, ppm, shot.yaw)

        if shot.plate:
            box = tuple(float(v) for v in lens.boxes[i])
            canvas = shot.plate.resize(shot.size, Image.Resampling.BICUBIC, box=box)
        else:
            canvas = Image.new("RGB", shot.size, ImageColor.getrgb(shot.ground))
            floor = float(origin[1])
            ImageDraw.Draw(canvas).line([(0, floor), (shot.size[0], floor)], "#516477", width=2)
    for (actor, head), frame in zip(shot.cast, frames):
        name, bend = actor["id"], None
        if name in shot.drawn:
            from nb3_drawn import paint_actor

            def bend(joints, name=name):
                cost = paint_actor(canvas, shot.drawn[name], t, joints, view, shot.yaw)
                shot.bent[name].append(cost)

        draw(canvas, actor, frame, view, ppm, head, bend)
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
    notes = {}
    shot, moves = scene(doc, plan.parent), perform(doc, notes)
    if doc.get("camera") is not None:
        moves, whole = list(moves), {}
        for frames in moves:
            for (actor, _), (joints, panels, _) in zip(shot.cast, frames):
                log_frame(whole, actor["id"], joints, panels)
        aim(doc, shot, {name: np.array(rows) for name, rows in whole.items()})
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
                        log_frame(log, name, joints, panels)
                proc.stdin.write(picture(shot, frames, i).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("body preview encoding failed")
        os.replace(movie, output)
    if tracks:
        with tracks.open("wb") as stream:
            np.savez_compressed(stream, fps=fps, **log)
    for name, note in notes.items():
        stats[name]["dynamics"] = note
    for name, rows in shot.bent.items():
        from nb3_drawn import summary

        stats[name]["drawings"] = summary(rows)
    result = {"frames": count, "fps": fps, "actors": stats}
    if shot.lens:
        result["camera"] = shot.lens.report
    if report:
        report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    return result


def command(args):
    print(
        json.dumps(render(args.plan, args.output, args.report, args.tracks), indent=2)
    )
