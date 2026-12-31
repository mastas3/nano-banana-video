"""Perform a pose sheet: bend the finished drawings so the character follows the 3D figure.

paint_actor() is the one call a renderer needs per actor and frame.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from nb3_motion import integer, number
from nb3_poses import performance, save
from nb3_skeleton import (
    JOINTS,
    SEGMENTS,
    TURN,
    camera,
    depths,
    difference,
    features,
    limb_turns,
    paint_order,
)
from nb3_warp import Puppet
from PIL import Image, ImageColor, ImageDraw

ENOUGH = 20.0  # expected error above which another drawing is worth making
STEP = 1.25  # a zoom beyond this resizes the drawing again instead of stretching pixels


class Drawn:
    """The drawings of one actor. Layers and meshes are built when a frame first needs them.

    ppm: canvas pixels per metre of the ordinary framing. Frames are pure functions of their number.
    """

    def __init__(self, sheet, folder, ppm):
        self.sheet, self.folder = sheet, Path(folder)
        self.ppm = float(ppm)
        if not 0 < self.ppm < math.inf:
            raise ValueError("expected positive pixels per metre")
        count = len(sheet["drawings"])
        end = 0
        for span in sheet["spans"]:
            if span["from"] != end or span["to"] <= end:
                raise ValueError(f"pose sheet spans must follow each other, see frame {end}")
            end = span["to"]
            for k in [span["drawing"], *span.get("borrow", {}).values()]:
                if not 0 <= integer(k) < count:
                    raise ValueError(f"span at frame {span['from']} uses drawing {k} of {count}")
        self.frames = end
        self.files = []
        for k, item in enumerate(sheet["drawings"]):
            file = self.folder / item["drawing"]
            if not file.is_file():
                raise ValueError(f"drawing {k} (frame {item['frame']}) is missing: {file}")
            self.files.append(file)
        self.built = {}

    def span(self, t):
        for span in self.sheet["spans"]:
            if span["from"] <= t < span["to"]:
                return span
        raise ValueError(f"frame {t} is outside the {self.frames} frames of the pose sheet")

    def picture(self, k):
        """The drawing and its marks in its own pixels, whatever size the artist returned."""
        item = self.sheet["drawings"][k]
        with Image.open(self.files[k]) as src:
            if "A" not in src.getbands() and "transparency" not in src.info:
                raise ValueError(f"{self.files[k].name} has no transparency, key the background first")
            image = src.convert("RGBA")
        w, h = item["size"]
        grow = image.width / w
        if abs(image.height / h / grow - 1) > 0.02:
            raise ValueError(f"{self.files[k].name} is {image.size}, not the shape {w}x{h} of its marks")
        marks = {n: np.asarray(item["marks"][n], float) * grow for n in JOINTS}
        return image, marks, item["pixels_per_metre"] * grow

    def puppet(self, k, level=0):
        """Drawing k at the ordinary size times STEP to the level."""
        if (k, level) not in self.built:
            image, marks, unit = self.picture(k)
            joints = {n: np.asarray(p) / self.sheet["scale"] for n, p in self.pose_of(k).items()}
            scale = self.ppm * self.sheet["scale"] / unit * STEP**level
            order = self.sheet["drawings"][k].get("order") or paint_order(depths(joints, 0))
            self.built[k, level] = Puppet(image, marks, unit, order=order, scale=scale)
        return self.built[k, level]

    def pose_of(self, k):
        """Joints of drawing k in camera space: right, up, towards the viewer."""
        turn = camera(self.sheet["camera_yaw"]).T
        return {n: np.asarray(p, float) @ turn for n, p in self.sheet["drawings"][k]["joints"].items()}


def load_drawings(path, ppm):
    """Open poses.json. ppm: canvas pixels per metre, as in the body scene."""
    path = Path(path)
    return Drawn(json.loads(path.read_text(encoding="utf8")), path.parent, ppm)


def paint_actor(canvas, drawn, t, joints, view, yaw):
    """Paint the actor of frame t on an RGB canvas in place and report what the bending cost.

    joints: {name: xyz} of this frame. view: the projection to canvas pixels that nb3_stage.render
    uses. yaw: its camera angle. Paint the back cloth before this call, front cloth and sword after.
    The report holds expected_error, turn, stretch, squeeze, fold, miss_px and ask, which is None
    or a sentence saying why this frame wants its own drawing.
    """
    span = drawn.span(t)
    k, scale = span["drawing"], drawn.sheet["scale"]
    here = {n: np.asarray(joints[n], float) @ camera(yaw).T for n in JOINTS}
    targets = {n: np.asarray(view(np.asarray(joints[n], float)), float) for n in JOINTS}
    up = np.asarray(view(np.array([0.0, 1.0, 0.0]))) - np.asarray(view(np.zeros(3)))
    ratio = float(np.hypot(*up)) / drawn.ppm
    level = round(math.log(ratio) / math.log(STEP))
    zoom = 1.0 if abs(ratio - 1) < 1e-9 else ratio / STEP**level
    order = paint_order({n: p[2] / scale for n, p in here.items()})
    lenders = {limb: drawn.puppet(e, level) for limb, e in span.get("borrow", {}).items()}
    patch, corner, report = drawn.puppet(k, level).warp(targets, order, zoom, lenders)
    composite(canvas, patch, corner)
    return {**report, "drawing": k, **judge(drawn, span, here, t, bool(report["short"]))}


def judge(drawn, span, here, t, short):
    """Expected error of a bent drawing, and whether this frame deserves one of its own."""
    main, borrowed = span["drawing"], span.get("borrow", {})
    parts, bent = {}, {}
    for k in dict.fromkeys([main, *borrowed.values()]):
        then = drawn.pose_of(k)
        pair = features({n: np.array([then[n], here[n]]) for n in JOINTS}, 0)
        cost, turn = difference(pair, 0, 1), limb_turns(pair, 0, 1)
        # Facing and body always count from the main drawing, a limb from the one that shows it.
        for part, value in cost.items():
            if borrowed.get(part, main) == k:
                parts[part] = float(value)
        bent.update({m: float(v) for m, v in turn.items() if borrowed.get(m, main) == k})
    total, worst, most = sum(parts.values()), max(parts, key=parts.get), max(bent, key=bent.get)
    why = {"facing": "the body faces another way", "body": "a hidden part of the body shows"}
    ask = None
    if short:
        ask = "a limb was drawn end on and cannot reach"
    elif total > ENOUGH:
        ask = why.get(worst, f"{worst} is too far from its drawing")
    elif bent[most] > TURN:
        ask = f"{most} turns {bent[most]:.0f} degrees from its drawing"
    return {
        "expected_error": round(total, 2),
        "turn": round(bent[most], 1),
        "ask": ask and f"draw frame {t}: {ask}",
    }


def composite(canvas, patch, corner):
    """Premultiplied float patch over an RGB picture, clipped to the canvas."""
    x, y = corner
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(canvas.width, x + patch.shape[1]), min(canvas.height, y + patch.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    patch = patch[y0 - y : y1 - y, x0 - x : x1 - x]
    under = np.asarray(canvas.crop((x0, y0, x1, y1)).convert("RGB"), np.float32)
    mixed = patch[..., :3] + under * (1 - patch[..., 3:] / 255)
    canvas.paste(Image.fromarray(np.rint(mixed).clip(0, 255).astype(np.uint8)), (x0, y0))


def fit_marks(reference, drawing, key):
    """Uniform scale and shift that lay the figure's silhouette over the drawn one.

    reference: the flat key-colour render. Returns (scale, dx, dy, overlap from 0 to 1) in the
    pixels of the reference. Good for a first guess of the marks, the joints still need a look.
    """
    n = 192
    figure = np.abs(np.asarray(reference.convert("RGB"), int) - ImageColor.getrgb(key)).max(-1) > 90
    side = max(reference.size)
    alpha = drawing.convert("RGBA").getchannel("A").resize(reference.size, Image.Resampling.BOX)

    def shrink(mask):
        small = Image.fromarray(mask.astype(np.uint8) * 255)
        out = Image.new("L", (2 * n, 2 * n))
        out.paste(small.resize([round(v * n / side) for v in small.size], Image.Resampling.BOX))
        return np.asarray(out, float) / 255

    if not figure.any():
        raise ValueError("the reference render shows no figure")
    goal = shrink(np.asarray(alpha) > 128)
    if goal.sum() < 20:
        raise ValueError("the drawing is empty")
    there = np.fft.rfft2(goal)
    best = (0.0, 1.0, 0.0, 0.0)
    for zoom in np.linspace(0.75, 1.3, 23):
        size = [max(1, round(v * zoom)) for v in reference.size]
        scaled = Image.fromarray(figure.astype(np.uint8) * 255).resize(size, Image.Resampling.BOX)
        crop = np.zeros((side, side), bool)
        part = np.asarray(scaled)[:side, :side] > 128
        crop[: part.shape[0], : part.shape[1]] = part
        mine = shrink(crop)
        both = np.fft.irfft2(there * np.conj(np.fft.rfft2(mine)), s=goal.shape)
        overlap = both / np.maximum(1e-9, mine.sum() + goal.sum() - both)
        y, x = np.unravel_index(overlap.argmax(), overlap.shape)
        if overlap[y, x] > best[0]:
            dx, dy = (v - 2 * n if v > n else v for v in (x, y))
            best = (float(overlap[y, x]), float(zoom), float(dx * side / n), float(dy * side / n))
    return best[1], best[2], best[3], best[0]


def adjust(drawn):
    """Refit the marks of every drawing from its silhouette, in place. Returns one line each.

    Starts from the reference every time, so corrections made by hand are replaced.
    """
    lines = []
    for k, item in enumerate(drawn.sheet["drawings"]):
        with Image.open(drawn.folder / item["reference"]) as src:
            reference = src.convert("RGB")
        with Image.open(drawn.files[k]) as src:
            zoom, dx, dy, overlap = fit_marks(reference, src, drawn.sheet["key"])
        for name, (x, y) in item["reference_marks"].items():
            item["marks"][name] = [round(x * zoom + dx, 2), round(y * zoom + dy, 2)]
        item["pixels_per_metre"] = round(drawn.sheet["pixels_per_metre"] * zoom, 4)
        lines.append(f"drawing {k}: scale {zoom:.3f}, shift {dx:.0f} {dy:.0f}, overlap {overlap:.2f}")
    return lines


def overlay(drawn, width=640):
    """Contact sheet of the drawings with their marks, to check them by eye."""
    cells = []
    for k in range(len(drawn.files)):
        image, marks, _ = drawn.picture(k)
        cell = Image.new("RGB", image.size, "#c8c8c8")
        cell.paste(image, (0, 0), image)
        s = width / image.width
        cell = cell.resize((width, round(image.height * s)), Image.Resampling.LANCZOS)
        pen = ImageDraw.Draw(cell)
        for name, bones in SEGMENTS.items():
            tone = "#ff2d2d" if name.endswith("_l") else "#1c6bff" if name.endswith("_r") else "#111111"
            for a, b, *_ in bones:
                pen.line([tuple(marks[a] * s), tuple(marks[b] * s)], tone, 2)
        for name, p in marks.items():
            x, y = p * s
            pen.ellipse([x - 4, y - 4, x + 4, y + 4], "#ffe14d", "#111111")
            pen.text((x + 6, y - 6), name, "#111111")
        pen.text((8, 8), f"{k}: {drawn.files[k].name}   red = left side, blue = right side", "#111111")
        cells.append(cell)
    columns = min(4, len(cells))
    tall = max(c.height for c in cells)
    sheet = Image.new("RGB", (columns * width, -(-len(cells) // columns) * tall), "#c8c8c8")
    for k, cell in enumerate(cells):
        sheet.paste(cell, (k % columns * width, k // columns * tall))
    return sheet


def render(plan, sheet, output, tracks=None):
    """Preview: the drawn actor alone on the flat background of its scene. Returns the report."""
    doc = json.loads(Path(plan).read_text(encoding="utf8"))
    fps, w, h = integer(doc.get("fps", 60), 1), integer(doc["width"], 2), integer(doc["height"], 2)
    ppm = number(doc.get("pixels_per_metre", h / 2.7))
    origin = np.asarray(doc.get("origin", [w * 0.5, h * 0.87]), float)
    yaw = number(doc.get("camera_yaw", 12))
    drawn = load_drawings(sheet, ppm)
    _, path = performance(doc, drawn.sheet["actor"], tracks)
    if len(path["pelvis"]) != drawn.frames:
        raise ValueError(f"the sheet covers {drawn.frames} frames, the scene {len(path['pelvis'])}")
    inputs = {Path(p).resolve() for p in (plan, sheet, tracks, *drawn.files) if p}
    if Path(output).resolve() in inputs:
        raise ValueError("choose an output that is not an input")
    from nb3_stage import project

    rows = []
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=Path(output).parent) as temp:
        movie = Path(temp) / "movie.mp4"
        command = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-r", str(fps)]
        command += ["-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-i", "-", "-c:v", "libx264"]
        command += ["-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            for t in range(drawn.frames):
                canvas = Image.new("RGB", (w, h), doc.get("background", "#142033"))
                joints = {n: path[n][t] for n in JOINTS}
                rows.append(
                    paint_actor(canvas, drawn, t, joints, lambda p: project(p, origin, ppm, yaw), yaw)
                )
                proc.stdin.write(canvas.tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("drawing preview encoding failed")
        os.replace(movie, output)
    return summary(rows)


def summary(rows):
    """Worst values over a shot and one request per run of frames that need another drawing."""
    asks, last = [], None
    for t, row in enumerate(rows):
        if row["ask"] and (last is None or t > last + 1 or row["drawing"] != rows[last]["drawing"]):
            asks.append((t, t))
        if row["ask"]:
            asks[-1] = (asks[-1][0], t)
            last = t
    worst = [max(range(a, b + 1), key=lambda t: rows[t]["expected_error"]) for a, b in asks]
    return {
        "frames": len(rows),
        "worst_expected_error": max(r["expected_error"] for r in rows),
        "worst_turn": max(r["turn"] for r in rows),
        "worst_joint_miss_px": round(max(r["miss_px"] for r in rows), 3),
        "worst_fold": round(max(r["fold"] for r in rows), 4),
        "worst_stretch": round(max(r["stretch"] for r in rows), 3),
        "worst_squeeze": round(min(r["squeeze"] for r in rows), 3),
        "asks": [{"from": a, "to": b, "ask": rows[t]["ask"]} for (a, b), t in zip(asks, worst)],
    }


def add_parser(subparsers):
    p = subparsers.add_parser("drawn", help="Bend pose sheet drawings along a body scene")
    p.add_argument("sheet", type=Path, help="poses.json with its drawings in place")
    p.add_argument("--fit", action="store_true", help="Shift and scale all marks to the drawings")
    p.add_argument("--check", type=Path, help="Write a picture of the drawings with their marks")
    p.add_argument("--plan", type=Path, help="Body scene to perform")
    p.add_argument("--tracks", type=Path, help="NPZ from body --tracks, default solve the keys")
    p.add_argument("-o", "--output", type=Path, help="Preview movie")
    p.add_argument("--report", type=Path, help="Write worst values and wanted drawings as JSON")
    p.set_defaults(func=command)
    return p


def command(args):
    try:
        if not (args.fit or args.check or args.output):
            raise ValueError("nothing to do, use --fit, --check or --output")
        drawn = load_drawings(args.sheet, 100)
        if args.fit:
            print("\n".join(adjust(drawn)))
            temporary = args.sheet.with_suffix(".tmp")
            temporary.write_text(json.dumps(drawn.sheet, indent=1) + "\n", encoding="utf8")
            os.replace(temporary, args.sheet)
        if args.check:
            if args.check.resolve() in {f.resolve() for f in drawn.files}:
                raise ValueError("choose a check picture that is not a drawing")
            save(overlay(drawn), args.check)
        if args.output:
            if not args.plan:
                raise ValueError("give the body scene with --plan")
            report = render(args.plan, args.sheet, args.output, args.tracks)
            print(json.dumps(report, indent=2))
            if args.report:
                args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    except (ValueError, KeyError, TypeError, OSError) as err:
        raise SystemExit(f"Drawing error: {err}") from err


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    add_parser(parser.add_subparsers(required=True))
    options = parser.parse_args()
    options.func(options)
