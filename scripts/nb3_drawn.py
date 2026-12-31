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
from nb3_marks import adjust, bad_marks, label, overlay, solidify, some
from nb3_motion import integer, number
from nb3_outputs import publish_image, publish_text, separate
from nb3_poses import performance
from nb3_skeleton import (
    JOINTS,
    TURN,
    camera,
    depths,
    difference,
    features,
    limb_turns,
    paint_order,
)
from nb3_warp import Puppet
from PIL import Image

ENOUGH = 20.0  # expected error above which another drawing is worth making
STEP = 1.25  # a zoom beyond this resizes the drawing again instead of stretching pixels
KEEP = 6  # drawings ready to bend, unless one frame needs more. About 30 MB each at 700 pixels


class Drawn:
    """The drawings of one actor. Layers and meshes are built when a frame first needs them.

    ppm: canvas pixels per metre of the ordinary framing. Frames are pure functions of their number,
    in any order. Going forwards is fastest, because only the drawings needed next stay in memory.
    strict: refuse marks that cannot be used. Without it the sheet can still be fitted and looked at.
    """

    def __init__(self, sheet, folder, ppm, strict=True):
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
        self.files = [self.folder / item["drawing"] for item in sheet["drawings"]]
        self.used = sorted({k for span in sheet["spans"] for k in self.cast_of(span)})
        for k in self.used:
            if not self.files[k].is_file():
                raise ValueError(f"{label(sheet, k)} is missing: {self.files[k]}")
        if strict:
            wrong = [(k, bad_marks(sheet["drawings"][k])) for k in self.used]
            wrong = [f"{label(sheet, k)} {words}" for k, words in wrong if words]
            if wrong:
                raise ValueError(some(wrong, "drawings"))
        self.built = {}

    @staticmethod
    def cast_of(span):
        """The main drawing of a span, then the ones that lend it a limb."""
        return list(dict.fromkeys([span["drawing"], *span.get("borrow", {}).values()]))

    def span(self, t):
        for span in self.sheet["spans"]:
            if span["from"] <= t < span["to"]:
                return span
        raise ValueError(f"frame {t} is outside the {self.frames} frames of the pose sheet")

    def read(self, k):
        """Drawing k as RGBA with a solid inside. Refuses a picture that cannot be cut out."""
        with Image.open(self.files[k]) as src:
            if "A" not in src.getbands() and "transparency" not in src.info:
                raise ValueError(f"{label(self.sheet, k)} has no transparency, key the background first")
            image = src.convert("RGBA")
        w, h = self.sheet["drawings"][k]["size"]
        if abs(image.height / h * w / image.width - 1) > 0.02:
            raise ValueError(f"{label(self.sheet, k)} is {image.size}, not the shape {w}x{h} of its marks")
        try:
            return solidify(image)
        except ValueError as err:
            raise ValueError(f"{label(self.sheet, k)} {err}") from err

    def picture(self, k):
        """The drawing and its marks in its own pixels, whatever size the artist returned."""
        image, item = self.read(k), self.sheet["drawings"][k]
        grow = image.width / item["size"][0]
        marks = {n: np.asarray(item["marks"][n], float) * grow for n in JOINTS}
        return image, marks, item["pixels_per_metre"] * grow

    def problems(self, k):
        """What stops drawing k from being used, in words. Empty when it is fine."""
        words = bad_marks(self.sheet["drawings"][k])
        out = [f"{label(self.sheet, k)} {words}"] if words else []
        try:
            self.read(k)
        except ValueError as err:
            out.append(str(err))
        return out

    def check(self):
        """Refuse the sheet if any drawing it uses is broken. Reads every picture once."""
        wrong = [words for k in self.used for words in self.problems(k)]
        if wrong:
            raise ValueError(some(wrong, "problems"))

    def build(self, k, level):
        """Cut and mesh drawing k at the ordinary size times STEP to the level."""
        image, marks, unit = self.picture(k)
        joints = {n: np.asarray(p) / self.sheet["scale"] for n, p in self.pose_of(k).items()}
        scale = self.ppm * self.sheet["scale"] / unit * STEP**level
        order = self.sheet["drawings"][k].get("order") or paint_order(depths(joints, 0))
        try:
            return Puppet(image, marks, unit, order=order, scale=scale)
        except ValueError as err:
            raise ValueError(f"{label(self.sheet, k)}: {err}") from err

    def next_use(self, k, t):
        """Frames from t until drawing k is on screen again, infinite when it never is."""
        ahead = [max(0, s["from"] - t) for s in self.sheet["spans"] if s["to"] > t and k in self.cast_of(s)]
        return min(ahead, default=math.inf)

    def cast(self, t, level=0):
        """{drawing: Puppet} for frame t. Makes room first by dropping what is needed last."""
        wanted = [(k, level) for k in self.cast_of(self.span(t))]
        spare = [key for key in self.built if key not in wanted]  # least recently used first
        spare.sort(key=lambda key: self.next_use(key[0], t), reverse=True)
        for key in spare[: max(0, len(spare) + len(wanted) - KEEP)]:
            self.built.pop(key, None)
        for key in wanted:
            self.built[key] = self.built.pop(key, None) or self.build(*key)
        return {key[0]: self.built[key] for key in wanted}

    def pose_of(self, k):
        """Joints of drawing k in camera space: right, up, towards the viewer."""
        turn = camera(self.sheet["camera_yaw"]).T
        return {n: np.asarray(p, float) @ turn for n, p in self.sheet["drawings"][k]["joints"].items()}


def load_drawings(path, ppm, strict=True):
    """Open poses.json. ppm: canvas pixels per metre, as in the body scene."""
    path = Path(path)
    return Drawn(json.loads(path.read_text(encoding="utf8")), path.parent, ppm, strict)


def paint_actor(canvas, drawn, t, joints, view, yaw):
    """Paint the actor of frame t on an RGB canvas in place and report what the bending cost.

    joints: {name: xyz} of this frame. view: the projection to canvas pixels that nb3_stage.render
    uses. yaw: its camera angle. Paint the back cloth before this call, front cloth and sword after.
    The report holds frame, drawing, expected_error, turn, stretch, squeeze, fold, miss_px and ask,
    which is None or a sentence saying why this frame wants its own drawing.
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
    puppets = drawn.cast(t, level)
    lenders = {limb: puppets[e] for limb, e in span.get("borrow", {}).items()}
    patch, corner, report = puppets[k].warp(targets, order, zoom, lenders)
    composite(canvas, patch, corner)
    return {**report, "frame": t, "drawing": k, **judge(drawn, span, here, t, bool(report["short"]))}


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


def inputs(drawn, sheet, plan=None, tracks=None):
    """Every file that a command on this sheet reads or that belongs to it."""
    guides = [drawn.folder / item["reference"] for item in drawn.sheet["drawings"]]
    return {
        "the pose sheet": Path(sheet),
        "the scene": plan,
        "the tracks": tracks,
        "a drawing": drawn.files,
        "a reference render": guides,
        "a prompt": [path.with_suffix(".txt") for path in guides],
    }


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
    separate({"--output": output}, inputs(drawn, sheet, plan, tracks))
    drawn.check()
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
    """Worst values of a shot, or of a part of one, from the reports of paint_actor in frame order.

    asks: [{"from", "to", "drawing", "ask"}], one request per run of frames that want a drawing of
    their own. from and to are frames of the scene, both included, as `poses --add` expects them.
    """
    asks, last = [], None
    for row in rows:
        if row["ask"]:
            more = last and row["frame"] == last["frame"] + 1 and row["drawing"] == last["drawing"]
            if not more:
                asks.append([])
            asks[-1].append(row)
        last = row if row["ask"] else None
    worst = [max(group, key=lambda row: row["expected_error"]) for group in asks]
    return {
        "frames": len(rows),
        "worst_expected_error": max(r["expected_error"] for r in rows),
        "worst_turn": max(r["turn"] for r in rows),
        "worst_joint_miss_px": round(max(r["miss_px"] for r in rows), 3),
        "worst_fold": round(max(r["fold"] for r in rows), 4),
        "worst_stretch": round(max(r["stretch"] for r in rows), 3),
        "worst_squeeze": round(min(r["squeeze"] for r in rows), 3),
        "asks": [
            {"from": g[0]["frame"], "to": g[-1]["frame"], "drawing": w["drawing"], "ask": w["ask"]}
            for g, w in zip(asks, worst)
        ],
    }


def add_parser(subparsers):
    p = subparsers.add_parser("drawn", help="Bend pose sheet drawings along a body scene")
    p.add_argument("sheet", type=Path, help="poses.json with its drawings in place")
    p.add_argument("--fit", action="store_true", help="Shift and scale all marks to the drawings")
    p.add_argument("--force", action="store_true", help="With --fit, replace corrected marks as well")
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
        if args.output and not args.plan:
            raise ValueError("give the body scene with --plan")
        if args.report and not args.output:
            raise ValueError("--report describes a movie, give --output as well")
        if args.force and not args.fit:
            raise ValueError("--force belongs to --fit")
        # Without a movie, broken marks may be fitted again or looked at.
        drawn = load_drawings(args.sheet, 100, strict=bool(args.output) and not args.fit)
        outputs = {"--output": args.output, "--check": args.check, "--report": args.report}
        separate(outputs, inputs(drawn, args.sheet, args.plan, args.tracks))
        poor = []
        if args.fit:
            lines, poor = adjust(drawn, args.force)
            print("\n".join(lines))
            publish_text(args.sheet, json.dumps(drawn.sheet, indent=1) + "\n")
        if args.check:
            publish_image(args.check, overlay(drawn))
            for k in range(len(drawn.files)):
                print("\n".join(drawn.problems(k)) or f"{label(drawn.sheet, k)}: no problem found")
        if poor:
            raise ValueError("; ".join(poor) + ". Draw the pose again, or correct the marks by hand")
        if args.output:
            report = render(args.plan, args.sheet, args.output, args.tracks)
            print(json.dumps(report, indent=2))
            if args.report:
                publish_text(args.report, json.dumps(report, indent=2) + "\n")
    except (ValueError, KeyError, TypeError, OSError) as err:
        raise SystemExit(f"Drawing error: {err}") from err


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    add_parser(parser.add_subparsers(required=True))
    options = parser.parse_args()
    options.func(options)
