"""Offline proof for drawings on the figure: a stand-in artist, three ways to fill the gaps.

The "artist" paints an asymmetric character with ink lines, stripes and patches straight from the
3D joints, so the true picture of every frame is known. Chosen key frames are drawn once. All other
frames are then guessed by holding, by holding and moving with the pelvis, and by warping.

    python3 examples/drawings.py out/drawings            # numbers and a contact sheet
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from nb3_body import bake, controls, pose
from nb3_cutout import premultiply
from nb3_drawn import load_drawings, paint_actor
from nb3_poses import choose, write_sheet
from nb3_skeleton import JOINTS, cost_matrix, features
from nb3_stage import project

INK = "#1b1526"
BACK = np.array([207, 214, 221])
SKIN, HAIR = "#f0bd95", "#7a3b26"
TEAL, NAVY, GREY = "#2f8f8b", "#2d3c78", "#8d93a5"


def unit(v):
    return v / max(1e-9, np.linalg.norm(v))


def hull(points):
    """Convex outline of a small 2D point set."""
    rows = sorted(map(tuple, points))
    chains = []
    for seq in (rows, rows[::-1]):
        out = []
        for p in seq:
            while len(out) > 1 and (
                (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])
            ) <= 0:
                out.pop()
            out.append(p)
        chains.append(out[:-1])
    return chains[0] + chains[1]


class Tube:
    """Round body part between two joints, addressed by position along it and angle around it."""

    def __init__(self, a, b, radii, side, flat=1.0):
        self.a, self.b, self.r, self.flat = a, b, radii, flat
        self.axis = unit(b - a)
        self.u = unit(side - self.axis * (side @ self.axis))
        self.v = np.cross(self.u, self.axis)

    def at(self, s, turn):
        """Surface points. turn is degrees, 0 = towards `side`, 90 = towards the front."""
        s, turn = np.broadcast_arrays(np.asarray(s, float), np.radians(turn))
        r = np.interp(s, np.linspace(0, 1, len(self.r)), self.r)[..., None]
        ring = np.cos(turn)[..., None] * self.u + self.flat * np.sin(turn)[..., None] * self.v
        return self.a + s[..., None] * (self.b - self.a) + r * ring


def artist(joints, origin, ppm, yaw, size, scale=1.0, ss=2):
    """Paint the character. Returns a straight-alpha RGBA image of the given size."""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    eye = np.array([s, 0, c])
    j = {k: np.asarray(v, float) for k, v in joints.items()}

    def view(p):
        flat = np.asarray(p) @ np.array([[c, 0], [0, -1], [-s, 0]])
        return (np.asarray(origin) + flat * ppm) * ss

    img = Image.new("RGBA", (size[0] * ss, size[1] * ss))
    d = ImageDraw.Draw(img)
    line = max(1, round(0.011 * ppm * scale * ss))
    ring = np.linspace(0, 360, 24, endpoint=False)

    def solids(shapes):
        """One outline around the union of several convex shapes."""
        outlines = [hull(view(p)) for p in shapes]
        for h in outlines:
            d.line([*h, h[0], h[1]], INK, line, joint="curve")
        return outlines

    def tube_shape(t):
        ends = []
        for end, r in ((t.a, t.r[0]), (t.b, t.r[-1])):
            for across in (t.u, t.v * t.flat):
                ends += [end + r * (math.cos(a) * across + math.sin(a) * t.axis) for a in np.radians(ring)]
        ends += list(t.at(np.repeat(np.linspace(0, 1, len(t.r)), 24), np.tile(ring, len(t.r))))
        return ends

    def patch(t, s0, s1, a0, a1, tone, ink=False):
        """Fill the visible part of a surface rectangle."""
        turns = np.linspace(a0, a1, max(2, round(abs(a1 - a0) / 6) + 1))
        mid = t.at(0.5, turns) - (t.a + t.b) / 2
        keep = turns[(mid @ eye) > 0]
        if len(keep) < 2:
            return
        runs = np.split(keep, np.flatnonzero(np.diff(keep) > 6.5) + 1)
        for run in runs:
            if len(run) > 1:
                pts = [*view(t.at(s0, run)), *view(t.at(s1, run[::-1]))]
                d.polygon([tuple(p) for p in pts], tone)
                if ink:
                    pts.append(pts[0])
                    d.line([tuple(p) for p in pts], INK, max(1, line // 2))

    chest_side = unit(j["shoulder_l"] - j["shoulder_r"])
    hip_side = unit(j["hip_l"] - j["hip_r"])

    def limb(kind, side):
        left = side == "_l"
        if kind == "upperarm":
            t = Tube(j["shoulder" + side], j["elbow" + side], [0.078 * scale, 0.056 * scale], chest_side)
            fills = [(t, TEAL if left else SKIN)]
        elif kind == "forearm":
            t = Tube(j["elbow" + side], j["wrist" + side], [0.056 * scale, 0.04 * scale], chest_side)
            hand = Tube(j["wrist" + side], j["fist" + side], [0.045 * scale, 0.052 * scale], chest_side)
            fills = [(t, TEAL if left else SKIN), (hand, "#f4e3b2" if left else SKIN)]
        elif kind == "thigh":
            t = Tube(j["hip" + side], j["knee" + side], [0.112 * scale, 0.076 * scale], hip_side)
            fills = [(t, NAVY if left else GREY)]
        else:
            t = Tube(j["knee" + side], j["ankle" + side], [0.076 * scale, 0.05 * scale], hip_side)
            foot = Tube(j["ankle" + side], j["toe" + side], [0.058 * scale, 0.036 * scale], hip_side)
            fills = [(t, NAVY if left else GREY), (foot, "#6d4327" if left else "#d8d2c4")]
        shapes = solids([tube_shape(x) for x, _ in fills])
        for (_, tone), shape in reversed(list(zip(fills, shapes))):
            d.polygon(shape, tone)
        if kind == "upperarm":
            if left:
                patch(t, 0.45, 0.58, 0, 360, "#f3b63f")
                patch(t, 0.68, 0.81, 0, 360, "#f3b63f")
            else:
                patch(t, 0.05, 0.42, 0, 360, TEAL)
                patch(t, 0.36, 0.42, 0, 360, INK)
                patch(t, 0.55, 0.75, 215, 290, "#b5413c", True)
        elif kind == "forearm":
            if left:
                patch(t, 0.80, 0.98, 0, 360, "#e8743b", True)
            else:
                patch(t, 0.62, 0.92, 0, 360, "#b5413c", True)
        elif kind == "thigh":
            if left:
                patch(t, 0.0, 1.0, 60, 78, "#5b70bf")
            else:
                patch(t, 0.0, 1.0, 215, 250, "#e9e6df")
        elif left:
            patch(t, 0.02, 0.22, 40, 140, "#c98d4a", True)
            patch(t, 0.62, 1.0, 0, 360, "#6d4327", True)
            patch(t, 0.62, 0.70, 0, 360, "#c98d4a")
        else:
            patch(t, 0.0, 0.8, 215, 250, "#e9e6df")
            patch(t, 0.80, 0.92, 0, 360, "#b5413c")

    def torso():
        low = j["pelvis"] - 0.05 * scale * unit(j["chest"] - j["pelvis"])
        high = j["chest"] + 0.06 * scale * unit(j["neck"] - j["chest"])
        widths = np.array([0.135, 0.112, 0.14, 0.168, 0.13]) * scale
        t = Tube(low, high, widths, chest_side, 0.74)
        neck = Tube(j["chest"], j["head"], [0.055 * scale, 0.05 * scale], chest_side)
        rows = np.linspace(0, 1, 9)
        loops = [t.at(np.full(24, r), ring) for r in rows]
        parts = [np.vstack(pair) for pair in zip(loops, loops[1:])]
        shapes = solids([tube_shape(neck), *parts])
        d.polygon(shapes[0], SKIN)
        for shape in shapes[1:]:
            d.polygon(shape, TEAL)
            d.line([*shape, shape[0]], TEAL, 2)
        for r in np.linspace(0.3, 0.95, 9):
            patch(t, r, r + 0.012, -50, 35, "#23706d")
        for k in range(8):
            a, b = 20 + 17 * k, 20 + 17 * (k + 1)
            top = 0.93 - 0.085 * k
            turns = np.linspace(a, b, 4)
            if ((t.at(0.5, turns) - (t.a + t.b) / 2) @ eye > 0).all():
                upper = view(t.at(np.linspace(top, top - 0.085, 4), turns))
                lower = view(t.at(np.linspace(top - 0.15, top - 0.235, 4), turns))
                d.polygon([tuple(q) for q in [*upper, *lower[::-1]]], "#e8743b")
        patch(t, 0.0, 0.10, 0, 360, "#3f2a1d", True)
        patch(t, -0.01, 0.11, 78, 104, "#f3c955", True)

    def head():
        o, x = j["head"], unit(j["gaze"] - j["head"])
        up = unit((j["head"] - j["neck"]) - x * ((j["head"] - j["neck"]) @ x))
        z = np.cross(x, up)
        r = 0.135 * scale

        def ball(lon, lat, k=1.0):
            lon, lat = np.radians(lon)[..., None], np.radians(lat)[..., None]
            level = np.cos(lon) * x + np.sin(lon) * z
            return o + k * r * (np.cos(lat) * level + np.sin(lat) * up)

        lon, lat = np.meshgrid(np.linspace(0, 360, 24), np.linspace(-90, 90, 13))
        skull = ball(lon, lat).reshape(-1, 3)
        chin = np.array([o + r * (0.55 * x - 1.12 * up), o + r * (0.8 * x - 0.85 * up)])
        nose = o + r * np.array([1.16 * x - 0.12 * up, 0.9 * x + 0.15 * up, 0.9 * x - 0.3 * up])
        shapes = solids([np.vstack([skull, chin]), nose])
        for shape in shapes:
            d.polygon(shape, SKIN)
        near = 1 if z @ eye > 0 else -1

        def area(lons, lats, tone, ink=False):
            p = ball(np.array(lons, float), np.array(lats, float), 1.02)
            if ((p - o) @ eye > -0.25 * r).all():
                q = [tuple(v) for v in view(p)]
                d.polygon(q, tone)
                if ink:
                    d.line([*q, q[0]], INK, max(1, line // 2))

        # Hair: everything on the sphere above a slanted hairline, as many small tiles.
        for la in range(-40, 90, 10):
            for lo in range(0, 360, 12):
                m = abs((lo + 186) % 360 - 180)
                if la + 5 > 78 - 0.75 * m:
                    round_ = np.array([lo, lo + 12.5, lo + 12.5, lo])
                    p = ball(round_, np.array([la, la, la + 10.5, la + 10.5]), 1.05)
                    if ((p.mean(0) - o) @ eye) > 0:
                        d.polygon([tuple(v) for v in view(p)], HAIR)
        for lo in range(0, 360, 12):
            area([lo, lo + 12.5, lo + 12.5, lo], [22, 22, 34, 34], "#d43f4d")
        for k in (1, -1):
            area([k * 22, k * 44, k * 44, k * 22], [-2, -2, 14, 14], "#ffffff", True)
            area([k * 24, k * 34, k * 34, k * 24], [-2, -2, 12, 12], "#22304a")
        area([near * 10, near * 40, near * 38, near * 10], [-38, -34, -38, -42], INK)
        area([near * 82, near * 100, near * 100, near * 82], [-12, -12, 10, 10], "#dc9f78", True)

    depth = {k: float(v @ eye) for k, v in j.items()}
    base = (depth["pelvis"] + depth["chest"]) / 2
    jobs = [(base, torso), (base + 0.02, head)]
    for side in ("_l", "_r"):
        for kind, a, b, bias in (
            ("thigh", "hip", "knee", -0.3),
            ("calf", "knee", "ankle", -0.3),
            ("upperarm", "shoulder", "elbow", 0),
            ("forearm", "elbow", "wrist", 0),
        ):
            z = (depth[a + side] + depth[b + side]) / 2 + bias * scale
            jobs.append((z, lambda kind=kind, side=side: limb(kind, side)))
    for _, job in sorted(jobs, key=lambda item: item[0]):
        job()
    if ss > 1:
        arr = np.asarray(img, np.float32)
        a = arr[..., 3:] / 255
        pre = np.concatenate([arr[..., :3] * a, a * 255], 2)
        pre = pre.reshape(size[1], ss, size[0], ss, 4).mean((1, 3))
        alpha = pre[..., 3:]
        rgb = np.divide(pre[..., :3] * 255, alpha, out=np.zeros_like(pre[..., :3]), where=alpha > 0)
        img = Image.fromarray(np.rint(np.concatenate([rgb, alpha], 2)).clip(0, 255).astype(np.uint8), "RGBA")
    return img


def walk(frames, period=64, speed=0.95):
    """A calm walk as per-frame control samples."""
    out = []
    for t in range(frames):
        p = t / period
        x = speed * t / 60
        q = {"root": [x, 0.855 + 0.014 * math.cos(4 * math.pi * p), 0], "lean": 4,
             "twist": 9 * math.sin(2 * math.pi * p), "nod": 0}
        stride = speed * period / 60
        for side, phase, z in (("l", 0.0, 0.10), ("r", 0.5, -0.10)):
            u = (p + phase) % 1.0
            if u < 0.6:
                dx, dy, foot = stride * (0.3 - u), 0.075, 0
                if u > 0.45:
                    dy += 0.09 * ((u - 0.45) / 0.15) ** 2
                    foot = -40 * ((u - 0.45) / 0.15) ** 2
            else:
                w = (u - 0.6) / 0.4
                e = w * w * (3 - 2 * w)
                dx = stride * (-0.3 + 0.6 * e)
                dy = 0.075 + 0.09 * (1 - w) ** 2 + 0.07 * math.sin(math.pi * w)
                foot = -40 * (1 - w) ** 1.5 + 14 * math.sin(math.pi * w)
            q["ankle_" + side] = [x + dx, dy, z]
            q["foot_" + side] = foot
            swing = 26 * math.cos(2 * math.pi * (p + phase + 0.5))
            q["arm_" + side] = [-90 + swing, -72 + swing * 1.25, 4 if side == "l" else -4, 0]
        out.append(q)
    return out


def fencer():
    """The performance of examples/body.json, joints only."""
    doc = json.loads((ROOT / "examples/body.json").read_text())
    actor = doc["actors"][0]
    rows = bake(controls(actor["keys"], doc["frames"]), 60, [], clearance=0.0)
    return [f[0] for f in rows], doc["camera_yaw"]


def walker(frames=128):
    return [pose(q)[0] for q in walk(frames)], 12


def turner(frames=91):
    """Turn on the spot from right profile through the camera to left profile."""
    keys = [
        {"f": 0, "yaw": 0, "arm_l": [-70, -30, 10, 0], "arm_r": [-110, -80, -10, 0]},
        {"f": frames - 1, "yaw": -180, "arm_l": [-100, -60, 10, 0], "arm_r": [-80, -40, -10, 0]},
    ]
    return [pose(q)[0] for q in controls(keys, frames)], 0


def puncher(frames=61):
    """The near arm swings from pointing along the picture to pointing at the camera."""
    keys = [
        {"f": 0, "yaw": 0, "arm_l": [-20, 0, 0, 0], "arm_r": [-100, -60, 0, 0]},
        {"f": frames - 1, "yaw": 0, "arm_l": [-20, 0, -85, -85], "arm_r": [-100, -60, 0, 0]},
    ]
    return [pose(q)[0] for q in controls(keys, frames)], 0


SCENES = {"fencer": fencer, "walk": walker, "turn": turner, "punch": puncher}


def draw_sheet(sheet, folder, slip=0.0):
    """Stand in for the image service: paint every pose of a sheet at its reference size.

    slip: standard deviation in pixels of careless joint marks.
    """
    dice = np.random.default_rng(7)
    (folder / "drawn").mkdir(parents=True, exist_ok=True)
    for item in sheet["drawings"]:
        ppm, yaw = item["pixels_per_metre"] / sheet["scale"], sheet["camera_yaw"]
        origin = item["marks"]["pelvis"] - project(np.array(item["joints"]["pelvis"]), 0, ppm, yaw)
        image = artist(item["joints"], origin, ppm, yaw, item["size"], sheet["scale"])
        image.save(folder / item["drawing"])
        for name, mark in item["marks"].items():
            item["marks"][name] = (mark + dice.normal(0, slip, 2)).tolist()
    (folder / "poses.json").write_text(json.dumps(sheet), encoding="utf8")


def compare(name, count, folder, ppm=400, step=3, reuse=False, slip=0.0):
    """Draw `count` poses of a scene and score three ways to fill the other frames."""
    seq, yaw = SCENES[name]()
    tracks = {n: np.array([j[n] for j in seq]) for n in JOINTS}
    cost = cost_matrix(features(tracks, yaw))
    spans = choose(cost, count=count, hold=4, reuse=reuse)
    sheet = write_sheet({"camera_yaw": yaw}, folder, spans, {"id": name}, tracks)
    draw_sheet(sheet, folder, slip)
    drawn = load_drawings(folder / "poses.json", ppm)
    flat = np.concatenate([project(p, np.zeros(2), ppm, yaw) for p in tracks.values()])
    low = flat.min(axis=0) - 0.24 * ppm
    size = [int(v) // 2 * 2 for v in flat.max(axis=0) + 0.24 * ppm - low]

    def view(p):
        return project(p, -low, ppm, yaw)

    def picture(t):
        return premultiply(artist(seq[t], -low, ppm, yaw, size))

    def flatten(pre):
        return pre[..., :3] + BACK * (1 - pre[..., 3:] / 255)

    keys = {d: picture(d) for d, _, _ in spans}
    rows = []
    for t in range(0, len(seq), step):
        key = next(d for d, a, b in spans if a <= t < b)
        true = picture(t)
        slide = np.rint(view(tracks["pelvis"][t]) - view(tracks["pelvis"][key])).astype(int)
        moved = np.zeros_like(true)
        paste(moved, keys[key], slide)
        canvas = Image.new("RGB", size, tuple(BACK))
        began = time.perf_counter()
        report = paint_actor(canvas, drawn, t, seq[t], view, yaw)
        spent = time.perf_counter() - began
        # The same call on two backgrounds gives back the silhouette.
        other = Image.new("RGB", size, "#000000")
        paint_actor(other, drawn, t, seq[t], view, yaw)
        warped = np.asarray(canvas, np.float32)
        alpha = 255 - (warped - np.asarray(other, np.float32)).mean(-1) * 255 / BACK.mean()
        mine = {"hold": keys[key], "slide": moved, "warp": np.dstack([warped, alpha])}
        row = {"frame": t, "key": key, "seconds": spent, "report": report, "cost": cost[key, t]}
        for way, image in mine.items():
            shape = image[..., 3] > 128, true[..., 3] > 128
            either = shape[0] | shape[1]
            seen = image[..., :3] if way == "warp" else flatten(image)
            row[way] = (
                float((shape[0] & shape[1]).sum() / either.sum()),
                float(abs(seen - flatten(true)).mean(-1)[either].mean()),
            )
            row[way + "_image"] = seen
        row["true_image"] = flatten(true)
        row["place"] = view(tracks["pelvis"][t])
        rows.append(row)
    return spans, rows


def paste(target, patch, slide):
    h, w = target.shape[:2]
    x, y = slide
    target[max(0, y) : h + min(0, y), max(0, x) : w + min(0, x)] = patch[
        max(0, -y) : h + min(0, -y), max(0, -x) : w + min(0, -x)
    ]


def contact_sheet(rows, frames, path, half=(330, 400)):
    """Truth, hold, hold moved with the pelvis and warp, one column per frame, at full size."""
    labels = {"true": "truth", "hold": "hold", "slide": "hold + pelvis", "warp": "warp"}
    pick = [min(rows, key=lambda r: abs(r["frame"] - t)) for t in frames]
    w, h = 2 * half[0], 2 * half[1]
    sheet = Image.new("RGB", (w * len(pick), h * 4), tuple(BACK))
    pen = ImageDraw.Draw(sheet)
    for i, row in enumerate(pick):
        x, y = np.rint(row["place"]).astype(int) - (half[0], half[1] - 40)
        for k, (field, label) in enumerate(labels.items()):
            image = Image.fromarray(np.rint(row[field + "_image"]).clip(0, 255).astype(np.uint8))
            back = Image.new("RGB", (w, h), tuple(BACK))
            back.paste(image, (-int(x), -int(y)))
            sheet.paste(back, (i * w, k * h))
            text = f"{label}  frame {row['frame']} from drawing {row['key']}"
            if k:
                iou, diff = row[field]
                text += f"  IoU {iou:.3f}  diff {diff:.1f}"
            pen.text((i * w + 10, k * h + 10), text, "#111111", font_size=20)
    sheet.save(path)


JOBS = [("fencer", 6), ("walk", 6), ("turn", 6), ("punch", 3)]


def run(folder, jobs=JOBS, step=3):
    folder = Path(folder)
    ways = ("hold", "slide", "warp")
    print("scene   drawn   IoU: hold  +pelvis  warp   colour error: hold  +pelvis  warp   ms")
    for name, count in jobs:
        spans, rows = compare(name, count, folder / name, step=step)
        between = [r for r in rows if r["frame"] != r["key"]]
        iou, off = ([np.mean([r[w][k] for r in between]) for w in ways] for k in (0, 1))
        ms = 1000 * np.median([r["seconds"] for r in between])
        print(
            f"{name:8}{len(spans):5}{iou[0]:12.3f}{iou[1]:9.3f}{iou[2]:6.3f}"
            f"{off[0]:20.1f}{off[1]:9.1f}{off[2]:6.1f}{ms:5.0f}"
        )
        worst = max(between, key=lambda r: r["warp"][1])
        lost = [r["frame"] for r in between if r["warp"][1] > min(r["hold"][1], r["slide"][1])]
        print(
            f"        worst warp at frame {worst['frame']}: IoU {worst['warp'][0]:.3f}, "
            f"colour {worst['warp'][1]:.1f}. Worse than a hold at {lost or 'no frame'}"
        )
        frames = np.linspace(0, len(rows) - 1, 10)[1:-1:2].round().astype(int)
        frames = sorted({rows[i]["frame"] for i in frames} | {worst["frame"]})
        contact_sheet(rows, frames, folder / f"{name}.png")


if __name__ == "__main__":
    chosen = [(n, c) for n, c in JOBS if n in sys.argv[2:]] or JOBS
    run(sys.argv[1] if len(sys.argv) > 1 else "out/drawings", chosen)
