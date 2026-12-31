"""Generated character, film and injected faults for testing nb3_drift.

Run `python tests/drift_art.py --seeds 1 2 3` to reproduce the numbers in
references/drift.md. Thresholds were chosen on seeds 101-105, not on reported ones.
"""

import argparse
import colorsys
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nb3_drift as drift

W, H, FW, FH = 200, 280, 384, 288
SKIN, HAIR, INK = (233, 190, 160), (92, 52, 30), (28, 22, 28)
JACKET, LEGS, BOOTS = (40, 112, 170), (72, 74, 96), (128, 82, 40)
SCARF, BUCKLE = (204, 46, 46), (238, 200, 48)


def shift_hue(colour, degrees):
    h, s, v = colorsys.rgb_to_hsv(*[c / 255.0 for c in colour])
    return tuple(int(round(c * 255)) for c in colorsys.hsv_to_rgb((h + degrees / 360.0) % 1, s, v))


def random_pose(rng):
    u = rng.uniform
    return np.array([u(-0.12, 0.12), u(0.15, 1.9), u(-0.9, 1.4), u(0.15, 1.9), u(-0.9, 1.4),
                     u(0.02, 0.55), u(-0.4, 0.1), u(0.02, 0.55), u(-0.4, 0.1), u(-6, 6)])


def character(pose, hue=0.0, scarf=1.0, head=1.0, width=1.0):
    """One drawing on transparency. hue shifts the jacket, scarf is the share left."""
    k = 2
    image = Image.new("RGBA", (W * k, H * k))
    draw = ImageDraw.Draw(image)

    def limb(a, b, r, colour):
        for extra, fill in ((2.2, INK), (0, colour)):
            rad = (r + extra) * k
            draw.line([tuple(a * k), tuple(b * k)], fill=fill, width=int(2 * rad))
            for p in (a, b):
                draw.ellipse([*(p * k - rad), *(p * k + rad)], fill=fill)

    def polar(origin, angle, length):
        return origin + length * np.array([math.sin(angle), math.cos(angle)])

    lean, la, lb, ra, rb, lh, lk, rh, rk, tilt = pose
    hip = np.array([W / 2, 168.0])
    neck = polar(hip, math.pi + lean, 66)
    for side, thigh, knee in ((-1, lh, lk), (1, rh, rk)):
        top = hip + [side * 10 * width, 0]
        mid = polar(top, side * thigh, 40)
        foot = polar(mid, side * (thigh + knee), 40)
        limb(top, mid, 9 * width, LEGS)
        limb(mid, foot, 8 * width, LEGS)
        limb(foot, foot + [side * 9, 3], 8, BOOTS)
    jacket = shift_hue(JACKET, hue)
    limb(hip + [0, -8], neck + [0, 14], 21 * width, jacket)
    limb(hip + [-13 * width, -2], hip + [13 * width, -2], 5, HAIR)
    draw.rectangle([*((hip + [-6, -8]) * k), *((hip + [6, 3]) * k)], fill=BUCKLE)
    for side, upper, bend in ((-1, la, lb), (1, ra, rb)):
        top = neck + [side * 18 * width, 14]
        elbow = polar(top, side * upper, 32)
        hand = polar(elbow, side * (upper + bend), 30)
        limb(top, elbow, 7.5, jacket)
        limb(elbow, hand, 6.5, jacket)
        limb(hand, hand, 6.5, SKIN)
    face = neck + [tilt, -26 * head]
    r = 25 * head

    def disc(centre, rad, fill):
        draw.ellipse([*((centre - rad) * k), *((centre + rad) * k)], fill=fill)

    disc(face, r + 2.2, INK)
    disc(face, r, HAIR)
    disc(face + [0, 0.2 * r], 0.8 * r, SKIN)
    for side in (-1, 1):
        disc(face + [side * 0.32 * r + tilt / 3, 0.12 * r], 0.1 * r, INK)
    if scarf > 0:
        half = 19 * scarf
        limb(neck + [-half, 4], neck + [half, 4], 7 * math.sqrt(scarf), SCARF)
        limb(neck + [9, 6], neck + [9, 6 + 36 * scarf], 5 * math.sqrt(scarf), SCARF)
    return image.resize((W, H), Image.Resampling.LANCZOS)


def lighting(rng):
    """A per-shot grade: exposure, warm/cool tint and a little gamma."""
    exposure = rng.uniform(0.62, 1.18)
    gain = exposure * np.array([rng.uniform(0.85, 1.15), 1.0, rng.uniform(0.85, 1.15)])
    return gain, rng.uniform(0.93, 1.07)


def grade(rgb, light, rng, noise=1.5):
    gain, gamma = light
    out = 255 * (rgb / 255.0) ** gamma * gain + rng.normal(0, noise, rgb.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def background(rng):
    base = rng.uniform(40, 210, 3)
    image = Image.new("RGB", (FW, FH), tuple(int(v) for v in base))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, int(FH * 0.82), FW, FH], fill=tuple(int(v * 0.6) for v in base))
    for _ in range(6):
        x, y = rng.randint(0, FW - 30), rng.randint(0, FH - 40)
        draw.rectangle([x, y, x + rng.randint(15, 80), y + rng.randint(15, 70)],
                       fill=tuple(int(v) for v in rng.uniform(30, 225, 3)))
    return np.array(image, dtype=np.float64)


def references(folder, seed, count=6):
    rng = np.random.RandomState(1000 + seed)
    names = []
    for i in range(count):
        name = "ref%d.png" % i
        character(random_pose(rng)).save(folder / name)
        names.append(name)
    return names


def plan_faults(rng, shots, strength):
    """Shot number -> arguments for character(); the drifting run is 10 shots long."""
    start = rng.randint(2, shots - 12)
    faults = {start + i: {"hue": strength["drift"] * (i + 1) / 10.0, "kind": "drift"}
              for i in range(10)}
    free = [i for i in range(shots) if i not in faults]
    picks = rng.permutation(free)[:3]
    for shot, (kind, args) in zip(picks, (("hue", {"hue": strength["hue"]}),
                                          ("scarf", {"scarf": 1 - strength["scarf"]}),
                                          ("proportion", {"head": strength["head"]}))):
        faults[int(shot)] = dict(args, kind=kind)
    return faults


STRENGTH = {"hue": 30.0, "scarf": 1.0, "head": 1.35, "drift": 30.0}


def film(folder, seed, mode="plate", shots=36, length=24, strength=STRENGTH, faulty=True):
    """Write frames, review.json and return (path, truth)."""
    rng = np.random.RandomState(seed)
    frames = folder / "frames"
    frames.mkdir()
    faults = plan_faults(rng, shots, strength) if faulty else {}
    clean = [i for i in range(shots) if i not in faults]
    black_shot, frozen_shot = (int(v) for v in rng.permutation(clean)[:2])
    black = black_shot * length + 5 if faulty else -1
    frozen = (frozen_shot * length + 4, 16) if faulty else (-1, 0)
    listing = []
    for s in range(shots):
        light, back = lighting(rng), background(rng)
        a, b = random_pose(rng), random_pose(rng)
        x, y = rng.randint(20, FW - W - 20), rng.randint(0, FH - H)
        args = {k: v for k, v in faults.get(s, {}).items() if k != "kind"}
        where = {"box": [x - 12, y, x + W + 12, y + H]}
        if mode == "plate":
            Image.fromarray(grade(back, light, rng, 0)).save(folder / ("plate%d.png" % s))
            where["plate"] = "plate%d.png" % s
        if mode == "mask":
            (folder / ("mask%d" % s)).mkdir()
            where["mask"] = "mask%d" % s
        held = None
        for f in range(length):
            number = s * length + f
            t = f / float(length)
            cel = character(a + (b - a) * 0.35 * t, **args)
            step = int(round(10 * t))
            alpha = np.zeros((FH, FW))
            canvas = Image.fromarray(back.astype(np.uint8))
            canvas.paste(cel, (x + step, y), cel)
            alpha[y : y + H, x + step : x + step + W] = np.array(cel)[:, :, 3]
            out = grade(np.array(canvas, dtype=np.float64), light, rng)
            if number == black:
                out = np.zeros_like(out)
            if number == frozen[0]:
                held = out
            if frozen[0] <= number < frozen[0] + frozen[1]:
                out = held
            Image.fromarray(out).save(frames / ("%06d.png" % number), compress_level=1)
            if mode == "mask":
                box = where["box"]
                Image.fromarray((alpha[box[1] : box[3], box[0] : box[2]] > 127)).save(
                    folder / ("mask%d" % s) / ("%06d.png" % number))
        listing.append({"id": "s%02d" % s, "start": s * length, "end": (s + 1) * length,
                        "characters": {"mira": where}})
    doc = {"characters": [{"name": "mira", "refs": references(folder, seed)}],
           "frames": "frames", "fps": 24, "shots": listing}
    (folder / "review.json").write_text(json.dumps(doc))
    truth = {"faults": {"s%02d" % k: v["kind"] for k, v in faults.items()},
             "black": black, "frozen": frozen}
    return folder / "review.json", truth


def cel_set(folder, seed, count=36, strength=STRENGTH, faulty=True):
    """Clean transparent cels, the most reliable input."""
    rng = np.random.RandomState(seed)
    (folder / "cels").mkdir()
    faults = plan_faults(rng, count, strength) if faulty else {}
    for i in range(count):
        args = {k: v for k, v in faults.get(i, {}).items() if k != "kind"}
        character(random_pose(rng), **args).save(folder / "cels" / ("c%02d.png" % i))
    doc = {"characters": [{"name": "mira", "refs": references(folder, seed), "cels": "cels"}]}
    (folder / "review.json").write_text(json.dumps(doc))
    return folder / "review.json", {"faults": {"c%02d.png" % k: v["kind"] for k, v in faults.items()}}


def score(report, truth):
    """Which injected faults were listed, and how many clean shots were listed too."""
    listed = {r["shot"] for r in report["ranked"] if r["kind"] == "character"}
    drifted = {s for d in report["drift"] for s in d["shots"]}
    faults = truth["faults"]
    out = {}
    for shot, kind in faults.items():
        if kind != "drift":
            out[kind] = shot in listed
    ramp = sorted(s for s, k in faults.items() if k == "drift")
    if ramp:
        out["drift"] = bool(drifted & set(ramp)) or len(listed & set(ramp)) >= 3
        out["drift_by_cusum"] = bool(drifted & set(ramp))
    out["clean"] = 36 - len(faults)
    out["false_shots"] = len(listed - set(faults))
    out["false_drift"] = sum(not set(d["shots"]) & set(ramp) for d in report["drift"])
    events = [r for r in report["ranked"] if r["kind"] not in ("character", "drift")]
    if truth.get("black", -1) >= 0:
        start, length = truth["frozen"]
        hit_black = [e for e in events if e["kind"] == "black" and e["frame"] == truth["black"]]
        hit_frozen = [e for e in events if e["kind"] == "frozen" and abs(e["frame"] - start) <= 1]
        out["black"], out["frozen"] = bool(hit_black), bool(hit_frozen)
        out["false_technical"] = len(events) - len(hit_black) - len(hit_frozen)
    elif "black" in truth:
        out["false_technical"] = len(events)
    out["to_review"] = report["frames_to_review"]
    return out


STRENGTHS = {
    "hue": [3, 5, 8, 12, 20],
    "scarf": [0.25, 0.4, 0.5, 0.75, 1.0],
    "head": [1.2, 1.35, 1.5, 1.6, 1.8],
    "width": [0.7, 1.2, 1.35, 1.45, 1.6],
    "drift": [3, 4, 6, 10, 20],
}


def observe_shot(profile, rng, mode, args):
    """One shot measured as scan_film does it, without writing a film."""
    light, state = lighting(rng), rng.randint(1 << 30)
    results = []
    for _ in range(3 if mode == "plate" else 1):
        cel = character(random_pose(rng), **args)
        if mode == "cels":
            rgba = np.array(cel)
            rgb, mask = rgba[:, :, :3], rgba[:, :, 3] >= 128
        else:
            back = Image.fromarray(background(np.random.RandomState(state)).astype(np.uint8))
            back = back.resize((W, H))
            canvas = back.copy()
            canvas.paste(cel, (0, 0), cel)
            rgb = grade(np.array(canvas, dtype=np.float64), light, rng)
            plate = grade(np.array(back, dtype=np.float64), light, rng, 0)
            mask = np.abs(rgb.astype(int) - plate).max(axis=2) > 10
        figure = drift.features.crop_figure(rgb, mask)
        results.append(profile.measure(figure[0], figure[1], mode == "plate"))
    scores = sorted((r["score"] for r in results), reverse=True)
    track = np.ma.median(np.ma.masked_invalid(np.array([r["track"] for r in results])), axis=0)
    return {"score": float(np.median(scores)) if len(scores) > 2 else scores[-1],
            "track": track.filled(np.nan)}


def sweep(seeds, mode, count=16):
    """Share of shots listed at each fault strength, and slow drift by total hue change."""
    totals = {}
    for seed in seeds:
        with tempfile.TemporaryDirectory() as temp:
            path, _ = cel_set(Path(temp), seed, faulty=False)
            profile = drift.Review(path).profiles["mira"]
        rng = np.random.RandomState(seed * 77)
        add = lambda key, value: totals.setdefault(key, []).append(value)
        for kind, values in STRENGTHS.items():
            for value in values if kind != "drift" else []:
                args = {"scarf": 1 - value} if kind == "scarf" else {kind: value}
                for _ in range(count):
                    add((kind, value), observe_shot(profile, rng, mode, args)["score"] > 1)
        for total in [0] + STRENGTHS["drift"]:
            run = []
            for i in range(36):
                ramp = total * (i - 11) / 10.0 if total and 12 <= i < 22 else 0
                run.append(observe_shot(profile, rng, mode, {"hue": ramp}))
            alarms = drift.cusum(profile, run)
            if not total:
                add(("clean shot listed", 0), sum(r["score"] > 1 for r in run) / 36.0)
                add(("clean sequence drift alarm", 0), bool(alarms))
                continue
            add(("drift: CUSUM alarm", total), any(a["to"] >= 12 and a["from"] < 22
                                                   for a in alarms))
            add(("drift: ramp shots listed one by one", total),
                np.mean([r["score"] > 1 for r in run[12:22]]))
    for (kind, value), found in totals.items():
        print("%-5s %-36s %5s  %.2f  (n=%d)" % (mode, kind, value, np.mean(found), len(found)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--mode", default="plate", choices=["plate", "mask", "box", "cels"])
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--work", help="keep the generated files here")
    parser.add_argument("--sweep", action="store_true", help="detection by fault strength")
    args = parser.parse_args()
    if args.sweep:
        sweep(args.seeds, "cels" if args.mode == "cels" else "plate")
        return
    for seed in args.seeds:
        began = time.time()
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(args.work or temp) / ("%s%d" % (args.mode, seed))
            folder.mkdir(parents=True, exist_ok=True)
            make = cel_set if args.mode == "cels" else film
            extra = {} if args.mode == "cels" else {"mode": args.mode}
            path, truth = make(folder, seed, faulty=not args.clean, **extra)
            report = drift.run(path, folder / "drift.json", folder / "sheet.png")
            print(args.mode, seed, json.dumps(score(report, truth)),
                  "%.0fs" % (time.time() - began), flush=True)


if __name__ == "__main__":
    main()
