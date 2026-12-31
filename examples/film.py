"""Build a five-shot film with its own drawings, timing and sound, then render it.

Run it twice to see the cache. Every file lands in out/film, or in the folder you name.
"""

import json
import math
import random
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import nb3_timeline

W, H, FPS = 960, 540, 60
NIGHT, DEEP, WARM, PALE = "#101a33", "#0a0f20", "#ff9d47", "#ffe9c4"


def glow(size, color, strength=200):
    """A soft round light."""
    light = Image.new("L", (size, size))
    ImageDraw.Draw(light).ellipse([size * 0.3, size * 0.3, size * 0.7, size * 0.7], strength)
    picture = Image.new("RGBA", (size, size), color)
    picture.putalpha(light.filter(ImageFilter.GaussianBlur(size * 0.11)))
    return picture


def sky():
    ramp = Image.linear_gradient("L").resize((W, H))
    picture = Image.composite(Image.new("RGB", (W, H), "#3c4a72"), Image.new("RGB", (W, H), NIGHT), ramp)
    d, rng = ImageDraw.Draw(picture), random.Random(8)
    for _ in range(140):
        x, y = rng.randrange(W), rng.randrange(330)
        d.point((x, y), rng.choice(["#6f7fa8", "#a9b6d8", "#e8ecff"]))
    return picture


def hill(seed, height, color):
    """A ridge wide enough to slide behind the frame."""
    picture = Image.new("RGBA", (W + 360, H))
    rng = random.Random(seed)
    waves = [(rng.uniform(0.002, 0.012), rng.uniform(0, 6), rng.uniform(8, 34)) for _ in range(5)]
    top = [(x, height + sum(a * math.sin(f * x + p) for f, p, a in waves)) for x in range(0, W + 361, 6)]
    ImageDraw.Draw(picture).polygon([(0, H), *top, (W + 360, H)], color)
    return picture


def lantern():
    """A paper lantern as two halves that share one slanted cut."""
    whole = Image.new("RGBA", (180, 240))
    d = ImageDraw.Draw(whole)
    d.ellipse([10, 24, 170, 216], WARM, "#7c2f1c", 4)
    for i in range(1, 6):
        d.arc([10, 24 + i * 16, 170, 216 - i * 16], 0, 360, "#d3622a", 2)
    d.rectangle([58, 14, 122, 32], "#40241c")
    d.rectangle([58, 208, 122, 226], "#40241c")
    d.ellipse([58, 74, 122, 166], PALE)
    keep = Image.new("L", whole.size)
    ImageDraw.Draw(keep).polygon([(0, 0), (180, 0), (180, 92), (0, 148)], 255)
    halves = []
    for mask in (keep, keep.point(lambda v: 255 - v)):
        half = whole.copy()
        half.putalpha(Image.composite(whole.getchannel("A"), Image.new("L", whole.size), mask))
        halves.append(half)
    return halves


def artwork(out):
    night = sky()
    night.save(out / "sky.png")
    moon = glow(420, PALE, 130)
    ImageDraw.Draw(moon).ellipse([158, 158, 262, 262], "#fff3dc")
    moon.save(out / "moon.png")
    glow(560, WARM, 150).save(out / "halo.png")
    for name, args in {"far": (3, 330, "#27345a"), "near": (5, 420, "#141d38"), "bank": (9, 492, DEEP)}.items():
        hill(*args).save(out / f"{name}.png")
    top, bottom = lantern()
    top.save(out / "top.png")
    bottom.save(out / "bottom.png")
    # The courtyard for the fight: the same sky, a wall and a floor that meets the actor's feet.
    yard = night.copy()
    d = ImageDraw.Draw(yard)
    d.rectangle([0, 300, W, 470], "#1b2546")
    for x in range(-20, W, 96):
        d.rectangle([x, 286, x + 14, 470], "#121a35")
    d.rectangle([0, 286, W, 300], "#2a3763")
    d.rectangle([0, 470, W, H], "#0d1430")
    yard.paste(glow(520, WARM, 110), (560, 60), glow(520, WARM, 110))
    yard.save(out / "yard.png")


def note(freq, seconds, decay):
    t = np.arange(round(48000 * seconds)) / 48000
    return sum(np.sin(2 * np.pi * freq * k * t) / k**2 for k in (1, 2.76, 5.4)) * np.exp(-t * decay)


def save_sound(file, samples):
    with wave.open(str(file), "wb") as stream:
        stream.setparams((1, 2, 48000, 0, "NONE", ""))
        stream.writeframes((np.clip(samples, -1, 1) * 32000).astype("<i2").tobytes())


def score(out, events):
    """Place every sound on the frame where the timeline put its cue."""
    rng = np.random.default_rng(2)
    mix = np.zeros(events["film.end"] * 48000 // FPS)

    def add(event, sound, gain, before=0.0):
        at = round((events[event] / FPS - before) * 48000)
        mix[at : at + len(sound)] += gain * sound[: len(mix) - at]

    air = np.convolve(rng.normal(size=len(mix)), np.ones(220) / 220, "same")
    mix += 0.25 * air
    rush = rng.normal(size=12000) * np.linspace(0, 1, 12000) ** 3
    add("bell.start", note(220, 3, 1.6), 0.3)
    add("strike.start", np.convolve(rush, np.ones(9) / 9, "same"), 0.7, before=0.25)
    add("strike.start", note(74, 1, 7), 0.6)
    add("rest.start", note(330, 2, 1.8), 0.15)
    save_sound(out / "mix.wav", mix)


def ridge(name, y0, drift, frames):
    return {"id": name, "image": f"../{name}.png", "ease": "linear",
            "keys": [{"f": 0, "x": W / 2 + drift, "y": y0}, {"f": frames, "x": W / 2 - drift}]}


def write(out):
    (out / "shots").mkdir(parents=True, exist_ok=True)
    artwork(out)
    save_sound(out / "bell.wav", 0.4 * note(220, 1.4, 1.6))
    timeline = {
        "fps": FPS,
        "cues": [{"id": "bell", "audio": "bell.wav"}, {"id": "strike", "seconds": 0.3},
                 {"id": "fall", "seconds": 1.6}, {"id": "rest", "seconds": 1.8}],
        "rules": [{"from": "film.start", "to": "bell.start", "min": 0.8},
                  {"name": "answer the bell", "from": "bell.end", "to": "strike.start", "min": 1.1, "max": 1.1},
                  {"from": "strike.end", "to": "fall.start", "min": 1.2},
                  {"from": "fall.end", "to": "rest.start", "min": 0, "max": 0}],
        "length": {"max": 12},
    }
    view = [{"id": "sky", "image": "../sky.png"},
            {"id": "moon", "image": "../moon.png", "keys": [{"f": 0, "x": 690, "y": 190}, {"f": 150, "y": 178}]}]
    hills = {"layers": [*view, ridge("far", 270, 30, 240), ridge("near", 270, 80, 240), ridge("bank", 270, 160, 240)],
             "frames": 240}
    # The cut lands 8 frames into the shot. The lower half falls, the upper one swings on.
    cut = {"frames": 150, "layers": [
        *view, ridge("far", 270, 12, 150),
        {"id": "hook", "keys": [{"f": 0, "x": 480, "y": -20, "angle": 3}, {"f": "@fall.start+8", "angle": -2},
                                {"f": "@fall.start+34", "angle": 11}, {"f": "@fall.end-10", "angle": -4}]},
        {"id": "light", "parent": "hook", "image": "../halo.png",
         "keys": [{"f": 0, "y": 270, "opacity": 1}, {"f": "@fall.start+8", "opacity": 1},
                  {"f": "@fall.start+50", "opacity": 0.12}]},
        {"id": "top", "parent": "hook", "image": "../top.png", "keys": [{"f": 0, "y": 270}]},
        {"id": "whole", "parent": "hook", "image": "../bottom.png", "out": "@fall.start+8",
         "keys": [{"f": 0, "y": 270}]},
        {"id": "bottom", "image": "../bottom.png", "in": "@fall.start+8",
         "keys": [{"f": "@fall.start+8", "x": 489, "y": 250, "angle": -2},
                  {"f": "@fall.start+60", "x": 408, "y": 700, "angle": -58}]},
        ridge("bank", 270, 30, 150)]}
    calm = {"frames": 150, "layers": [
        *view, ridge("far", 270, 20, 150), ridge("near", 270, 50, 150),
        {"id": "spark", "image": "../halo.png",
         "keys": [{"f": 0, "x": 250, "y": 430, "scale": 0.35, "opacity": 0.9},
                  {"f": "@rest.end-30", "opacity": 0.5}, {"f": "@rest.end", "opacity": 0}]},
        ridge("bank", 270, 100, 150)]}
    fight = json.loads((HERE / "body.json").read_text(encoding="utf8"))
    fight.update(plate="../yard.png", origin=[430, 496], camera_yaw=18)
    film = {
        "width": W, "height": H, "fps": FPS, "timeline": "timeline.json", "audio": "mix.wav",
        "shots": [
            {"id": "hills", "kind": "motion", "plan": "shots/hills.json", "start": 0},
            {"id": "wide", "kind": "body", "plan": "shots/fight.json", "start": "strike.start-65"},
            {"id": "low", "take": "wide", "start": "strike.start+3",
             "set": {"camera_yaw": -38, "pixels_per_metre": 290, "origin": [330, 510]}},
            {"id": "lantern", "kind": "motion", "plan": "shots/lantern.json", "start": "fall.start"},
            {"id": "calm", "kind": "motion", "plan": "shots/calm.json", "start": "rest.start"},
        ],
    }
    for name, doc in {"timeline": timeline, "film": film, "shots/hills": hills, "shots/fight": fight,
                      "shots/lantern": cut, "shots/calm": calm}.items():
        (out / f"{name}.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf8")
    score(out, nb3_timeline.load(out / "timeline.json")["events"])


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent / "out" / "film"
    if not (folder / "film.json").exists():  # Keep the edits you make to the scene files.
        write(folder)
    subprocess.run([sys.executable, str(SCRIPTS / "nb3_film.py"), str(folder / "film.json"),
                    "-o", str(folder / "film.mp4")], check=True)
