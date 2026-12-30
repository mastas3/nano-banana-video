"""Build a small offline pose animation and two-link rig from the included frog sheet."""

import json
import math
import random
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "out" / "clock"
CLI = HERE.parent / "scripts" / "nb3_video.py"


def run(*args):
    subprocess.run([sys.executable, str(CLI), *map(str, args)], check=True)


def artwork():
    """Draw pond, brass linkage and light in local pixel coordinates."""
    panel = Image.new("RGB", (640, 360))
    p = ImageDraw.Draw(panel)
    for y in range(360):
        f = y / 360
        p.line((0, y, 640, y), (9 + int(10 * f), 19 + int(55 * f), 34 + int(53 * f)))
    rng = random.Random(19)
    for _ in range(90):
        x, y = rng.randrange(640), rng.randrange(260)
        p.ellipse((x, y, x + 1, y + 1), rng.choice(["#518c8e", "#65969a", "#d9b87e"]))
    p.rectangle((0, 288, 640, 360), "#0e2637")
    for _ in range(55):
        x, y = rng.randrange(640), rng.randrange(294, 360)
        p.line((x, y, x + rng.randrange(9, 71), y), rng.choice(["#326372", "#1c414e"]), 2)
    for x in (80, 309, 555):
        for w, h, y, color in [
            (91, 12, 302, "#071821"),
            (83, 11, 292, "#276165"),
            (83, 10, 288, "#609778"),
        ]:
            p.ellipse((x - w, y - h, x + w, y + h), color)
    panel.save(OUTPUT / "pond.png")
    for name, length in [("link", 170), ("rod", 180)]:
        link = Image.new("RGBA", (length + 40, 40))
        p = ImageDraw.Draw(link)
        for width, color in [(15, "#141923"), (11, "#ce8745"), (6, "#59372f")]:
            p.line((20, 20, 20 + length, 20), color, width)
        p.line((20, 15, 20 + length, 15), "#f7c779", 2)
        for x in (20, length + 20):
            for r, color in [
                (17, "#161623"),
                (14, "#cf8649"),
                (11, "#76462f"),
                (7, "#f6c469"),
                (3, "#67432f"),
            ]:
                p.ellipse((x - r, 20 - r, x + r, 20 + r), color)
        link.save(OUTPUT / (name + ".png"))
    lamp = Image.new("RGBA", (162, 162))
    p = ImageDraw.Draw(lamp)
    for r in range(80, 0, -1):
        p.ellipse((81 - r, 81 - r, 81 + r, 81 + r), (255, 190, 81, round(228 * math.exp(-r / 19))))
    p.ellipse((71, 71, 91, 91), "#fff3b5")
    lamp.save(OUTPUT / "beacon.png")


def main():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    run(
        "slice-sheet",
        HERE / "clockwork-frog-sheet.jpg",
        OUTPUT / "frog",
        "--cols",
        2,
        "--rows",
        2,
        "--align",
        "bottom-center",
        "--chroma-key",
        "green",
        "--pad",
        4,
    )
    artwork()
    sections = [
        {"name": "spot", "frames": 24},
        {"name": "chase", "frames": 36},
        {"name": "catch", "frames": 36},
    ]
    # The first hop crosses the section boundary without a cut or velocity reset.
    keys = []
    for start, x, dx in [(14, 80, 229), (52, 309, 246)]:
        for t in range(23):
            u = t / 22
            pose = 1 if t < 8 else 2 if t < 16 else 3 if t < 22 else 0
            keys.append(
                {"f": start + t, "x": x + u * dx, "y": 288 - 440 * u * (1 - u), "pose": pose}
            )
    keys.insert(0, {"f": 0, "x": 80, "y": 288, "scale": 0.54, "pose": 0})
    path = [
        (0, 185, 179),
        (11, 165, 188),
        (22, 330, 89),
        ("chase+11", 402, 172),
        (48, 395, 195),
        ("catch+5", 555, 95),
        (82, 597, 197),
        (95, 613, 134),
    ]
    layers = [
        {"id": "scene", "image": "pond.png"},
        {"id": "goal", "keys": [{"f": f, "x": x, "y": y} for f, x, y in path]},
        {
            "id": "crane",
            "image": "link.png",
            "anchor": [20 / 210, 0.5],
            "keys": [{"f": 0, "x": 365, "y": -8}],
            "ik": {"target": "goal", "lengths": [170, 180], "bend": -1},
        },
        {"id": "forearm", "parent": "crane.elbow", "image": "rod.png", "anchor": [20 / 220, 0.5]},
        {
            "id": "lamp",
            "parent": "crane.tip",
            "image": "beacon.png",
            "keys": [
                {"f": 0, "scale": 0.8},
                {"f": 24, "scale": 1.4},
                {"f": 52, "scale": 0.8},
                {"f": 66, "scale": 1.4},
                {"f": 95, "scale": 1},
            ],
        },
        {
            "id": "frog",
            "poses": [f"frog/frame_{i:03d}.png" for i in range(1, 5)],
            "anchor": [0.5, 0.98],
            "keys": keys,
            "ease": "linear",
        },
    ]
    plan = OUTPUT / "scene.json"
    plan.write_text(
        json.dumps(
            {"width": 640, "height": 360, "fps": 24, "sections": sections, "layers": layers},
            indent=2,
        ),
        encoding="utf8",
    )
    run("continuous", plan, "-o", OUTPUT / "chase.mp4", "--report", OUTPUT / "review.json")


if __name__ == "__main__":
    main()
