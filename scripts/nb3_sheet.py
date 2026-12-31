"""Write a pose sheet for the artist, and extend one without losing finished drawings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from nb3_motion import integer, number
from nb3_outputs import publish_image, publish_text
from nb3_skeleton import JOINTS, LIMBS, SEGMENTS, camera, difference, features
from PIL import Image, ImageColor

KEYS = {"green": "#00FF00", "magenta": "#FF00FF", "blue": "#0000FF"}
MOVED = 0.005  # metres at unit scale. A joint further off means the drawing shows another pose.


def lend(f, spans):
    """Limbs that a drawing hides but its span shows, and the drawing to take them from instead.

    Returns one {limb: drawn frame} per span. The choice holds for a whole span, so nothing flickers.
    """
    names, drawings = list(SEGMENTS), sorted({d for d, _, _ in spans})
    share = {}
    for limb, parts in LIMBS.items():
        area = [sum(sum(bone[2:]) for bone in SEGMENTS[p]) for p in parts]
        share[limb] = f["shown"][:, [names.index(p) for p in parts]] @ (area / np.sum(area))
    loans = []
    for d, a, b in spans:
        loan, t = {}, np.arange(a, b)
        for limb, seen in share.items():
            if seen[d] < 0.35 and seen[a:b].max() - seen[d] > 0.2:
                offers = []
                for e in drawings:
                    if seen[e] >= 0.6:
                        c = difference(f, np.full(len(t), e), t)
                        offers.append((float((c[limb] + 0.3 * c["facing"]).mean()), e))
                if offers:
                    loan[limb] = min(offers)[1]
        loans.append(loan)
    return loans


def key_color(actor):
    """The flat background furthest from every colour on the figure."""
    used = [actor.get("color", "#83a7be"), actor.get("trim", "#ffd482"), "#354e64", "#0a121e"]
    used.append(actor.get("hair_color", "#e9ecff"))
    rgb = np.array([ImageColor.getrgb(c)[:3] for c in used], float)
    return max(KEYS.values(), key=lambda k: np.linalg.norm(rgb - ImageColor.getrgb(k), axis=1).min())


def describe(z, limbs_seen, facing):
    """Plain words about a pose for the prompt."""
    side = "left" if z["shoulder_l"] > z["shoulder_r"] else "right"
    x, toward = facing[0], facing[2]
    view = "to the right" if x > 0 else "to the left"
    if abs(toward) > 0.8:
        view = "towards the viewer" if toward > 0 else "away from the viewer"
    elif abs(toward) > 0.35:
        view += ", turned partly " + ("towards the viewer" if toward > 0 else "away from the viewer")
    lines = [f"The character faces {view}. The character's {side} side is nearer to the viewer."]
    for limb, seen in limbs_seen.items():
        part, s = limb.split("_")
        if seen < 0.35:
            word = "left" if s == "l" else "right"
            lines.append(f"The {word} {part} is mostly hidden behind the body, as in the reference.")
    return " ".join(lines)


def read_sheet(folder):
    """The pose sheet of a folder, or None."""
    path = Path(folder) / "poses.json"
    if not path.exists():
        return None
    try:
        sheet = json.loads(path.read_text(encoding="utf8"))
    except ValueError as err:
        raise ValueError(f"{path} cannot be read: {err}") from err
    if not isinstance(sheet, dict) or "spans" not in sheet or "drawings" not in sheet:
        raise ValueError(f"{path} is not a pose sheet, choose another folder")
    return sheet


def compare(old, actor, yaw, tracks):
    """Split the drawings of an earlier sheet into (still right, pose changed) for a performance.

    Moving the whole actor changes no pose. A drawing is never matched to another frame.
    """
    right, changed = [], []
    scale = number(actor.get("scale", 1))
    same = (old["actor"], old["camera_yaw"], old["scale"]) == (actor["id"], yaw, scale)
    for item in old["drawings"]:
        t, ok = item["frame"], False
        if same and t < len(tracks["pelvis"]):
            then = np.array([item["joints"][n] for n in JOINTS], float)
            now = np.array([tracks[n][t] for n in JOINTS], float)
            gap = (now - now[0]) - (then - then[0])  # JOINTS starts with the pelvis
            ok = np.linalg.norm(gap, axis=1).max() <= MOVED * scale
        (right if ok else changed).append(item)
    return right, changed


def finished(folder, item):
    return (Path(folder) / item["drawing"]).is_file()


def file_stem(folder, t, taken):
    """pose_fNNNN. A number follows when that name already holds a picture of another pose."""
    stem, k = f"pose_f{t:04d}", 1
    while stem in taken or (folder / "drawn" / f"{stem}.png").exists():
        k += 1
        stem = f"pose_f{t:04d}_{k}"
    return stem


def set_aside(folder):
    """Copy the present sheet to a free name, because some of its marks are about to go."""
    k = 1
    while (folder / f"poses_before_{k}.json").exists():
        k += 1
    path = folder / f"poses_before_{k}.json"
    publish_text(path, (folder / "poses.json").read_text(encoding="utf8"))
    return path


def write_sheet(doc, folder, spans, actor, tracks, size=None, character=None, renew=True):
    """Write reference renders, prompts and poses.json. Returns the sheet as a dict.

    A sheet that is already in the folder is extended. Entries whose pose is unchanged stay exactly
    as they are, with their marks, size and order, when their drawing is finished. renew: make the
    guides of unfinished ones again. No file of a finished drawing is ever written.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    scale, yaw = number(actor.get("scale", 1)), number(doc.get("camera_yaw", 12))
    old = read_sheet(folder)
    right, changed = compare(old, actor, yaw, tracks) if old else ([], [])
    kept = {i["frame"]: i for i in right if finished(folder, i) or not renew}
    f = features(tracks, yaw)
    drawn = {d for d, _, _ in spans}
    frames = sorted(drawn | set(kept))
    make = sorted(drawn - set(kept))
    flat = {d: np.array([tracks[n][d] for n in JOINTS]) @ camera(yaw).T for d in frames}
    for item in kept.values():
        item.setdefault("reference_pixels_per_metre", old["pixels_per_metre"])
    first = next(iter(kept.values()), None)
    size = size or (first["size"][0] if first else 1024)
    extent = max((np.ptp(flat[d][:, :2], axis=0).max() for d in make), default=0) + 0.48 * scale
    ppm = size / extent
    if first:  # same size of figure as before, as long as the pose fits
        ppm = min(ppm, first["reference_pixels_per_metre"] / scale * size / first["size"][0])
    key = old["key"] if first else key_color(actor)
    character = character or (old or {}).get("character") or "the character"
    taken = {Path(i["drawing"]).stem for i in [*kept.values(), *changed]}
    entries = dict(kept)
    for d in make:
        guide = Guide(actor, {n: np.asarray(tracks[n][d], float) for n in JOINTS}, flat[d], yaw)
        shown = dict(zip(SEGMENTS, f["shown"][d]))
        entries[d] = guide.write(folder, file_stem(folder, d, taken), d, size, ppm, key, shown, character)
    place = {d: k for k, d in enumerate(frames)}
    sheet = {
        "version": 1,
        "actor": actor["id"],
        "frames": len(tracks["pelvis"]),
        "camera_yaw": yaw,
        "scale": scale,
        "key": key,
        "pixels_per_metre": round(ppm * scale, 4),
        "character": character,
        "drawings": [entries[d] for d in frames],
        "spans": [
            {"drawing": place[d], "from": a, "to": b, "borrow": {m: place[e] for m, e in loan.items()}}
            for (d, a, b), loan in zip(spans, lend(f, spans))
        ],
    }
    if any(finished(folder, item) for item in changed):
        set_aside(folder)
    publish_text(folder / "poses.json", json.dumps(sheet, indent=1) + "\n")
    return sheet


class Guide:
    """The picture, the words and the sheet entry for one pose."""

    def __init__(self, actor, joints, flat, yaw):
        self.actor = {k: v for k, v in actor.items() if k not in ("pieces", "sword", "head")}
        self.joints, self.flat, self.yaw = joints, flat, yaw

    def write(self, folder, stem, frame, size, ppm, key, shown, character):
        from nb3_stage import draw, project

        scale, yaw, joints = number(self.actor.get("scale", 1)), self.yaw, self.joints
        middle = (self.flat[:, :2].max(axis=0) + self.flat[:, :2].min(axis=0)) / 2 * [1, -1]
        origin = size / 2 - middle * ppm
        big = Image.new("RGB", (2 * size, 2 * size), key)

        def view(p):
            return project(p, 2 * origin, 2 * ppm, yaw)

        draw(big, self.actor, (joints, [], None), view, 2 * ppm, None)
        publish_image(folder / f"{stem}.png", big.resize((size, size), Image.Resampling.BOX))
        publish_text(folder / f"{stem}.txt", self.words(shown, key, character))
        marks = {n: np.round(project(joints[n], origin, ppm, yaw), 2).tolist() for n in JOINTS}
        return {
            "frame": frame,
            "reference": f"{stem}.png",
            "drawing": f"drawn/{stem}.png",
            "size": [size, size],
            "pixels_per_metre": round(ppm * scale, 4),
            "reference_pixels_per_metre": round(ppm * scale, 4),
            "marks": marks,
            "reference_marks": {n: list(p) for n, p in marks.items()},
            "joints": {n: np.round(joints[n], 6).tolist() for n in JOINTS},
        }

    def words(self, shown, key, character):
        seen = {limb: np.mean([shown[p] for p in parts]) for limb, parts in LIMBS.items()}
        z = {n: float(p[2]) for n, p in zip(JOINTS, self.flat)}
        gaze = (self.joints["gaze"] - self.joints["head"]) @ camera(self.yaw).T
        return (
            "Two input images. The first image is a pose guide: a simple figure made of flat "
            "shapes. The second image is the character design.\n\n"
            f"Draw {character} from the second image in the pose of the first image, as one 2D "
            "animation frame, 1:1 square. Match the guide closely: head, shoulders, elbows, hands, "
            "hips, knees and feet sit at the same places in the frame, at the same size. "
            f"{describe(z, seen, gaze / np.linalg.norm(gaze))} Hands are closed and empty. No "
            "weapon, cape, scarf or long loose hair, those are added later.\n\n"
            "Keep the face, hair, clothes, colours, line weight and shading exactly as in the second "
            "image. Nothing of the guide's colours or shapes remains. Plain flat "
            f"{key} background. No shadow, floor, text or border. The whole body is inside the "
            "frame.\n"
        )
