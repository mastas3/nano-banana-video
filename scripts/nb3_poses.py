"""Choose which frames of a performance to draw and write a pose sheet for the artist.

Reads a body scene, never calls an image service. The sheet is read back by nb3_drawn.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from nb3_body import controls, pose
from nb3_motion import integer, number
from nb3_skeleton import JOINTS, LIMBS, SEGMENTS, camera, cost_matrix, difference, features
from PIL import Image, ImageColor

KEYS = {"green": "#00FF00", "magenta": "#FF00FF", "blue": "#0000FF"}


def choose(cost, count=None, tolerance=None, required=(), hold=1, reuse=False):
    """Pick drawings and the span each one covers, with the smallest summed cost.

    cost[i, t]: trouble when the drawing of frame i is shown at frame t. Give either count (that
    many spans) or tolerance (fewest spans whose worst frame stays under it). Required frames are
    drawn themselves. hold is the shortest span. With reuse a drawing may come back later.
    Returns [(drawn frame, first frame, end frame)] covering every frame once, in order.
    """
    cost = np.asarray(cost, float)
    n = len(cost)
    if cost.shape != (n, n) or not n or not np.isfinite(cost).all():
        raise ValueError("expected a square, finite cost matrix")
    if (count is None) == (tolerance is None):
        raise ValueError("give either a number of drawings or a tolerance")
    if not 1 <= integer(hold, 1) <= n:
        raise ValueError(f"a hold of {hold} frames does not fit in {n}")
    need = sorted(set(required))
    for r in need:
        if not 0 <= integer(r) < n:
            raise ValueError(f"required frame {r} is outside the {n} frames")
    many = n if count is None else integer(count, 1)
    total = np.concatenate([np.zeros((n, 1)), np.cumsum(cost, axis=1)], axis=1)
    inside = np.searchsorted(need, np.arange(n + 1))  # required frames before each boundary
    price = np.full((n + 1, n + 1), np.inf)
    for a in range(n):
        # sums[d, b]: frame a + d drawn for all of a to a + 1 + b. Only d <= b lies in the span.
        sums = total[a:, a + 1 :] - total[a:, a : a + 1]
        if tolerance is not None:
            worst = np.maximum.accumulate(cost[a:, a:], axis=1)
            sums = np.where(worst <= tolerance, sums, np.inf)
        low = np.diagonal(np.minimum.accumulate(sums, axis=0)).copy()
        held = inside[a + 1 :] - inside[a]
        if held[-1]:
            r = need[inside[a]]
            low = np.where(held == 1, sums[r - a], low)
        low[held > 1] = np.inf
        low[: hold - 1] = np.inf
        price[a, a + 1 :] = low
    best = np.full(n + 1, np.inf)
    best[0] = 0
    back = []
    for _ in range(many):
        table = best[:, None] + price
        back.append(table.argmin(axis=0))
        best = table.min(axis=0)
        if tolerance is not None and np.isfinite(best[n]):
            break
    if not np.isfinite(best[n]):
        why = f"a hold of {hold}" + (f" and required frames {need}" if need else "")
        if tolerance is not None:
            why += f" within a tolerance of {tolerance:g}"
        raise ValueError(f"{len(back)} drawings cannot cover {n} frames with {why}")
    spans, b = [], n
    for step in reversed(back):
        a = int(step[b])
        mine = [r for r in need if a <= r < b]
        sums = total[a:b, b] - total[a:b, a]
        if tolerance is not None:
            sums = np.where(cost[a:b, a:b].max(axis=1) <= tolerance, sums, np.inf)
        spans.append((mine[0] if mine else a + int(sums.argmin()), a, b))
        b = a
    spans.reverse()
    return recur(cost, spans, need, hold, tolerance) if reuse else spans


def assign(cost, drawings, need, hold):
    """Best drawing for every frame when any of them may return, each time for at least hold."""
    n = cost.shape[1]
    c = cost[drawings].copy()
    for r in need:
        c[[d != r for d in drawings], r] = 1e9
    total = np.concatenate([np.zeros((len(drawings), 1)), np.cumsum(c, axis=1)], axis=1)
    best, back = np.full(n + 1, np.inf), [None] * (n + 1)
    best[0] = 0
    run = np.full(len(drawings), np.inf)
    start = np.zeros(len(drawings), int)
    for b in range(hold, n + 1):
        fresh = best[b - hold] - total[:, b - hold] + 1e-6  # tiny price per change
        better = fresh < run
        run, start = np.where(better, fresh, run), np.where(better, b - hold, start)
        k = int((run + total[:, b]).argmin())
        best[b], back[b] = run[k] + total[k, b], (drawings[k], int(start[k]))
    spans, b = [], n
    while b:
        d, a = back[b]
        spans.append((d, a, b))
        b = a
    return spans[::-1], float(best[n])


def recur(cost, spans, need, hold, tolerance):
    """Let recurring poses share a drawing: alternate assignment and re-centring, then thin out."""
    drawings = sorted({d for d, _, _ in spans})
    now, value = assign(cost, drawings, need, hold)
    for _ in range(30):
        used = {}
        for d, a, b in now:
            used.setdefault(d, []).extend(range(a, b))
        middle = {int(cost[:, t].sum(axis=1).argmin()) for d, t in used.items() if d not in need}
        after, lower = assign(cost, sorted(middle | set(need)), need, hold)
        if lower >= value - 1e-9:
            break
        now, value = after, lower
    if tolerance is not None:
        drawings = sorted({d for d, _, _ in now})
        for d in [d for d in drawings if d not in need]:
            fewer = [e for e in drawings if e != d]
            if fewer:
                after, _ = assign(cost, fewer, need, hold)
                if max(cost[e, a:b].max() for e, a, b in after) <= tolerance:
                    drawings, now = fewer, after
    # Two spans of one drawing that touch are one span.
    out = [now[0]]
    for d, a, b in now[1:]:
        out[-1:] = [(d, out[-1][1], b)] if d == out[-1][0] else [out[-1], (d, a, b)]
    return out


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


def performance(doc, actor_id=None, tracks=None):
    """The actor entry of a body scene and its joints, {name: (frames, 3)}."""
    actors = {a["id"]: a for a in doc["actors"]}
    name = actor_id or next(iter(actors))
    if name not in actors:
        raise ValueError(f"the scene has no actor {name!r}, only {sorted(actors)}")
    actor = actors[name]
    if tracks is None:
        # Cloth does not move the joints, so they can be solved without a simulation.
        floor = actor.get("physics", {}).get("clearance")
        strict = not actor.get("allow_miss", False)
        rows = controls(actor["keys"], integer(doc["frames"], 1))
        seq = [pose(q, actor.get("scale", 1), strict, floor)[0] for q in rows]
        return actor, {n: np.array([joints[n] for joints in seq]) for n in JOINTS}
    with np.load(tracks, allow_pickle=False) as data:
        absent = [n for n in JOINTS if f"{name}.{n}" not in data]
        if absent:
            raise ValueError(f"{Path(tracks).name} has no track {name}.{absent[0]}")
        return actor, {n: data[f"{name}.{n}"] for n in JOINTS}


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


def write_sheet(doc, folder, spans, actor, tracks, size=1024, character="the character"):
    """Write reference renders, prompts and poses.json. Returns the sheet as a dict."""
    from nb3_stage import draw, project

    scale, yaw = number(actor.get("scale", 1)), number(doc.get("camera_yaw", 12))
    f = features(tracks, yaw)
    frames = sorted({d for d, _, _ in spans})
    pad = 0.24 * scale
    flat = {d: np.array([tracks[n][d] for n in JOINTS]) @ camera(yaw).T for d in frames}
    extent = max(np.ptp(p[:, :2], axis=0).max() for p in flat.values()) + 2 * pad
    ppm = size / extent
    key = key_color(actor)
    plain = {k: v for k, v in actor.items() if k not in ("pieces", "sword", "head")}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    drawings = []
    for k, d in enumerate(frames):
        middle = (flat[d][:, :2].max(axis=0) + flat[d][:, :2].min(axis=0)) / 2 * [1, -1]
        origin = size / 2 - middle * ppm
        joints = {n: np.asarray(tracks[n][d], float) for n in JOINTS}
        big = Image.new("RGB", (2 * size, 2 * size), key)
        view = lambda p, origin=origin: project(p, 2 * origin, 2 * ppm, yaw)  # noqa: E731
        draw(big, plain, (joints, [], None), view, 2 * ppm, None)
        name = f"pose_{k:02d}_f{d:04d}"
        save(big.resize((size, size), Image.Resampling.BOX), folder / f"{name}.png")
        shown = dict(zip(SEGMENTS, f["shown"][d]))
        seen = {limb: np.mean([shown[p] for p in parts]) for limb, parts in LIMBS.items()}
        z = {n: float(p[2]) for n, p in zip(JOINTS, flat[d])}
        gaze = (joints["gaze"] - joints["head"]) @ camera(yaw).T
        words = (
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
        (folder / f"{name}.txt").write_text(words, encoding="utf8")
        guide = {n: np.round(project(joints[n], origin, ppm, yaw), 2).tolist() for n in JOINTS}
        drawings.append(
            {
                "frame": d,
                "reference": f"{name}.png",
                "drawing": f"drawn/{name}.png",
                "size": [size, size],
                "pixels_per_metre": round(ppm * scale, 4),
                "marks": guide,
                "reference_marks": dict(guide),
                "joints": {n: np.round(joints[n], 6).tolist() for n in JOINTS},
            }
        )
    place = {d: k for k, d in enumerate(frames)}
    sheet = {
        "version": 1,
        "actor": actor["id"],
        "frames": len(tracks["pelvis"]),
        "camera_yaw": yaw,
        "scale": scale,
        "key": key,
        "pixels_per_metre": round(ppm * scale, 4),
        "drawings": drawings,
        "spans": [
            {"drawing": place[d], "from": a, "to": b, "borrow": {m: place[e] for m, e in loan.items()}}
            for (d, a, b), loan in zip(spans, lend(f, spans))
        ],
    }
    text = json.dumps(sheet, indent=1) + "\n"
    temporary = folder / "poses.json.tmp"
    temporary.write_text(text, encoding="utf8")
    os.replace(temporary, folder / "poses.json")
    return sheet


def save(image, path):
    temporary = path.with_suffix(".tmp")
    image.save(temporary, format="PNG")
    os.replace(temporary, path)


def add_parser(subparsers):
    p = subparsers.add_parser("poses", help="Choose frames to draw and write a pose sheet")
    p.add_argument("plan", type=Path, help="Body scene JSON")
    p.add_argument("-o", "--output", type=Path, required=True, help="Folder for the sheet")
    p.add_argument("--actor", help="Actor id, default the first one")
    p.add_argument("--tracks", type=Path, help="NPZ from body --tracks, default solve the keys")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--count", type=int, help="Number of drawings")
    group.add_argument("--tolerance", type=float, help="Fewest drawings within this cost (default 10)")
    p.add_argument("--require", type=int, nargs="*", default=[], help="Frames that must be drawn")
    p.add_argument("--hold", type=int, default=4, help="Shortest time on one drawing, in frames")
    p.add_argument("--reuse", action="store_true", help="Let recurring poses share a drawing")
    p.add_argument("--size", type=int, default=1024, help="Reference image size in pixels")
    p.add_argument("--character", default="the character", help="Words for the character")
    p.add_argument("--redo", action="store_true", help="Replace a sheet that already exists")
    p.set_defaults(func=command)
    return p


def command(args):
    try:
        target = args.output / "poses.json"
        if target.exists() and not args.redo:
            raise ValueError(f"{target} exists and may hold corrected marks, use --redo to replace it")
        doc = json.loads(args.plan.read_text(encoding="utf8"))
        actor, tracks = performance(doc, args.actor, args.tracks)
        cost = cost_matrix(features(tracks, number(doc.get("camera_yaw", 12))))
        limit = 10.0 if args.count is None and args.tolerance is None else args.tolerance
        spans = choose(cost, args.count, limit, args.require, args.hold, args.reuse)
        integer(args.size, 256)
        sheet = write_sheet(doc, args.output, spans, actor, tracks, args.size, args.character)
    except (ValueError, KeyError, TypeError, OSError) as err:
        raise SystemExit(f"Pose sheet error: {err}") from err
    for span, (d, a, b) in zip(sheet["spans"], spans):
        c = cost[d, a:b]
        line = f"frames {a:4d} to {b - 1:4d}: drawing {span['drawing']:2d} (frame {d}), "
        line += f"expected error mean {c.mean():.1f} worst {c.max():.1f}"
        if span["borrow"]:
            line += ", borrows " + ", ".join(f"{m} from {e}" for m, e in span["borrow"].items())
        print(line)
    print(f"{len(sheet['drawings'])} drawings to make, sheet in {target}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    add_parser(parser.add_subparsers(required=True))
    options = parser.parse_args()
    options.func(options)
