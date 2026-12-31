"""Automatic camera: keep every required point in the safe area with the calmest path.

World units, +Y up. A camera is a centre (x, y) and a half-height for each frame. In
those three numbers "this point is inside the safe area" is a linear inequality, so
framing is exact and the path is the solution of a convex problem.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
from nb3_calm import calm_path, tapered
from nb3_follow import body_points, quick_tracks
from nb3_framing import Framing, required, safe_reach

STILL = 0.0025  # Frame heights per second. Under 3 pixels per second at 1080p.


class Camera(NamedTuple):
    centre: np.ndarray  # (frames, 2)
    half_height: np.ndarray  # (frames,)
    aspect: float
    report: dict


def setting(value, name, zero=False):
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = np.nan
    if not np.isfinite(value) or value < 0 or (value == 0 and not zero):
        kind = "zero or a positive number" if zero else "a positive number"
        raise ValueError(f"camera {name} must be {kind}")
    return value


def overshoot(points, camera, *, margin=0.08, mask=None):
    """World distance of the worst required point beyond the safe area on each frame."""
    xy, seen = required(points, mask)
    left, right, bottom, top = safe_reach(margin)
    d = xy - camera.centre[:, None]
    h = camera.half_height[:, None]
    wide = camera.aspect * h
    beyond = np.maximum(
        np.maximum(d[..., 0] - right * wide, -d[..., 0] - left * wide),
        np.maximum(d[..., 1] - top * h, -d[..., 1] - bottom * h),
    )
    return np.where(seen, np.maximum(beyond, 0.0), 0.0).max(axis=1)


def measure(camera, fps):
    """How much the picture moves, in frame heights and seconds, at the frame corner."""
    h = camera.half_height
    if len(h) < 2:
        still = dict.fromkeys(("travel", "acceleration", "peak_speed"), 0.0)
        return {"still_share": 1.0, **still}
    size = 0.5 * (h[1:] + h[:-1])
    pan = np.diff(camera.centre, axis=0) / size[:, None]
    speed = np.column_stack([pan, np.diff(h) / size]) * fps / 2
    zoom = np.abs(speed[:, 2])
    corner = np.hypot(
        np.abs(speed[:, 0]) + camera.aspect * zoom, np.abs(speed[:, 1]) + zoom
    )
    return {
        "still_share": float((corner < STILL).mean()),
        "travel": float(corner.sum() / fps),
        "acceleration": float(np.linalg.norm(np.diff(speed, axis=0), axis=1).sum()),
        "peak_speed": float(corner.max()),
    }


def pin_table(pins, frames, first):
    """Rows of (x, y, half-height) with NaN where the camera is free."""
    if not pins:
        return None
    table = np.full((frames, 3), np.nan)
    for pin in pins:
        f = pin.get("f")
        if type(f) is not int or not first <= f < first + frames:
            raise ValueError(
                f"camera pin frame {f!r} is outside {first} to {first + frames - 1}"
            )
        if set(pin) - {"f", "centre", "half_height"} or len(pin) < 2:
            raise ValueError(f"frame {f}: a camera pin sets centre, half_height or both")
        if "centre" in pin:
            centre = np.asarray(pin["centre"], float)
            if centre.shape != (2,) or not np.isfinite(centre).all():
                raise ValueError(f"frame {f}: camera pin centre needs two numbers")
            table[f - first, :2] = centre
        if "half_height" in pin:
            table[f - first, 2] = setting(pin["half_height"], f"pin half_height at frame {f}")
    return table


def zoom_range(zoom, tight, pins):
    """Fill in open ends. By default nothing is closer than a fifth of the widest need."""
    smallest, largest = (None, None) if zoom is None else zoom
    largest = np.inf if largest is None else setting(largest, "largest zoom")
    if smallest is None:
        smallest = min(0.2 * tight, largest)
        if pins is not None and not np.isnan(pins[:, 2]).all():
            smallest = min(smallest, float(np.nanmin(pins[:, 2])))
        if smallest <= 0:
            raise ValueError("the camera points have no extent, set the smallest zoom")
    smallest = setting(smallest, "smallest zoom")
    if smallest > largest:
        raise ValueError("camera zoom is the smallest, then the largest half-height")
    return smallest, largest


def solve_camera(
    points,
    aspect,
    *,
    fps=60,
    mask=None,
    names=None,
    margin=0.08,
    zoom=None,
    bounds=None,
    pins=None,
    stillness=2.0,
    ease=1.0,
    lead=0.25,
    pace=0.75,
    balance=(0.5, 0.35),
    relax=False,
    first=0,
):
    """Solve one continuous shot. Points are (frames, points, 2), NaN where absent.

    stillness: the camera ignores any change that is over within this many seconds,
        unless somebody would leave the safe area.
    ease: seconds that a free move takes from standstill to standstill.
    lead: compose for where the action will be this many seconds from now.
    pace: comfortable speed in frame heights per second. Faster only when it must.
    balance: share of the spare room on the left and below. 0.5 centres.
    margin: safe margin as a share of the frame, one number or a dict of sides.
    zoom: (smallest, largest) half-height. Either may be None.
    bounds: (left, bottom, right, top) of the plate that the view must stay inside.
    pins: [{"f": frame, "centre": [x, y], "half_height": h}], either value optional.
    relax: when the limits rule out a frame, let points pass the safe area and report it.
        The worst overshoot is the least possible one. Frames within `ease` seconds may
        use a fading part of it, which avoids jumps. Zoom, plate and pins still hold.
    first: number of the first frame, for pins, messages and the report.
    """
    aspect, fps = setting(aspect, "aspect"), setting(fps, "fps")
    taste = {
        "stillness": setting(stillness, "stillness"),
        "ease": setting(ease, "ease"),
        "lead": setting(lead, "lead", zero=True),
        "pace": setting(pace, "pace"),
    }
    reach = safe_reach(margin)
    xy, seen = required(points, mask)
    frames, known = len(xy), seen.any(axis=1)
    if not known.any():
        raise ValueError("camera needs at least one visible point in the shot")
    names = [f"point {i}" for i in range(xy.shape[1])] if names is None else list(names)
    if len(names) != xy.shape[1]:
        raise ValueError("camera needs one name per point")
    share = np.asarray(balance, float)
    if share.shape != (2,) or not ((share >= 0) & (share <= 1)).all():
        raise ValueError("camera balance needs two shares from 0 to 1")
    if bounds is not None:
        bounds = np.asarray(bounds, float)
        if bounds.shape != (4,) or not np.isfinite(bounds).all():
            raise ValueError("camera bounds are left, bottom, right and top of the plate")
        bounds = bounds.reshape(2, 2)
        if (bounds[0] >= bounds[1]).any():
            raise ValueError("camera bounds are left, bottom, right and top of the plate")
    pins = pin_table(pins, frames, first)
    framing = Framing(xy, seen, names, aspect, reach, bounds, pins)
    zoom = zoom_range(zoom, float(framing.tight.max()), pins)

    # Decide feasibility first. Every frame stands alone here.
    spare = np.zeros((frames, 2))
    sizes = framing.sizes(zoom)
    impossible = sizes[0] > sizes[1] + 1e-9 * np.abs(sizes[1])
    if impossible.any():
        fixed = framing.sizes(zoom, hard=True)
        broken = fixed[0] > fixed[1] + 1e-9 * np.abs(fixed[1])
        if broken.any():
            raise ValueError(framing.explain(fixed, int(np.argmax(broken)), first))
        if not relax:
            raise ValueError(framing.explain(sizes, int(np.argmax(impossible)), first))
        spare[impossible] = framing.least_spare(impossible, *fixed[:2])
        # Neighbours may use a fading part of it, so that the view neither shakes nor
        # jumps when the reason ends. The worst overshoot stays the least possible.
        spare = np.column_stack([tapered(v, round(taste["ease"] * fps)) for v in spare.T])
        sizes = framing.sizes(zoom, spare)

    heights = np.minimum(sizes[0], sizes[1]), sizes[1]
    path, info = calm_path(framing, zoom, spare, heights, known, fps, share, **taste)

    # Put the last digits exactly inside. Each frame has a closed-form valid range.
    h = np.clip(path[:, 2], *heights)
    centre = np.empty((frames, 2))
    for axis in (0, 1):
        low, high = framing.interval(axis, h, spare)
        centre[:, axis] = np.clip(path[:, axis], np.minimum(low, high), high)
    if pins is not None:
        centre = np.where(np.isnan(pins[:, :2]), centre, pins[:, :2])
    camera = Camera(centre, h, aspect, {})
    beyond = overshoot(xy, camera, margin=margin, mask=seen)
    slack = 1e-9 * (1.0 + float(np.abs(xy).max()))
    lost = beyond > spare.max(axis=1) + slack
    if lost.any():
        raise RuntimeError(f"frame {first + int(np.argmax(lost))}: camera lost a point")
    beyond[beyond <= slack] = 0.0
    camera.report.update(
        frames=frames,
        fps=fps,
        violations=int((beyond > 0).sum()),
        worst_overshoot=float(beyond.max()),
        worst_frame=first + int(beyond.argmax()) if beyond.any() else None,
        half_height=[float(h.min()), float(h.max())],
        **measure(camera, fps),
        solver=info,
    )
    return camera


def stage_view(camera, width, height):
    """Per-frame (origin (frames, 2), pixels_per_metre (frames,)) for nb3_stage.project."""
    if abs(width - camera.aspect * height) > 1:
        raise ValueError("camera was solved for a different output shape")
    ppm = 0.5 * height / camera.half_height
    x, y = camera.centre.T
    return np.column_stack([0.5 * width - x * ppm, 0.5 * height + y * ppm]), ppm


def plate_boxes(camera, bounds, size):
    """Per-frame crop (left, top, right, bottom) in pixels of a plate that fills bounds.

    Use with Pillow: plate.resize((w, h), Image.Resampling.BICUBIC, box=tuple(boxes[i])).
    """
    left, bottom, right, top = bounds
    scale = np.array([size[0] / (right - left), size[1] / (top - bottom)])
    x, y = camera.centre.T
    h, wide = camera.half_height, camera.aspect * camera.half_height
    box = np.column_stack([x - wide - left, top - y - h, x + wide - left, top - y + h])
    return np.clip(box * np.tile(scale, 2), 0, np.tile(size, 2))


def plan_camera(doc, tracks=None, first=0, last=None):
    """Camera for a body scene. `doc["camera"]` is "auto" or a dict of options.

    first, last: solve only these frames, last included. Solve each side of a cut on
    its own, otherwise the camera prepares for action that belongs to the next shot.

    Options are the keywords of solve_camera, plus cloth, ground and spans of body_points.
    A scene with a plate keeps the view inside the area that the plate covers under the
    fixed origin and pixels_per_metre, unless bounds are given.
    """
    options = doc.get("camera", "auto")
    options = {} if options == "auto" else dict(options)
    allowed = {"margin", "zoom", "bounds", "pins", "stillness", "ease", "lead", "pace"}
    allowed |= {"balance", "relax", "cloth", "ground", "spans"}
    if set(options) - allowed:
        raise ValueError(f"unknown camera options {sorted(set(options) - allowed)}")
    width, height = doc["width"], doc["height"]
    if doc.get("plate") and options.get("bounds") is None:
        ppm = doc.get("pixels_per_metre", height / 2.7)
        x, y = doc.get("origin", [width * 0.5, height * 0.87])
        options["bounds"] = [-x / ppm, (y - height) / ppm, (width - x) / ppm, y / ppm]
    follow = {key: options.pop(key) for key in ("cloth", "ground", "spans") if key in options}
    points, names = body_points(
        quick_tracks(doc) if tracks is None else tracks,
        doc.get("camera_yaw", 12),
        actors=doc["actors"],
        **follow,
    )
    last = len(points) - 1 if last is None else last
    if not 0 <= first <= last < len(points):
        raise ValueError(f"camera frames {first} to {last} are outside the scene")
    pins = options.pop("pins", None) or []
    pin_table(pins, len(points), 0)
    return solve_camera(
        points[first : last + 1],
        width / height,
        fps=doc.get("fps", 60),
        names=names,
        pins=[pin for pin in pins if first <= pin["f"] <= last],
        first=first,
        **options,
    )


def command(args):
    paths = [p.resolve() for p in (args.plan, args.tracks, args.output) if p]
    if len(set(paths)) != len(paths):
        raise ValueError("use distinct input and output paths")
    doc = json.loads(args.plan.read_text(encoding="utf8"))
    if args.tracks:
        with np.load(args.tracks, allow_pickle=False) as saved:
            camera = plan_camera(doc, {key: saved[key] for key in saved.files})
    else:
        camera = plan_camera(doc)
    origin, ppm = stage_view(camera, doc["width"], doc["height"])
    result = {
        "width": doc["width"],
        "height": doc["height"],
        "origin": origin.tolist(),
        "pixels_per_metre": ppm.tolist(),
        "centre": camera.centre.tolist(),
        "half_height": camera.half_height.tolist(),
        "report": camera.report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        draft = Path(temp) / "camera.json"
        draft.write_text(json.dumps(result) + "\n", encoding="utf8")
        os.replace(draft, args.output)
    print(json.dumps(camera.report, indent=2))


def add_parser(subparsers):
    parser = subparsers.add_parser(
        "camera", help="Solve a camera path that keeps the actors of a body scene in frame"
    )
    parser.add_argument("plan", type=Path, help="Body scene JSON with optional camera block")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Path as JSON")
    parser.add_argument(
        "--tracks", type=Path, help="NPZ from body --tracks, adds hair and cloth"
    )
    parser.set_defaults(func=command)
    return parser
