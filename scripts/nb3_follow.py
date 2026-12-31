"""Points a camera has to keep visible, taken from baked body tracks."""

from __future__ import annotations

import math

import numpy as np
from nb3_body import pose
from nb3_dynamics import perform
from nb3_motion import integer, number

# Drawn half-thickness around each joint of the preview figure at unit scale, in metres.
THICKNESS = {
    "head": 0.15,
    "neck": 0.07,
    "chest": 0.19,
    "pelvis": 0.14,
    "shoulder": 0.09,
    "elbow": 0.07,
    "wrist": 0.065,
    "fist": 0.065,
    "hip": 0.115,
    "knee": 0.08,
    "ankle": 0.05,
    "toe": 0.03,
    "sword": 0.025,
}


def view_plane(points, yaw):
    """World XYZ to camera-plane metres, matching nb3_stage.project with +Y up."""
    p = np.asarray(points, float)
    angle = np.radians(np.asarray(yaw, float))
    angle = angle.reshape(angle.shape + (1,) * (p.ndim - 1 - angle.ndim))
    return np.stack([p[..., 0] * np.cos(angle) - p[..., 2] * np.sin(angle), p[..., 1]], -1)


def span_mask(spans, frames, who):
    """Frames on which an actor must stay in view. Pairs are first and last frame."""
    if spans and not isinstance(spans[0], (list, tuple)):
        spans = [spans]
    seen = np.zeros(frames, bool)
    for pair in spans:
        if len(pair) != 2 or not 0 <= integer(pair[0]) <= integer(pair[1]):
            raise ValueError(f"camera span of {who} needs a first and a last frame")
        seen[pair[0] : pair[1] + 1] = True
    return seen


def body_points(tracks, yaw=12, *, actors=None, cloth=1.0, ground=0.0, spans=None):
    """Return (points, names) for solve_camera from `<actor>.<joint>` arrays.

    tracks: the --tracks NPZ of the body command, or a dict of the same arrays. Joints
        have shape (frames, 3) and `piece_N` panels (frames, rows, cols, 3).
    actors: the actor list of the scene. It supplies the scale, and the blade tip is
        only required from actors that carry a sword. Without it every tip counts.
    cloth: share of each panel, from the attachment, that must stay visible. 0 ignores
        hair and cloth.
    ground: floor height. The floor below each actor stays visible, which keeps a leap
        readable. None lets the floor leave the picture.
    spans: {actor: [first, last]} or a list of such pairs. The actor may leave the
        picture on all other frames.
    """
    cast = None if actors is None else {a["id"]: a for a in actors}
    spans = dict(spans or {})
    cloth = number(cloth)
    if not 0 <= cloth <= 1:
        raise ValueError("camera cloth is a share from 0 to 1")
    corners, names, found = [], [], set()
    for key in sorted(k for k in tracks if "." in k):
        who, part = key.split(".", 1)
        actor = {} if cast is None else cast.get(who)
        if actor is None:
            continue
        if part == "sword" and cast is not None and not actor.get("sword"):
            continue
        found.add(who)
        flat = view_plane(tracks[key], yaw)
        if part.startswith("piece_"):
            rows = math.ceil(cloth * flat.shape[1])
            if not rows:
                continue
            # A box is enough, the limits only depend on the extremes.
            flat = flat[:, :rows].reshape(len(flat), -1, 2)
            low, high = flat.min(axis=1), flat.max(axis=1)
        else:
            joint = part[:-2] if part[-2:] in ("_l", "_r") else part
            reach = THICKNESS.get(joint, 0.0) * number(actor.get("scale", 1))
            low, high = flat - reach, flat + reach
            if part == "pelvis" and ground is not None:
                low = np.column_stack([low[:, 0], np.minimum(low[:, 1], number(ground))])
        if who in spans:
            hidden = ~span_mask(spans[who], len(flat), who)
            low, high = low.copy(), high.copy()
            low[hidden] = high[hidden] = np.nan
        corners += [low, high]
        names += [key, key]
    missing = set(spans) - found
    if missing or not corners:
        raise ValueError(f"no body tracks for {', '.join(sorted(missing)) or 'any actor'}")
    if len({len(c) for c in corners}) != 1:
        raise ValueError("body tracks have different frame counts")
    return np.stack(corners, axis=1), names


def quick_tracks(doc):
    """Joint tracks of a body scene as it is drawn, without simulating hair and cloth.

    An actor with a `dynamics` block is corrected first, like in the body command.
    """
    count, fps = integer(doc["frames"], 1), integer(doc.get("fps", 60), 1)
    log = {}
    for actor in doc["actors"]:
        floor = (actor.get("physics") or {}).get("clearance")
        try:
            samples = perform(actor, count, fps)[0]
        except ValueError as err:
            raise ValueError(f"{actor['id']}: {err}") from err
        for data in samples:
            joints = pose(
                data, actor.get("scale", 1), not actor.get("allow_miss", False), floor
            )[0]
            for part, position in joints.items():
                log.setdefault(f"{actor['id']}.{part}", []).append(position)
    return {key: np.array(value) for key, value in log.items()}
