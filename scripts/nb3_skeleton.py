"""Facts about the figure that drawings need: segments, paint order, how far apart two poses are."""

from __future__ import annotations

import math

import numpy as np

# Joints a drawing must mark. fist, toe and gaze give hands, feet and the face a direction.
JOINTS = ("pelvis", "chest", "neck", "head", "gaze") + tuple(
    part + side
    for side in ("_l", "_r")
    for part in ("shoulder", "elbow", "wrist", "fist", "hip", "knee", "ankle", "toe")
)
# segment: [(joint, joint, half width at each end)], metres at unit scale, clothes included.
SEGMENTS = {
    "torso": [
        ("pelvis", "chest", 0.13, 0.15),
        ("chest", "neck", 0.13, 0.055),
        ("chest", "shoulder_l", 0.12, 0.07),
        ("chest", "shoulder_r", 0.12, 0.07),
        ("pelvis", "hip_l", 0.12, 0.10),
        ("pelvis", "hip_r", 0.12, 0.10),
    ],
    "head": [("neck", "head", 0.05, 0.15), ("head", "gaze", 0.15, 0.03)],
}
# The joint where a segment continues into its neighbour. The two share one mesh there.
HINGES = {"head": ("torso", "neck")}
LIMBS = {}
# Limb bones with their share of the picture.
BONES = []
for _s in ("_l", "_r"):
    SEGMENTS["upperarm" + _s] = [("shoulder" + _s, "elbow" + _s, 0.085, 0.062)]
    SEGMENTS["forearm" + _s] = [
        ("elbow" + _s, "wrist" + _s, 0.062, 0.05),
        ("wrist" + _s, "fist" + _s, 0.06, 0.065),
    ]
    SEGMENTS["thigh" + _s] = [("hip" + _s, "knee" + _s, 0.115, 0.08)]
    SEGMENTS["calf" + _s] = [
        ("knee" + _s, "ankle" + _s, 0.08, 0.055),
        ("ankle" + _s, "toe" + _s, 0.062, 0.045),
    ]
    HINGES["forearm" + _s] = ("upperarm" + _s, "elbow" + _s)
    HINGES["calf" + _s] = ("thigh" + _s, "knee" + _s)
    LIMBS["arm" + _s] = ("upperarm" + _s, "forearm" + _s)
    LIMBS["leg" + _s] = ("thigh" + _s, "calf" + _s)
    BONES += [
        ("arm" + _s, "shoulder" + _s, "elbow" + _s, 0.10),
        ("arm" + _s, "elbow" + _s, "wrist" + _s, 0.09),
        ("leg" + _s, "hip" + _s, "knee" + _s, 0.16),
        ("leg" + _s, "knee" + _s, "ankle" + _s, 0.12),
        ("leg" + _s, "ankle" + _s, "toe" + _s, 0.03),
    ]
# These lines tell which way the body faces.
FACING = [("shoulder_r", "shoulder_l", 0.35), ("hip_r", "hip_l", 0.15), ("head", "gaze", 0.20)]
LEG_BIAS = 0.3
# Fitted to 165 measured warps of a textured character (see references/drawings.md). A total of 10
# means the bent drawing is expected to be off by 10 of 255 colour levels inside the silhouette.
# bend: (turn / 60 degrees) ** 1.5 in the picture. stretch: limb drawn shorter than it is needed.
# shrink: the reverse. facing: per 30 degrees. exposed: share of the body that was hidden.
WEIGHTS = {"bend": 9.0, "stretch": 28.0, "shrink": 8.0, "facing": 20.0, "exposed": 80.0}
TURN = 75.0  # degrees a limb may turn from its drawing before shoulders and hips look wrong


def camera(yaw):
    """Rows of the view: right, up, towards the viewer. Matches nb3_stage.project."""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def depths(joints, yaw):
    """Metres towards the camera for every joint."""
    toward = camera(yaw)[2]
    return {name: float(np.asarray(joints[name], float) @ toward) for name in JOINTS}


def paint_order(z, scale=1.0):
    """Segment names from far to near. The torso covers a leg unless it reaches well forward."""
    body = (z["pelvis"] + z["chest"]) / 2
    rank = {"torso": body, "head": body + 0.02 * scale}
    for name, bones in SEGMENTS.items():
        if name not in rank:
            a, b = bones[0][:2]
            leg = name.startswith(("thigh", "calf"))
            rank[name] = (z[a] + z[b]) / 2 - (LEG_BIAS * scale if leg else 0)
    return sorted(rank, key=rank.get)


def capsule(points, a, b, ra, rb):
    """Distance from a tapered bone divided by its half width. points: (..., 2)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = b - a
    u = np.clip((points - a) @ axis / max(1e-9, float(axis @ axis)), 0, 1)
    gap = points - (a + u[..., None] * axis)
    return np.hypot(gap[..., 0], gap[..., 1]) / (ra + u * (rb - ra))


def reach(points, marks, name, unit):
    """Normalised distance to a whole segment, 1 at its expected outline. unit: pixels per metre."""
    return np.min(
        [
            capsule(points, marks[a], marks[b], ra * unit, rb * unit)
            for a, b, ra, rb in SEGMENTS[name]
        ],
        axis=0,
    )


def visible(flat, order):
    """Share of every segment that no nearer segment covers. flat: {joint: metres, +Y down}."""
    share = {}
    for i, name in enumerate(order):
        spots = []
        for a, b, ra, rb in SEGMENTS[name]:
            if name == "torso" and "_" in b:
                continue
            p, way = flat[a], flat[b] - flat[a]
            side = np.array([-way[1], way[0]]) / max(1e-6, float(np.hypot(*way)))
            for u in (0.1, 0.35, 0.6, 0.85):
                for v in (-0.6, 0.0, 0.6):
                    spots.append(p + u * way + v * side * (ra + u * (rb - ra)))
        spots = np.array(spots)
        clear = np.ones(len(spots), bool)
        for other in order[i + 1 :]:
            clear &= reach(spots, flat, other, 1.0) > 0.95
        share[name] = float(clear.mean())
    return share


def features(tracks, yaw):
    """What the pose cost needs, once per shot. tracks: {joint: (frames, 3)} in metres."""
    missing = [n for n in JOINTS if n not in tracks]
    if missing:
        raise ValueError(f"tracks need joint {missing[0]}")
    p = {n: np.asarray(tracks[n], float) for n in JOINTS}
    count = len(p["pelvis"])
    if not count:
        raise ValueError("the performance has no frames")
    for name, rows in p.items():
        if rows.shape != (count, 3) or not np.isfinite(rows).all():
            raise ValueError(f"joint {name} needs one finite xyz position per frame")
    # The trunk never changes length, so it gives the size of the actor.
    scale = float(np.linalg.norm(p["neck"] - p["pelvis"], axis=1).mean()) / 0.585
    if scale < 1e-6:
        raise ValueError("pelvis and neck are at the same place")
    view = {n: rows @ camera(yaw).T / scale for n, rows in p.items()}

    def direction(a, b):
        d = view[b] - view[a]
        return d / np.maximum(1e-9, np.linalg.norm(d, axis=1, keepdims=True))

    limbs = np.stack([direction(a, b) for _, a, b, _ in BONES], axis=1)
    front = np.stack([direction(a, b) for a, b, _ in FACING], axis=1)
    # Turn every frame upright, because a warp can rotate the whole body in the picture for free.
    trunk = direction("pelvis", "neck")
    size = np.maximum(1e-9, np.hypot(trunk[:, 0], trunk[:, 1]))[:, None]
    c, s = trunk[:, 1:2] / size, trunk[:, 0:1] / size
    for d in (limbs, front):
        x, y = d[..., 0].copy(), d[..., 1].copy()
        d[..., 0], d[..., 1] = c * x - s * y, s * x + c * y
    shown = []
    for t in range(count):
        flat = {n: view[n][t, :2] * [1, -1] for n in JOINTS}
        share = visible(flat, paint_order({n: view[n][t, 2] for n in JOINTS}))
        shown.append([share[n] for n in SEGMENTS])
    return {"limbs": limbs, "front": front, "shown": np.array(shown)}


def turns(f, i, t):
    """Degrees that each limb bone turns in the picture against the body, less when seen end on."""
    a, b = f["limbs"][i], f["limbs"][t]
    cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    size = np.minimum(np.hypot(a[..., 0], a[..., 1]), np.hypot(b[..., 0], b[..., 1]))
    return size * np.degrees(abs(np.arctan2(cross, (a * b)[..., :2].sum(-1))))


def limb_turns(f, i, t):
    """Largest turn of each limb in degrees. 0 while the limb is mostly hidden at frame t."""
    each, names, out = turns(f, i, t), list(SEGMENTS), {}
    for limb, parts in LIMBS.items():
        seen = f["shown"][t][..., [names.index(p) for p in parts]].mean(-1) > 0.35
        mine = [k for k, bone in enumerate(BONES) if bone[0] == limb]
        out[limb] = np.where(seen, each[..., mine].max(-1), 0.0)
    return out


def difference(f, i, t):
    """Expected trouble of bending the drawing of frame i to frames t (index arrays broadcast).

    Returns {part of the body: cost}, one entry per limb plus "facing" and "body".
    """
    a, b = f["limbs"][i], f["limbs"][t]
    drawn, wanted = np.hypot(a[..., 0], a[..., 1]), np.hypot(b[..., 0], b[..., 1])
    each = (
        WEIGHTS["bend"] * (turns(f, i, t) / 60) ** 1.5
        + WEIGHTS["stretch"] * np.maximum(0, wanted - drawn) / (drawn + 0.2)
        + WEIGHTS["shrink"] * np.maximum(0, drawn - wanted)
    ) * [share for *_, share in BONES]
    look = np.degrees(np.arccos((f["front"][i] * f["front"][t]).sum(-1).clip(-1, 1))) / 30
    out = {"facing": WEIGHTS["facing"] * (look * [share for *_, share in FACING]).sum(-1)}
    area = np.array([np.mean([sum(bone[2:]) for bone in bones]) for bones in SEGMENTS.values()])
    fresh = np.maximum(0, f["shown"][t] - f["shown"][i]) * area / area.sum() * WEIGHTS["exposed"]
    names = list(SEGMENTS)
    out["body"] = fresh[..., names.index("torso")] + fresh[..., names.index("head")]
    for limb, parts in LIMBS.items():
        out[limb] = each[..., [k for k, bone in enumerate(BONES) if bone[0] == limb]].sum(-1)
        out[limb] = out[limb] + sum(fresh[..., names.index(n)] for n in parts)
    return out


def cost_matrix(f):
    """C[i, t]: trouble when the drawing of frame i is bent to frame t. Zero on the diagonal.

    Visible limbs beyond TURN cost extra, 1 per 3 degrees, so that such a pose is drawn when possible.
    """
    t = np.arange(len(f["limbs"]))
    rows = []
    for i in t:
        i = np.full(len(t), i)
        beyond = np.maximum(0, np.max(list(limb_turns(f, i, t).values()), axis=0) - TURN) / 3
        rows.append(sum(difference(f, i, t).values()) + beyond)
    return np.stack(rows)
