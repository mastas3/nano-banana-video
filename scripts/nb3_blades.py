"""Geometry of two swords: closest points, which side a blade is on, and unwanted crossings."""

from __future__ import annotations

import numpy as np
from nb3_footing import runs

PASS = 0.015  # Metres beyond which crossing blades count as having passed through each other.
GRAZE = 0.005  # Metres that a blade may be inside a body before it is listed.
# Bones that a blade should not touch, with half their thickness in metres at scale 1. The legs and
# arms taper, so theirs is the slimmer end and a graze is not a cut.
BODY = [("trunk", "pelvis", "chest", 0.14), ("neck", "chest", "head", 0.12)] + [
    (f"{side} {name}", a + s, b + s, radius)
    for side, s in (("left", "_l"), ("right", "_r"))
    for name, a, b, radius in (("upper arm", "shoulder", "elbow", 0.055), ("forearm", "elbow", "wrist", 0.045),
                               ("thigh", "hip", "knee", 0.075), ("shin", "knee", "ankle", 0.05))
]


def blade(p, frame, along=None, joints=None):
    """Hilt and tip of the sword on a frame as drawn, that is after physics, or a point part of the way."""
    hilt, tip = (joints or p.joints)["wrist_l"][frame], (joints or p.joints)["sword"][frame]
    return (hilt, tip) if along is None else hilt + along * (tip - hilt)


def between(a, b, c, d):
    """Shortest vector from segments a-b to c-d, row by row, and the shares along each of them."""
    u, v, w = b - a, d - c, a - c

    def dot(x, y):
        return np.sum(x * y, axis=1)

    uu, uv, vv = np.maximum(dot(u, u), 1e-12), dot(u, v), np.maximum(dot(v, v), 1e-12)
    uw, vw = dot(u, w), dot(v, w)
    det = uu * vv - uv * uv
    s = np.where(det > 1e-9, (uv * vw - vv * uw) / np.maximum(det, 1e-9), 0.0).clip(0, 1)
    for _ in range(2):  # Alternate projections settle at once unless the segments are nearly parallel.
        t = ((s * uv + vw) / vv).clip(0, 1)
        s = ((t * uv - uw) / uu).clip(0, 1)
    return c + t[:, None] * v - a - s[:, None] * u, s, t


def side_of(p, q, part, middle, reach=0.0):
    """Normal of the crossing over some frames, and the signed distance of q's blade along it.

    The normal keeps its direction through parallel blades. The distance is NaN where the blades
    do not cross when seen along the normal.
    """
    a, b, c, d = (who.joints[x][part] for who in (p, q) for x in ("wrist_l", "sword"))
    normal = np.cross(b - a, d - c)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    turns = np.sign(np.sum(normal[1:] * normal[:-1], axis=1))
    turns[turns == 0] = 1.0
    sign = np.r_[1.0, np.cumprod(turns)]
    normal = normal * (sign * sign[middle])[:, None]
    depth = np.sum((c - a) * normal, axis=1)
    _, s, t = between(a, b, c, d)
    crossing = (s > reach) & (s < 1 - reach) & (t > reach) & (t < 1 - reach)
    return normal, np.where(crossing, depth, np.nan), depth


def clearance(p, q):
    """What happens between the meetings: blades that pass through each other, blades near bodies."""
    n = min(len(p.joints["sword"]), len(q.joints["sword"]))
    _, depth, _ = side_of(p, q, slice(0, n), 0, 0.02)
    through, side = [], 0.0
    for t in range(n):  # A side counts once the blades are clearly on it, and is forgotten when they part.
        if np.isnan(depth[t]):
            side = 0.0
        elif abs(depth[t]) > PASS:
            if side and np.sign(depth[t]) != side:
                through.append(t)
            side = np.sign(depth[t])
    out = {"blades_pass_through_on_frames": through}
    for name, who, other in (("a", p, q), ("b", q, p)):
        near, size = [], float(other.actor.get("scale", 1))
        for _, one, two, radius in BODY:
            gap, _, _ = between(who.joints["wrist_l"][:n], who.joints["sword"][:n], other.joints[one][:n], other.joints[two][:n])
            near.append(np.linalg.norm(gap, axis=1) - radius * size)
        near = np.array(near)
        part, frame = np.unravel_index(np.argmin(near), near.shape)
        inside = []
        for first, last in runs(near.min(axis=0) < -GRAZE):
            k, t = np.unravel_index(np.argmin(near[:, first : last + 1]), (len(BODY), last + 1 - first))
            deepest = round(-float(near[k, first + t]), 3)
            inside.append({"from": first, "to": last, "worst": first + int(t), "part": BODY[k][0], "deepest": deepest})
        out[f"{who.actor['id']}_blade_to_{other.actor['id']}_m"] = {
            "least": round(float(near[part, frame]), 3), "frame": int(frame), "part": BODY[part][0], "inside": inside,
        }
    return out
