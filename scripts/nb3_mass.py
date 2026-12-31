"""Segment masses and whole-clip kinematics for the body rig, all frames at once.

`Rig` repeats the joint placement of `nb3_body.pose` on arrays, because a trajectory
solver needs thousands of evaluations. tests/test_dynamics.py compares the two.
"""

from __future__ import annotations

import numpy as np
from nb3_body import DEFAULT, OPTIONAL

SIDES = (("l", 1.0), ("r", -1.0))
THIGH, SHANK = 0.451, 0.441
UPPER, FORE = 0.316, 0.281
ARM = UPPER + FORE
FOOT = np.array([0.168, -0.066, 0.0])  # Ankle to toe at foot pitch zero.

# Share of body mass, centre of mass from the first joint and radius of gyration about it,
# the last two in segment lengths. Source: D. A. Winter, Biomechanics and Motor Control of
# Human Movement, 4th ed. (2009), Table 4.1, after Dempster. The rig's "fist" and "head"
# joints sit where that table puts the centres of the hand and of the head with neck.
# The table gives no gyration radius for the trunk alone, so 0.35 along the spine and 9 cm
# across it are estimates. They only affect spin, never the centre of mass.
SEGMENTS = [("neck", "head", 0.081, 1.0, 0.495)] + [
    (a + s, b + s, mass, centre, gyration)
    for s in ("_l", "_r")
    for a, b, mass, centre, gyration in (
        ("shoulder", "elbow", 0.028, 0.436, 0.322),
        ("elbow", "wrist", 0.016, 0.430, 0.303),
        ("fist", "fist", 0.006, 0.0, 0.0),
        ("hip", "knee", 0.100, 0.433, 0.323),
        ("knee", "ankle", 0.0465, 0.433, 0.302),
        ("ankle", "toe", 0.0145, 0.5, 0.475),
    )
]
TRUNK, TRUNK_ALONG, TRUNK_ACROSS = 0.497, 0.35, 0.09 / 0.186


def _points():
    """Two point masses per segment reproduce its mass, centre and inertia."""
    rows, mass = [], []
    for a, b, share, centre, gyration in SEGMENTS:
        for side in (-1, 1):
            u = centre + side * gyration
            row = {a: 1 - u}
            row[b] = row.get(b, 0.0) + u
            rows.append(row)
            mass.append(share / 2)
    for along in (-1, 1):
        for across in (-1, 1):
            u = 0.5 + along * TRUNK_ALONG
            half = across * TRUNK_ACROSS / 2
            rows.append({"pelvis": 1 - u, "chest": u, "shoulder_l": half, "shoulder_r": -half})
            mass.append(TRUNK / 4)
    return rows, np.array(mass)


POINTS, POINT_MASS = _points()
JOINT_MASS = {}
for _row, _share in zip(POINTS, POINT_MASS):
    for _name, _weight in _row.items():
        JOINT_MASS[_name] = JOINT_MASS.get(_name, 0.0) + _weight * _share


def centre(joints):
    """Centre of mass from a dict of joints, for one frame or for a whole clip."""
    return sum(weight * joints[name] for name, weight in JOINT_MASS.items())


def masses(joints):
    """Point masses (frames, points, 3) that stand in for the segments."""
    return np.stack(
        [sum(w * joints[name] for name, w in row.items()) for row in POINTS], axis=1
    )


def turn(degrees, vertical=False):
    """Batch of `nb3_body.rot`."""
    a = np.radians(np.asarray(degrees, float))
    c, s = np.cos(a), np.sin(a)
    m = np.zeros(a.shape + (3, 3))
    i, j, k = (0, 2, 1) if vertical else (0, 1, 2)
    m[..., i, i], m[..., i, j], m[..., j, i], m[..., j, j] = c, -s, s, c
    m[..., k, k] = 1.0
    return m


def direction(elevation, lateral):
    """Batch of `nb3_body.ray`."""
    e, w = np.radians(elevation), np.radians(lateral)
    return np.stack([np.cos(e) * np.cos(w), np.sin(e) * np.cos(w), np.sin(w)], axis=-1)


def angles(vectors):
    """Elevation and lateral angle, in degrees, of directions in the base frame."""
    v = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
    return (
        np.degrees(np.arctan2(v[..., 1], v[..., 0])),
        np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1))),
    )


def apply(matrix, vectors):
    return np.einsum("...ij,...j->...i", matrix, vectors)


def limb(root, target, a, b, pole):
    """Batch two-bone reach with the conventions of `nb3_contact.solve`."""
    reach = target - root
    d = np.linalg.norm(reach, axis=1, keepdims=True)
    axis = np.where(d < 1e-11, [1.0, 0.0, 0.0], reach / np.maximum(d, 1e-11))
    pole = pole / np.linalg.norm(pole, axis=1, keepdims=True)
    along = np.sum(axis * pole, axis=1, keepdims=True)
    pole = np.where(abs(along) > 1 - 1e-9, np.eye(3)[np.argmin(abs(axis), axis=1)], pole)
    bend = pole - np.sum(axis * pole, axis=1, keepdims=True) * axis
    bend /= np.linalg.norm(bend, axis=1, keepdims=True)
    length = np.clip(d, abs(a - b), a + b)
    x = 0.5 * (length + (a - b) * (a + b) / length)
    return root + axis * x + bend * np.sqrt(np.maximum(0.0, a * a - x * x)), root + length * axis


def stack(samples):
    """Turn per-frame samples into arrays of shape (frames,) or (frames, size)."""
    if not samples:
        raise ValueError("dynamics needs at least one frame")
    names = list(DEFAULT) + [name for name in OPTIONAL if name in samples[0]]
    for frame, row in enumerate(samples):
        if any((name in row) != (name in samples[0]) for name in OPTIONAL):
            raise ValueError(f"frame {frame}: a limb target must be present on every frame or none")
    return {
        name: np.array([row.get(name, DEFAULT.get(name)) for row in samples], float)
        for name in names
    }


class Rig:
    """Joint positions for a stacked clip. Legs reach for ankles about a chosen knee pole."""

    def __init__(self, q, scale):
        self.q, self.scale = q, float(scale)
        self.pole = {}
        for side, sign in SIDES:
            if "ankle_" + side in q:
                self.pole[side] = np.broadcast_to([1.0, 0.0, sign * 0.23], (len(q["yaw"]), 3))
            else:
                # Authored leg angles: remember where the knee points between hip and ankle.
                u, v, w, z = q["leg_" + side].T
                thigh, shank = THIGH * direction(u, w), SHANK * direction(v, z)
                axis = thigh + shank
                axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
                pole = thigh - np.sum(thigh * axis, axis=1, keepdims=True) * axis
                size = np.linalg.norm(pole, axis=1, keepdims=True)
                forward = np.array([1.0, 0.0, sign * 0.23])
                self.pole[side] = np.where(size > 0.02 * THIGH, pole / np.maximum(size, 1e-9), forward)

    def frames(self, q):
        base = turn(q["yaw"], True) @ turn(q["roll"])
        trunk = base @ turn(-q["lean"]) @ turn(q["twist"], True)
        return base, trunk, base @ turn(q["nod"] - 0.32 * q["lean"])

    def authored_ankles(self):
        """World ankles of the authored clip, whichever way the legs were written."""
        q, out = self.q, {}
        base = self.frames(q)[0]
        for side, sign in SIDES:
            if "ankle_" + side in q:
                out[side] = q["ankle_" + side].copy()
                continue
            u, v, w, z = q["leg_" + side].T
            leg = THIGH * direction(u, w) + SHANK * direction(v, z) + [0, 0, sign * 0.098]
            out[side] = q["root"] + self.scale * apply(base, leg)
        return out

    def hips(self, root, base):
        return {s: root + sign * 0.098 * self.scale * base[:, :, 2] for s, sign in SIDES}

    def joints(self, q, root, ankles, frames=None):
        """The joints that carry mass, for pelvis path `root` and world `ankles`."""
        k = self.scale
        base, trunk, face = frames or self.frames(q)
        chest = root + 0.49 * k * trunk[:, :, 1]
        neck = chest + 0.095 * k * trunk[:, :, 1]
        out = {"pelvis": root, "chest": chest, "neck": neck}
        out["head"] = neck + 0.133 * k * face[:, :, 1]
        hips = self.hips(root, base)
        for side, sign in SIDES:
            s = "_" + side
            shoulder = chest + sign * 0.186 * k * trunk[:, :, 2]
            if "wrist" + s in q:
                pole = apply(base, np.array([-0.6, -1.0, sign * 0.55]))
                elbow, wrist = limb(shoulder, q["wrist" + s], UPPER * k, FORE * k, pole)
            else:
                u, v, w, z = q["arm" + s].T
                elbow = shoulder + UPPER * k * apply(base, direction(u, w))
                wrist = elbow + FORE * k * apply(base, direction(v, z))
            knee, ankle = limb(
                hips[side], ankles[side], THIGH * k, SHANK * k, apply(base, self.pole[side])
            )
            toe = ankle + k * apply(base @ turn(q["foot" + s]), FOOT)
            out.update({"shoulder" + s: shoulder, "elbow" + s: elbow, "wrist" + s: wrist})
            out["fist" + s] = wrist + (0.055 / FORE) * (wrist - elbow)
            out.update({"hip" + s: hips[side], "knee" + s: knee, "ankle" + s: ankle, "toe" + s: toe})
        return out

    def write(self, q, side, base, joints):
        """Store one leg back in the form its author used: a target, or four angles."""
        s = "_" + side
        if "ankle" + s in self.q:
            q["ankle" + s] = joints["ankle" + s]
            return
        inverse = np.swapaxes(base, 1, 2)
        upper = angles(apply(inverse, joints["knee" + s] - joints["hip" + s]))
        lower = angles(apply(inverse, joints["ankle" + s] - joints["knee" + s]))
        q["leg" + s] = np.stack([upper[0], lower[0], upper[1], lower[1]], axis=1)
