"""Constraint helpers for frame-accurate animation on a curved 3D prop.

Units are arbitrary but consistent. Angles are unwrapped radians. Feed this
module animation keys or mapped cel anchors, never raw image pixels as 3D.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def vec(x):
    a = np.asarray(x, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("expected three finite coordinates")
    return a


def unit(x):
    a = vec(x)
    norm = np.linalg.norm(a)
    if norm < 1e-11:
        raise ValueError("zero or parallel axis")
    return a / norm


def progress(u):
    """Quintic minimum-jerk step, with zero velocity and acceleration at both ends."""
    if not math.isfinite(u):
        raise ValueError("time must be finite")
    u = max(0.0, min(1.0, u))
    return u**3 * (10.0 + u * (6.0 * u - 15.0))


class Rim:
    """An oriented circle and normal clearance (e.g. landing, sliding, lifting)."""

    def __init__(self, center, normal, radial, radius):
        if not 0 < radius < math.inf:
            raise ValueError("radius must be positive and finite")
        self.center = vec(center)
        self.radius = float(radius)
        self.normal = unit(normal)
        self.v = unit(np.cross(self.normal, unit(radial)))
        self.u = np.cross(self.v, self.normal)

    def sample(self, angle, lift=0.0):
        """Return target and columns [outward, tangent, normal] for the prop."""
        if not math.isfinite(angle) or not math.isfinite(lift):
            raise ValueError("angle and lift must be finite")
        radial = math.cos(angle) * self.u + math.sin(angle) * self.v
        tang = np.cross(self.normal, radial)
        point = self.center + self.radius * radial + lift * self.normal
        return point, np.column_stack((radial, tang, self.normal))

    def distance(self, point):
        """Shortest Euclidean distance from a point to the circular curve."""
        diff = vec(point) - self.center
        height = self.normal @ diff
        return math.hypot(
            height, np.linalg.norm(diff - height * self.normal) - self.radius
        )


def transport(axis, next_axis, bend):
    """Minimal rotation between aim directions, without arbitrary twist at a pole."""
    a, b = unit(axis), unit(next_axis)
    n = unit(vec(bend) - (a @ bend) * a)
    c = np.clip(a @ b, -1, 1)
    cross = np.cross(a, b)
    # A half-turn has no unique axis. Preserve the previous bend direction.
    if c > -1 + 1e-9:
        v = np.cross(cross, n)
        n = n + v + np.cross(cross, v) / (1 + c)
    return unit(n - (n @ b) * b)


@dataclass(frozen=True)
class Pose:
    elbow: np.ndarray
    wrist: np.ndarray
    tip: np.ndarray
    axis: np.ndarray
    bend: np.ndarray
    miss: float


def solve(root, target, offset, lengths, pole, previous=None, *, strict=True):
    """Solve a two-bone arm for a world-space hand offset from wrist to contact.

    Pass the preceding Pose to parallel-transport the elbow plane in time.
    The pole is an initial direction. With strict=False unreachable contacts
    return the closest reachable point and a nonzero miss in scene units.
    """
    root, target, offset = map(vec, (root, target, offset))
    a, b = map(float, lengths)
    if not (0 < a < math.inf and 0 < b < math.inf):
        raise ValueError("bone lengths must be positive and finite")
    reach = target - offset - root
    d = np.linalg.norm(reach)
    if d < 1e-11:
        axis = previous.axis if previous is not None else np.array([1.0, 0.0, 0.0])
    else:
        axis = unit(reach)
    length = max(abs(a - b), min(d, a + b))
    if strict and abs(d - length) > 1e-8 * (a + b):
        raise ValueError(f"unreachable contact by {abs(d - length):.6g} scene units")
    if previous is not None:
        bend = transport(previous.axis, axis, previous.bend)
    else:
        pole = unit(pole)
        if abs(axis @ pole) > 1 - 1e-9:
            pole = np.eye(3)[np.argmin(abs(axis))]
        bend = unit(pole - (pole @ axis) * axis)
    # Intersection of upper- and lower-arm spheres is a circle. The
    # transported basis chooses one elbow on the circle continuously.
    x = 0.5 * (length + (a - b) * (a + b) / length) if length else 0.0
    elbow = root + axis * x + bend * math.sqrt(max(0.0, a * a - x * x))
    wrist = root + length * axis
    tip = wrist + offset
    return Pose(elbow, wrist, tip, axis, bend, float(np.linalg.norm(tip - target)))
