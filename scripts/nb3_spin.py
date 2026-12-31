"""Whole-body rotation in flight: angular momentum stays constant, so a tuck turns faster."""

from __future__ import annotations

import math

import numpy as np
from nb3_chain import SECOND, Nodes, minimise, stencil
from nb3_contact import progress
from nb3_mass import FOOT, POINT_MASS, masses, turn

LEAST = 60.0  # Degrees within one flight that count as a spin.
SPIN_HZ = 2.5  # Rate at which the legs can build up or stop the turn on the ground.
SETTLE = 0.15  # Seconds for a foot to go from flat on the ground to its authored pitch.


def find(q, flights, enabled):
    """Spins as (first, last, channel), and a note for every flight that cannot be handled."""
    spins, notes = [], []
    for a, b in flights if enabled else []:
        roll, yaw = (abs(np.ptp(q[name][a : b + 1])) for name in ("roll", "yaw"))
        if max(roll, yaw) < LEAST:
            continue
        if min(roll, yaw) > 15.0:
            notes.append(
                f"flight on frames {a}-{b} turns {roll:.0f} degrees in roll and {yaw:.0f} in yaw. "
                "Only one axis at a time can keep its angular momentum, so both stay as authored."
            )
            continue
        spins.append((a, b, "roll" if roll > yaw else "yaw"))
    return spins, notes


def relative(q, joints, channel, a, b):
    """Point masses about the centre of mass, seen from a body that does not turn on `channel`."""
    points = masses({name: value[a : b + 1] for name, value in joints.items()})
    points = points - np.einsum("p,tpd->td", POINT_MASS, points)[:, None]
    base = turn(q["yaw"][a : b + 1], True)
    if channel == "roll":
        base = base @ turn(q["roll"][a : b + 1])
    return np.einsum("tji,tpj->tpi", base, points)


def momentum(points, channel):
    """Per step: moment of inertia, and momentum of the limbs relative to the body."""
    middle, step = 0.5 * (points[1:] + points[:-1]), np.diff(points, axis=0)
    i, j = (0, 1) if channel == "roll" else (0, 2)
    inertia = np.einsum("p,tp->t", POINT_MASS, middle[..., i] ** 2 + middle[..., j] ** 2)
    limbs = np.einsum(
        "p,tp->t", POINT_MASS, middle[..., i] * step[..., j] - middle[..., j] * step[..., i]
    )
    return inertia, limbs


def share(points, channel):
    """Angle in flight as share * total + offset, for constant angular momentum."""
    inertia, limbs = momentum(points, channel)
    part = np.r_[0.0, np.cumsum(1 / inertia)]
    lost = np.r_[0.0, np.cumsum(np.degrees(limbs / inertia))]
    part /= part[-1]
    return part[1:-1], (part * lost[-1] - lost)[1:-1]


def retime(want, now, joints, spins, stance, fps):
    """New roll and yaw. Frames further than 0.4 s from a spinning flight keep their values."""
    n, out = len(stance), {}
    for channel in ("roll", "yaw"):
        mine = [(a, b) for a, b, name in spins if name == channel]
        if not mine:
            continue
        near = np.zeros(n, bool)
        spans = []
        for a, b in mine:
            near[max(0, a - round(0.4 * fps)) : b + round(0.4 * fps) + 1] = True
            part, offset = share(relative(now, joints, channel, a, b), channel)
            spans.append((a, b, part, offset[:, None]))
        goal = want[channel][:, None]
        nodes = Nodes(n, 1, ~near, goal, spans)
        bend = np.full((n, 1), (fps / (2 * math.pi * SPIN_HZ)) ** 4)
        bend[~stance] = 0.0
        path, _ = minimise(
            nodes,
            [
                (stencil(n, 1, {0: 1.0}), goal, np.where(stance, 1.0, 0.0)[:, None] + 1e-3),
                (stencil(n, 1, SECOND), 0 * goal, bend),
            ],
        )
        out[channel] = path[:, 0]
    return out


def level(want, now, footing, fps):
    """Foot pitch that keeps planted soles at one angle to the ground while the body turns."""
    out = {}
    window = max(1, round(SETTLE * fps))
    for side in "lr":
        name = "foot_" + side
        shift = np.zeros(len(footing.stance))
        for c in footing.contacts:
            if c.foot != side:
                continue
            part = slice(c.first, c.last + 1)
            pitch = float(np.median((want["roll"] + want[name])[part]))
            shift[part] = pitch - now["roll"][part] - want[name][part]
        if abs(shift).max() < 1e-9:
            continue
        held = shift.copy()
        for c in footing.contacts:
            if c.foot != side:
                continue
            for edge, way in ((c.first, -1), (c.last, 1)):
                for k in range(1, window):
                    t = edge + way * k
                    if not 0 <= t < len(shift) or footing.on[side][t]:
                        break
                    shift[t] += held[edge] * (1 - progress(k / window))
        out[name] = want[name] + shift
    return out


def roll_off(pitch, roll, height, scale):
    """Foot pitch, turned as little as needed to keep the toe out of the floor.

    `height` is that of the ankle over the floor under the sole. While the heel comes up the toe
    stays where it is and the foot rolls over it, as in life.
    """
    size, rest = scale * math.hypot(FOOT[0], FOOT[1]), math.degrees(math.atan2(FOOT[1], FOOT[0]))
    deepest = -np.degrees(np.arcsin(np.clip(height / size, -1.0, 1.0)))
    angle = (rest + roll + pitch + 270.0) % 360.0 - 270.0  # -90 is a foot that points straight down.
    lack = np.where(angle >= -90.0, deepest - angle, -180.0 - deepest - angle)
    low = np.where(angle >= -90.0, lack > 0, lack < 0)
    return np.where(low, pitch + lack, pitch) if low.any() else pitch


def drift(q, joints, spin):
    """Relative spread of angular momentum over a spinning flight."""
    a, b, channel = spin
    inertia, limbs = momentum(relative(q, joints, channel, a, b), channel)
    total = inertia * np.radians(np.diff(q[channel][a : b + 1])) + limbs
    return float(np.ptp(total) / max(1e-12, abs(total.mean())))
