"""Turn planned and timed pieces into one continuous performance with a contact schedule.

At a join the body switches to the next clip at once and carries the difference in pose and
speed along as an offset that dies out ("inertialization", D. Bollo, GDC 2018). That keeps marks
where they are. Planted feet never take part in the blend: a footprint is one fixed point until
the foot leaves it, and the path through the air is bent to meet the next one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from nb3_beats import clock
from nb3_clip import CHANNELS
from nb3_footing import LEG
from nb3_mass import Rig

BLEND = (0.12, 0.45)  # Shortest and longest blend in seconds.
STEP = 0.28  # Seconds for a corrective step.
LAND = 0.12  # Least seconds for a foot in the air to find a footprint.


@dataclass
class Print:
    """A footprint: `foot` stands on `at` from frame `first` to `last`."""

    foot: str
    first: int
    last: int
    at: np.ndarray


def fade(offset, speed, frames, count, goal=0.0):
    """Quintic from `offset`, moving at `speed` per frame, to a standstill at `goal`."""
    n = max(1, frames)
    k = np.minimum(np.arange(count), n)
    u = (k / n).reshape((-1,) + (1,) * np.ndim(offset))
    gap, pull = np.asarray(offset) - goal, n * np.asarray(speed)
    rest = 1 - u
    # Hermite basis with zero acceleration at both ends.
    return goal + rest**3 * (gap * (1 + 3 * u + 6 * u * u) + pull * u * (1 + 3 * u))


def unwind(old, new):
    """Whole turns to add to limb, roll and yaw angles so that a blend goes the short way."""
    out = dict(new)
    for name in ("yaw", "roll"):
        out[name] = new[name] + 360 * np.round((old[name] - new[name][0]) / 360)
    for name in ("arm_l", "arm_r"):
        blade = [old["blade"]] if name == "arm_l" else []
        start = [new["blade"][0]] if name == "arm_l" else []
        gap = np.r_[old[name][:2], blade] - np.r_[new[name][0, :2], start]
        whole = 360 * np.round(np.median(gap) / 360)
        out[name] = new[name] + [whole, whole, 0, 0]
        if name == "arm_l":
            out["blade"] = new["blade"] + whole
    return out


def weave(pieces, times, fps):
    """Return (channels, footprints, joins) for the whole film, frame 0 to the last knot."""
    last = int(times[-1][1][-1])
    q, raw, starts, notes = {}, {}, [], []
    for k, (piece, rows) in enumerate(zip(pieces, times)):
        first, stop = int(rows[1][0]), int(rows[1][-1])
        new = piece.world(clock(rows))
        starts.append(first)
        if k:
            before, earlier = ({n: q[n][first - d] for n in CHANNELS} for d in (0, 1))
            new = unwind(before, new)
            frames = _blend(piece, rows, fps)
            notes.append((first, frames))
            for name in CHANNELS:
                if name.startswith("ankle"):
                    continue
                gap = before[name] - new[name][0]
                speed = before[name] - earlier[name] - (new[name][1] - new[name][0])
                new[name] = new[name] + fade(gap, speed, frames, len(new[name]))
        for name in CHANNELS:
            q.setdefault(name, np.zeros((last + 1,) + new[name].shape[1:]))[first : stop + 1] = new[name]
        for foot in "lr":
            raw.setdefault(foot, []).append((first, stop, new["ankle_" + foot]))
    prints = footprints(pieces, times, raw, fps)
    for foot in "lr":
        mine = [p for p in prints if p.foot == foot]
        path, pitch = walk(raw[foot], mine, starts, last, fps)
        q["ankle_" + foot] = path
        q["foot_" + foot] = q["foot_" + foot] + pitch
    return q, prints, notes


def _blend(piece, rows, fps):
    join = piece.join
    frames = round(fps * min(max(BLEND[0] + 0.9 * join.pose + 0.6 * join.speed, BLEND[0]), BLEND[1]))
    ahead = rows[1][1] - rows[1][0] if len(rows[1]) > 2 else frames
    return int(max(3, min(frames, ahead))) if ahead >= 6 else int(max(3, frames))


def footprints(pieces, times, raw, fps):
    """One list of footprints from all pieces, joined where a foot stays down."""
    out = {"l": [], "r": []}
    for k, (piece, rows) in enumerate(zip(pieces, times)):
        source, start, stop = clock(rows), int(rows[1][0]), int(rows[1][-1])
        for foot, a, b, at, held in piece.rows:
            inside = np.flatnonzero((source >= a - 1e-6) & (source <= b + 1e-6))
            if not len(inside):
                continue
            first, last, mine = start + int(inside[0]), start + int(inside[-1]), out[foot]
            down = bool(mine) and mine[-1].last >= first
            if held and down:
                mine[-1].last = last
                continue
            if k and a <= piece.enter:  # The clip has this foot down, the body does not yet.
                far = float(np.linalg.norm(raw[foot][k - 1][2][-1] - at))
                wait = max(LAND + 0.15 * far, STEP if down else 0.0)
                other = [p.last for p in out["r" if foot == "l" else "l"] if p.last > start]
                room = min([last - 2] + [p - 1 for p in other]) - start
                first = start + max(4, min(round(wait * fps), room))
            if mine and mine[-1].last >= first - 1:
                mine[-1].last = min(mine[-1].last, first - 2, start if k else first - 2)
                if mine[-1].last < mine[-1].first:
                    mine.pop()
            if first < last or stop == last == first:
                mine.append(Print(foot, first, last, np.asarray(at, float)))
    return sorted(out["l"] + out["r"], key=lambda p: (p.first, p.foot))


def walk(raw, prints, starts, last, fps):
    """Ankle path that stands exactly on its footprints and follows the clips in between."""
    path, pitch = np.zeros((last + 1, 3)), np.zeros(last + 1)
    clip = [None] * (last + 1)  # Number of the piece that rules each frame.
    for k, (first, stop, _) in enumerate(raw):
        clip[first : stop + 1] = [k] * (stop + 1 - first)
    for p in prints:
        path[p.first : p.last + 1] = p.at
    free, standing = 0, False
    for p in [*prints, None]:
        a, b = free, p.first if p else last
        if b > a:
            cuts = [a] + [s for s in starts if a < s < b] + [b]
            here, speed = (path[a].copy() if standing else raw[clip[a]][2][a - raw[clip[a]][0]]), np.zeros(3)
            for t0, t1 in zip(cuts, cuts[1:]):  # noqa: RUF007 (Python 3.9)
                first, _, points = raw[clip[t0]]
                part, n = points[t0 - first : t1 - first + 1], t1 - t0
                lands = p is not None and t1 == b
                slope = speed - (part[1] - part[0]) if t0 != a else np.zeros(3)
                end = p.at - part[-1] if lands else np.zeros(3)
                line = part + fade(here - part[0], slope, n if lands else min(n, round(BLEND[1] * fps)), n + 1, end)
                low = np.minimum(np.linspace(min(here[1], line[0, 1]), line[-1, 1], n + 1), part[:, 1])
                line[:, 1] = np.maximum(line[:, 1], low)
                path[t0 : t1 + 1] = line
                here, speed = line[-1], line[-1] - line[-2]
            if standing and p:
                _lift(path, pitch, a, b)
        if p:
            free, standing = p.last, True
    return path, pitch


def _lift(path, pitch, a, b):
    """A foot that only shifts its footprint still has to leave the ground to do it."""
    far = float(np.linalg.norm((path[b] - path[a])[[0, 2]]))
    height = path[a : b + 1, 1].max() - max(path[a, 1], path[b, 1])
    wanted = 0.04 + 0.12 * min(far, 0.6)
    if b - a < 3 or height >= wanted or far < 0.02:
        return
    u = np.linspace(0, 1, b - a + 1)
    bump = np.sin(math.pi * u) ** 2
    path[a : b + 1, 1] += (wanted - height) * bump
    pitch[a : b + 1] -= 16 * bump * np.cos(math.pi * u)


def within_reach(q, prints, scale=1.0):
    """Close the last centimetres to every footprint when nb3_dynamics is not there to do it."""
    out, longest = dict(q), (1 - 1e-7) * LEG * scale
    down = {side: np.zeros(len(q["root"]), bool) for side in "lr"}
    for p in prints:
        down[p.foot][p.first : p.last + 1] = True
    base = Rig(q, scale).frames(q)[0]
    for _ in range(12):
        for side, sign in (("l", 1.0), ("r", -1.0)):
            away = out["ankle_" + side] - out["root"] - sign * 0.098 * scale * base[:, :, 2]
            size = np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
            extra = away * np.maximum(0.0, 1 - longest / size)
            planted = down[side][:, None]
            out["root"] = out["root"] + np.where(planted, extra, 0.0)
            out["ankle_" + side] = out["ankle_" + side] - np.where(planted, 0.0, extra)
    return out
