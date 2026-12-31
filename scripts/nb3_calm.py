"""The taste of the automatic camera: what a move costs against what it improves.

Every price is in seconds of poor framing, so the answer does not depend on frame rate,
units or subject size. Absolute values make most of the path exactly still or exactly
steady. Squares would give a constant small drift.
"""

from __future__ import annotations

import numpy as np
from nb3_pathsolve import minimise

IDLE = 0.01  # Weight of composition on frames where nobody has to be seen.
RUSH = 1.5  # Seconds of poor framing accepted before a move exceeds the pace.
FUSS = 0.2  # Corrections around this many half-heights or less get expensive.
LEAK = 4.0  # Price of a point outside the safe area, against 1 for poor composition.


def windows(values, reach, **pad):
    padded = np.pad(values, reach, **pad)
    return np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1)


def rolling(values, reach, pick):
    return pick(windows(values, reach, mode="edge"), axis=-1)


def tapered(values, reach):
    """Upper envelope that falls to zero over `reach` frames on both sides of a peak."""
    slope = 1 - np.abs(np.arange(-reach, reach + 1)) / (reach + 1)
    return (windows(values, reach) * slope).max(axis=-1)


def filled(values, known):
    """Interpolate per-frame values across frames without points, hold at the ends."""
    at = np.flatnonzero(known)
    return np.interp(np.arange(len(values)), at, values[at])


def comfortable(aim, size, pace, half):
    """Speed per frame of pan, tilt and zoom that does not feel rushed yet.

    It is the chosen pace, or the speed of the action when that keeps going for a whole
    move. A chase is followed at its own speed. A jump of the action raises nothing.
    """
    limit = np.full((len(aim) - 1, 3), 2.0 * pace)
    for axis in (0, 1):
        step = np.diff(aim[:, axis]) / size[1:]
        sustained = rolling(np.abs(rolling(step, half, np.mean)), half, np.min)
        limit[:, axis] = np.maximum(limit[:, axis], sustained)
    return limit


def constraints(framing, zoom, spare):
    """Rows (x, y, h) and per-frame limits: row @ camera <= limit."""
    rows, limits = [], []

    def add(row, values):
        if np.isfinite(values).any():
            rows.append(row)
            limits.append(values)

    ones = np.ones(framing.frames)
    for axis, e in enumerate(np.eye(2)):
        add([*e, -framing.inner[0, axis]], framing.low[:, axis] + spare[:, axis])
        add([*-e, -framing.inner[1, axis]], spare[:, axis] - framing.high[:, axis])
        if framing.bounds is not None:
            add([*-e, framing.outer[axis]], -framing.bounds[0][axis] * ones)
            add([*e, framing.outer[axis]], framing.bounds[1][axis] * ones)
    add([0, 0, -1], -zoom[0] * ones)
    add([0, 0, 1], zoom[1] * ones)
    return np.array(rows, float), np.column_stack(limits)


def composition(framing, known, share, ahead, leaking):
    """Rows, goals and prices of the wishes |row @ camera - goal|, and a cost per frame.

    The first two rows place the action, with the spare room split by `share`. The cost
    prefers a small half-height. When points may pass the safe area, four more rows
    charge for it: max(0, u) equals (|u| + u) / 2.
    """
    low, high = (
        np.column_stack([filled(v, known) for v in end.T])
        for end in (framing.low, framing.high)
    )
    inner = framing.inner
    rows = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    for axis in (0, 1):
        rows[axis][2] = share[axis] * inner[:, axis].sum() - inner[0, axis]
    goals = [(low + share * (high - low))[ahead]]
    price, cost = [1.0, 1.0], np.array([0.0, 0.0, 1.0])
    if leaking:
        for axis, e in enumerate(np.eye(2)):
            rows += [[*e, -inner[0, axis]], [*-e, -inner[1, axis]]]
            goals.append(np.column_stack([low[:, axis], -high[:, axis]]))
            price += [LEAK / 2] * 2
        cost = cost + LEAK / 2 * np.sum(rows[2:], axis=0)
    return np.array(rows), np.hstack(goals), np.array(price), cost


def calm_path(
    framing, zoom, spare, heights, known, fps, share, *, stillness, ease, lead, pace
):
    """Return (path (frames, 3) of centre x, centre y and half-height, solver info)."""
    frames = framing.frames
    half = max(1, round(ease * fps / 2))
    # Movement is judged relative to the size of the view. The size has to be known
    # before a solve to keep it convex, so start from a smooth envelope of the size the
    # points need and repeat once with the size that came out.
    reach = max(1, round(fps / 2))
    size = rolling(filled(heights[0], known), reach, np.max)
    size = np.clip(rolling(size, reach, np.mean), *heights)
    ahead = np.minimum(np.arange(frames) + round(lead * fps), frames - 1)
    rows, goal, price, cost = composition(framing, known, share, ahead, spare.any())
    side, limit = constraints(framing, zoom, spare)
    aim = goal[:, :2]

    # Solve in coordinates around the action, with the view about one unit high.
    unit = float(np.median(size))
    origin = np.array([*np.median(aim, axis=0), 0.0])
    goal, limit = (goal - rows @ origin) / unit, (limit - side @ origin) / unit
    # A hair of extra room keeps touching limits solvable. The caller trims it.
    limit += 1e-7
    finite = np.isfinite(limit)
    limit[~finite] = 10 * (1 + np.abs(limit[finite]).max())
    path = (np.column_stack([aim - size[:, None] * rows[:2, 2], size]) - origin) / unit
    frozen = np.zeros((frames, 3), bool)
    if framing.pins is not None:
        frozen = ~np.isnan(framing.pins)
        path = np.where(frozen, (framing.pins - origin) / unit, path)

    # A detour of one unit pays stillness / 2 on the way out and on the way back. A free
    # move settles at the duration where easing costs as much as the late framing.
    # The pair |v - c| + |v + c| is flat up to speed c and steep beyond it. A zoom moves
    # the side edges of a wide picture further than its top edge, so it peaks earlier.
    moves = [(1, stillness / 2, 0), (2, ease**2 / 100, 0), (3, ease**3 / 220, 0)]
    moves += [(1, RUSH, 1), (1, RUSH, -1)]
    edge = np.array([1.0, 1.0, max(1.0, framing.outer[0])])
    present = np.where(known, 1.0, IDLE)
    fuss = np.ones((max(frames - 1, 0), 1))
    for tolerance in (1e-4, 1e-6):
        relative = unit / size
        smooth = []
        for order, seconds, sign in moves:
            if frames <= order:
                continue
            near = np.lib.stride_tricks.sliding_window_view(relative, order + 1)
            near = near.mean(axis=1)[:, None] * (edge if sign else np.ones(3))
            weight, shift = seconds * fps**order * near, 0.0
            if sign:
                shift = sign * comfortable(aim, size, pace / fps, half) / near
            elif order == 1:
                weight = weight * fuss
            smooth.append((order, weight, shift))
        worth = (relative * present)[:, None]
        path, info = minimise(
            path,
            smooth,
            rows.T,
            goal,
            worth * price,
            worth * cost,
            side.T,
            limit,
            frozen=frozen,
            tolerance=tolerance,
        )
        size = np.clip(path[:, 2] * unit, *heights)
        if frames > 1:
            # Raise the price of small corrections. They merge or disappear, and pan,
            # tilt and zoom prefer to move together.
            step = np.abs(np.diff(path, axis=0)).sum(axis=1) * unit / size[1:]
            total = rolling(rolling(step, half, np.sum), half, np.max)
            fuss = 1 + FUSS / (total[:, None] + 0.3 * FUSS)
    path = path * unit + origin
    if framing.pins is not None:
        path = np.where(frozen, framing.pins, path)
    return path, info
