"""Which camera sizes can frame the action on each frame, and why not when none can.

World units, +Y up. A bound on the centre is `constant + slope * half_height`. A frame
is possible when every lower bound can stay below every upper bound for one half-height.
Frames are independent, so the first impossible frame is known before any solving.
"""

from __future__ import annotations

import numpy as np

SIDES = ("left", "right", "bottom", "top")


def safe_reach(margin):
    """Reach of the safe area from the centre as (left, right, bottom, top), 1 = edge."""
    if isinstance(margin, dict):
        if set(margin) - set(SIDES):
            raise ValueError(f"camera margin sides are {', '.join(SIDES)}")
        margin = [margin.get(side, 0.08) for side in SIDES]
    sizes = np.asarray(margin, float)
    if sizes.shape not in ((), (4,)) or not ((sizes >= 0) & (sizes < 0.5)).all():
        raise ValueError(
            "camera margin is a share of the frame from 0 to below 0.5, "
            "as one number or one per side"
        )
    return 1.0 - 2.0 * np.broadcast_to(sizes, (4,))


def required(points, mask=None):
    """Return finite points and a boolean array of the ones that must be visible."""
    xy = np.asarray(points, float)
    if xy.ndim == 2:
        xy = xy[:, None]
    if xy.ndim != 3 or xy.shape[2] != 2 or 0 in xy.shape:
        raise ValueError("camera points need shape (frames, points, 2)")
    if np.isinf(xy).any():
        frame = int(np.argwhere(np.isinf(xy))[0, 0])
        raise ValueError(f"frame {frame}: a camera point is infinite")
    seen = ~np.isnan(xy).any(axis=2)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != seen.shape or mask.dtype != bool:
            raise ValueError("camera mask needs booleans of shape (frames, points)")
        seen &= mask
    return np.where(seen[..., None], xy, 0.0), seen


class Framing:
    """Per-frame limits. Causes of a limit are kept so that errors can name them."""

    def __init__(self, xy, seen, names, aspect, reach, bounds=None, pins=None):
        self.names, self.frames = names, len(xy)
        low = np.where(seen[..., None], xy, np.inf)
        high = np.where(seen[..., None], xy, -np.inf)
        self.who = low.argmin(axis=1), high.argmax(axis=1)
        self.low, self.high = low.min(axis=1), high.max(axis=1)
        self.bounds, self.pins = bounds, pins
        # Reach of the safe area and of the whole picture, per unit of half-height.
        left, right, bottom, top = reach
        self.inner = np.array([[aspect * left, bottom], [aspect * right, top]])
        self.outer = np.array([aspect, 1.0])
        self.tight = np.max((self.high - self.low) / self.inner.sum(axis=0), axis=1)

    def limits(self, axis, spare=None):
        """Lower and upper bounds on the centre as (kind, constant, slope).

        spare: (frames, 2) distance that points may pass the safe area in each axis.
        """
        room = 0.0 if spare is None else spare[:, axis]
        below = [("point", self.high[:, axis] - room, -self.inner[1, axis])]
        above = [("point", self.low[:, axis] + room, self.inner[0, axis])]
        if self.bounds is not None:
            first, last = (np.full(self.frames, end[axis]) for end in self.bounds)
            below.append(("plate", first, self.outer[axis]))
            above.append(("plate", last, -self.outer[axis]))
        if self.pins is not None:
            pin = self.pins[:, axis]
            below.append(("pin", np.where(np.isnan(pin), -np.inf, pin), 0.0))
            above.append(("pin", np.where(np.isnan(pin), np.inf, pin), 0.0))
        return below, above

    def interval(self, axis, h, spare=None):
        """Range of centres that satisfies every bound at half-height h."""
        below, above = self.limits(axis, spare)
        return (
            np.max([a + u * h for _, a, u in below], axis=0),
            np.min([b + v * h for _, b, v in above], axis=0),
        )

    def sizes(self, zoom, spare=None, hard=False):
        """Smallest and largest usable half-height, plus the cause of each per frame.

        hard=True leaves the points out and keeps zoom, plate bounds and pins.
        """
        low, high = np.full(self.frames, zoom[0]), np.full(self.frames, zoom[1])
        why = np.zeros((2, self.frames), int)
        causes = [("zoom", "zoom", None), ("pin", "pin", None)]
        if self.pins is not None:
            pin = np.where(np.isnan(self.pins[:, 2]), 0.0, self.pins[:, 2])
            why[0][pin > low] = 1
            low = np.maximum(low, pin)
            pin[pin == 0.0] = np.inf
            why[1][pin < high] = 1
            high = np.minimum(high, pin)
        for axis in (0, 1):
            below, above = self.limits(axis, spare)
            for kind, a, u in below:
                for other, b, v in above:
                    if hard and "point" in (kind, other):
                        continue
                    # a + u h <= b + v h, solved for h.
                    slope, room = u - v, b - a
                    side = 0 if slope <= 0 else 1
                    if abs(slope) < 1e-12:
                        value = np.where(room < -1e-9, np.inf, -np.inf)
                    else:
                        value = room / slope
                    better = value > low if side == 0 else value < high
                    why[side][better] = len(causes)
                    if side == 0:
                        low = np.maximum(low, value)
                    else:
                        high = np.minimum(high, value)
                    causes.append((kind, other, axis))
        return low, high, why, causes

    def reason(self, cause, frame, limit, possible):
        kind, other, axis = cause
        low, high = (self.names[who[frame, axis or 0]] for who in self.who)
        if kind == other == "point":
            gap = self.high[frame, axis] - self.low[frame, axis]
            way = ("apart across the frame", "apart in height")[axis]
            return f"{low} and {high} are {gap:.4g} {way} and need {limit}"
        if kind == other:
            who = {"zoom": "zoom limits", "pin": "pins", "plate": "plate bounds"}[kind]
            return f"the {who} need {limit}"
        who = "the pinned centre"
        if "point" in (kind, other):
            who = high if kind == "point" else low
        place = "with the pinned centre"
        if "plate" in (kind, other):
            place = f"near the {SIDES[2 * axis + (other == 'plate')]} plate edge"
        return f"{who} {place} " + (f"needs {limit}" if possible else "cannot be framed")

    def explain(self, sizes, frame, first=0):
        """One sentence for a frame whose smallest size exceeds its largest."""
        low, high, why, causes = sizes
        parts = [
            self.reason(
                causes[why[side][frame]],
                frame,
                f"a half-height of {word} {value[frame]:.4g}",
                0 < value[frame] < np.inf,
            )
            for side, word, value in ((0, "at least", low), (1, "at most", high))
        ]
        return f"frame {first + frame}: camera cannot frame this, " + " but ".join(parts) + (
            '. Lower "margin", widen "zoom" or "bounds", or set "relax": true to accept the closest view'
        )

    def least_spare(self, chosen, low, high):
        """Smallest overshoot (chosen frames, 2) of the safe area that makes them possible.

        The overshoot needed at half-height h is the largest of a few straight lines in
        h, so its minimum is at an end of the range or where two lines cross.
        """
        slopes, constants, axes = [], [], []
        for axis in (0, 1):
            below, above = self.limits(axis)
            for kind, a, u in below:
                for other, b, v in above:
                    share = (kind == "point") + (other == "point")
                    if share:
                        gap = np.where(np.isfinite(a - b), a - b, -1e12)[chosen]
                        slopes.append((u - v) / share)
                        constants.append(gap / share)
                        axes.append(axis)
        low, high = low[chosen], np.minimum(high[chosen], 1e12)
        trial = [low, high]
        for i, (u, a) in enumerate(zip(slopes, constants)):
            for v, b in zip(slopes[:i], constants[:i]):
                if abs(u - v) > 1e-12:
                    trial.append(np.clip((b - a) / (u - v), low, high))
        worst = [
            np.max([a + u * h for u, a in zip(slopes, constants)], axis=0) for h in trial
        ]
        h = np.array(trial)[np.argmin(worst, axis=0), np.arange(len(low))]
        need = np.zeros((len(low), 2))
        for u, a, axis in zip(slopes, constants, axes):
            need[:, axis] = np.maximum(need[:, axis], a + u * h)
        return need
