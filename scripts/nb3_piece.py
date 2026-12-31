"""One clip placed in the world: its pelvis path, its extra turning and travel, its footprints."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from nb3_clip import PLACES
from nb3_joins import SNAP
from nb3_mass import apply, turn

SOFT = 0.15  # Share of a stretched gait spent easing in and out of the new stride.


def glide(u, soft=SOFT):
    """0 to 1 at an even pace, with short soft ends."""
    pace = 1 / (1 - soft)
    return np.where(
        u < soft, pace * u * u / (2 * soft),
        np.where(u > 1 - soft, 1 - pace * (1 - u) ** 2 / (2 * soft), pace * (u - soft / 2)),
    )


@dataclass
class Piece:
    move: object
    rate: float  # Source frames per film frame.
    name: str = ""  # Name of the item in the sequence, empty when inserted.
    item: dict = field(default_factory=dict)
    join: object = None  # How the previous piece runs into this one.
    enter: float = 0.0
    leave: float = 0.0
    heading: float = 0.0  # World yaw of the clip's own +X on entry.
    spot: np.ndarray = None  # World x, z of the pelvis on entry, as [x, 0, z].
    bend: float = 0.0  # Degrees turned on top of what the clip turns.
    push: np.ndarray = None  # Metres travelled on top of what the clip travels.
    goal: np.ndarray = None  # World x, z where the piece and the links after it should end.
    held: dict = field(default_factory=dict)  # Footprints taken over from the previous piece.
    rows: list = field(default_factory=list)  # World footprints: [foot, first, last, ankle, inherited].

    def turning(self):
        """Degrees the clip turns by itself, or 0 when it only sways."""
        yaw = self.move.motion([self.enter, self.leave])["yaw"]
        return float(yaw[1] - yaw[0]) if abs(yaw[1] - yaw[0]) > 45 else 0.0

    def ramp(self):
        """Source frames between which extra travel and turning are spread, or None without a step."""
        steps = self.move.steps(self.enter, self.leave)
        marks = [m for m in self.move.marks.values() if m >= self.enter]
        lifts = [max(self.enter, max([b for f, a, b, _ in steps if f == foot and a <= self.enter], default=self.enter))
                 for foot in "lr"]
        lands = sorted(a for _, a, _, _ in steps if a > min(lifts) + 1)
        if not lands:
            return None
        early = [a for a in lands if marks and a <= min(marks)]
        end = early[-1] if early and not self.move.cycle else lands[-1]
        return min(lifts), end, sum(a <= end for a in lands)

    def trace(self):
        """World pelvis path and extra yaw on a grid of source frames, from entry to exit."""
        self.grid = np.linspace(self.enter, self.leave, max(2, math.ceil(self.leave - self.enter) + 1))
        q = self.move.motion(self.grid)
        self._local = q["root"] * [1, 0, 1]
        ramp = self.ramp()
        turned = q["yaw"] - q["yaw"][0]
        if abs(turned[-1]) > 45:
            share = turned / turned[-1]  # A turning move turns more or less, in its own rhythm.
        elif ramp is None:
            share = np.zeros(len(self.grid))
        else:
            u = np.clip((self.grid - ramp[0]) / max(1e-9, ramp[1] - ramp[0]), 0, 1)
            share = glide(u) if self.move.cycle else u * u * (3 - 2 * u)
        self.extra = self.heading + share * self.bend
        middle = 0.5 * (self.extra[1:] + self.extra[:-1])
        step = apply(turn(middle, True), np.diff(self._local, axis=0))
        self.root = self.spot + np.vstack([np.zeros(3), np.cumsum(step, axis=0)])
        if self.push is not None and ramp is not None:
            self.root = self.root + share[:, None] * self.push

    def place(self, times, points):
        """World position of clip points that move with the body, one per time."""
        now = np.stack([np.interp(times, self.grid, self._local[:, k]) for k in range(3)], axis=1)
        there = np.stack([np.interp(times, self.grid, self.root[:, k]) for k in range(3)], axis=1)
        return there + apply(turn(np.interp(times, self.grid, self.extra), True), points - now)

    def world(self, times):
        """Channels of the clip in world space, footprints not yet applied."""
        q = self.move.motion(times)
        for name in PLACES:
            q[name] = self.place(times, q[name])
        q["yaw"] = q["yaw"] + np.interp(times, self.grid, self.extra)
        return q

    def settle(self, leave):
        """Fix where the piece ends, and with it the pelvis path and all footprints."""
        self.leave = float(leave)
        self.trace()
        self.rows = []
        for foot, a, b, at in self.move.steps(self.enter, self.leave):
            held = self.held.get(foot) if a <= self.enter else None
            middle = np.clip([0.5 * (max(a, self.enter) + min(b, self.leave)) if a > self.enter else self.enter], *self.grid[[0, -1]])
            spot = held if held is not None else self.place(middle, np.asarray(at)[None])[0]
            self.rows.append([foot, float(a), float(b), spot, held is not None])

    def end(self):
        """World pelvis x, z and yaw at the exit."""
        q = self.world([self.leave])
        return q["root"][0] * [1, 0, 1], float(q["yaw"][0])

    def standing(self, time):
        """Footprints in use at a source time."""
        return {foot: spot for foot, a, b, spot, _ in self.rows if a <= time <= b}


def follow(piece, before):
    """Put a piece where the previous one ends, matching footprints rather than the pelvis."""
    root, yaw = before.end()
    q = piece.move.motion([piece.enter])
    piece.heading = yaw - float(q["yaw"][0])
    around = turn(np.array([piece.heading]), True)[0]
    here = q["root"][0] * [1, 0, 1]
    old = before.standing(before.leave)
    new = {foot: (b, np.asarray(at)) for foot, a, b, at in piece.move.steps(piece.enter, piece.enter)}
    both = sorted(set(old) & set(new))
    shift = {f: (old[f] - around @ (new[f][1] - here)) * [1, 0, 1] for f in both}
    piece.held = {}
    if len(both) == 2 and np.linalg.norm(shift["l"] - shift["r"]) > SNAP * piece.move.scale:
        both = [max(both, key=lambda f: new[f][0])]  # The foot that stays longer is the anchor.
    if both:
        piece.spot = np.mean([shift[f] for f in both], axis=0)
        piece.held = {f: old[f] for f in both}
    else:
        piece.spot = root
