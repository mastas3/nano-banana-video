"""When each foot stands on the ground: authored contact lists, or a schedule read off the clip."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from nb3_contact import vec
from nb3_mass import FOOT, SHANK, THIGH
from nb3_motion import integer

G = 9.81
LEG = THIGH + SHANK
REST = -FOOT[1]  # Ankle height over the sole at unit scale.
RISE, SPEED = 0.04, 0.6  # Metres at unit scale and metres per second that still count as standing.
BRIEF = 0.08  # Seconds. Shorter contacts and gaps in an inferred schedule are noise.


@dataclass
class Contact:
    foot: str
    first: int
    last: int  # Inclusive.
    at: np.ndarray  # Ankle while planted.


@dataclass
class Footing:
    contacts: list
    frames: int
    inferred: bool
    flights: list = field(default_factory=list)  # (last stance frame, first landing frame).

    def __post_init__(self):
        self.on = {side: np.zeros(self.frames, bool) for side in "lr"}
        self.at = {side: np.full((self.frames, 3), np.nan) for side in "lr"}
        for c in self.contacts:
            self.on[c.foot][c.first : c.last + 1] = True
            self.at[c.foot][c.first : c.last + 1] = c.at
        self.stance = self.on["l"] | self.on["r"]
        # A flight is anchored on the frames around it, or on the edge of the clip.
        self.flights = [
            (max(0, a - 1), min(self.frames - 1, b + 1)) for a, b in runs(~self.stance)
        ]
        self.flights = [(a, b) for a, b in self.flights if b - a >= 2]

    def rows(self):
        return [
            {"foot": c.foot, "from": int(c.first), "to": int(c.last), "at": [round(float(v), 4) for v in c.at]}
            for c in self.contacts
        ]


def runs(mask):
    """Inclusive (first, last) pairs of consecutive true values."""
    edge = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return [(int(a), int(b) - 1) for a, b in zip(edge[::2], edge[1::2])]


def speeds(path, fps):
    if len(path) < 2:
        return np.zeros(len(path))
    return np.linalg.norm(np.gradient(path, axis=0), axis=1) * fps


def resting_place(path, speed, first, last):
    """Where the authored foot is most still inside a contact."""
    v = speed[first : last + 1]
    return path[first : last + 1][v <= v.min() + 0.002].mean(axis=0)


def authored(rows, ankles, fps):
    """Check a scene's contact list and give every contact one ankle position."""
    if not isinstance(rows, list):
        raise ValueError("contacts must be a list of foot, from and to")
    frames, out = len(ankles["l"]), []
    speed = {side: speeds(ankles[side], fps) for side in "lr"}
    for row in rows:
        if not isinstance(row, dict) or set(row) - {"at"} != {"foot", "from", "to"}:
            raise ValueError(f"a contact takes foot, from, to and optionally at, got {row!r}")
        side = row["foot"]
        if side not in ("l", "r"):
            raise ValueError(f"contact foot must be l or r, got {side!r}")
        first, last = integer(row["from"]), integer(row["to"])
        if not first <= last < frames:
            raise ValueError(f"contact of foot {side} on frames {first}-{last} is outside 0-{frames - 1}")
        at = vec(row["at"]) if "at" in row else resting_place(ankles[side], speed[side], first, last)
        out.append(Contact(side, first, last, at))
    out.sort(key=lambda c: (c.foot, c.first))
    for a, b in zip(out, out[1:]):  # noqa: RUF007 (Python 3.9)
        if a.foot == b.foot and b.first <= a.last + 1:
            raise ValueError(
                f"contacts of foot {a.foot} on frames {a.first}-{a.last} and {b.first}-{b.last} "
                "need at least one frame between them"
            )
    return Footing(out, frames, False)


def infer(ankles, hips, mass, fps, gravity, scale, ground):
    """Read contacts from slow, low ankles, then keep feet down until a jump can be ballistic.

    Sparse keys lift a foot long before the body rises. For each stretch with both feet up, the
    takeoff and landing frames are chosen so that a real parabola between them stays close to the
    authored centre of mass, starts and ends near its authored velocity, and moves the feet little.
    """
    frames = len(mass)
    contacts, brief = [], max(2, round(BRIEF * fps))
    for side in "lr":
        path, speed = ankles[side], speeds(ankles[side], fps)
        rest = min(max(path[:, 1].min(), ground), ground + 0.14 * scale)
        on = (path[:, 1] <= rest + RISE * scale) & (speed <= SPEED)
        # A target the leg cannot meet is a foot left behind, not a foot that stands.
        on &= np.linalg.norm(hips[side] - path, axis=1) <= 1.05 * LEG * scale
        for a, b in runs(~on):
            same = a > 0 and b < frames - 1 and np.linalg.norm(path[a - 1] - path[b + 1]) < 0.05 * scale
            if b - a + 1 < brief and same:
                on[a : b + 1] = True
        for a, b in runs(on):
            if b - a + 1 >= brief or a == 0 or b == frames - 1:
                contacts.append(Contact(side, a, b, resting_place(path, speed, a, b)))
    near = max(1, fps // 10)  # A foot that left longer ago is already swinging.
    for first, last in Footing(contacts, frames, True).flights:
        before = {c.foot: c for c in contacts if first - near <= c.last <= first}
        after = {c.foot: c for c in contacts if last <= c.first <= last + near}
        a, b = _ballistic_part(first, last, before, after, ankles, hips, mass, fps, gravity, scale)
        for c in before.values():
            c.last = _held(c, range(c.last, a + 1), ankles, hips, scale)
        for c in after.values():
            c.first = _held(c, range(c.first, b - 1, -1), ankles, hips, scale)
    contacts.sort(key=lambda c: (c.foot, c.first))
    return Footing(contacts, frames, True)


def _miss(contact, frames, ankles, hips, scale):
    """Cost per frame of planting a foot where the author lifted it, infinite if out of reach."""
    side = contact.foot
    drift = np.linalg.norm(ankles[side][frames] - contact.at, axis=1)
    stretch = np.linalg.norm(hips[side][frames] - contact.at, axis=1) - 0.97 * LEG * scale
    cost = drift**2 + (10 * np.maximum(0.0, stretch)) ** 2
    return np.where((stretch > 0.05 * scale) | (drift > 0.45 * scale), np.inf, cost)


def _held(contact, frames, ankles, hips, scale):
    """Walk from the authored end of a contact and return the last frame it can keep."""
    frames = list(frames)
    lost = np.isinf(_miss(contact, frames, ankles, hips, scale))[1:]
    return int(frames[int(np.argmax(lost)) if lost.any() else -1])


def _ballistic_part(first, last, before, after, ankles, hips, mass, fps, gravity, scale):
    """Best (takeoff, landing) frames inside an airborne stretch."""
    velocity = np.gradient(mass, axis=0) * fps

    def hold_cost(contacts, frames):
        """Cumulative cost of keeping a foot down; the easiest foot carries the hold."""
        costs = [np.cumsum(_miss(c, frames, ankles, hips, scale)) for c in contacts.values()]
        costs = np.min(costs, axis=0)
        return costs - costs[0] if np.isfinite(costs[0]) else np.r_[0.0, costs[1:]]

    reach = min(last - first - 2, 2 * fps)
    early = np.arange(first, first + reach + 1) if before else np.array([first])
    late = np.arange(last, last - reach - 1, -1) if after else np.array([last])
    start = hold_cost(before, early) if before else np.zeros(1)
    stop = hold_cost(after, late) if after else np.zeros(1)
    best, choice = np.inf, (first, last)
    tau = 0.1  # Seconds in which a leg can correct a wrong velocity.
    for i, a in enumerate(early):
        for j, b in enumerate(late):
            if b - a < 4 or start[i] + stop[j] >= best:
                continue
            time = (b - a) / fps
            u = np.arange(b - a + 1)[:, None] / (b - a)
            path = mass[a] + u * (mass[b] - mass[a])
            path[:, 1] += 0.5 * gravity * G * time * time * (u * (1 - u))[:, 0]
            leave = (mass[b] - mass[a]) / time
            rise = np.array([0, 0.5 * gravity * G * time, 0])
            jump = np.sum((leave + rise - velocity[a]) ** 2) * bool(before)
            jump += np.sum((leave - rise - velocity[b]) ** 2) * bool(after)
            cost = np.sum((path - mass[a : b + 1]) ** 2) + jump * tau**3 * fps + start[i] + stop[j]
            if cost < best:
                best, choice = cost, (int(a), int(b))
    return choice
