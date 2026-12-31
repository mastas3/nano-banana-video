"""Where one move can run into the next: join costs, the best frames, and paths between moves.

A join is scored in metres. Pose is the average distance between matching joints once both
bodies face the same way over the same spot. Speed is the average difference in joint velocity
times 0.08 s. Footing is what the feet would have to do about it. A blend hides a small total;
a large one needs another move in between, found as the shortest path over all pairs of moves.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
from nb3_clip import figure
from nb3_mass import turn

WEIGHTS = {
    "head": 1.5, "chest": 1.5, "pelvis": 1.5, "wrist_l": 1.0, "wrist_r": 0.6, "elbow_l": 0.6,
    "elbow_r": 0.4, "knee_l": 0.8, "knee_r": 0.8, "ankle_l": 1.0, "ankle_r": 1.0, "sword": 0.35,
}
TAU = 0.08  # Seconds that turn a speed difference into a distance.
CLEAN = 0.30  # Metres. Above this a blend looks like a slide or a pop.
SNAP = 0.10  # Metres between two footprints that a planted foot may simply ignore.
JUMP = 0.5  # Price of leaving or meeting the ground without a jump or a landing.
TRIM = 0.0004  # Price per frame cut from the ends, so that a tie plays the whole move.
HASTE = 0.4  # Price per second of an inserted move.


@dataclass
class Look:
    """What a join compares, for several times of one move, seen from the body itself."""

    times: np.ndarray
    place: np.ndarray  # (times, joints, 3), pelvis at x = z = 0, facing +X.
    speed: np.ndarray  # Metres per second in the same axes.
    down: np.ndarray  # (times, 2) for the left and right foot.
    feet: np.ndarray  # (times, 2, 2) horizontal ankles.


def look(move, times, rate=1.0):
    """`rate` is the playback speed. Times are source frames."""
    times = np.asarray(times, float)
    low, high = (-np.inf, np.inf) if move.cycle else (0, move.last)
    a, b = np.clip(times - 0.5, low, high), np.clip(times + 0.5, low, high)
    clips = [figure(move.motion(t), move.scale) for t in (times, a, b)]
    here, before, after = (np.stack([c[n] for n in WEIGHTS], axis=1) for c in clips)
    q = move.motion(times)
    back = np.swapaxes(turn(q["yaw"], True), 1, 2)
    middle = q["root"] * [1, 0, 1]
    seconds = (b - a) / (move.fps * rate)
    down = np.zeros((len(times), 2), bool)
    for foot, first, last, _ in move.steps(times.min(), times.max()):
        down[:, "lr".index(foot)] |= (times >= first) & (times <= last)
    place = np.einsum("tij,tnj->tni", back, here - middle[:, None])
    feet = place[:, [list(WEIGHTS).index("ankle_" + s) for s in "lr"]][:, :, [0, 2]]
    speed = np.einsum("tij,tnj->tni", back, (after - before) / seconds[:, None, None])
    return Look(times, place / move.scale, speed / move.scale, down, feet / move.scale)


def compare(a, b):
    """Pose, speed and footing cost for every time of `a` against every time of `b`."""
    w = np.array(list(WEIGHTS.values()))
    w = w / w.sum()

    def gap(x, y):
        d = x[:, None] - y[None]
        return np.sqrt(np.einsum("n,ijnk->ij", w, d * d))

    pose, speed = gap(a.place, b.place), TAU * gap(a.speed, b.speed)
    old, new = a.down[:, None], b.down[None]
    both = (old & new).all(axis=2)
    stance = (a.feet[:, 0] - a.feet[:, 1])[:, None] - (b.feet[:, 0] - b.feet[:, 1])[None]
    apart = np.linalg.norm(stance, axis=2)
    feet = np.where(both, np.where(apart <= SNAP, 0.3 * apart, 0.04 + 0.4 * apart), 0.0)
    # A foot in the air that the next move wants on the ground has to get there first.
    reach = np.linalg.norm(a.feet[:, None] - b.feet[None], axis=3)
    feet = feet + np.where(~old & new, 0.03 + 0.3 * reach, 0.0).sum(axis=2)
    feet = feet + JUMP * (old.any(axis=2) != new.any(axis=2))
    return pose, speed, feet


@dataclass
class Join:
    leave: float  # Source frame of the first move.
    enter: float  # Source frame of the second, shown on the same film frame.
    cost: float
    pose: float
    speed: float
    feet: float


def best(a, b):
    """Cheapest pair of times between two looks."""
    pose, speed, feet = compare(a, b)
    trim = TRIM * ((a.times.max() - a.times)[:, None] + (b.times - b.times.min())[None])
    total = pose + speed + feet
    i, j = np.unravel_index(np.argmin(total + trim), total.shape)
    parts = (float(m[i, j]) for m in (total, pose, speed, feet))
    return Join(float(a.times[i]), float(b.times[j]), *parts)


def entries(move, step=1):
    """Frames on which a move may start. Any frame of a cycle will do."""
    return np.arange(0, move.last if move.cycle else move.core[0] + 1, step)


def exits(move, step=1):
    return np.arange(0, move.last, step) if move.cycle else np.arange(move.core[1], move.last + 1, step)


class Library:
    """Moves by name, with both hands of every move and the cost graph between them."""

    def __init__(self, moves):
        self.moves = {}
        for move in moves:
            if move.name in self.moves:
                raise ValueError(f"two moves are called {move.name}")
            self.moves[move.name] = move
        self._looks, self._graph, self._seen = {}, {}, {}

    def find(self, name):
        """The move with that name, or all moves that answer to it."""
        family = [m for m in self.moves.values() if m.answers == name]
        if family:
            return family
        if name in self.moves:
            return [self.moves[name]]
        raise ValueError(f"no move called {name!r}. The library has {', '.join(sorted(self.moves))}")

    def look(self, move, times, rate=1.0):
        """`look`, remembered, because plans are made again and again while a duel is adjusted."""
        key = (move.name, move.flipped, move.scale, rate, np.asarray(times, float).tobytes())
        if key not in self._seen:
            self._seen[key] = look(move, times, rate)
        return self._seen[key]

    def _ends(self, name, flipped, speed=1.0):
        key = (name, flipped, speed)
        if key not in self._looks:
            move = self.moves[name]
            move = move.flip() if flipped else move
            step = 2 if move.cycle else 1
            self._looks[key] = look(move, exits(move, step), speed), look(move, entries(move, step), speed)
        return self._looks[key]

    def join(self, a, b):
        """Join between two (name, mirrored) pairs at normal speed, computed once."""
        if (a, b) not in self._graph:
            self._graph[a, b] = best(self._ends(*a)[0], self._ends(*b)[1])
        return self._graph[a, b]

    def links(self):
        return [(name, side) for name, move in self.moves.items() if move.link for side in (False, True)]

    def path(self, leaving, arriving, speed=1.0, limit=CLEAN):
        """Moves to put between, given looks at the end of one move and the start of another.

        Returns a list of (name, mirrored), or raises NoPath naming what is missing.
        Dijkstra over moves with "link": true. Every single join has to be clean by itself.
        `speed` is the playback speed of the inserted moves.
        """
        links = self.links()
        start = {n: best(leaving, self._ends(*n, speed)[1]).cost for n in links}
        stop = {n: best(self._ends(*n, speed)[0], arriving).cost for n in links}
        far = {n: c + self._time(n) for n, c in start.items() if c <= limit}
        queue, before, done = [(c, n) for n, c in far.items()], {}, set()
        heapq.heapify(queue)
        goal, answer = np.inf, None
        while queue:
            cost, n = heapq.heappop(queue)
            if n in done or cost >= goal:
                continue
            done.add(n)
            if stop[n] <= limit and cost + stop[n] < goal:
                goal, answer = cost + stop[n], n
            for m in links:
                step = self.join(n, m).cost
                if m not in done and step <= limit and cost + step + self._time(m) < far.get(m, np.inf):
                    far[m], before[m] = cost + step + self._time(m), n
                    heapq.heappush(queue, (far[m], m))
        if answer is None:
            raise NoPath(start, stop, done, limit)
        route = [answer]
        while route[-1] in before:
            route.append(before[route[-1]])
        return route[::-1]

    def _time(self, node):
        move = self.moves[node[0]]
        frames = 0.5 * move.last if move.cycle else move.core[1] - move.core[0]
        return HASTE * frames / move.fps


class NoPath(ValueError):
    """No route between two moves. `advice` says which end is the obstacle."""

    def __init__(self, start, stop, reached, limit):
        def nearest(costs):
            name, side = min(costs, key=lambda n: costs[n])
            return f"{name}{' (mirrored)' if side else ''} at {costs[name, side]:.2f}"

        if not start:
            self.advice = 'the library has no moves with "link": true'
        elif not reached:
            self.advice = f"nothing starts close enough to where the first one ends (nearest: {nearest(start)}). "
            self.advice += "Add a move that starts there"
        elif min(stop.values()) > limit:
            self.advice = f"nothing ends close enough to where the second one starts (nearest: {nearest(stop)}). "
            self.advice += "Add a move that ends there"
        else:
            ends = sorted({n for n, _ in reached})
            begins = sorted({n for (n, _), c in stop.items() if c <= limit})
            self.advice = f"from the first one only {', '.join(ends)} can be reached, but it takes {', '.join(begins)} "
            self.advice += "to get into the second. Add a move between those"
        super().__init__(self.advice)
