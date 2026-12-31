"""One actor of a sequence file: entries in, solved samples, marks and a report out."""

from __future__ import annotations

import math

import numpy as np
from nb3_beats import TooEarly, beats
from nb3_body import DEFAULT
from nb3_clip import CHANNELS, figure, pair
from nb3_dynamics import correct
from nb3_motion import integer
from nb3_sequence import Plan, named, unroll
from nb3_weave import weave, within_reach


class Performer:
    """One actor's entries, kept so that a duel can move, delay and solve it again."""

    def __init__(self, library, actor, fps, rest="guard", seed=None, vary=1.0):
        start = actor.get("start", {})
        if not isinstance(start, dict) or set(start) - {"at", "heading"}:
            raise ValueError(f"start takes at [x, z] and heading, got {start!r}")
        self.library, self.actor, self.fps, self.rest = library, actor, fps, rest
        self.at, self.heading = pair(start.get("at", [0, 0]), "start.at"), start.get("heading", 0)
        self.items = unroll(library, actor["moves"])
        self.fixed = {f"{i['name']}.{m}": integer(f) for i in self.items for m, f in i.get("at", {}).items()}
        self.length, self.nudges, self.touch, self.hits = None, {}, [], []
        self.noise = None
        if seed is not None:
            self.noise = np.random.default_rng([integer(seed), *map(ord, actor["id"])])
            for item in self.items:
                item["speed"] = item.get("speed", 1) * (1 + 0.04 * vary * self.noise.uniform(-1, 1))
            self.waves = vary * self.noise.normal(size=(6, 3, 2))
        self.rests = {}
        self.plan()

    def plan(self):
        """Choose clips, joins and frames. Adds idle moves where a fixed mark leaves time to fill."""
        for _ in range(3 * len(self.items) + 3):
            plan = Plan(self.library, self.items, self.fps, self.actor.get("scale", 1), self.at, self.heading, self.nudges)
            try:
                self.times = beats(plan.pieces, self.fps, self.fixed, self.length)
            except TooEarly as wait:
                self._wait(plan.pieces, wait)
                continue
            self.pieces = plan.pieces
            return self
        raise ValueError(f"{self.actor['id']}: the fixed marks leave gaps that idle moves cannot fill")

    def _wait(self, pieces, wait):
        if self.rest not in self.library.moves:
            raise ValueError(f"{self.actor['id']}: {wait}") from wait
        item = named({"move": self.rest, "id": "rest"}, self.rests)
        after = [p.name for p in pieces[wait.piece :] if p.name]
        names = [i["name"] for i in self.items]
        last = str(wait).startswith("the end")
        spot = len(names) if last or not after else names.index(after[0])
        if any(self.items[k]["id"] == "rest" for k in (spot - 1, spot) if 0 <= k < len(names)):
            raise ValueError(f"{self.actor['id']}: {wait}") from wait
        self.items.insert(spot, item)

    def frame(self, mark):
        """Film frame of a mark under the present timing."""
        name, _, label = mark.rpartition(".")
        for piece, (source, frames) in zip(self.pieces, self.times):
            if piece.name == name and label in piece.move.marks:
                at = np.flatnonzero(source == piece.move.marks[label])
                if len(at):
                    return int(frames[at[0]])
        raise ValueError(f"{self.actor['id']} has no mark {mark!r} that is played")

    def solve(self, again=True):
        """Samples after the dynamics pass, with everything needed for a report.

        With again=False the last correction is reused, which is close enough while only arms move.
        """
        q, self.prints, self.joins = weave(self.pieces, self.times, self.fps)
        if self.noise is not None:
            self._vary(q)
        for edit in self.touch:
            edit(self, q)
        scale = self.actor.get("scale", 1)
        if self.lawless:
            self.report, self.q = None, within_reach(q, self.prints, scale)
            q = self.q
        elif again:
            self.q = self._weigh(q, scale)
        else:
            legs = ("root", "yaw", "roll", "ankle_l", "ankle_r", "foot_l", "foot_r")
            self.q = {n: self.q[n] if n in legs else v for n, v in q.items()}
        self.raw = q
        self.joints = figure(self.q, scale)
        return self

    def _weigh(self, q, scale):
        """nb3_dynamics with the footprints of the moves, never with inferred contacts."""
        wind = np.asarray(self.actor.get("wind", DEFAULT["wind"]), float)
        samples = [{**{n: q[n][t] for n in CHANNELS}, "wind": wind} for t in range(len(q["root"]))]
        spec = {**(self.actor.get("dynamics") or {}), "contacts": self.contacts()}
        ground = (self.actor.get("physics") or {}).get("ground", 0.0)
        try:
            out, self.report = correct(samples, self.fps, spec, scale, ground=ground, keys=range(len(samples)),
                                       strict=not self.actor.get("allow_miss", False))
        except ValueError as err:
            raise ValueError(f"{self.actor['id']}: {err}") from err
        return {n: np.array([row[n] for row in out]) for n in CHANNELS}

    @property
    def lawless(self):
        """The reason why this actor plays without dynamics, or None."""
        if self.actor.get("dynamics") is False:
            return "the actor has dynamics false"
        rebels = sorted({p.move.name for p in self.pieces if not p.move.weighs})
        return f"{', '.join(rebels)} has dynamics false" if rebels else None

    def contacts(self):
        return [{"foot": p.foot, "from": p.first, "to": p.last, "at": [float(v) for v in p.at]} for p in self.prints]

    def _vary(self, q):
        """Slow drift of trunk, head and arms by a degree or two, none at the marks."""
        t = np.arange(len(q["root"])) / self.fps
        hits = [f for piece, (s, f) in zip(self.pieces, self.times) for f in f[1:-1]]
        calm = np.ones(len(t))
        for f in hits:
            calm *= 1 - np.exp(-(((t - f / self.fps) / 0.12) ** 2))
        waves = [
            calm * sum(a * np.sin(2 * math.pi * pace * t + 3 * b) for pace, (a, b) in zip((0.23, 0.41, 0.77), row))
            for row in self.waves
        ]
        for name, wave in zip(("lean", "twist", "nod", "blade"), waves):
            q[name] = q[name] + wave
        for name, wave in zip(("arm_l", "arm_r"), waves[4:]):
            q[name] = q[name] + 1.5 * wave[:, None] * [1, 1, 0, 0]

    def entry(self):
        """What the film file and the reader need to know about this actor."""
        rows = []
        for piece, (source, frames) in zip(self.pieces, self.times):
            marks = {m: int(frames[np.flatnonzero(source == f)[0]]) for m, f in piece.move.marks.items() if f in source}
            row = {"name": piece.name or None, "move": piece.move.label, "from": int(frames[0]), "to": int(frames[-1])}
            row["speed"] = round(float((source[-1] - source[0]) / (frames[-1] - frames[0]) * self.fps / piece.move.fps), 3)
            if marks:
                row["marks"] = marks
            if piece.join is not None:
                j = piece.join
                row["join"] = {k: round(getattr(j, k), 3) for k in ("cost", "pose", "speed", "feet")}
                row["join"].update(leave=round(j.leave, 1), enter=round(j.enter, 1))
            rows.append(row)
        worst = max((p for p in self.pieces if p.join), key=lambda p: p.join.cost, default=None)
        return {
            "frames": len(self.raw["root"]), "moves": rows, "inserted": sum(not p.name for p in self.pieces),
            "worst_join": None if worst is None else [worst.move.label, round(worst.join.cost, 3)],
            "smoothness": smoothness(self.joints, self.joins, self.prints, self.fps, self.hits),
            "dynamics": self.report or {"off": self.lawless},
        }


def smoothness(joints, joins, prints, fps, hits=()):
    """Largest change of joint speed between two frames, in m/s, sorted by what happens there.

    A blade that is stopped (`hits`) and a foot that lands or leaves change speed abruptly in life
    too. They are kept apart, so that blends at joins can be compared with the inside of moves.
    """
    names = [n for n in joints if n not in ("spine", "gaze", "toe_l", "toe_r", "sword")] + ["sword"]
    jump = np.stack([np.linalg.norm(np.diff(joints[n], 2, axis=0), axis=1) * fps for n in names], axis=1)
    blend, feet, clash = (np.zeros(len(jump), bool) for _ in range(3))
    for first, frames in joins:
        blend[max(0, first - 2) : first + frames] = True
    for p in prints:
        for edge in (p.first, p.last):
            feet[max(0, edge - 3) : edge + 2] = True
    for f in hits:
        clash[max(0, f - 2) : f + 1 + round(0.1 * fps)] = True

    def worst(rows, part):
        if not rows.any():
            return None
        some = np.where(rows[:, None], jump[:, part], -1.0)
        t, k = np.unravel_index(np.argmax(some), some.shape)
        return {"m_s": round(float(some[t, k]), 3), "joint": names[part][k], "frame": int(t) + 1}

    body, sword = slice(0, len(names) - 1), slice(len(names) - 1, None)
    free, out = ~clash, {}
    out["body"] = {
        "joins": worst(blend & ~feet & free, body), "inside": worst(~blend & ~feet & free, body),
        "footfalls": worst(feet & free, body), "blade_hits": worst(clash, body),
    }
    out["sword"] = {"joins": worst(blend & free, sword), "inside": worst(~blend & free, sword), "blade_hits": worst(clash, sword)}
    return out
