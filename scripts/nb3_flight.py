"""Trajectory solver behind `nb3_dynamics`: ballistic flight, pushing ground, planted feet.

The solver moves the pelvis, and the airborne feet with it, as little as it can. The unknown is
the path of the centre of mass. Flights are parabolas by construction, so gravity holds exactly
there. On the ground the path answers to limits on force, friction, balance and leg reach. The
link between pelvis and centre of mass is not linear, because the legs bend, so a short sequence
of convex problems is solved, each around the last answer.
"""

from __future__ import annotations

import math

import numpy as np
from nb3_chain import SECOND, THIRD, WIDTH, Nodes, minimise, stencil
from nb3_footing import G, LEG, REST, authored, infer
from nb3_mass import FOOT, Rig, apply, centre, stack
from nb3_motion import number
from nb3_spin import find, level, retime, roll_off

OPTIONS = {"gravity": 1.0, "friction": 0.9, "max_force": 5.0, "spin": True}
ROUNDS, SETTLED, STEADY = 40, 3e-3, 0.5  # Most rounds, and the metres and degrees of change that end them.
BODY_HZ, FOOT_HZ = 3.5, 5.0  # Faster detail than this is smoothed on purpose.
TIP = 2.0  # Price of a centre of pressure one metre outside the feet, per frame.
STRAIGHT = 0.985  # Share of full leg length the solver keeps to, short of a locked knee.


def options(spec):
    """Defaults plus an actor's `dynamics` block."""
    if not isinstance(spec, dict) or set(spec) - set(OPTIONS) - {"contacts", "flights"}:
        raise ValueError(f"dynamics takes contacts, flights, {', '.join(OPTIONS)}")
    out = {**OPTIONS, **spec}
    for name in ("gravity", "friction", "max_force"):
        if number(out[name]) <= 0:
            raise ValueError(f"dynamics {name} must be positive")
    if type(out["spin"]) is not bool:
        raise ValueError("dynamics spin must be true or false")
    if out["max_force"] <= out["gravity"]:
        raise ValueError("dynamics max_force must exceed gravity, or the body cannot stand up")
    return out


class Problem:
    """One actor's clip: what was authored, where the feet stand, and the current answer."""

    def __init__(self, samples, fps, spec, scale, ground, keys):
        self.o, self.fps, self.scale = options(spec), fps, scale
        self.q = stack(samples)
        self.n = len(samples)
        self.rig = Rig(self.q, scale)
        self.want = self.q["root"].copy()
        self.want_base = self.rig.frames(self.q)[0]
        self.want_ankles = self.rig.authored_ankles()
        joints = self.rig.joints(self.q, self.want, self.want_ankles)
        self.want_mass = centre(joints)
        contacts = self.o.get("contacts")
        if contacts is None:
            hips = {s: joints["hip_" + s] for s in "lr"}
            self.footing = infer(
                self.want_ankles, hips, self.want_mass, fps, self.o["gravity"], scale, ground
            )
        else:
            self.footing = authored(contacts, self.want_ankles, fps)
        self.gravity = self._gravity()
        self.keys = np.zeros(self.n, bool)
        self.keys[[k for k in keys if k < self.n]] = True
        self.spins, self.notes = find(self.q, self.footing.flights, self.o["spin"])
        self.now = dict(self.q)
        self.rounds = 1
        self.root, self.mass = self.want.copy(), self.want_mass.copy()
        self.ankles = {s: a.copy() for s, a in self.want_ankles.items()}
        self.frames = self.rig.frames(self.now)

    def _gravity(self):
        """Gravity factor on each flight, in the order of the schedule."""
        flights = self.footing.flights
        factors = [self.o["gravity"]] * len(flights)
        rows = self.o.get("flights", [])
        for row in rows if isinstance(rows, list) else [None]:
            if not isinstance(row, dict) or set(row) != {"at", "gravity"} or type(row["at"]) is not int:
                raise ValueError("dynamics flights is a list of at (a frame in the air) and gravity")
            hit = [i for i, (a, b) in enumerate(flights) if a < row["at"] < b]
            if not hit:
                raise ValueError(f"no flight contains frame {row['at']}, flights are {flights}")
            if number(row["gravity"]) <= 0:
                raise ValueError(f"gravity at frame {row['at']} must be positive")
            factors[hit[0]] = row["gravity"]
        return factors

    def solve(self):
        """Alternate turning, feet and travel until nothing moves, then remove the remainder."""
        for self.rounds in range(1, ROUNDS + 1):
            before = [self.now[name] for name in ("roll", "yaw")]
            self.turn()
            self.swing()
            moved = self.travel(0.3 * (self.rounds - 1))
            turned = max(float(abs(self.now[name] - old).max()) for name, old in zip(("roll", "yaw"), before))
            if moved < SETTLED and turned < STEADY:
                break
        else:
            what = f"the pelvis by {100 * moved:.1f} cm" if moved >= SETTLED else f"the turn by {turned:.1f} degrees"
            self.notes.append(f"the solver did not settle: the last of {ROUNDS} rounds still moved {what}. "
                              "Check the report, give the flight more frames, or author it closer to a real jump.")
        self.finish()
        return self

    def turn(self):
        if self.spins:
            joints = self.joints()
            self.now.update(
                retime(self.q, self.now, joints, self.spins, self.footing.stance, self.fps)
            )
        flat = {"foot_" + side: self.q["foot_" + side] for side in "lr"}
        self.pitch = {**flat, **level(self.q, self.now, self.footing, self.fps)}
        self.toes()
        self.frames = self.rig.frames(self.now)

    def toes(self):
        """Pitch of the feet in the air, for the ankles of the moment."""
        for side in "lr":
            name, floor = "foot_" + side, self._under(side)
            if floor is None:
                self.now[name] = self.pitch[name]
                continue
            # An ankle drawn below the floor means a lower floor there, not a foot inside it.
            floor = np.where(self.footing.on[side], -np.inf, np.minimum(floor, self.want_ankles[side][:, 1]))
            height = self.ankles[side][:, 1] - floor + REST * self.scale
            self.now[name] = roll_off(self.pitch[name], self.now["roll"], height, self.scale)

    def joints(self):
        return self.rig.joints(self.now, self.root, self.ankles, self.frames)

    def finish(self):
        """Put the bent-leg body exactly on the solved path, with every ankle within reach."""
        goal, longest = self.mass, (1 - 1e-7) * LEG * self.scale
        inverse = self.link()
        loose = np.zeros((self.n, 1), bool)  # Standing frames where reach beats the path.
        for _ in range(16):
            self.toes()
            error = np.where(loose, 0.0, goal - centre(self.joints()))
            if abs(error).max() < 1e-11:
                break
            step = apply(inverse, error)
            self.root = self.root + step
            for side in "lr":  # Feet in the air travel along, as the link assumes.
                self.ankles[side] = self.ankles[side] + self.follow[side] * step
            for side in "lrlrlr":
                away = self.ankles[side] - self.rig.hips(self.root, self.frames[0])[side]
                size = np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
                extra = away * np.maximum(0.0, 1 - longest / size)
                planted = self.footing.on[side][:, None]
                self.root = self.root + np.where(planted, extra, 0.0)
                self.ankles[side] = np.where(planted, self.ankles[side], self.ankles[side] - extra)
                loose |= planted & (size > longest)
        self.mass = centre(self.joints())

    def swing(self):
        """Carry airborne feet along with the body and blend them into the planted frames."""
        carry = self.frames[0] @ self.want_base.swapaxes(1, 2)
        hips = self.rig.hips(self.root, self.frames[0])
        stiff = (self.fps / (2 * math.pi * FOOT_HZ)) ** 4
        self.follow = {}
        for side in "lr":
            on, at = self.footing.on[side], self.footing.at[side]
            goal = self.root + apply(carry, self.want_ankles[side] - self.want)
            here, second = stencil(self.n, 3, {0: 1.0}), stencil(self.n, 3, SECOND)
            nodes = Nodes(self.n, 3, on, at)
            ones = np.ones((self.n, 3))
            bend = np.zeros((self.n, 3))
            bend[1:-1] = np.diff(goal, 2, axis=0)
            costs = [(here, goal, ones), (second, bend, stiff * ones)]
            away = hips[side] - self.ankles[side]
            size = np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
            away = away / size
            rows = np.zeros((self.n, 3, WIDTH, 3))
            rows[:, 0, 1], rows[:, 1, 1], rows[:, 2, 1, 1] = -away, away, -1.0
            along = np.sum(away * hips[side], axis=1)
            short = np.minimum(0.3 * LEG * self.scale, self._length(side))
            bound = np.stack([STRAIGHT * LEG * self.scale - along, along - short, -self._floor(side)], axis=1)
            price = np.broadcast_to([1e4, 1e2, 1e3], bound.shape)
            self.ankles[side], _ = minimise(nodes, costs, (rows, bound, price))
            unit = Nodes(self.n, 1, on, np.zeros((self.n, 1)))
            one = np.ones((self.n, 1))
            costs = [(stencil(self.n, 1, {0: 1.0}), one, one), (stencil(self.n, 1, SECOND), 0 * one, stiff * one)]
            self.follow[side] = np.clip(minimise(unit, costs)[0], 0.0, 1.0)

    def _length(self, side):
        hips = self.rig.hips(self.want, self.want_base)[side]
        return np.linalg.norm(hips - self.want_ankles[side], axis=1)

    def _under(self, side):
        """Lower ankle height of the contacts before and after each frame, or None without any."""
        on, height = self.footing.on[side], self.footing.at[side][:, 1]
        known, t = np.flatnonzero(on), np.arange(self.n)
        if not len(known):
            return None
        before = known[np.clip(np.searchsorted(known, t, "right") - 1, 0, None)]
        after = known[np.clip(np.searchsorted(known, t), 0, len(known) - 1)]
        return np.minimum(height[before], height[after])

    def _floor(self, side):
        """Lowest ankle height in the air: the lower of the contacts around it, or as authored."""
        under, drawn = self._under(side), self.want_ankles[side][:, 1]
        return drawn if under is None else np.minimum(under, drawn)

    def link(self):
        """Centre of mass now, and how the pelvis moves when it moves."""
        self.mass = centre(self.joints())
        change, h = np.zeros((self.n, 3, 3)), 0.005
        for axis in range(3):
            step = h * np.eye(3)[axis]
            pair = [
                centre(self.rig.joints(
                    self.now, self.root + sign * step,
                    {s: a + sign * self.follow[s] * step for s, a in self.ankles.items()}, self.frames,
                ))
                for sign in (1, -1)
            ]
            change[:, :, axis] = (pair[0] - pair[1]) / (2 * h)
        return np.linalg.inv(change)

    def spans(self):
        out = []
        for (a, b), factor in zip(self.footing.flights, self.gravity):
            k = np.arange(1, b - a)
            drop = np.zeros((len(k), 3))
            drop[:, 1] = 0.5 * factor * G / self.fps**2 * k * (b - a - k)
            out.append((a, b, k / (b - a), drop))
        return out

    def travel(self, hold):
        """One convex step for the centre of mass; the pelvis follows through the link."""
        inverse = self.link()
        nodes = Nodes(self.n, 3, spans=self.spans())
        rows = np.zeros((self.n, 3, WIDTH, 3))
        rows[:, :, 1] = inverse
        target = self.want - self.root + apply(inverse, self.mass)
        ones = np.ones((self.n, 3))
        smooth = (self.fps / (2 * math.pi * BODY_HZ)) ** 6
        # Outside the clip the body is taken to stand still, which avoids a jolt on frame 1.
        ends = np.zeros((self.n, 3))
        ends[[1, -2]] = smooth * self.footing.stance[[1, -2], None]
        costs = [
            (rows, target, self._closeness()[:, None] * ones),
            (stencil(self.n, 3, SECOND), 0 * ones, ends),
            (stencil(self.n, 3, {0: 1.0}), self.mass, hold * ones),
            (stencil(self.n, 3, THIRD), 0 * ones, smooth * ones),
        ]
        path, excess = minimise(nodes, costs, self.limits(inverse))
        step = apply(inverse, path - self.mass)
        self.root = self.root + step
        self.mass, self.excess = path, excess
        return float(abs(step).max())

    def _closeness(self):
        """Weight of the authored pelvis: contact poses first, then keys, then the rest."""
        w = np.where(self.footing.stance, 1.0, 0.25)
        w[self.keys & self.footing.stance] = 4.0
        for a, b in self.footing.flights:
            w[max(0, a - 1) : a + 1] = w[b : b + 2] = 8.0
        return w

    def limits(self, inverse):
        """Rows for push, strength (0, 1), friction (2-9), balance (10-21), reach and height."""
        n, fps, o = self.n, self.fps, self.o
        c, acc = self.mass, np.zeros((self.n, 3))
        acc[1:-1] = np.diff(c, 2, axis=0) * fps**2 / G
        stand = self.footing.stance.copy()
        stand[[0, -1]] = False
        kinds = 2 + 8 + 12 + 2 + 1
        rows = np.zeros((n, kinds, WIDTH, 3))
        bound = np.full((n, kinds), np.inf)
        price = np.zeros((n, kinds))
        difference = np.zeros((n, WIDTH))
        difference[stand, :3] = np.array([1.0, -2.0, 1.0]) * fps**2 / G
        # The ground pushes, never pulls, and only so hard. Forces are in body weights.
        rows[:, 0, :, 1], bound[:, 0] = -difference, o["gravity"]
        rows[:, 1, :, 1], bound[:, 1] = difference, o["max_force"] - o["gravity"]
        price[:, :2] = 30.0
        # Friction: an eight-sided pyramid inside the cone.
        grip = o["friction"] * math.cos(math.pi / 8)
        for k in range(8):
            a = math.pi * k / 4
            rows[:, 2 + k, :, 0] = math.cos(a) * difference
            rows[:, 2 + k, :, 2] = math.sin(a) * difference
            rows[:, 2 + k, :, 1] = -grip * difference
            bound[:, 2 + k] = grip * o["gravity"]
        price[:, 2:10] = 30.0
        floor = self._balance(rows[:, 10:22], bound[:, 10:22], acc, difference)
        price[:, 10:22] = np.where(stand, TIP, 0.0)[:, None]
        # Reach: hips stay within a leg's length of the ankles, planted or not.
        hips = self.rig.hips(self.root, self.frames[0])
        for k, side in enumerate("lr"):
            away = hips[side] - self.ankles[side]
            size = np.linalg.norm(away, axis=1)
            share = 1 - self.follow[side]
            pull = share * apply(inverse.swapaxes(1, 2), away / np.maximum(size, 1e-9)[:, None])
            rows[:, 22 + k, 1] = pull
            bound[:, 22 + k] = STRAIGHT * LEG * self.scale - size + np.sum(pull * c, axis=1)
            # A foot in the air can still catch up by itself, so it only tugs at the pelvis.
            price[:, 22 + k] = np.where(self.footing.on[side], 1e3, np.where(share[:, 0] > 0.2, 5.0, 0.0))
        # The pelvis stays above the floor, or as low as the author put it.
        low = np.minimum(self.want[:, 1], floor + 0.25 * self.scale)
        rows[:, 24, 1] = -inverse[:, 1]
        bound[:, 24] = self.root[:, 1] - low - np.sum(inverse[:, 1] * c, axis=1)
        price[:, 24] = np.where(np.isfinite(floor), 1e2, 0.0)
        bound = np.where(np.isfinite(bound), bound, np.inf)
        return np.where(np.isfinite(rows), rows, 0.0), bound, price

    def _balance(self, rows, bound, acc, difference):
        """Keep the centre of pressure inside the feet, as a moment per body weight.

        force * distance - height * push <= 0 for each side of the outline. The two products are
        linearised: the first rounds keep only the terms in the horizontal path, which is safe far
        from the answer, and later rounds use the full tangent, which converges fast.
        """
        c, gravity = self.mass, self.o["gravity"]
        force = np.maximum(acc[:, 1] + gravity, 0.0)
        normals, reach, floor = self.support()
        height = np.maximum(c[:, 1] - floor, 0.1 * self.scale)
        for k in range(12):
            normal = normals[:, k]
            for axis, part in ((0, 0), (2, 1)):
                rows[:, k, 1, axis] = force * normal[:, part]
                rows[:, k, :, axis] -= (height * normal[:, part])[:, None] * difference
            bound[:, k] = force * reach[:, k]
            if self.rounds > 3:
                past = np.sum(normal * c[:, [0, 2]], axis=1) - reach[:, k]
                push = np.sum(normal * acc[:, [0, 2]], axis=1)
                rows[:, k, :, 1] += past[:, None] * difference
                rows[:, k, 1, 1] -= push
                bound[:, k] += past * (force - gravity) - push * c[:, 1]
        return floor

    def support(self):
        """Outline of the standing feet as twelve half planes, and the height of the floor."""
        k = self.scale
        yaw = np.radians(self.now["yaw"])
        ahead = np.stack([np.cos(yaw), np.sin(yaw)], axis=1)
        across = np.stack([-ahead[:, 1], ahead[:, 0]], axis=1)
        spots, floor = [], np.full(self.n, np.inf)
        for side in "lr":
            at = self.footing.at[side]
            floor = np.fmin(floor, at[:, 1] - REST * k)
            for along in (-0.05, FOOT[0] + 0.04):
                for wide in (-0.045, 0.045):
                    spots.append(at[:, [0, 2]] + k * (along * ahead + wide * across))
        spots = np.stack(spots, axis=1)
        both = self.footing.on["l"] & self.footing.on["r"]
        line = np.where(both[:, None], self.footing.at["l"][:, [0, 2]] - self.footing.at["r"][:, [0, 2]], ahead)
        first = np.arctan2(line[:, 1], line[:, 0])
        angle = first[:, None] + np.arange(12) * math.pi / 6
        normals = np.stack([np.cos(angle), np.sin(angle)], axis=2)
        reach = np.fmax.reduce(np.einsum("tkd,tsd->tks", normals, spots), axis=2)
        return normals, np.where(np.isfinite(reach), reach, 0.0), floor
