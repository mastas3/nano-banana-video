"""One move: a short body clip in its own frame, starting at the origin and facing +X.

    move = Move(json_document, "slash")
    motion = move.motion([0, 0.5, 1])      # Channels as arrays, legs as ankles, arms as angles.
    other = move.flip()                    # The same move, mirrored.

The file format, and what mirroring means for a sword, are in references/moves.md.
"""

from __future__ import annotations

import copy
import math

import numpy as np
from nb3_body import DEFAULT, OPTIONAL, controls
from nb3_footing import infer, resting_place, speeds
from nb3_mass import Rig, angles, apply, centre, direction, stack
from nb3_motion import integer, number

BLADE = 1.055  # Metres from the left wrist to the tip at unit scale.
PLACES = ("root", "ankle_l", "ankle_r")
PLAIN = ("roll", "lean", "twist", "nod", "foot_l", "foot_r", "blade", "blade_depth")
ARMS = ("arm_l", "arm_r")
CHANNELS = (*PLACES, "yaw", *PLAIN, *ARMS)  # Every move has all of these, and nothing else.
FIELDS = {
    "name", "about", "fps", "frames", "keys", "contacts", "marks", "entry", "exit",
    "core", "cycle", "travel", "mirror", "answers", "link", "dynamics",
}
OTHER = {"l": "r", "r": "l"}


def pair(value, field, what="[x, z]"):
    """Two finite numbers from a file, or an error that names the field."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field} takes {what}, got {value!r}")
    return [number(v) for v in value]


class Spline:
    """`nb3_motion.curve` with ease "smooth", for all numbers of a channel and many times at once."""

    def __init__(self, rows):
        self.times = np.array([f for f, _ in rows], float)
        self.values = np.array([v for _, v in rows])
        self.slopes = np.zeros_like(self.values)
        if len(rows) > 2:
            pace = np.diff(self.values, axis=0) / np.diff(self.times)[:, None]
            a, b = pace[:-1], pace[1:]
            same = a * b > 0
            self.slopes[1:-1] = np.where(same, 2 * a * b / np.where(same, a + b, 1.0), 0.0)

    def __call__(self, t):
        t = np.clip(t, self.times[0], self.times[-1])
        if len(self.times) == 1:
            return np.repeat(self.values, len(t), axis=0)
        k = np.clip(np.searchsorted(self.times, t, "right") - 1, 0, len(self.times) - 2)
        h = (self.times[k + 1] - self.times[k])[:, None]
        u, a, b = (t - self.times[k])[:, None] / h, self.values[k], self.values[k + 1]
        bend = h * u * (1 - u) * ((1 - u) * self.slopes[k] - u * self.slopes[k + 1])
        return a + (b - a) * u * u * (3 - 2 * u) + bend


class Move:
    """A checked clip that can be sampled at any time, mirrored and resized."""

    def __init__(self, data, name=None):
        if not isinstance(data, dict):
            raise ValueError("a move must be a JSON object")
        self.name = data.get("name", name)
        if not isinstance(self.name, str) or not self.name or set(self.name) & set(". #"):
            raise ValueError(f"a move needs a name without dots, spaces or #, got {self.name!r}")
        try:
            self._read(data)
        except (KeyError, TypeError) as err:
            raise ValueError(f"move {self.name}: missing or malformed {err}") from err
        except ValueError as err:
            raise ValueError(f"move {self.name}: {err}") from err

    def _read(self, data):
        if set(data) - FIELDS:
            raise ValueError(f"unknown fields {sorted(set(data) - FIELDS)}")
        self.fps, self.frames = integer(data.get("fps", 60), 1), integer(data["frames"], 2)
        self.cycle = data.get("cycle", False)
        self.travel = np.zeros(3)
        if type(self.cycle) is not bool or ("travel" in data) != self.cycle:
            raise ValueError("a move with cycle true needs travel [x, z] per cycle, and only that one")
        if self.cycle:
            self.travel[[0, 2]] = pair(data["travel"], "travel")
        self.last = self.frames if self.cycle else self.frames - 1
        self.swap = data.get("mirror", "arms") == "arms"
        if data.get("mirror", "arms") not in ("arms", "sword"):
            raise ValueError('mirror must be "arms" or "sword"')
        self.about = data.get("about", "")
        self.entry, self.exit = (data.get(k, "any") for k in ("entry", "exit"))
        self.answers, self.link = data.get("answers"), data.get("link", False)
        self.weighs = data.get("dynamics", True)  # False for a move that means to break physics.
        if type(self.link) is not bool or type(self.weighs) is not bool:
            raise ValueError("link and dynamics must be true or false")
        self.marks = {k: integer(v) for k, v in data.get("marks", {}).items()}
        core = pair(data.get("core", [0, self.last]), "core", "two frames")
        self.core = (integer(core[0]), integer(core[1]))
        if not self.core[0] <= self.core[1] <= self.last:
            raise ValueError(f"core {core} must be two frames in order within 0-{self.last}")
        for mark, f in self.marks.items():
            if not (0 if self.cycle else self.core[0]) <= f <= self.core[1]:
                raise ValueError(f"mark {mark} on frame {f} is outside the core {list(self.core)}")
        self.flipped, self.scale = False, 1.0
        self.keys = self._uniform(data["keys"])
        self.curves = self._curves()
        start = self.motion([0.0])
        away = max(abs(start["root"][0, 0]), abs(start["root"][0, 2]))
        if away > 0.01 or abs(start["yaw"][0]) > 0.5:
            raise ValueError("a move starts at root x = z = 0 with yaw 0. Use extract to normalise it")
        self.rows = self._contacts(data.get("contacts"))

    def _uniform(self, keys):
        """Keys per channel as (frame, values), with legs as ankle targets and arms as angles."""
        samples = controls(keys, self.frames)
        q = stack(samples)
        out = {}
        for name in CHANNELS:
            rows = [(k["f"], np.atleast_1d(np.asarray(k[name], float))) for k in keys if name in k]
            default = DEFAULT.get(name)
            out[name] = rows or [(0, np.atleast_1d(np.asarray(default or 0.0, float)))]
        dense = {}
        rig = Rig(q, 1.0)
        ankles = rig.authored_ankles()
        for side in "lr":
            if "ankle_" + side not in q:
                dense["ankle_" + side] = ankles[side]
        if any("wrist_" + side in q for side in "lr"):
            joints, base = rig.joints(q, q["root"], ankles), rig.frames(q)[0]
            for side in "lr":
                if "wrist_" + side in q:
                    dense["arm_" + side] = arm_angles(joints, base, side)
        for name, path in dense.items():
            out[name] = list(enumerate(path))
        return out

    def _curves(self):
        """One spline per channel. A cycle sees its neighbours, so it has no seam."""
        out = {}
        for name, rows in self.keys.items():
            if self.cycle:
                shift = self.travel if name in PLACES else 0.0
                rows = [(f + k * self.last, v + k * shift) for k in (-1, 0, 1) for f, v in rows]
            out[name] = Spline(rows)
        return out

    def motion(self, times):
        """Channels at clip times in source frames, as arrays. A cycle accepts any time."""
        times = np.asarray(times, float)
        turns = np.floor(times / self.last) if self.cycle else np.zeros(len(times))
        local, out = times - turns * self.last, {}
        for name, spline in self.curves.items():
            value = spline(local)
            if name in PLACES:
                value = self.scale * (value + turns[:, None] * self.travel)
            out[name] = value if value.shape[1] > 1 else value[:, 0]
        return mirror(out, self.swap) if self.flipped else out

    def _contacts(self, rows):
        path = {s: self.motion(np.arange(self.frames))["ankle_" + s] for s in "lr"}
        if rows is None:
            if self.cycle:
                raise ValueError("a cycle needs its contacts written out")
            q = self.motion(np.arange(self.frames))
            joints = Rig(q, 1.0).joints(q, q["root"], path)
            hips = {s: joints["hip_" + s] for s in "lr"}
            return infer(path, hips, centre(joints), self.fps, 1.0, 1.0, 0.0).rows()
        out = []
        for row in rows:
            if not isinstance(row, dict) or set(row) - {"at"} != {"foot", "from", "to"} or row["foot"] not in ("l", "r"):
                raise ValueError(f"a contact takes foot (l or r), from, to and optionally at, got {row!r}")
            a, b = integer(row["from"]), integer(row["to"])
            if not a <= b or b >= (2 * self.last if self.cycle else self.frames) or (self.cycle and b - a >= self.last):
                raise ValueError(f"contact of foot {row['foot']} on frames {a}-{b} does not fit the clip")
            at = row.get("at")
            if at is None:
                here = self.motion(np.arange(a, b + 1))["ankle_" + row["foot"]]
                at = resting_place(here, speeds(here, self.fps), 0, b - a)
            elif not isinstance(at, list) or len(at) != 3:
                raise ValueError(f"contact at takes the ankle as [x, y, z], got {at!r}")
            out.append({"foot": row["foot"], "from": a, "to": b, "at": [float(v) for v in at]})
        return out

    def steps(self, start, stop):
        """Contacts between two clip times as (foot, first, last, ankle), in order of time.

        A foot that never lifts in a cycle is one long contact. Rounds are joined before the ends
        are cut off, because a time between the last frame of one round and the first of the next
        belongs to neither of them.
        """
        turns = range(math.floor(start / self.last) - 2, math.ceil(stop / self.last) + 2) if self.cycle else [0]
        spare, out = 1.0 if self.cycle else 0.0, []
        for k in turns:
            for row in self.rows:
                a, b = row["from"] + k * self.last, row["to"] + k * self.last
                if b < start - spare or a > stop + spare:
                    continue
                at = self.scale * (np.asarray(row["at"]) + k * self.travel)
                foot = row["foot"]
                if self.flipped:
                    foot, at = OTHER[foot], at * [1, 1, -1]
                out.append((foot, a, b, at))
        out.sort(key=lambda row: (row[0], row[1]))
        joined = []
        for foot, a, b, at in out:
            if joined and joined[-1][0] == foot and a <= joined[-1][2] + 1 and np.allclose(at, joined[-1][3]):
                a = joined.pop()[1]
            joined.append((foot, a, b, at))
        joined = [row for row in joined if row[2] >= start and row[1] <= stop]
        return sorted(joined, key=lambda row: (row[1], row[0]))

    def flip(self):
        """The mirrored move."""
        out = copy.copy(self)
        out.flipped = not self.flipped
        out.entry, out.exit = (_other_side(tag) for tag in (self.entry, self.exit))
        return out

    def sized(self, scale):
        out = copy.copy(self)
        out.scale = float(scale)
        return out

    @property
    def label(self):
        return self.name + (" (mirrored)" if self.flipped else "")


def _other_side(tag):
    return tag[:-1] + OTHER[tag[-1]] if tag[-2:] in ("-l", "-r") else tag


def mirror(q, swap=True):
    """Reflect channels in the move's own X-Y plane, so left becomes right.

    Rotation about the lateral axis (roll, lean, nod, foot pitch, limb elevation, blade pitch)
    looks the same in the mirror. Rotation about the vertical (yaw, twist), lateral angles and
    lateral positions change sign. Legs always change sides. With swap=True arms do too. With
    swap=False each arm keeps its job and mirrors about its own shoulder, so the sword, which
    the rig ties to the left hand, still makes the cut.
    """
    out = dict(q)
    for name in ("yaw", "twist", "blade_depth"):
        out[name] = -q[name]
    out["root"] = q["root"] * [1, 1, -1]
    for side, other in OTHER.items():
        out["ankle_" + side] = q["ankle_" + other] * [1, 1, -1]
        out["foot_" + side] = q["foot_" + other]
        out["arm_" + side] = q["arm_" + (other if swap else side)] * [1, 1, -1, -1]
    return out


def arm_angles(joints, base, side):
    """The four arm angles that reproduce solved elbow and wrist positions."""
    inverse, s = np.swapaxes(base, 1, 2), "_" + side
    upper = angles(apply(inverse, joints["elbow" + s] - joints["shoulder" + s]))
    lower = angles(apply(inverse, joints["wrist" + s] - joints["elbow" + s]))
    rows = [np.degrees(np.unwrap(np.radians(v))) for v in (upper[0], lower[0])]
    rows[1] += 360 * np.round((rows[0][0] - rows[1][0]) / 360)
    return np.stack([*rows, upper[1], lower[1]], axis=1)


def figure(q, scale=1.0):
    """World joints of a clip, with the blade tip, for all frames at once."""
    rig = Rig(q, scale)
    frames = rig.frames(q)
    joints = rig.joints(q, q["root"], {s: q["ankle_" + s] for s in "lr"}, frames)
    joints["sword"] = joints["wrist_l"] + BLADE * scale * apply(frames[0], direction(q["blade"], q["blade_depth"]))
    return joints


def slim(path, tolerance):
    """Fewest frames, chosen greedily, whose smooth curve stays within `tolerance` of `path`."""
    path = np.asarray(path, float)
    path = path[:, None] if path.ndim == 1 else path
    if np.ptp(path, axis=0).max() <= tolerance:
        return [0]
    keep, every = [0, len(path) - 1], np.arange(len(path))
    while True:
        error = abs(Spline([(f, path[f]) for f in keep])(every) - path).max(axis=1)
        if error.max() <= tolerance:
            return keep
        keep = sorted({*keep, int(np.argmax(error))})


def body_keys(q, tolerance=None):
    """Channel arrays as ordinary body keys: one per frame, or as few as `tolerance` allows.

    `tolerance` is in metres for places and in degrees * 200 for angles (1 mm goes with 0.2).
    """
    n = len(q["root"])
    rows = {}
    for name, path in q.items():
        place = name in PLACES or name in OPTIONAL
        if tolerance is None:
            frames = range(n) if n == 1 or np.ptp(np.asarray(path), axis=0).max() > 0 else [0]
        else:
            frames = slim(path, tolerance if place else 200 * tolerance)
        digits = 10 if tolerance is None else (5 if place else 3)
        for f in frames:
            value = path[f]
            rows.setdefault(f, {"f": f})[name] = (
                [round(float(v), digits) for v in value] if np.ndim(value) else round(float(value), digits)
            )
    return [rows[f] for f in sorted(rows)]
