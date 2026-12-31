"""Two sequences that touch: marks on the same frame, blades on the same point.

Each meeting names a mark of one actor and a mark of another. Both are put on one film frame. The
second actor is then placed, and steps are lengthened or shortened, so that the two blades cross.
What is left after the dynamics pass, a few centimetres, is taken up by both sword arms.
"""

from __future__ import annotations

import numpy as np
from nb3_beats import find
from nb3_blades import between, blade, clearance, side_of
from nb3_clip import arm_angles, figure, pair
from nb3_mass import FORE, UPPER, Rig, limb
from nb3_motion import integer, number

FIELDS = {"a", "b", "at", "tolerance", "stop", "along", "blades"}
ALONG = (0.72, 0.45)  # Where the blades cross, from hilt to tip: weak part against strong part.
SPAN = ((0.40, 0.88), (0.25, 0.75))
STEP = 0.25  # Metres that one step may be adjusted, for an actor of scale 1.
ROUNDS = 6
CLOSE = 1e-3  # Metres of miss that are not worth another round.
REACH_IN, REACH_OUT = 0.15, 0.2  # Seconds over which an arm adapts before and after a meeting.
BOUNCE = 0.03  # Seconds of its own swing that a stopped blade runs back.
SWING = 600.0  # Degrees per second at which a blade is cutting rather than pushing.
APART = 0.008  # Metres between the centre lines of two touching blades.
LEAD = 0.12  # Half the seconds before a meeting from which the blades keep the sides they will meet on.
GRAZE = 0.005  # Metres that a blade may be inside a body before a note is written.
FADE = 0.1  # Half the seconds over which one meeting hands the blades over to the next.


class Meeting:
    def __init__(self, row, cast, number_):
        if not isinstance(row, dict) or not {"a", "b"} <= set(row) or set(row) - FIELDS:
            raise ValueError(f"a meeting takes {', '.join(sorted(FIELDS))}, got {row!r}")
        self.sides = []
        for key in ("a", "b"):
            actor, _, mark = str(row[key]).partition(".")
            if actor not in cast:
                raise ValueError(f"meeting {number_}: no actor called {actor!r} in {row[key]!r}")
            self.sides.append((actor, mark))
        if self.sides[0][0] == self.sides[1][0]:
            raise ValueError(f"meeting {number_}: {row['a']} and {row['b']} belong to the same actor")
        self.name = f"{row['a']} = {row['b']}"
        self.tolerance = float(number(row.get("tolerance", 0.02)))
        self.at = integer(row["at"]) if "at" in row else None
        self.stop = row.get("stop", "auto")
        self.blades = row.get("blades", True)  # False only puts the two marks on one frame.
        self.along = pair(row["along"], "along", "a point on each blade from hilt to tip") if "along" in row else None
        self.frame, self.moved = None, np.zeros(3)  # Moved: distance that steps were changed by.
        self.wrist = [np.zeros(3), np.zeros(3)]
        self.side, self.guard = 0.0, None  # Which side the first blade came from, and pushes that keep it there.


def meet(cast, rows, actors, last=None):
    """Time and place everyone up to frame `last`, then report how close the blades come."""
    meetings = _in_order([Meeting(row, cast, k + 1) for k, row in enumerate(rows)], cast)
    for m in meetings:
        _same_frame(m, [cast[actor] for actor, _ in m.sides])
    timed = [{"meeting": m.name, "frame": m.frame} for m in meetings if not m.blades]
    meetings = sorted((m for m in meetings if m.blades), key=lambda m: m.frame)
    length = last or max(int(p.times[-1][1][-1]) for p in cast.values())
    _windows(meetings, length + 1, cast[actors[0]["id"]].fps)
    placed = {a["id"] for a in actors if "at" in a.get("start", {})} | {actors[0]["id"]}
    for a in actors:
        if a["id"] not in placed and "heading" not in a.get("start", {}):
            cast[a["id"]].heading = cast[actors[0]["id"]].heading + 180
    for p in cast.values():
        p.length = length
        p.hits = [m.frame for m in meetings if p.actor["id"] in {actor for actor, _ in m.sides}]
        p.touch = [lambda who, q, name=p.actor["id"]: _arms(who, q, name, meetings)]
        p.plan().solve()
    for round_ in range(ROUNDS):
        worst = _adjust(cast, meetings, placed, round_)
        for _ in range(4 if round_ > 1 else 0):  # Arms alone hardly disturb the physics.
            for p in cast.values():
                p.solve(again=False)
            if worst < CLOSE:
                break
            worst = _adjust(cast, meetings, placed, ROUNDS)
        for p in cast.values():
            (p.plan() if round_ < 2 else p).solve()
        if round_ > 1 and max((_miss(cast, m) for m in meetings), default=0.0) < APART + CLOSE:
            break
    for name, p in cast.items():
        if p.report and p.report["conflicts"]:
            raise ValueError(f"{name} cannot take part in a meeting, because physics moves the body in a way that "
                             f"breaks the choreography: {p.report['conflicts'][0]}")
    pairs = sorted({tuple(sorted(actor for actor, _ in m.sides)) for m in meetings})
    between_them = {f"{a} and {b}": clearance(cast[a], cast[b]) for a, b in pairs}
    return {
        "contacts": [_report(cast, m) for m in meetings], "timed": timed, "between": between_them,
        "notes": [text for a, b in pairs for text in _notes(a, b, between_them[f"{a} and {b}"], meetings, cast[a].fps)],
    }


def _notes(a, b, row, meetings, fps):
    """Sentences about what looks wrong between two meetings."""
    for f in row["blades_pass_through_on_frames"]:
        yield f"the blades of {a} and {b} pass through each other on frame {f}. Let one of them step or swing clear"
    for one, two in ((a, b), (b, a)):
        near = row[f"{one}_blade_to_{two}_m"]
        if near["least"] > -GRAZE:
            continue
        hits = [m for m in meetings if {s[0] for s in m.sides} == {a, b} and abs(m.frame - near["frame"]) < 0.4 * fps]
        cure = f'try another "along" for {hits[0].name}' if hits else "the two stand close, so give one of them a step-back"
        yield (f"on frame {near['frame']} the blade of {one} is {-100 * near['least']:.0f} cm inside the {near['part']} "
               f"of {two}: {cure}")


def _in_order(meetings, cast):
    """Meetings in the order they are played, however they are listed.

    Frames are fixed one meeting after the other, so an earlier one must never have to wait for a
    later one. Each actor's own list of moves decides who is earlier.
    """
    spots = [{actor: find(cast[actor].pieces, mark) for actor, mark in m.sides} for m in meetings]
    left, out = list(range(len(meetings))), []

    def before(j, k, actor):
        return actor in spots[j] and spots[j][actor] < spots[k][actor]

    while left:
        ready = [k for k in left if not any(before(j, k, actor) for j in left for actor in spots[k])]
        if not ready:
            j, k = next((j, k) for j in left for k in left if any(before(j, k, a) for a in spots[k])
                        and any(before(k, j, a) for a in spots[j]))
            ways = []
            for actor in spots[j]:
                if actor in spots[k]:
                    names = [dict(meetings[n].sides)[actor].rpartition(".")[0] for n in ((j, k) if before(j, k, actor) else (k, j))]
                    ways.append(f"{actor} plays {names[0]} before {names[1]}")
            raise ValueError(f"{meetings[j].name} and {meetings[k].name} cannot both happen: {', but '.join(ways)}")
        out.append(meetings[ready[0]])
        left.remove(ready[0])
    return out


def _same_frame(meeting, both):
    """The later of the two natural frames, or the requested one."""
    for (_, mark), p in zip(meeting.sides, both):
        find(p.pieces, mark)
    for _ in range(4):
        frame = meeting.at or max(p.frame(mark) for (_, mark), p in zip(meeting.sides, both))
        for (_, mark), p in zip(meeting.sides, both):
            p.fixed[mark] = frame
            p.plan()
        if all(p.frame(mark) == frame for (_, mark), p in zip(meeting.sides, both)):
            meeting.frame = frame
            return
        for (_, mark), p in zip(meeting.sides, both):
            del p.fixed[mark]
    raise ValueError(f"{meeting.name}: the two marks cannot share a frame")


def _windows(meetings, frames, fps):
    """Frames that belong to each meeting, with weights. Those of one pair overlap and add up to 1."""
    pairs = {}
    for m in meetings:
        pairs.setdefault(frozenset(actor for actor, _ in m.sides), []).append(m)
    soft = max(1, round(FADE * fps))
    for row in pairs.values():
        edges = [(max(0.5 * (m.frame + n.frame), n.frame - 2 * LEAD * fps)) for m, n in zip(row, row[1:])]  # noqa: RUF007
        for m, a, b in zip(row, [None, *edges], [*edges, None]):
            first = 0 if a is None else max(0, int(a) - soft)
            stop = frames if b is None else min(frames, int(b) + soft + 1)
            t, m.window = np.arange(first, stop), (first, stop)
            into = np.ones(len(t)) if a is None else np.clip((t - int(a) + soft) / (2 * soft), 0, 1)
            out = np.ones(len(t)) if b is None else np.clip((int(b) + soft - t) / (2 * soft), 0, 1)
            m.weight = into * into * (3 - 2 * into) * out * out * (3 - 2 * out)


def _adjust(cast, meetings, placed, round_):
    """One round of corrections. Returns the largest remaining miss."""
    worst, done = 0.0, {}  # How far each pair has already been brought together in this round.
    for k, m in enumerate(meetings):
        (one, _), (two, _) = m.sides
        p, q = cast[one], cast[two]
        so_far = done.get((one, two), np.zeros(3)) - done.get((two, one), np.zeros(3))
        loose = [name for name in (two, one) if name not in placed][:1]  # Has no place yet, so it can go anywhere.
        if m.along is None:
            m.along = _crossing(p, q, m.frame, bool(loose), so_far)
        gap = blade(q, m.frame, m.along[1]) - blade(p, m.frame, m.along[0])
        if round_ > 1:  # Now that they meet, let the edges touch from the side the cut came from.
            here = m.frame - m.window[0]
            normal, depth, far = side_of(p, q, slice(*m.window), here)
            m.side = m.side or float(np.sign(far[max(0, here - max(1, int(0.05 * p.fps)))]) or 1.0)
            gap = gap - m.side * APART * normal[here]
        worst = max(worst, float(np.linalg.norm(gap)))
        need = gap * [1, 0, 1] - so_far
        if loose:
            who, way = cast[loose[0]], -need if loose[0] == two else need
            who.at = [float(who.at[0] + way[0]), float(who.at[1] + way[2])]
            placed.add(loose[0])
        elif round_ < 2:
            _step(p, q, m, meetings[:k], need, so_far)
            m.moved = m.moved + need
        else:
            need = np.zeros(3)
        done[one, two] = done.get((one, two), np.zeros(3)) + need
        if round_ > 1:
            mine, other = _able(p, m.frame, 0.5 * gap), _able(q, m.frame, -0.5 * gap)
            share = 0.5 if mine == other else float(mine)
            m.wrist[0], m.wrist[1] = m.wrist[0] + share * gap, m.wrist[1] - (1 - share) * gap
            _hold_apart(m, normal, depth, p.fps)
    return worst


def _able(who, frame, push):
    """Whether the sword arm is long enough to move the hilt by `push`."""
    arm = who.joints["wrist_l"][frame] + push - who.joints["shoulder_l"][frame]
    return bool(np.linalg.norm(arm) < 0.998 * (UPPER + FORE) * float(who.actor.get("scale", 1)))


def _hold_apart(m, normal, depth, fps):
    """Push both hilts so that blades that cross stay on one side of each other until they part.

    The crossing of the meeting itself keeps the side the cut came from. Any other crossing in the
    window, such as two guards that touch, keeps the side it is mostly on.
    """
    here = m.frame - m.window[0]
    crossing = ~np.isnan(depth)
    edges = np.flatnonzero(np.diff(np.r_[False, crossing, False].astype(int)))
    reach = max(1, round(0.05 * fps))
    kernel = np.hanning(2 * reach + 3)[1:-1]
    push = np.zeros(len(depth))
    for a, b in zip(edges[::2], edges[1::2]):
        side = m.side if a <= here < b else float(np.sign(np.sum(depth[a:b])) or 1.0)
        lack = np.zeros(len(depth))
        lack[a:b] = np.maximum(0.0, APART - side * depth[a:b])
        lack[here] = 0.0
        wide = np.array([lack[max(0, t - reach) : t + reach + 1].max() for t in range(len(lack))])
        push += side * np.convolve(np.pad(wide, reach, "edge"), kernel / kernel.sum(), "valid")
    calm = np.minimum(abs(np.arange(len(depth)) - here) * 30 / fps, 1)  # Nothing on the frame of the hit itself.
    push = (push * calm * m.weight)[:, None] * normal
    m.guard = push if m.guard is None else m.guard + push


def _crossing(p, q, frame, free, drift):
    """Points on both blades that need the least correction to come together."""
    best = None
    for u in np.linspace(*SPAN[0], 25):
        for v in np.linspace(*SPAN[1], 26):
            gap = blade(q, frame, v) - blade(p, frame, u)
            level = 0.0 if free else 0.6 * float(np.linalg.norm((gap - drift)[[0, 2]]))
            cost = level + 3 * abs(gap[1]) + 5 * ((u - ALONG[0]) ** 2 + (v - ALONG[1]) ** 2)
            if best is None or cost < best[0]:
                best = cost, [float(u), float(v)]
    return best[1]


def _step(p, q, m, earlier, need, so_far):
    """Spread a change of distance over the steps both actors take since they last met.

    `so_far` is what this round has already moved the first actor towards the second, which the
    joints do not show yet.
    """
    chances, count = [], 0
    for (actor, mark), who, sign in ((m.sides[0], p, 1.0), (m.sides[1], q, -1.0)):
        stop, source = find(who.pieces, mark)
        start = max([find(who.pieces, s[1])[0] for e in earlier for s in e.sides if s[0] == actor], default=-1) + 1
        for piece in who.pieces[start : stop + 1]:
            ramp = piece.ramp()
            if piece.name and ramp and (piece is not who.pieces[stop] or ramp[1] <= source):
                chances.append((who, piece, sign, STEP * ramp[2] * float(who.actor.get("scale", 1))))
                count += ramp[2]
    total = sum(c[3] for c in chances)  # Metres, because a taller actor takes longer steps.
    size = float(np.linalg.norm(need + m.moved))
    if size > total:
        line = (q.joints["pelvis"] - p.joints["pelvis"])[m.frame] * [1, 0, 1] - so_far
        way = "closer together" if need @ line > 0 else "further apart"
        raise ValueError(
            f"{m.name} on frame {m.frame}: the actors have to be {size:.2f} m {way}, and the {count} step(s) they take "
            f"before it can add {total:.2f} m. Give one of them {'an advance' if need @ line > 0 else 'a step-back'} "
            "before this meeting")
    for who, piece, sign, room in chances:
        who.nudges[piece.name] = who.nudges.get(piece.name, np.zeros(3)) + sign * need * room / total


def _arms(who, q, name, meetings):
    """Stop the swing of a blocked blade, then bring both hilts to where the blades cross."""
    scale, fps = float(who.actor.get("scale", 1)), who.fps
    mine = [(m, k) for m in meetings for k in (0, 1) if m.sides[k][0] == name and m.frame is not None]
    for m, k in mine:
        if k == 0 and (m.stop is True or m.stop == "auto" and _swing(q, m.frame) * fps > SWING):
            _bounce(who, q, m)
    if not any(np.any(m.wrist[k]) or m.guard is not None for m, k in mine):
        return
    joints = figure(q, scale)
    shift = np.zeros((len(q["root"]), 3))
    for m, k in mine:
        into, out = round(REACH_IN * fps), round(REACH_OUT * fps)
        t = np.arange(len(shift)) - m.frame
        ramp = np.where(t < 0, 1 + t / into, 1 - t / out).clip(0, 1)
        shift += (ramp**3 * (10 - 15 * ramp + 6 * ramp**2))[:, None] * m.wrist[k]
        if m.guard is not None:
            shift[slice(*m.window)] += (0.5 if k else -0.5) * m.guard
    moved = np.flatnonzero(np.any(shift != 0, axis=1))
    root = joints["shoulder_l"][moved]
    target = joints["wrist_l"][moved] + shift[moved]
    away = target - root
    size, longest = np.linalg.norm(away, axis=1, keepdims=True), (UPPER + FORE) * scale * 0.9995
    target = root + away * np.minimum(1.0, longest / size)
    pole = joints["elbow_l"][moved] - 0.5 * (root + joints["wrist_l"][moved])
    pole = np.where(np.linalg.norm(pole, axis=1, keepdims=True) > 1e-3, pole, [0.0, -1.0, 0.0])
    joints["elbow_l"], joints["wrist_l"] = joints["elbow_l"].copy(), joints["wrist_l"].copy()
    joints["elbow_l"][moved], joints["wrist_l"][moved] = limb(root, target, UPPER * scale, FORE * scale, pole)
    base = Rig(q, scale).frames(q)[0]
    fresh = arm_angles(joints, base, "l")
    q["arm_l"] = np.where(np.any(shift != 0, axis=1)[:, None], q["arm_l"] + _near(fresh - q["arm_l"]), q["arm_l"])


def _near(change):
    return (change + 180.0) % 360.0 - 180.0


def _swing(q, frame):
    return abs(float(q["blade"][frame] - q["blade"][frame - 1]))


def _bounce(who, q, m):
    """After a blocked cut the blade runs back a little way, then goes to guard instead of through."""
    k, _ = find(who.pieces, m.sides[0][1])
    f, end = m.frame, int(who.times[k][1][-1])
    back = BOUNCE * who.fps
    if end - f < 8 * back:
        return
    t = np.arange(end - f + 1)
    u = np.minimum(t / (3 * back), 1.0)
    behind = f - back * u * u * (3 - 2 * u)
    give = 1.2 * t * np.exp(-40 * t / who.fps)  # The arm is heavier than the blade and gives way for a moment.
    ease = np.clip((t - 2 * back) / (end - f - 2 * back), 0, 1)
    ease = ease**3 * (10 - 15 * ease + 6 * ease**2)
    for name in ("arm_l", "blade", "blade_depth"):
        path, when = q[name].copy(), behind + (give if name == "arm_l" else 0)
        low = np.clip(np.floor(when).astype(int), 0, len(path) - 2)
        part = (when - low).reshape((-1,) + (1,) * (path.ndim - 1))
        swing = path[low] * (1 - part) + path[low + 1] * part
        q[name] = path
        q[name][f : end + 1] = swing + ease.reshape(part.shape) * (path[end] - swing)
    for name in ("lean", "twist", "nod"):  # The trunk follows the cut only half as far.
        q[name] = q[name].copy()
        q[name][f : end + 1] -= 0.55 * (1 - ease) * (q[name][f : end + 1] - q[name][f])


def _miss(cast, m):
    p, q = (cast[actor] for actor, _ in m.sides)
    return float(np.linalg.norm(between(*(x[None] for x in (*blade(p, m.frame), *blade(q, m.frame))))[0]))


def _report(cast, m):
    p, q = (cast[actor] for actor, _ in m.sides)
    f = m.frame
    gap, u, v = (x[0] for x in between(*(x[None] for x in (*blade(p, f), *blade(q, f)))))
    frames = [who.frame(mark) for (_, mark), who in zip(m.sides, (p, q))]
    raw = [end[None] for who in (p, q) for end in blade(who, f, joints=figure(who.raw, float(who.actor.get("scale", 1))))]
    row = {
        "meeting": m.name, "frame": f, "frames": frames,
        "miss_before_physics_m": round(float(np.linalg.norm(between(*raw)[0])), 5),
        "miss_m": round(float(np.linalg.norm(gap)), 5),
        "tolerance_m": m.tolerance, "along_blades": [round(float(u), 2), round(float(v), 2)],
        "point": [round(float(x), 3) for x in blade(p, f, u)],
        "steps_changed_m": round(float(np.linalg.norm(m.moved)), 3),
        "arm_moved_m": [round(float(np.linalg.norm(w)), 3) for w in m.wrist],
        "held_apart_m": 0.0 if m.guard is None else round(0.5 * float(np.linalg.norm(m.guard, axis=1).max()), 3),
    }
    if row["miss_m"] > m.tolerance or frames != [f] * 2:
        raise ValueError(f"{m.name} on frame {f}: the blades pass {100 * row['miss_m']:.1f} cm apart, more than "
                         f"{100 * m.tolerance:.1f} cm. Bring the actors closer, or pick marks where both blades are out in front")
    return row
