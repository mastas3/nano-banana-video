"""Plan a list of moves: which clips play, from which frame to which, where and facing where.

The result is a list of `Piece` with world transforms and footprints. Timing to whole film frames
is in nb3_beats, drawing out the samples in nb3_weave.
"""

from __future__ import annotations

import math

import numpy as np
from nb3_joins import CLEAN, NoPath, best, entries, exits
from nb3_mass import turn
from nb3_motion import integer, number
from nb3_piece import Piece, follow

FIELDS = {"move", "id", "speed", "mirror", "to", "travel", "heading", "repeat", "frames", "seconds", "at"}
BEND = 25.0  # Degrees a body turns within one step without a turning move.
STRETCH = (0.55, 1.2)  # How much a gait may shorten or lengthen its stride.
LUNGE = 0.45  # Metres that each step of any other move may be moved.
BRIEF = 0.15  # Seconds that a cycle lasts at least, so that two blends do not pile up.


def unroll(library, items):
    """Checked entries, one per piece, each with a unique "name": slash, slash#2, slash#3."""
    if not isinstance(items, list) or not items:
        raise ValueError("a sequence needs a list of moves")
    out, names = [], {}
    for item in items:
        item = _check(item)
        cycle = library.find(item["move"])[0].cycle
        copies = 1 if cycle else item.pop("repeat", 1)
        if not cycle and {"frames", "seconds"} & set(item):
            raise ValueError(f"{item['id']}: only a cycle has a length to choose. Use speed, or at with a mark")
        for k in range(copies):
            one = dict(item)
            if k:
                one.pop("at", None)
            if k + 1 < copies:
                one.pop("to", None)
                one.pop("travel", None)
            out.append(named(one, names))
    return out


def named(item, names):
    n = names[item["id"]] = names.get(item["id"], 0) + 1
    item["name"] = item["id"] if n == 1 else f"{item['id']}#{n}"
    return item


def _check(item):
    if isinstance(item, str):
        item = {"move": item}
    if not isinstance(item, dict) or "move" not in item or set(item) - FIELDS:
        raise ValueError(f"a sequence entry takes move and {', '.join(sorted(FIELDS - {'move'}))}, got {item!r}")
    item = {"id": item["move"], **item}
    if not isinstance(item["id"], str) or not item["id"] or set(item["id"]) & set(". #"):
        raise ValueError(f"an entry id needs letters without dots, spaces or #, got {item['id']!r}")
    if number(item.get("speed", 1)) <= 0:
        raise ValueError(f"{item['id']}: speed must be positive")
    if item.get("mirror", False) not in (True, False, "auto"):
        raise ValueError(f'{item["id"]}: mirror must be true, false or "auto"')
    if len({"to", "travel"} & set(item)) > 1 or len({"repeat", "frames", "seconds"} & set(item)) > 1:
        raise ValueError(f"{item['id']}: use one of to and travel, and one of repeat, frames and seconds")
    if "to" in item and (not isinstance(item["to"], list) or len(item["to"]) != 2):
        raise ValueError(f"{item['id']}: to is a world position [x, z]")
    if not isinstance(item.get("at", {}), dict):
        raise ValueError(f'{item["id"]}: at maps marks to frames, for example {{"hit": 120}}')
    integer(item.get("repeat", 1), 1)
    return item


class Plan:
    """Pieces for one actor. `items` come from `unroll`, `nudges` move named entries by metres."""

    def __init__(self, library, items, fps, scale=1.0, at=(0, 0), heading=0.0, nudges=None):
        self.library, self.fps, self.scale = library, integer(fps, 1), float(number(scale))
        self.at = np.array([number(at[0]), 0.0, number(at[1])])
        self.facing, self.nudges = float(number(heading)), nudges or {}
        self.pieces = []
        for item in items:
            self.add(item)
        last = self.pieces[-1]
        self.close(last, last.enter if last.move.cycle else last.move.last, [])

    def options(self, item):
        out = []
        for move in self.library.find(item["move"]):
            move = move.sized(self.scale)
            mirror = item.get("mirror", False)
            out += [move] if mirror is False else [move.flip()] if mirror is True else [move, move.flip()]
        return out

    def rate(self, move, item):
        return float(item.get("speed", 1)) * move.fps / self.fps

    def add(self, item):
        moves = self.options(item)
        if self.pieces:
            self.extend(moves, item, item["name"])
        else:
            facing = float(item.get("heading", self.facing))
            self.pieces.append(
                Piece(moves[0], self.rate(moves[0], item), item["name"], item, heading=facing, spot=self.at)
            )
            if abs(self.missing(self.pieces[0], item)) > 1e-6:
                self.pieces[0].bend = self.missing(self.pieces[0], item)
        if "to" in item or "travel" in item:
            self.pieces[-1].goal = self.goal(item)

    def goal(self, item):
        """World x, z that an entry asks for. `travel` counts from the end of the entry before."""
        piece = self.pieces[-1]
        if "to" in item:
            return np.array([number(item["to"][0]), 0.0, number(item["to"][1])])
        earlier = [p for p in self.pieces[:-1] if p.name or p.turning()]
        origin = earlier[-1].end()[0] if earlier else piece.spot
        way = turn(np.array([piece.heading + piece.bend]), True)[0][:, 0]
        return origin + number(item["travel"]) * way

    def leaving(self, piece):
        """Source times at which a piece may end."""
        move, item = piece.move, piece.item
        if move.cycle and ("frames" in item or "seconds" in item):
            frames = item["frames"] if "frames" in item else round(number(item["seconds"]) * self.fps)
            return np.array([piece.enter + integer(frames, 1) * piece.rate])
        times = exits(move).astype(float)
        return times if move.cycle else times[times >= piece.enter]

    def chain(self, piece, moves, item):
        """Cheapest [(move, rate, join)] from a piece to one of several moves, with links between.

        An entry that says nothing about mirroring is mirrored only when it cannot be joined
        otherwise, as when a mirrored leap has to land.
        """
        try:
            return self._chain(piece, moves, item)
        except ValueError:
            if not item or "mirror" in item:
                raise
            try:
                return self._chain(piece, [m.flip() for m in moves], item)
            except ValueError:
                pass
            raise

    def _chain(self, piece, moves, item):
        last = self.look(piece.move, self.leaving(piece), piece.rate)
        rates = [self.rate(m, item) for m in moves]
        firsts = [self.look(m, entries(m), r) for m, r in zip(moves, rates)]
        joins = [best(last, f) for f in firsts]
        k = min(range(len(moves)), key=lambda n: joins[n].cost)
        if joins[k].cost <= CLEAN:
            return [(moves[k], rates[k], joins[k])]
        found = []
        for n, move in enumerate(moves):
            for speed in self._paces(piece, move, rates[n]):  # A slow walk needs a slow first step.
                try:
                    found.append((n, speed, self.library.path(last, firsts[n], speed)))
                    break
                except NoPath as err:
                    advice = err.advice
        if not found:
            raise ValueError(f"{piece.move.label} cannot run into {moves[k].label}: the join costs "
                             f"{joins[k].cost:.2f}, clean is {CLEAN:.2f}, and {advice}.")
        n, speed, route = min(found, key=lambda row: (len(row[2]), row[0]))
        out = []
        for name, mirrored in route:
            move = self.library.moves[name].sized(self.scale)
            move, rate = move.flip() if mirrored else move, speed * move.fps / self.fps
            join = best(last, self.look(move, entries(move), rate))
            out.append((move, rate, join))
            last = self.look(move, exits(move), rate)
        return [*out, (moves[n], rates[n], best(last, firsts[n]))]

    def look(self, move, times, rate):
        """What a join compares, at the playback speed that `rate` means at this film's fps."""
        return self.library.look(move, times, round(rate * self.fps / move.fps, 6))

    def _paces(self, piece, move, rate):
        """Speeds to try for inserted moves: that of the gait they lead into or out of, then normal."""
        gaits = [(move, rate), (piece.move, piece.rate)]
        found = [round(r * self.fps / m.fps, 6) for m, r in gaits if m.cycle and np.any(m.travel)]
        return list(dict.fromkeys([*found, 1.0]))

    def extend(self, moves, item, name):
        """Append a move, with links and a turn before it when they are needed."""
        base = list(self.pieces)
        self.append(self.chain(base[-1], moves, item), item, name)
        missing = self.missing(self.pieces[-1], item)
        if abs(missing) > self.bends(self.pieces[-1]):
            self.pieces = base
            spins = self.spins(base[-1], missing)
            chain = self.chain(base[-1], [move for move, _ in spins], {})
            self.append(chain, {}, "")
            self.pieces[-1].bend = missing - next(angle for move, angle in spins if move is chain[-1][0])
            self.append(self.chain(self.pieces[-1], moves, item), item, name)
            missing = self.missing(self.pieces[-1], item)
            if abs(missing) > self.bends(self.pieces[-1]) + 10:
                raise ValueError(f"{name} still faces {missing:.0f} degrees away from its target after a turn. "
                                 "Move the target further away, or give a heading")
        self.pieces[-1].bend = missing

    def missing(self, piece, item):
        """Degrees between where a piece faces and where its item wants it to face."""
        if "heading" in item:
            wanted = number(item["heading"])
        elif "to" in item and piece.move.cycle and np.any(piece.move.travel):
            away = np.array([number(item["to"][0]), 0.0, number(item["to"][1])]) - piece.spot
            if np.linalg.norm(away) < 0.05:
                return 0.0
            wanted = math.degrees(math.atan2(away[2], away[0]))
        else:
            return 0.0
        piece.leave = piece.enter + piece.move.last if piece.move.cycle else piece.move.last
        return (wanted - piece.heading - piece.turning() + 180.0) % 360.0 - 180.0

    def bends(self, piece):
        """Degrees a piece can turn on top of its own, given the steps it takes."""
        if piece.turning():
            return 155.0
        ramp = piece.ramp()
        return 5.0 if ramp is None else BEND * min(ramp[2], 3)

    def spins(self, piece, degrees):
        """Turning moves that turn the right way, with the angle each of them turns by itself."""
        out = []
        for move in self.library.moves.values():
            whole = float(np.diff(move.motion([0, move.last])["yaw"])[0]) if move.link and not move.cycle else 0.0
            sized = move.sized(self.scale)
            out += [(m, a) for m, a in ((sized, whole), (sized.flip(), -whole)) if abs(a) > 45 and a * degrees > 0]
        if not out:
            raise ValueError(f"{piece.move.label} would have to turn {degrees:.0f} degrees before the next move, "
                             'and the library has no turning move with "link": true')
        return out

    def append(self, chain, item, name):
        """Settle the last piece against a chain, then add the chain. Only its last piece stays open."""
        first, links = self.pieces[-1], chain[:-1]
        spill = self.close(first, chain[0][2].leave, links)
        for _ in range(3):
            before, added = first, []
            for k, (move, rate, join) in enumerate(chain):
                open_end = k == len(chain) - 1
                piece = Piece(move, rate, name if open_end else "", item if open_end else {}, join, join.enter)
                follow(piece, before)
                if not open_end:
                    self.close(piece, chain[k + 1][2].leave, [], spill * self.share(links, k))
                added.append(piece)
                before = piece
            if first.goal is None:
                break
            miss = first.goal - added[-1].spot
            if self.nudges.get(first.name) is not None:
                miss = miss + self.nudges[first.name]
            if np.linalg.norm(miss) < 1e-4:
                break
            first.push = first.push + miss
            first.settle(first.leave)
        self.pieces += added

    def share(self, links, k=None):
        """Steps taken by the links after a piece, or the share of link number k in them."""
        steps = []
        for n, (move, rate, join) in enumerate(links):
            stop = links[n + 1][2].leave if n + 1 < len(links) else move.last
            ramp = Piece(move, rate, enter=join.enter, leave=max(stop, join.enter + 1)).ramp()
            steps.append(ramp[2] if ramp else 0)
        return sum(steps) if k is None else steps[k] / max(1, sum(steps))

    def close(self, piece, leave, links, push=None):
        """Choose the exit time of a piece. Returns travel that the links after it have to add."""
        move, goal, nothing = piece.move, piece.goal, np.zeros(3)
        nudge = self.nudges.get(piece.name) if piece.name else None
        piece.push = push
        piece.settle(self.turns(piece, leave, links) if move.cycle else leave)
        if goal is None and nudge is None:
            return nothing
        miss = nothing if nudge is None else np.asarray(nudge, float)
        if goal is not None:
            miss = miss + goal - piece.end()[0] - self.carried(piece, links)
        ramp, size = piece.ramp(), float(np.linalg.norm(miss))
        gait = move.cycle and np.any(move.travel)
        if ramp is None and size > 0.02 and not gait:
            raise ValueError(f"{piece.name} would have to move {size:.2f} m, but {move.label} never "
                             "lifts a foot. Put a walk or a step before it")
        room = LUNGE * ramp[2] * self.scale if ramp else size
        if gait:
            natural = piece.end()[0] - piece.spot
            longer = miss @ natural > 0
            room = np.linalg.norm(natural) * (STRETCH[1] - 1 if longer else 1 - STRETCH[0]) if ramp else 0.0
        spare = LUNGE * self.share(links) * self.scale if goal is not None else 0.0
        if size > room + spare:
            beyond = gait and miss @ natural < 0
            raise ValueError(f"{piece.name} would end {size:.2f} m {'beyond' if beyond else 'away from'} its target, "
                             f"counting the moves inserted around it, and their steps can make up {room + spare:.2f} m. "
                             + ("Move the target further away, or use a walk or single steps" if beyond
                                else "Move the target, or put a walk or a step before it"))
        piece.push = miss * min(1.0, room / max(size, 1e-9))
        piece.settle(piece.leave)
        return miss - piece.push

    def carried(self, piece, links):
        """Travel of the links that follow, in world axes."""
        total, yaw = np.zeros(3), piece.end()[1]
        for k, (move, _, join) in enumerate(links):
            stop = move.last if k + 1 == len(links) else links[k + 1][2].leave
            if move.cycle:
                stop = join.enter + (stop - join.enter) % move.last
            q = move.motion([join.enter, stop])
            way = turn(np.array([yaw - q["yaw"][0]]), True)[0]
            total += way @ ((q["root"][1] - q["root"][0]) * [1, 0, 1])
            yaw += q["yaw"][1] - q["yaw"][0]
        return total

    def turns(self, piece, phase, links):
        """Exit time of a cycle: the right phase, after the requested repeats, time or distance."""
        move, item, last = piece.move, piece.item, piece.move.last
        if "frames" in item or "seconds" in item:
            return float(self.leaving(piece)[0])
        first = piece.enter + (phase - piece.enter) % last
        goal, least = piece.goal, piece.enter + BRIEF * self.fps * piece.rate
        stride = float(np.linalg.norm(move.travel)) * move.scale
        if goal is None or stride == 0:
            wish = piece.enter + (item.get("repeat", 1) if piece.name else 0) * last
            k = max(0, round((wish - first) / last))
            return first + k * last if first + k * last >= least else first + last
        whole = self.whole(piece)
        far = float((goal - piece.spot - self.carried(piece, links)) @ whole / np.linalg.norm(whole))
        choices = [t for t in (first + k * last for k in range(int(max(far, 0) / stride) + 3)) if t >= least]
        ratios = [max(0.05, far / ((t - piece.enter) / last * stride)) for t in choices]
        # Long strides soon run out of leg, so they count three times as much as short ones.
        return min(zip(choices, ratios), key=lambda c: max(3 * (c[1] - 1), 1 / c[1] - 1))[0]

    def whole(self, piece):
        """Travel of one plain cycle, with the piece traced that far."""
        push, piece.push = piece.push, None
        piece.leave = piece.enter + piece.move.last
        piece.trace()
        piece.push = push
        return piece.root[-1] - piece.root[0]
