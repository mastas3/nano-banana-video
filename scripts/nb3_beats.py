"""Whole film frames for a planned sequence, with chosen marks on exact frames.

Every piece is a row of knots: its entry, its marks, its exit. Between two fixed marks an idle
move takes up the slack first, then the moves run slower or faster, all by the same factor.
"""

from __future__ import annotations

import math

import numpy as np

PACE = 1.3  # The most that other moves are slowed down or sped up to meet a mark.
IDLE = 0.15  # Seconds that an idle move keeps when time is short.


class TooEarly(ValueError):
    """A mark comes so soon that the actor has to wait somewhere. `piece` is the one to wait before."""

    def __init__(self, piece, text):
        self.piece = piece
        super().__init__(text)


def still(piece):
    """An idle move whose length nobody asked for."""
    return piece.move.cycle and not np.any(piece.move.travel) and not {"frames", "seconds"} & set(piece.item)


def locked(piece):
    return piece.move.cycle and bool({"frames", "seconds"} & set(piece.item))


def knots(piece):
    """Source frames of the entry, the marks that are played, and the exit."""
    if piece.move.cycle:
        return [piece.enter, piece.leave]
    inner = {float(m) for m in piece.move.marks.values() if piece.enter < m < piece.leave}
    return sorted(inner | {float(piece.enter), float(piece.leave)})


def find(pieces, name):
    """Piece number and source frame of a mark such as slash#2.hit."""
    owner, _, mark = str(name).rpartition(".")
    for k, piece in enumerate(pieces):
        if piece.name == owner:
            if mark not in piece.move.marks or not piece.enter <= piece.move.marks[mark] <= piece.leave:
                known = ", ".join(piece.move.marks) or "none"
                raise ValueError(f"{owner} has no mark {mark!r} that is played. Its marks: {known}")
            return k, float(piece.move.marks[mark])
    names = ", ".join(p.name for p in pieces if p.name)
    raise ValueError(f"no entry called {owner!r} for mark {name!r}. The sequence has {names}")


def beats(pieces, fps, fixed=None, length=None):
    """Frames for all knots: a list of (source frames, film frames) per piece.

    `fixed` maps marks to frames, `length` is the last frame of the film. Idle pieces are
    lengthened or shortened in place.
    """
    spans, owner = [], []
    for k, piece in enumerate(pieces):
        rows = knots(piece)
        for a, b in zip(rows, rows[1:]):  # noqa: RUF007 (Python 3.9)
            spans.append((b - a) / piece.rate)
            owner.append(k)
    goals = []
    for name, frame in (fixed or {}).items():
        k, source = find(pieces, name)
        goals.append((owner.index(k) + knots(pieces[k]).index(source), int(frame), name))
    if length is not None:
        goals.append((len(spans), int(length), "the end"))
    goals.sort()
    done, now = 0, 0
    for stop, frame, name in goals:
        part = range(done, stop)
        spans = _fit(pieces, owner, spans, part, frame - now, name, frame, fps)
        done, now = stop, frame
    for k, piece in enumerate(pieces):
        if still(piece):
            here = spans[owner.index(k)] * piece.rate
            if abs(piece.enter + here - piece.leave) > 1e-9:
                piece.settle(piece.enter + here)
    clock = np.r_[0.0, np.cumsum(spans)]
    frames = [round(float(t)) for t in clock]
    for n, frame, _ in goals:
        frames[n] = frame
    for n in range(1, len(frames)):
        if frames[n] <= frames[n - 1]:
            frames[n] = frames[n - 1] + 1
    for n, frame, name in goals:
        if frames[n] != frame:
            raise ValueError(f"{name} cannot land on frame {frame}: the moves before it are too short to divide")
    out, n = [], 0
    for piece in pieces:
        rows = knots(piece)
        out.append((np.array(rows), np.array(frames[n : n + len(rows)])))
        n += len(rows) - 1
    return out


def _fit(pieces, owner, spans, part, room, name, frame, fps):
    spans = list(spans)
    idle = [n for n in part if still(pieces[owner[n]])]
    fast = [n for n in part if n not in idle and not locked(pieces[owner[n]])]
    rest = room - sum(spans[n] for n in part if locked(pieces[owner[n]]))
    moving, least = sum(spans[n] for n in fast), IDLE * fps * len(idle)
    if idle and rest - moving >= least:
        waiting = sum(spans[n] for n in idle)
        for n in idle:
            spans[n] *= (rest - moving) / waiting
        return spans
    factor = (rest - least) / moving if moving else (1.0 if abs(rest - least) < 0.5 else math.inf if rest > least else 0.0)
    if factor > PACE:
        late = owner[part[-1]] if part else 0
        raise TooEarly(late, f"{name} would come {rest - moving:.0f} frames before frame {frame} and the sequence has "
                       "nowhere to wait. Add an idle move before it")
    if factor < 1 / PACE:
        first = frame - room + math.ceil(moving / PACE + least + room - rest)
        raise ValueError(f"{name} cannot land on frame {frame}: the moves before it need until frame {first}, even "
                         f"{PACE:g} times faster. Remove a move, or choose a later frame")
    for n in idle:
        spans[n] = IDLE * fps
    for n in fast:
        spans[n] *= factor
    return spans


def clock(rows):
    """Source time on every film frame of a piece: smooth, increasing and exact at the knots."""
    source, frames = rows
    t = np.arange(frames[0], frames[-1] + 1)
    width = np.diff(frames).astype(float)
    pace = np.diff(source) / width
    slope = np.r_[pace[0], 2 * pace[:-1] * pace[1:] / (pace[:-1] + pace[1:]), pace[-1]]
    k = np.clip(np.searchsorted(frames, t, "right") - 1, 0, len(width) - 1)
    u, h = (t - frames[k]) / width[k], width[k]
    return (
        source[k] + (source[k + 1] - source[k]) * u * u * (3 - 2 * u)
        + h * u * (1 - u) * ((1 - u) * slope[k] - u * slope[k + 1])
    )
