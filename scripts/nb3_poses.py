"""Choose which frames of a performance to draw and write a pose sheet for the artist.

Reads a body scene, never calls an image service. The sheet is read back by nb3_drawn.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from nb3_body import pose
from nb3_dynamics import perform
from nb3_motion import integer, number
from nb3_outputs import same, separate
from nb3_sheet import compare, finished, lend, read_sheet, write_sheet
from nb3_skeleton import JOINTS, cost_matrix, features

__all__ = ["choose", "extend", "lend", "performance", "write_sheet"]
HOLD, TOLERANCE = 4, 10.0


def choose(cost, count=None, tolerance=None, required=(), hold=1, reuse=False):
    """Pick drawings and the span each one covers, with the smallest summed cost.

    cost[i, t]: trouble when the drawing of frame i is shown at frame t. Give either count (that
    many spans) or tolerance (fewest spans whose worst frame stays under it). Required frames are
    drawn themselves. hold is the shortest span. With reuse a drawing may come back later.
    Returns [(drawn frame, first frame, end frame)] covering every frame once, in order.
    """
    cost = np.asarray(cost, float)
    n = len(cost)
    if cost.shape != (n, n) or not n or not np.isfinite(cost).all():
        raise ValueError("expected a square, finite cost matrix")
    if (count is None) == (tolerance is None):
        raise ValueError("give either a number of drawings or a tolerance")
    if not 1 <= integer(hold, 1) <= n:
        raise ValueError(f"a hold of {hold} frames does not fit in {n}")
    need = sorted(set(required))
    for r in need:
        if not 0 <= integer(r) < n:
            raise ValueError(f"required frame {r} is outside the {n} frames")
    many = n if count is None else integer(count, 1)
    total = np.concatenate([np.zeros((n, 1)), np.cumsum(cost, axis=1)], axis=1)
    price = prices(cost, need, hold, tolerance)
    best = np.full(n + 1, np.inf)
    best[0] = 0
    back = []
    for _ in range(many):
        table = best[:, None] + price
        back.append(table.argmin(axis=0))
        best = table.min(axis=0)
        if tolerance is not None and np.isfinite(best[n]):
            break
    if not np.isfinite(best[n]):
        raise ValueError(explain(cost, need, hold, tolerance, count))
    spans, b = [], n
    for step in reversed(back):
        a = int(step[b])
        mine = [r for r in need if a <= r < b]
        sums = total[a:b, b] - total[a:b, a]
        if tolerance is not None:
            sums = np.where(cost[a:b, a:b].max(axis=1) <= tolerance, sums, np.inf)
        spans.append((mine[0] if mine else a + int(sums.argmin()), a, b))
        b = a
    spans.reverse()
    return recur(cost, spans, need, hold, tolerance) if reuse else spans


def prices(cost, need, hold, tolerance):
    """price[a, b]: smallest summed cost of one drawing for frames a to b, infinite when not allowed."""
    n = len(cost)
    total = np.concatenate([np.zeros((n, 1)), np.cumsum(cost, axis=1)], axis=1)
    inside = np.searchsorted(need, np.arange(n + 1))  # required frames before each boundary
    price = np.full((n + 1, n + 1), np.inf)
    for a in range(n):
        # sums[d, b]: frame a + d drawn for all of a to a + 1 + b. Only d <= b lies in the span.
        sums = total[a:, a + 1 :] - total[a:, a : a + 1]
        if tolerance is not None:
            worst = np.maximum.accumulate(cost[a:, a:], axis=1)
            sums = np.where(worst <= tolerance, sums, np.inf)
        low = np.diagonal(np.minimum.accumulate(sums, axis=0)).copy()
        held = inside[a + 1 :] - inside[a]
        if held[-1]:
            r = need[inside[a]]
            low = np.where(held == 1, sums[r - a], low)
        low[held > 1] = np.inf
        low[: hold - 1] = np.inf
        price[a, a + 1 :] = low
    return price


def covered(price):
    """Which boundaries can be reached from frame 0 with allowed spans."""
    done = np.zeros(len(price), bool)
    done[0] = True
    for a in range(len(price) - 1):
        if done[a]:
            done |= np.isfinite(price[a])
    return done


def explain(cost, need, hold, tolerance, count):
    """Name the frame that makes a choice impossible, and the option that would help."""
    n = len(cost)
    price = prices(cost, need, hold, tolerance)
    done = covered(price)
    if done[-1]:  # only the number of drawings is wrong
        if count < len(need):
            return f"--count {count} is less than the {len(need)} required frames"
        if count * hold > n:
            most = f"use at most --count {n // hold}, or --hold {n // count}" if count <= n else "use fewer"
            return f"--count {count} drawings cannot all be held for {hold} of the {n} frames, {most}"
        return f"--count {count} drawings cannot cover the frames, try another number"
    alone = [t for t in (need or range(n)) if not np.isfinite(price[: t + 1, t + 1 :]).any()]
    alone = alone or [t for t in range(n) if not np.isfinite(price[: t + 1, t + 1 :]).any()]
    t = alone[0] if alone else int(np.flatnonzero(done)[-1])
    options = []
    shorter = [h for h in range(hold - 1, 0, -1) if covered(prices(cost, need, h, tolerance))[-1]]
    if shorter:
        options.append(f"--hold {shorter[0]}")
    loose = covered(prices(cost, need, hold, None))[-1]
    if loose:  # the tolerance is what stops it
        low, high = tolerance, float(cost.max())
        while high - low > max(0.25, 0.01 * high):
            middle = (low + high) / 2
            low, high = (low, middle) if covered(prices(cost, need, hold, middle))[-1] else (middle, high)
        options.append(f"--tolerance {np.ceil(high * 2) / 2:g}")
        why = f"frame {t} moves too fast to hold one drawing for {hold} frames within a tolerance of "
        why += f"{tolerance:g}"
    else:
        near = [r for r in need if abs(r - t) < 2 * hold]
        words = ", ".join(map(str, near[:-1])) + f" and {near[-1]}" if len(near) > 1 else str(t)
        why = f"required frames {words} are too close together to hold each for {hold} frames"
    if t in need:
        options.append(f"leave frame {t} out of --require" if loose else "require fewer of them")
    return f"{why}. Use " + ", or ".join(options)


def assign(cost, drawings, need, hold):
    """Best drawing for every frame when any of them may return, each time for at least hold."""
    n = cost.shape[1]
    c = cost[drawings].copy()
    for r in need:
        c[[d != r for d in drawings], r] = 1e9
    total = np.concatenate([np.zeros((len(drawings), 1)), np.cumsum(c, axis=1)], axis=1)
    best, back = np.full(n + 1, np.inf), [None] * (n + 1)
    best[0] = 0
    run = np.full(len(drawings), np.inf)
    start = np.zeros(len(drawings), int)
    for b in range(hold, n + 1):
        fresh = best[b - hold] - total[:, b - hold] + 1e-6  # tiny price per change
        better = fresh < run
        run, start = np.where(better, fresh, run), np.where(better, b - hold, start)
        k = int((run + total[:, b]).argmin())
        best[b], back[b] = run[k] + total[k, b], (drawings[k], int(start[k]))
    spans, b = [], n
    while b:
        d, a = back[b]
        spans.append((d, a, b))
        b = a
    return spans[::-1], float(best[n])


def recur(cost, spans, need, hold, tolerance):
    """Let recurring poses share a drawing: alternate assignment and re-centring, then thin out."""
    drawings = sorted({d for d, _, _ in spans})
    now, value = assign(cost, drawings, need, hold)
    for _ in range(30):
        used = {}
        for d, a, b in now:
            used.setdefault(d, []).extend(range(a, b))
        middle = {int(cost[:, t].sum(axis=1).argmin()) for d, t in used.items() if d not in need}
        after, lower = assign(cost, sorted(middle | set(need)), need, hold)
        if lower >= value - 1e-9:
            break
        now, value = after, lower
    if tolerance is not None:
        drawings = sorted({d for d, _, _ in now})
        for d in [d for d in drawings if d not in need]:
            fewer = [e for e in drawings if e != d]
            if fewer:
                after, _ = assign(cost, fewer, need, hold)
                if max(cost[e, a:b].max() for e, a, b in after) <= tolerance:
                    drawings, now = fewer, after
    return joined(now)


def joined(spans):
    """Two spans of one drawing that touch are one span."""
    out = [spans[0]]
    for d, a, b in spans[1:]:
        out[-1:] = [(d, out[-1][1], b)] if d == out[-1][0] else [out[-1], (d, a, b)]
    return out


def extend(cost, sheet, add, hold=None, reuse=False):
    """Spans for the drawings a sheet uses plus the frames in add, and no others.

    The new frames are drawn themselves. Without a hold, spans may be as short as the sheet has them.
    Drawings return at several times only if they already did, or with reuse.
    """
    n = len(cost)
    for t in add:
        if not 0 <= integer(t) < n:
            raise ValueError(f"frame {t} is outside the {n} frames")
    spans = [(sheet["drawings"][s["drawing"]]["frame"], s["from"], s["to"]) for s in sheet["spans"]]
    again = reuse or len({d for d, _, _ in spans}) < len(spans) or any(not a <= d < b for d, a, b in spans)
    hold = min(HOLD, *(b - a for _, a, b in spans)) if hold is None else integer(hold, 1)
    frames = sorted({d for d, _, _ in spans if d < n} | set(add))
    if not again:
        return choose(cost, count=len(frames), required=frames, hold=hold)
    now = joined(assign(cost, frames, sorted(set(add)), hold)[0])
    for t in add:
        if not any(d == t and a <= t < b for d, a, b in now):
            raise ValueError(explain(cost, sorted(set(add)), hold, None, None))
    return now


def performance(doc, actor_id=None, tracks=None):
    """The actor entry of a body scene and its joints, {name: (frames, 3)}."""
    actors = {a["id"]: a for a in doc["actors"]}
    name = actor_id or next(iter(actors))
    if name not in actors:
        raise ValueError(f"the scene has no actor {name!r}, only {sorted(actors)}")
    actor = actors[name]
    if tracks is None:
        # Cloth does not move the joints, so they can be solved without a simulation.
        floor = actor.get("physics", {}).get("clearance")
        strict = not actor.get("allow_miss", False)
        # With a dynamics block these are the corrected poses, the ones that the film shows.
        rows = perform(actor, integer(doc["frames"], 1), integer(doc.get("fps", 60), 1))[0]
        seq = [pose(q, actor.get("scale", 1), strict, floor)[0] for q in rows]
        return actor, {n: np.array([joints[n] for joints in seq]) for n in JOINTS}
    with np.load(tracks, allow_pickle=False) as data:
        absent = [n for n in JOINTS if f"{name}.{n}" not in data]
        if absent:
            raise ValueError(f"{Path(tracks).name} has no track {name}.{absent[0]}")
        return actor, {n: data[f"{name}.{n}"] for n in JOINTS}


def add_parser(subparsers):
    p = subparsers.add_parser("poses", help="Choose frames to draw and write a pose sheet")
    p.add_argument("plan", type=Path, help="Body scene JSON")
    p.add_argument("-o", "--output", type=Path, required=True, help="Folder for the sheet")
    p.add_argument("--actor", help="Actor id, default the first one")
    p.add_argument("--tracks", type=Path, help="NPZ from body --tracks, default solve the keys")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--count", type=int, help="Number of drawings")
    group.add_argument("--tolerance", type=float, help="Fewest drawings within this cost (default 10)")
    p.add_argument("--require", type=int, nargs="*", default=[], help="Frames that must be drawn")
    p.add_argument("--hold", type=int, help=f"Shortest time on one drawing, in frames (default {HOLD})")
    p.add_argument("--reuse", action="store_true", help="Let recurring poses share a drawing")
    p.add_argument("--size", type=int, help="Reference image size in pixels (default 1024)")
    p.add_argument("--character", help="Words for the character in the prompts")
    more = p.add_mutually_exclusive_group()
    more.add_argument("--add", type=int, nargs="*", metavar="FRAME",
                      help="Add these frames to the sheet and keep its drawings and marks")
    more.add_argument("--redo", action="store_true",
                      help="Choose again. Finished drawings of unchanged poses stay in the sheet")
    p.set_defaults(func=command)
    return p


def command(args):
    try:
        target = args.output / "poses.json"
        separate({"-o": target}, {"the scene": args.plan, "the tracks": args.tracks})
        above = args.output.resolve().parent
        if any(same((above / i["drawing"]).parent, args.output) for i in neighbour(above)):
            raise ValueError(f"{args.output} holds the finished drawings of {above / 'poses.json'}")
        old = read_sheet(args.output)
        if args.add is not None and old is None:
            raise ValueError(f"there is no pose sheet in {args.output} to add frames to")
        if args.add is not None and (args.count, args.tolerance, args.require) != (None, None, []):
            raise ValueError("--add cannot be combined with --count, --tolerance or --require")
        if old and args.add is None and not args.redo:
            raise ValueError(
                f"{target} exists. Use --add FRAME to add drawings, or --redo to choose again. "
                "Both keep finished drawings and corrected marks"
            )
        if args.size is not None:
            integer(args.size, 256)
        doc = json.loads(args.plan.read_text(encoding="utf8"))
        yaw = number(doc.get("camera_yaw", 12))
        actor, tracks = performance(doc, args.actor or (old or {}).get("actor"), args.tracks)
        cost = cost_matrix(features(tracks, yaw))
        if args.add is not None:
            spans = extend(cost, old, args.add, args.hold, args.reuse)
        else:
            limit = TOLERANCE if args.count is None and args.tolerance is None else args.tolerance
            hold = HOLD if args.hold is None else args.hold
            spans = choose(cost, args.count, limit, args.require, hold, args.reuse)
        changed = compare(old, actor, yaw, tracks)[1] if old else []
        style = {"size": args.size, "character": args.character, "renew": args.redo}
        sheet = write_sheet(doc, args.output, spans, actor, tracks, **style)
    except (ValueError, KeyError, TypeError, OSError) as err:
        raise SystemExit(f"Pose sheet error: {err}") from err
    print("\n".join(outcome(sheet, spans, cost, args.output, changed)))


def neighbour(folder):
    """The drawings of a pose sheet in that folder, if there is one."""
    try:
        return (read_sheet(folder) or {"drawings": []})["drawings"]
    except ValueError:
        return []


def outcome(sheet, spans, cost, folder, changed):
    """What the sheet covers and what is left to draw, one line each."""
    items, used = sheet["drawings"], set()
    for span, (d, a, b) in zip(sheet["spans"], spans):
        c = cost[d, a:b]
        line = f"frames {a:4d} to {b - 1:4d}: drawing {span['drawing']:2d} (frame {d}), "
        line += f"expected error mean {c.mean():.1f} worst {c.max():.1f}"
        if span["borrow"]:
            line += ", borrows " + ", ".join(f"{m} from {e}" for m, e in span["borrow"].items())
        used |= {span["drawing"], *span["borrow"].values()}
        yield line
    for item in changed:
        if finished(folder, item):
            where = "" if item["frame"] < sheet["frames"] else " (the scene is shorter now)"
            yield f"frame {item['frame']}: the pose changed since {item['drawing']} was drawn{where}"
    for k, item in enumerate(items):
        if k not in used:
            t = item["frame"]
            yield f"drawing {k} (frame {t}) is finished but not used, --add {t} uses it"
    make = [item for item in items if not finished(folder, item)]
    for item in make:
        yield f"to draw: {item['drawing']} from {item['reference']}"
    done = len(items) - len(make)
    yield f"{len(make)} drawings to make, {done} finished, sheet in {Path(folder) / 'poses.json'}"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    add_parser(parser.add_subparsers(required=True))
    options = parser.parse_args()
    options.func(options)
