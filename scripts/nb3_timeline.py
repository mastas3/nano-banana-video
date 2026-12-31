"""Cue timing: relations between events, solved to whole frames with readable conflicts."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

EVENT = re.compile(r"@?\s*([^@\s]+\.(?:start|end))(?:\s*([+-])\s*(\d+))?")
CUE_ID = re.compile(r"[^\s@.+]+")


class Edge(NamedTuple):
    """time(b) - time(a) >= low, in whole frames. `real` is the bound before rounding."""

    a: str
    b: str
    low: int
    real: Fraction
    text: str


class Conflict(ValueError):
    def __init__(self, cycle):
        super().__init__("contradictory timing")
        self.cycle = cycle


def exact(value, what):
    """Read a JSON number as the decimal the author typed, so 0.2 s at 60 fps is 12 frames."""
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{what}: expected a finite number of seconds, got {value!r}")
    return Fraction(repr(value))


def nearest(x):
    return math.floor(x + Fraction(1, 2))


def audio_seconds(file):
    """Length of the first audio stream, measured on its packets rather than the header."""
    found = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", "a:0",
         "-show_entries", "stream=time_base:packet=pts,duration", "-of", "json", str(file)],
        check=False, capture_output=True, text=True,
    )
    data = json.loads(found.stdout or "{}")
    ends = [int(p["pts"]) + int(p.get("duration", 0)) for p in data.get("packets", []) if "pts" in p]
    if found.returncode or not data.get("streams") or not ends:
        raise ValueError(f"cannot read the length of the audio file {file.name}")
    return max(ends) * Fraction(data["streams"][0]["time_base"])


def frame_at(value, events):
    """A frame number, or the frame of an expression such as "strike.start-20"."""
    if type(value) is int:
        return value
    match = EVENT.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise ValueError(f'expected a frame number or a cue such as "strike.start-20", got {value!r}')
    name, sign, shift = match.groups()
    if name not in events:
        raise ValueError(f"unknown event {name!r}, the timeline has: {', '.join(events)}")
    return events[name] + int((sign or "+") + (shift or "0"))


def longest(edges, source):
    """Bellman-Ford for the largest lower bound on every event, or a Conflict with its cycle."""
    names = dict.fromkeys([source, *(n for e in edges for n in (e.a, e.b))])
    best = dict.fromkeys(names)
    best[source] = 0
    via = {}
    for _ in names:
        last = None
        for edge in edges:
            if best[edge.a] is None:
                continue
            value = best[edge.a] + edge.low
            if best[edge.b] is None or value > best[edge.b]:
                best[edge.b], via[edge.b], last = value, edge, edge.b
        if last is None:
            return best
    # Something still improves after V passes. Walking back V steps lands on the loop.
    for _ in names:
        last = via[last].a
    cycle, node = [], last
    while True:
        cycle.append(via[node])
        node = via[node].a
        if node == last:
            raise Conflict(cycle[::-1])


class Network:
    def __init__(self, fps):
        self.fps, self.edges, self.notes = fps, [], []

    def span(self, frames, real=None):
        """Frames, with the seconds the author typed when they are known."""
        seconds = f"{float(abs(frames if real is None else real) / self.fps):.4f}".rstrip("0").rstrip(".")
        return f"{frames} frame{'' if frames == 1 else 's'} ({seconds} s)"

    def gap(self, a, b, frames, real, kind):
        """Say in words where b falls relative to a."""
        if frames == 0:
            return {"exactly": f"{b} falls on the same frame as {a}",
                    "at least": f"{b} does not come before {a}",
                    "at most": f"{b} does not come after {a}"}[kind]
        side = "after"
        if frames < 0:
            side = "before"
            kind = {"at least": "at most", "at most": "at least"}.get(kind, kind)
        return f"{b} comes {kind} {self.span(abs(frames), real)} {side} {a}"

    def add(self, label, a, b, low, high, say=None):
        """Constrain time(b) - time(a) to [low, high], given in exact fractions of a frame."""
        say = say or (lambda *bound: self.gap(a, b, *bound))
        least = None if low is None else math.ceil(low)
        most = None if high is None else math.floor(high)
        if low is not None and high is not None:
            if low > high:
                raise ValueError(f"{label}: min is larger than max")
            if least > most or low == high:
                # Exact, or a window that falls between two frames: use the nearest frame.
                least = most = nearest((low + high) / 2)
                if low != least or high != least:
                    ask = f"{float(low):.4g}" if low == high else f"{float(low):.4g} to {float(high):.4g}"
                    self.notes.append(f"{label}: {ask} frames is not a whole frame, using {least}")
        for bound, real, edge, kind in ((least, low, (a, b, 1), "at least"),
                                        (most, high, (b, a, -1), "at most")):
            if bound is not None:
                text = f"{label}: {say(bound, real, 'exactly' if least == most else kind)}"
                self.edges.append(Edge(*edge[:2], edge[2] * bound, edge[2] * real, text))

    def explain(self, cycle):
        """Name every rule on the loop. Say when only the rounding to frames is at fault."""
        if sum(e.real for e in cycle) <= 0:
            head = (f"These rules agree in seconds but not on whole frames at {self.fps} fps. "
                    "After rounding they miss each other by")
            tail = "Give one of them a range that is wider by that much, or use times that are whole frames."
        else:
            head = "The timeline has no solution. These rules contradict each other by"
            tail = "Loosen or remove one of them."
        lines = dict.fromkeys(e.text for e in cycle)
        miss = self.span(sum(e.low for e in cycle))
        return "\n".join([f"{head} {miss}:", *(f"  - {x}" for x in lines), tail])


def checked(row, allowed, what):
    if not isinstance(row, dict):
        raise ValueError(f"{what}: expected an object, got {row!r}")
    if set(row) - set(allowed):
        raise ValueError(f"{what}: unknown fields {sorted(set(row) - set(allowed))}")
    return row


def build(doc, base):
    checked(doc, ("fps", "cues", "rules", "length"), "timeline")
    fps = doc.get("fps")
    if type(fps) is not int or fps < 1:
        raise ValueError(f"timeline: fps must be a positive whole number, got {fps!r}")
    net, names = Network(fps), {"film.start": None, "film.end": None}
    length = doc.get("length", {})
    if not isinstance(length, dict):
        length = {"min": length, "max": length}
    checked(length, ("min", "max"), "length")
    low, high = (exact(length[k], f"length {k}") * fps if k in length else None for k in ("min", "max"))
    if high is not None and high < 0:
        raise ValueError("length: the film cannot be shorter than nothing")
    net.add("length", "film.start", "film.end", max(low or 0, 0), high,
            lambda n, real, kind: f"the film lasts {kind} {net.span(n, real)}")
    for cue in doc.get("cues", []):
        ident = checked(cue, ("id", "seconds", "audio"), "cue").get("id")
        what = f'cue "{ident}"'
        if not isinstance(ident, str) or not CUE_ID.fullmatch(ident) or ident == "film":
            raise ValueError(f'{what}: use a name without spaces, "@", "." or "+", other than "film"')
        start, end = ident + ".start", ident + ".end"
        if start in names:
            raise ValueError(f"{what}: this name is used twice")
        if ("seconds" in cue) == ("audio" in cue):
            raise ValueError(f'{what}: give either "seconds" or "audio"')
        names.update({start: None, end: None})
        if "audio" in cue:
            if not isinstance(cue["audio"], str):
                raise ValueError(f"{what}: audio must be a file name, got {cue['audio']!r}")
            file = (Path(base) / str(cue["audio"])).resolve()
            if not file.is_file():
                raise ValueError(f"{what}: missing audio file {cue['audio']}")
            real = audio_seconds(file) * fps
            frames = math.ceil(real)  # The cue ends only when the sound has finished.
        else:
            real = exact(cue["seconds"], what) * fps
            if real < 0:
                raise ValueError(f"{what}: a cue cannot last less than 0 seconds")
            frames = max(nearest(real), 1 if real else 0)
        text = f"{what} lasts {net.span(frames, real)}"
        net.edges += [Edge(start, end, frames, real, text), Edge(end, start, -frames, -real, text)]
        net.add(what, "film.start", start, Fraction(0), None, lambda *_: "it starts inside the film")
        net.add(what, end, "film.end", Fraction(0), None, lambda *_: "it ends inside the film")
    for i, rule in enumerate(doc.get("rules", []), 1):
        what = f"rule {i}"
        checked(rule, ("from", "to", "min", "max", "name"), what)
        if "name" in rule:
            what += f' "{rule["name"]}"'
        for side in ("from", "to"):
            if not isinstance(rule.get(side), str) or rule[side] not in names:
                raise ValueError(f"{what}: unknown event {rule.get(side)!r} in {side!r}, "
                                 f"the timeline has: {', '.join(names)}")
        if "min" not in rule and "max" not in rule:
            raise ValueError(f'{what}: give "min", "max" or both')
        bounds = [exact(rule[k], f"{what} {k}") * fps if k in rule else None for k in ("min", "max")]
        net.add(what, rule["from"], rule["to"], *bounds)
    return net, names


def resolve(doc, base_dir="."):
    """Return the earliest schedule in whole frames.

    `events` maps every cue start and end to its frame. `slack` is how many frames
    an event can move later, with the events tied to it, before the film gets longer.
    `notes` lists rules whose exact value is not a whole frame.
    """
    net, names = build(doc, base_dir)
    try:
        first = longest(net.edges, "film.start")
    except Conflict as err:
        raise ValueError(net.explain(err.cycle)) from None
    # Fix the film length, then find the latest frame of each event on the reversed graph.
    end = first["film.end"]
    back = [e._replace(a=e.b, b=e.a) for e in net.edges]
    back.append(Edge("film.start", "film.end", -end, Fraction(-end), ""))
    late = longest(back, "film.start")
    return {
        "fps": net.fps,
        "events": {n: first[n] for n in names},
        "slack": {n: -late[n] - first[n] for n in names},
        "notes": net.notes,
    }


def load(path):
    path = Path(path)
    try:
        doc = json.loads(path.read_text(encoding="utf8"))
    except json.JSONDecodeError as err:
        raise ValueError(f"{path.name} is not valid JSON: {err}") from err
    return resolve(doc, path.parent)


def events_for(value, base, fps):
    """Frames of all events, from a timeline, the name of a timeline file or of a film that has one."""
    base = Path(base)
    if isinstance(value, str):
        file = (base / value).resolve()
        if not file.is_file():
            raise ValueError(f"missing timeline file {value}")
        found, base = json.loads(file.read_text(encoding="utf8")), file.parent
        if "timeline" in found:
            return events_for(found["timeline"], base, fps)
        value = found
    if not isinstance(value, dict):
        raise ValueError(f"timeline must be an object or a file name, got {value!r}")
    solved = resolve({"fps": fps, **value}, base)
    if solved["fps"] != fps:
        raise ValueError(f"the timeline runs at {solved['fps']} fps, not at {fps}")
    return solved["events"]


def write_text(path, text):
    """Publish a small text file in one step."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / "part"
        part.write_text(text, encoding="utf8")
        os.replace(part, path)


def add_parser(subparsers):
    p = subparsers.add_parser("timeline", help="Solve cue timing to whole frames")
    p.add_argument("plan", type=Path, help="Timeline JSON (see references/film.md)")
    p.add_argument("-o", "--output", type=Path, help="Save the solved frames as JSON")
    p.set_defaults(func=command)
    return p


def command(args):
    try:
        result = load(args.plan)
        if args.output:
            cues = json.loads(args.plan.read_text(encoding="utf8")).get("cues", [])
            inputs = [args.plan, *(args.plan.parent / c["audio"] for c in cues if "audio" in c)]
            if args.output.exists() and any(os.path.samefile(args.output, f) for f in inputs):
                raise ValueError("choose an output path that is not the timeline or one of its sounds")
            write_text(args.output, json.dumps(result, indent=2) + "\n")
    except (ValueError, KeyError, TypeError, OSError) as err:
        raise SystemExit(f"Timeline error: {err}") from err
    print(f"{'frame':>7} {'seconds':>9} {'slack':>6}  event")
    for name, frame in sorted(result["events"].items(), key=lambda row: row[1]):
        print(f"{frame:>7} {frame / result['fps']:>9.3f} {result['slack'][name]:>6}  {name}")
    for note in result["notes"]:
        print("note:", note)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_parser(parser.add_subparsers())
    command(parser.parse_args(["timeline", *sys.argv[1:]]))
