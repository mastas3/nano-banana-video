"""Write choreography as a list of moves and get ordinary body keys back.

    plan, report = expand(json_document, folder)      # A scene for nb3_video.py body.
    move = extract(plan, "fencer", 40, 95, "lunge")   # Save a solved passage as a move.

Modules: `nb3_clip` one move, `nb3_joins` join costs and paths, `nb3_piece` and `nb3_sequence`
placing moves in the world, `nb3_beats` exact frames, `nb3_weave` blends and footprints,
`nb3_perform` one actor, `nb3_duel` and `nb3_blades` blades that meet. See references/moves.md.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
from nb3_body import DEFAULT
from nb3_clip import Move, body_keys
from nb3_duel import meet
from nb3_dynamics import _write
from nb3_dynamics import perform as weigh
from nb3_joins import Library
from nb3_mass import apply, stack, turn
from nb3_motion import integer, number
from nb3_outputs import separate
from nb3_perform import Performer
from nb3_timeline import events_for, frame_at

SHIPPED = Path(__file__).resolve().parents[1] / "examples" / "moves"
OURS = {"library", "actors", "meet", "seed", "vary", "rest", "frames", "solve", "timeline", "start"}
SCENE = {"fps": 60, "width": 1280, "height": 720, "pixels_per_metre": 150}


def load_library(paths=(SHIPPED,)):
    """All moves in some folders or files. A later folder may not repeat a name."""
    moves = []
    for path in map(Path, paths):
        files = sorted(path.glob("*.json")) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"no moves in {path}")
        for file in files:
            moves.append(Move(json.loads(file.read_text(encoding="utf8")), file.stem))
    return Library(moves)


def cued(doc, folder, fps):
    """Replace cues such as "@strike.start" by frames of this scene. Also return the cues that place moves.

    `start` is the film frame or cue on which frame 0 of the scene falls, as for a film shot.
    """
    from nb3_shotlist import localize  # Loads the drawing engines, which moves do not need.

    events, used = {}, {}
    if "timeline" in doc:
        events = events_for(doc["timeline"], folder, fps)
    zero = frame_at(doc.get("start", 0), events) if events else 0
    try:
        doc = {k: localize(v, events, zero, {} if k == "frames" else used, k)
               if k in ("actors", "meet", "frames") else v
               for k, v in doc.items()}
    except ValueError as err:
        raise ValueError(str(err) if events else f'{err}. Cues need a "timeline" in the moves file') from None
    return doc, {cue: frame_at(cue[1:], events) - zero for cue in used.values()}


def expand(doc, folder=".", library=None):
    """Return (body plan, report) for a sequence document.

    Actors keep all body fields (sword, pieces, physics). Their "moves" become keys on every frame,
    already corrected by nb3_dynamics, or with "solve": false raw keys and a dynamics block.
    """
    if not isinstance(doc, dict) or not doc.get("actors"):
        raise ValueError("a sequence file needs actors, each with an id and moves")
    fps = integer(doc.get("fps", 60), 1)
    doc, cues = cued(doc, folder, fps)
    if library is None:
        paths = [Path(folder) / p for p in doc["library"]] if "library" in doc else [SHIPPED]
        library = load_library(paths)
    cast = {}
    for actor in doc["actors"]:
        if not isinstance(actor.get("id"), str) or not actor["id"].isidentifier() or actor["id"] in cast:
            raise ValueError("each actor needs a unique identifier as id")
        if "moves" not in actor or "keys" in actor:
            raise ValueError(f"{actor['id']}: give moves, not keys")
        try:
            cast[actor["id"]] = Performer(library, actor, fps, doc.get("rest", "guard"), doc.get("seed"), number(doc.get("vary", 1)))
        except ValueError as err:
            raise ValueError(f"{actor['id']}: {err}") from err
    report = {}
    last = integer(doc["frames"], 2) - 1 if "frames" in doc else None
    if doc.get("meet"):
        report["meetings"] = meet(cast, doc["meet"], doc["actors"], last)
    else:
        last = last or max(int(p.times[-1][1][-1]) for p in cast.values())
        for p in cast.values():
            p.length = last
            p.plan().solve()
    longest = int(next(iter(cast.values())).times[-1][1][-1])
    plan = {**SCENE, **{k: v for k, v in doc.items() if k not in OURS}, "fps": fps, "frames": longest + 1, "actors": []}
    if cues:  # A film compares these with its own timeline.
        plan["cues"] = cues
    report.update(fps=fps, frames=longest + 1, actors={})
    for name, p in cast.items():
        actor = {k: v for k, v in p.actor.items() if k not in ("moves", "start", "dynamics", "wind")}
        solved = doc.get("solve", True) or p.lawless
        actor["keys"] = body_keys(p.q if solved else p.raw)
        actor["keys"][0]["wind"] = [float(v) for v in p.actor.get("wind", DEFAULT["wind"])]
        if not solved:
            actor["dynamics"] = {**(p.actor.get("dynamics") or {}), "contacts": p.contacts()}
        plan["actors"].append(actor)
        report["actors"][name] = p.entry()
    return plan, report


def extract(plan, actor, first, last, name, marks=None, tolerance=0.001, **fields):
    """A move from frames `first` to `last` of an actor in a body plan.

    A dynamics block is applied first, so what is saved is the solved motion. The clip is moved to
    the origin and turned to face +X. `marks` use the plan's frames. `tolerance` in metres (and
    0.2 degrees per millimetre) decides how many keys survive.
    """
    rows = [a for a in plan["actors"] if a.get("id") == actor]
    if not rows:
        raise ValueError(f"no actor called {actor!r}")
    frames, fps, row = integer(plan["frames"], 1), integer(plan.get("fps", 60), 1), rows[0]
    if not 0 <= integer(first) < integer(last) < frames:
        raise ValueError(f"frames {first}-{last} are not inside the plan's 0-{frames - 1}")
    samples, report = weigh(row, frames, fps)
    q = stack(samples[first : last + 1])
    scale = float(row.get("scale", 1))
    around = turn(-q["yaw"][:1], True)[0]
    origin = q["root"][0] * [1, 0, 1]

    def home(points):
        return apply(around, points - origin) / scale

    clip = {"name": name, "fps": fps, "frames": last - first + 1, "entry": "any", "exit": "any", **fields}
    for channel in ("root", "ankle_l", "ankle_r", "wrist_l", "wrist_r"):
        if channel in q:
            q[channel] = home(q[channel])
    q["yaw"] = q["yaw"] - q["yaw"][0]
    if marks:
        clip["marks"] = {k: integer(f) - first for k, f in marks.items()}
    if report:
        kept = [c for c in report["contacts"] if c["to"] >= first and c["from"] <= last]
        clip["contacts"] = [
            {"foot": c["foot"], "from": max(c["from"], first) - first, "to": min(c["to"], last) - first,
             "at": [round(float(v), 5) for v in home(np.asarray(c["at"], float)[None])[0]]}
            for c in kept
        ]
    drop = {"wind"} | {"leg_" + s for s in "lr" if "ankle_" + s in q} | {"arm_" + s for s in "lr" if "wrist_" + s in q}
    clip["keys"] = body_keys({k: v for k, v in q.items() if k not in drop}, tolerance)
    move = Move(clip, name)
    clip.setdefault("contacts", [{**c, "at": [round(v, 5) for v in c["at"]]} for c in move.rows])
    return clip


def add_parser(subparsers):
    parser = subparsers.add_parser("moves", help="Expand a list of moves into a body plan, list moves, or save one")
    parser.add_argument("action", choices=["expand", "list", "extract"])
    parser.add_argument("source", type=Path, nargs="?", help="Sequence file, body plan, or folder of moves")
    parser.add_argument("-o", "--output", type=Path, help="Body plan or move to write")
    parser.add_argument("--report", type=Path, help="Joins, marks, blade contacts and smoothness as JSON")
    parser.add_argument("--actor", help="extract: id of the actor")
    parser.add_argument("--range", type=int, nargs=2, metavar=("FIRST", "LAST"), help="extract: frames, both included")
    parser.add_argument("--name", help="extract: name of the new move")
    parser.add_argument("--mark", action="append", default=[], metavar="NAME=FRAME", help="extract: a mark, in plan frames")
    parser.set_defaults(func=command)
    return parser


def command(args):
    try:
        print(_run(args))
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as err:
        raise SystemExit(f"Moves input error: {err}") from err


def _run(args):
    if args.action == "list":
        library = load_library([args.source or SHIPPED])
        rows = [
            f"{m.name:<12}{'cycle' if m.cycle else '':<7}{m.last / m.fps:5.2f} s  {m.entry} > {m.exit}  "
            f"{' '.join(f'{k}={v}' for k, v in m.marks.items())}\n{'':12}{m.about}" for m in library.moves.values()
        ]
        return "\n".join(rows)
    if args.source is None or args.output is None:
        raise ValueError(f"{args.action} needs a source file and -o")
    doc, home = json.loads(args.source.read_text(encoding="utf8")), args.source.parent
    cues = doc.get("timeline")
    separate({"-o": args.output, "--report": args.report},
             {"the source": args.source, "the timeline": home / cues if isinstance(cues, str) else None})
    if args.action == "extract":
        if not (args.actor and args.range and args.name):
            raise ValueError("extract needs --actor, --range and --name")
        pairs = [m.partition("=") for m in args.mark]
        marks = {k: int(v) for k, _, v in pairs}
        clip = extract(doc, args.actor, *args.range, args.name, marks)
        _write(args.output, json.dumps(clip) + "\n")
        return f"{args.name}: {clip['frames']} frames, {len(clip['keys'])} keys"
    plan, report = expand(doc, args.source.resolve().parent)
    for owner, field in [(plan, "plate"), *((a, f) for a in plan["actors"] for f in ("head", "drawings"))]:
        if owner.get(field):  # Assets are relative to the plan, so keep them valid from the new folder.
            there = (args.source.resolve().parent / owner[field]).resolve()
            owner[field] = os.path.relpath(there, args.output.resolve().parent)
    _write(args.output, json.dumps(plan) + "\n")
    if args.report:
        _write(args.report, json.dumps(report, indent=2) + "\n")
    brief = copy.deepcopy(report)
    for row in brief["actors"].values():
        row["dynamics"] = {k: v for k, v in row["dynamics"].items() if k in ("off", "after", "pelvis_moved", "notes", "conflicts")}
        row["moves"] = [f"{m['from']}-{m['to']} {m['move']}" + (f" {m['marks']}" if "marks" in m else "") for m in row["moves"]]
    return json.dumps(brief, indent=2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_parser(parser.add_subparsers(dest="cmd", required=True))
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
