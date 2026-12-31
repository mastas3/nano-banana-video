"""Read a film file: check it, turn cues into frames and name every part by its content."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import nb3_motion as motion
import nb3_shots as shots
import nb3_stage as stage
import nb3_timeline as timeline
from nb3_cache import Hashes, digest, engine

FILM = ("width", "height", "fps", "frames", "timeline", "audio", "shots")
SHOT = ("id", "kind", "plan", "file", "start", "end", "offset", "set", "take")
PATHS = {"image", "poses", "video", "plate", "head", "file"}
PLAN_ERRORS = (ValueError, KeyError, TypeError, AttributeError)


def read_json(path, what):
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except FileNotFoundError:
        raise ValueError(f"{what}: missing file {path.name}") from None
    except ValueError as err:
        raise ValueError(f"{what}: {path.name} is not valid JSON: {err}") from err


def localize(node, events, zero, cues, where=""):
    """Turn "@strike.start+4" into the plan's own frame number wherever it appears."""
    if isinstance(node, dict):
        return {k: v if k in PATHS else localize(v, events, zero, cues, f"{where}.{k}".lstrip("."))
                for k, v in node.items()}
    if isinstance(node, list):
        return [localize(v, events, zero, cues, f"{where}[{i}]") for i, v in enumerate(node)]
    if not isinstance(node, str) or not node.startswith("@"):
        return node
    if re.fullmatch(r"sections\[\d+\]\.frames", where):
        raise ValueError(f"{where}: {node} is a moment, a section needs a length. Put the cue on a key")
    try:
        frame = timeline.frame_at(node, events) - zero
    except ValueError as err:
        raise ValueError(f"{where}: {err}") from None
    if frame < 0:
        raise ValueError(f"{where}: {node} falls {-frame} frames before frame 0 of this plan")
    cues[where] = node
    return frame


def tile(rows, events, length):
    """Read where every shot starts. Shots must fill the film without gaps or overlaps."""
    spans, previous = [], None
    for row in rows:
        timeline.checked(row, SHOT, f'shot "{row.get("id")}"' if isinstance(row, dict) else "shot")
        ident = row.get("id")
        if not isinstance(ident, str) or not ident or ident in {i for i, *_ in spans}:
            raise ValueError(f"shot {ident!r}: every shot needs its own id")
        try:
            start = timeline.frame_at(row.get("start"), events)
            end = timeline.frame_at(row["end"], events) if "end" in row else None
        except ValueError as err:
            raise ValueError(f'shot "{ident}": {err}') from None
        if previous is None and start != 0:
            raise ValueError(f'shot "{ident}" is the first and must start at frame 0, not {start}')
        if previous is not None and start <= previous[1]:
            raise ValueError(f'shot "{ident}" starts at frame {start}, but shot "{previous[0]}" before it '
                             f"starts at {previous[1]}: they overlap")
        previous = ident, start
        spans.append((ident, start, end))
    out = []
    follow = [*((start, f'shot "{ident}" starts') for ident, start, _ in spans[1:]), (length, "the film ends")]
    for (ident, start, end), (stop, what) in zip(spans, follow):
        if stop <= start:
            raise ValueError(f'shot "{ident}" starts at frame {start}, but the film ends at {length}')
        if end is not None and end != stop:
            word = "a gap" if end < stop else "an overlap"
            raise ValueError(f'shot "{ident}" ends at frame {end}, but {what} at {stop}: {word} '
                             f"of {abs(stop - end)} frames")
        out.append((start, stop - start))
    return out


def check_set(kind, plan, own, merged):
    """Refuse fields that would change nothing: a misspelled name, or a view the camera overrules."""
    known = {"fps", "frames", "actors"} | shots.VIEW if kind == "body" else shots.MOTION
    for name in own:
        if name not in known and name not in plan:
            near = difflib.get_close_matches(name, known, 1)
            raise ValueError(f'set: unknown field "{name}"' + (f', did you mean "{near[0]}"?' if near else ""))
    fixed = [name for name in ("origin", "pixels_per_metre") if name in own]
    if kind == "body" and fixed and {**plan, **merged}.get("camera") is not None:
        raise ValueError(f'set: {" and ".join(fixed)} would change nothing, because the automatic camera frames '
                         'this shot. Add "camera": null to frame it by hand')


def read_shot(row, start, length, film, earlier):
    """Resolve one shot to plan frames and name each of its parts by content."""
    size, fps, folder, events, hashes = film.size, film.fps, film.path.parent, film.events, film.hashes
    lead, own = None, row.get("set", {})
    if "take" in row:
        if row["take"] not in earlier:
            raise ValueError(f'take: there is no earlier shot "{row["take"]}"')
        if set(row) & {"kind", "plan", "file"}:
            raise ValueError("take already gives the plan and its kind")
        lead = earlier[row["take"]]
        same = {k: lead.row[k] for k in ("kind", "plan", "file", "set") if k in lead.row}
        row = {**same, **row}
        if "set" in same:
            row["set"] = {**same["set"], **row["set"]}
    kind = row.get("kind")
    if kind not in shots.ENGINES:
        raise ValueError(f"kind must be one of {', '.join(shots.ENGINES)}, got {kind!r}")
    offset = row.get("offset", start - lead.zero if lead else 0)
    if type(offset) is not int or offset < 0:
        raise ValueError(f"offset must be a whole plan frame, 0 or later, got {offset!r}")
    # Frame 0 of the plan falls here in the film. Shots of one take share it.
    zero = lead.zero if lead else start - offset
    need, cues, total, tracks = "file" if kind == "clip" else "plan", {}, None, None
    if not isinstance(row.get(need), str):
        raise ValueError(f'a {kind} shot needs "{need}"')
    source = (folder / row[need]).resolve()
    if kind == "clip":
        if not source.is_file():
            raise ValueError(f"missing file {row[need]}")
        if "set" in row or "plan" in row:
            raise ValueError('a clip shot has no plan, use "file" and "offset"')
        plan, base, grid = {"file": row["file"]}, folder, shots.MOVIE_GRID
    else:
        plan, base = read_json(source, "plan"), source.parent
        if not isinstance(plan, dict) or not isinstance(row.get("set", {}), dict):
            raise ValueError("a plan and its set are JSON objects")
        check_set(kind, plan, own, row.get("set", {}))
        made = plan.pop("cues", {})
        plan = localize({**plan, **row.get("set", {})}, events, zero, cues)
        now = {cue: timeline.frame_at(cue[1:], events) - zero for cue in made}
        late = [f"{cue} on frame {f}, which is now frame {now[cue]}" for cue, f in made.items() if now[cue] != f]
        if late:
            raise ValueError(f"{source.name} was made with {' and '.join(late)}. "
                             "Run moves expand on its moves file again")
        for name, value in (("width", size[0]), ("height", size[1]), ("fps", fps)):
            if plan.setdefault(name, value) != value:
                raise ValueError(f"{source.name} has {name} {plan[name]}, but the film has {value}")
        if kind == "body":
            stage.check_keys(plan)
            total = motion.integer(plan["frames"], 1)
        else:
            _, _, total, _, tracks, _ = motion.parse_plan(plan, base, kind)
        grid = shots.MOVIE_GRID if tracks and any(t["video"] for t in tracks) else shots.GRID
        if offset + length > total:
            raise ValueError(f"needs plan frames {offset} to {offset + length - 1}, "
                             f"but {source.name} has only {total}")
    code = {name: hashes(file) for name, file in film.engines[kind].items()}
    style = {"size": size, "fps": fps, "encoder": shots.ENCODER}
    parts = []
    for a, b in shots.split(offset, offset + length, grid):
        seen = shots.view(kind, plan, base, a, b, hashes, tracks, [offset, offset + length - 1])
        parts.append((a, b, digest([kind, style, code, [a, b], seen])))
    tracked = None
    if kind == "body":
        tracked = digest(["tracks", code, shots.performance(plan, base, hashes)])
    names = sorted(shots.named_files(plan, base))
    return SimpleNamespace(
        id=row["id"], kind=kind, row=row, start=start, length=length, offset=offset, zero=zero,
        plan=plan, base=base, cues=cues, parts=parts, tracks=tracked,
        inputs=[source, *((base / n).resolve() for n in names)],
        facts={"kind": kind, "format": style, "engine": code, "plan": plan, "first frame": offset,
               "length": length, "files": {n: hashes((base / n).resolve()) for n in names}})


def read_film(path):
    """Load and check a film file. The result names every part, without drawing anything."""
    path = Path(path).resolve()
    doc = timeline.checked(read_json(path, "film"), FILM, "film")
    for name, low in (("width", 2), ("height", 2), ("fps", 1)):
        if type(doc.get(name)) is not int or doc[name] < low:
            raise ValueError(f"film: {name} must be a whole number, {low} or more, got {doc.get(name)!r}")
    width, height, fps = doc["width"], doc["height"], doc["fps"]
    if width % 2 or height % 2:
        raise ValueError("film: H.264 needs even width and height")
    inputs, events, length = [path], {"film.start": 0}, doc.get("frames")
    if "timeline" in doc:
        cues, base = doc["timeline"], path.parent
        if not isinstance(cues, (dict, str)):
            raise ValueError(f"film: timeline must be an object or a file name, got {cues!r}")
        if isinstance(cues, str):
            file = (base / cues).resolve()
            inputs.append(file)
            cues, base = read_json(file, "timeline"), file.parent
        solved = timeline.resolve({"fps": fps, **cues}, base)
        if solved["fps"] != fps:
            raise ValueError(f"the timeline runs at {solved['fps']} fps, but the film at {fps}")
        inputs += [(base / c["audio"]).resolve() for c in cues.get("cues", []) if "audio" in c]
        events = solved["events"]
        if length not in (None, events["film.end"]):
            raise ValueError(f"frames is {length}, but the timeline ends at {events['film.end']}")
        length = events["film.end"]
    if length is None:
        raise ValueError('film: give "frames" or a "timeline"')
    if type(length) is not int or length < 1:
        raise ValueError(f"film: it needs at least one frame, got {length!r}")
    events["film.end"] = length
    if not isinstance(doc.get("shots"), list) or not doc["shots"]:
        raise ValueError("film: list at least one shot")
    film = SimpleNamespace(path=path, size=[width, height], fps=fps, frames=length, events=events,
                           inputs=inputs, hashes=Hashes(), audio=None, shots=[],
                           engines={k: {**engine(m), "nb3_shots.py": Path(shots.__file__).resolve()}
                                    for k, m in shots.ENGINES.items()})
    if "audio" in doc:
        if not isinstance(doc["audio"], str):
            raise ValueError(f"film: audio must be a file name, got {doc['audio']!r}")
        film.audio = (path.parent / doc["audio"]).resolve()
        if not film.audio.is_file():
            raise ValueError(f"film: missing audio file {doc['audio']}")
        inputs.append(film.audio)
    earlier = {}
    for row, (start, count) in zip(doc["shots"], tile(doc["shots"], events, length)):
        try:
            shot = read_shot(row, start, count, film, earlier)
        except PLAN_ERRORS as err:
            raise ValueError(f'shot "{row["id"]}": {plain(err)}') from err
        earlier[shot.id] = shot
        film.shots.append(shot)
        inputs += shot.inputs
    return film


def plain(err):
    return f"missing field {err}" if isinstance(err, KeyError) else str(err)
