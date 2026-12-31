"""Long films from a list of shots: draw only what changed, in parallel, and join it."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import nb3_stage
from nb3_cache import Cache, changes
from nb3_crew import run
from nb3_outputs import same
from nb3_reel import join
from nb3_shotlist import PLAN_ERRORS, plain, read_film

WORKERS = min(4, os.cpu_count() or 1)


def reasons(shot, old):
    """Say in words what differs from the last complete film."""
    if old is None:
        return ["not drawn before"]
    now, out = shot.facts, []
    out += [f"engine {n} changed" for n, *_ in changes(old["engine"], now["engine"])]
    names = {*old["files"], *now["files"]}
    out += [f"file {n} changed" for n in sorted(names) if old["files"].get(n) != now["files"].get(n)]
    rest = [(w, a, b) for k in ("kind", "format", "first frame", "length", "plan")
            for w, a, b in changes(old[k], now[k], k)]
    for where, before, after in rest[:4]:
        cue = shot.cues.get(where[5:]) if where.startswith("plan.") else None
        text = [json.dumps(v)[:40] if v is not None else "nothing" for v in (before, after)]
        out.append(f"{where} was {text[0]}, now {text[1]}" + (f" ({cue})" if cue else ""))
    if len(rest) > 4:
        out.append(f"{len(rest) - 4} more changes")
    return out


def status(film, cache):
    """List every shot with how many of its parts are ready, and why the others are not."""
    past, rows = cache.remember(film.path).get("shots", {}), []
    for shot in film.shots:
        states = [cache.look(key)[0] for *_, key in shot.parts]
        why = []
        if set(states) != {"ready"}:
            why = reasons(shot, past.get(shot.id))
            if "damaged" in states:
                why.insert(0, "a cached part is damaged")
            why = why or ["cached parts are missing"]
        rows.append({"id": shot.id, "kind": shot.kind, "start": shot.start, "frames": shot.length,
                     "plan_start": shot.offset, "parts": len(states), "ready": states.count("ready"),
                     "why": why})
    return rows


def draw_missing(film, chosen, cache, room, workers, say):
    """Simulate and draw whatever the cache lacks. Finished parts are kept at once."""
    todo, baking = {}, {}
    for shot in chosen:
        for a, b, key in shot.parts:
            if cache.look(key)[0] != "ready" and key not in todo:
                todo[key] = shot, a, b
                if shot.tracks and cache.look(shot.tracks)[0] != "ready":
                    baking.setdefault(shot.tracks, shot)
    for shot in {s.id: s for s, *_ in todo.values() if s.kind == "body"}.values():
        try:  # Find a missing plate or a bad camera before spending time on the others.
            nb3_stage.scene(shot.plan, shot.base)
        except (*PLAN_ERRORS, OSError) as err:
            raise ValueError(f'shot "{shot.id}": {plain(err)}') from err

    def finish(owners, jobs, verb):
        for done, (job, answer) in enumerate(run(jobs, workers), 1):
            shot = owners[job["key"]]
            if "error" in answer:
                span = f" frames {job['start']} to {job['stop'] - 1}" if "start" in job else ""
                raise ValueError(f'shot "{shot.id}"{span}: {answer["error"]}')
            film.hashes.recheck([*shot.inputs, *film.engines[shot.kind].values()])
            cache.put(job["key"], job["out"], answer["meta"])
            if done == len(jobs) or done * 20 // len(jobs) > (done - 1) * 20 // len(jobs):
                say(f"{verb} {done}/{len(jobs)} parts")

    def job(key, shot, suffix, **more):
        return {"key": key, "plan": shot.plan, "base": str(shot.base), "out": str(room / (key + suffix)), **more}

    finish(baking, [job(k, s, ".npy", do="bake") for k, s in baking.items()], "simulated")
    jobs = []
    for key, (shot, a, b) in todo.items():
        more = {}
        if shot.tracks:
            _, file, meta = cache.look(shot.tracks)
            more = {"tracks": str(file), "layout": meta["layout"],
                    "span": [shot.offset, shot.offset + shot.length - 1]}
        jobs.append(job(key, shot, ".mp4", do="draw", kind=shot.kind, size=film.size, fps=film.fps,
                        start=a, stop=b, **more))
    finish({k: s for k, (s, _, _) in todo.items()}, jobs, "drawn")
    return len(baking), len(todo)


def check_drawings(shots):
    """Name every broken drawing at once, before anything is drawn."""
    sheets = {(s.base / a["drawings"]).resolve() for s in shots if s.kind == "body"
              for a in s.plan["actors"] if a.get("drawings")}
    if sheets:
        from nb3_drawn import load_drawings

        for sheet in sorted(sheets):
            load_drawings(sheet, 100).check()


def wanted(shot, store):
    """One line for each actor whose drawings do not fit some frames of a finished shot."""
    asks = {}
    for *_, key in shot.parts:
        for name, rows in store.look(key)[2].get("asks", {}).items():
            known = asks.setdefault(name, [])
            for row in rows:  # One run of frames may cross from one part into the next.
                if known and row["from"] == known[-1]["to"] + 1 and row["drawing"] == known[-1]["drawing"]:
                    known[-1] = {**known[-1], "to": row["to"]}
                else:
                    known.append(row)
    for name, rows in asks.items():
        spans = ", ".join(f"{r['from']}-{r['to']}" for r in rows[:4]) + (", ..." if len(rows) > 4 else "")
        yield f"{shot.id}: {name} needs another drawing on plan frames {spans} ({rows[0]['ask']})"


def render(plan, output=None, *, only=None, workers=WORKERS, cache=None, say=lambda text: None):
    """Bring a film up to date and write it to output. Returns what was drawn and what was reused.

    `only` limits the work to one shot. With an output it also gives that shot as a
    movie with its own stretch of the soundtrack.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be 1 or more")
    film = read_film(plan)
    chosen = [s for s in film.shots if only in (None, s.id)]
    if not chosen:
        raise ValueError(f'there is no shot "{only}", the film has: {", ".join(s.id for s in film.shots)}')
    store = Cache(cache or film.path.parent / ".film-cache")
    if output is not None:
        output = Path(output).resolve()
        if any(same(output, f) for f in film.inputs) or any(same(store.root, p) for p in output.parents):
            raise ValueError(f"{output.name} is an input or inside the cache, choose another output")
        if output.is_dir():
            raise ValueError(f"{output} is a folder, give the output a file name")
    check_drawings([s for s in chosen if any(store.look(key)[0] != "ready" for *_, key in s.parts)])
    past = store.remember(film.path)
    keys = {k for s in film.shots for k in [s.tracks, *(key for *_, key in s.parts)] if k}
    # From here on --clean leaves these parts alone, even if this run is stopped.
    store.remember(film.path, {**past, "keys": sorted(keys.union(past.get("keys", [])))})
    with store.workspace() as tmp:
        baked, drawn = draw_missing(film, chosen, store, Path(tmp), workers, say)
        if output is not None:
            ready = [store.look(key)[1:] for s in chosen for *_, key in s.parts]
            if len({meta["decoder"] for _, meta in ready}) > 1:
                # One movie has one set of decoder settings, so a mix would play as garbage.
                raise ValueError("some cached parts come from a different ffmpeg and cannot be joined with the "
                                 f"others, delete {store.root} and run again")
            join([(file, meta["frames"]) for file, meta in ready], output, film.fps, tmp, film.audio,
                 chosen[0].start)
    facts = {**past.get("shots", {}), **{s.id: s.facts for s in chosen}}
    store.remember(film.path, {"shots": {s.id: facts[s.id] for s in film.shots if s.id in facts},
                                    "keys": sorted(keys)})
    for shot in chosen:
        for text in wanted(shot, store):
            say(text)
    total = sum(len(s.parts) for s in chosen)
    return {"frames": sum(s.length for s in chosen), "fps": film.fps, "shots": len(chosen),
            "parts": total, "drawn": drawn, "reused": total - drawn, "simulated": baked}


def add_parser(subparsers):
    p = subparsers.add_parser("film", help="Render a long film from a list of shots, reusing finished parts")
    p.add_argument("plan", type=Path, help="Film JSON (see references/film.md)")
    p.add_argument("-o", "--output", type=Path, help="Destination MP4")
    p.add_argument("--status", action="store_true", help="Show which shots are stale and why, draw nothing")
    p.add_argument("--only", metavar="SHOT", help="Work on one shot")
    p.add_argument("--workers", type=int, default=WORKERS, help=f"Drawing processes (default {WORKERS})")
    p.add_argument("--cache", type=Path, help="Cache folder (default .film-cache beside the film file)")
    p.add_argument("--clean", action="store_true", help="Delete cached parts that no film uses any more")
    p.set_defaults(func=command)
    return p


def command(args):
    try:
        if args.status:
            film = read_film(args.plan)
            show(film, status(film, Cache(args.cache or film.path.parent / ".film-cache")))
            return
        if not (args.output or args.only or args.clean):
            raise ValueError("give an output with -o, or use --status or --only")
        if args.output or args.only:
            done = render(args.plan, args.output, only=args.only, workers=args.workers, cache=args.cache,
                          say=lambda text: print(text, file=sys.stderr))
            print(f"{done['frames']} frames in {done['shots']} shots: {done['drawn']} parts drawn, "
                  f"{done['reused']} reused, {done['simulated']} performances simulated"
                  + (f" -> {args.output}" if args.output else ""))
        if args.clean:
            root = args.cache or args.plan.resolve().parent / ".film-cache"
            print(f"Freed {Cache(root).clean() / 1e6:.1f} MB")
    except (*PLAN_ERRORS, OSError) as err:
        raise SystemExit(f"Film error: {plain(err)}") from err
    except KeyboardInterrupt:
        raise SystemExit("Stopped. Finished parts are kept, run the same command to go on.") from None


def show(film, rows):
    print(f"{film.path.name}: {film.frames} frames at {film.fps} fps, {film.frames / film.fps:.2f} s")
    wide = max(len(r["id"]) for r in rows)
    for r in rows:
        span = f"{r['start']}-{r['start'] + r['frames'] - 1}"
        state = "ready" if r["ready"] == r["parts"] else "stale"
        print(f"  {r['id']:<{wide}}  {r['kind']:<10} {span:>13}  {r['ready']}/{r['parts']} parts  {state}"
              + ("" if not r["why"] else ": " + "; ".join(r["why"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_parser(parser.add_subparsers())
    command(parser.parse_args(["film", *sys.argv[1:]]))
