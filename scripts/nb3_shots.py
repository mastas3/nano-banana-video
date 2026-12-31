"""Draw one range of one shot. Everything here can change pixels, so its bytes are in every cache key."""

from __future__ import annotations

import bisect
import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

import nb3_motion as motion
import nb3_stage as stage
import numpy as np
from PIL import Image, ImageOps

# The module that draws each kind. Its imports are followed to find the whole engine.
ENGINES = {"motion": "nb3_motion", "continuous": "nb3_motion", "hybrid": "nb3_motion",
           "clip": "nb3_motion", "body": "nb3_stage"}
# A fixed thread count, because x264 output depends on it and the default follows the machine.
ENCODER = ["-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-threads", "2"]
REORDER = 2  # Pictures that this encoder may hold back to code B-frames.
# Parts start at multiples of this many plan frames, whatever the number of workers.
GRID = 60
MOVIE_GRID = 240  # A movie layer decodes from its beginning for every part.

# Fields whose effect on a range is understood. A plan with any other field is hashed whole.
MOTION = {"width", "height", "fps", "frames", "sections", "background", "layers"}
LAYER = {"id", "parent", "in", "out", "image", "poses", "video", "trim", "anchor", "keys", "ease",
         "cycle", "ik", "register"}
VIEW = {"width", "height", "origin", "pixels_per_metre", "camera_yaw", "plate", "background", "camera"}
LOOK = {"sword", "head", "head_width", "color", "hair_color", "trim", "drawings"}
PIECE_LOOK = {"color", "shade", "front"}
ACTOR = LOOK | {"id", "keys", "scale", "pieces", "physics", "allow_miss"}


def split(start, stop, grid):
    """Cut a range at multiples of the grid, so moving one end keeps the other parts."""
    cuts = [start, *range((start // grid + 1) * grid, stop, grid), stop]
    return list(zip(cuts, cuts[1:]))  # noqa: RUF007 (Python 3.9)


def near(keys, start, stop):
    """The keys that shape frames start to stop - 1. The spline looks two keys past each end."""
    out = {}
    for name in sorted({n for k in keys for n in k} - {"f"}):
        rows = [[k["f"], k[name]] for k in keys if name in k]
        times = [f for f, _ in rows]
        first = max(0, bisect.bisect_right(times, start) - 2)
        out[name] = rows[first : bisect.bisect_right(times, stop - 1) + 2]
    return out


def pose_sheet(value, base):
    """The drawings that an actor's pose sheet names, relative to the plan."""
    name = value.get("drawings")
    if not isinstance(name, str):
        return []
    sheet = (base / name).resolve()  # Drawings lie beside the real file, not beside a link to it.
    if not sheet.is_file():
        raise ValueError(f"missing pose sheet {name}")
    files = []
    for item in json.loads(sheet.read_text(encoding="utf8"))["drawings"]:
        file = sheet.parent / item["drawing"]
        files.append(os.path.relpath(file, Path(base).resolve()))
        if not file.is_file():
            raise ValueError(f"missing drawing {item['drawing']} of {name}")
    return files


def named_files(value, base):
    """Every string in a plan that names an existing file, as authored."""
    if isinstance(value, str):
        with contextlib.suppress(OSError, ValueError):  # A long note is not a file name.
            if value and (base / value).is_file():
                return {value}
        return set()
    more = set(pose_sheet(value, base)) if isinstance(value, dict) else set()
    rows = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return more.union(*(named_files(v, base) for v in rows))


def content(value, base, hashes):
    """The plan with every file name replaced by the hash of that file."""
    if isinstance(value, dict):
        out = {k: content(v, base, hashes) for k, v in value.items()}
        drawn = pose_sheet(value, base)
        if drawn:
            out["drawings"] = [out["drawings"], *(hashes((base / f).resolve()) for f in drawn)]
        return out
    if isinstance(value, list):
        return [content(v, base, hashes) for v in value]
    if named_files(value, base):
        return {"sha256": hashes((base / value).resolve())}
    return value


def layer_view(row, track, start, stop, hashes):
    """What one drawn layer contributes to a range: nearby keys and the drawings on screen."""
    look = {k: v for k, v in row.items() if k not in ("image", "poses", "video", "keys", "in", "out")}
    a, b = max(start, track["start"]), min(stop, track["end"])
    if "register" in row:  # Registration is solved over the whole layer.
        look.update(keys=track["keys"], span=[track["start"], track["end"]])
    else:
        look["keys"] = near(track["keys"], start, stop)
    files, loop = track["files"], track["cycle"]
    if a < b and files:
        pose = track["curves"][-1]
        if loop:
            shown = {(t - track["start"]) // loop % len(files) for t in range(a, b)}
        else:
            shown = {pose(t) for t in range(a, b)}
        look["drawn"] = {str(i): hashes(files[i]) for i in shown}
        # Cycles and movies count from the frame where the layer enters.
        look["shown"] = [track["start"] if loop or track["video"] else a, b, len(files) if loop else 0]
        look["movie"] = track["video"]
    elif not files:  # Without a picture it can still place children, which vanish outside its span.
        look["active"] = [a, b] if a < b else None
    return look


def view(kind, plan, base, start, stop, hashes, tracks=None, span=None):
    """Everything in a plan that can change these frames, without names of files or folders.

    span is the first and last plan frame of the shot. An automatic camera is solved over
    all of it, so every part depends on the whole performance and on where the cuts are.
    """
    if kind == "body" and plan.get("camera") is not None:
        return {"plan": content(plan, base, hashes), "span": span}
    if kind in ("motion", "continuous", "hybrid"):
        rows = plan["layers"]
        if set(plan) <= MOTION and all(set(row) <= LAYER for row in rows):
            return {"background": plan.get("background"),
                    "layers": [layer_view(r, t, start, stop, hashes) for r, t in zip(rows, tracks)]}
    if kind == "body" and set(plan) <= VIEW | {"fps", "frames", "actors"}:
        cast = plan["actors"]
        if all(set(actor) <= ACTOR for actor in cast):
            # Cloth remembers the past, never the future.
            seen = {k: v for k, v in plan.items() if k != "frames"}
            seen["actors"] = [{**a, "keys": near(a["keys"], 0, stop)} for a in cast]
            return content(seen, base, hashes)
    return content(plan, base, hashes)


def performance(plan, base, hashes):
    """The part of a body plan that moves joints and cloth. Cameras and colours can share it."""
    moves = {k: v for k, v in plan.items() if k not in VIEW}
    moves["actors"] = [
        {**{k: v for k, v in actor.items() if k not in LOOK},
         "pieces": [{k: v for k, v in p.items() if k not in PIECE_LOOK} for p in actor.get("pieces", [])]}
        for actor in plan["actors"]
    ]
    return content(moves, base, hashes)


def bake(job):
    """Simulate a whole performance in order into one array with a row per frame."""
    plan, out, layout, stats, notes = job["plan"], None, None, {}, {}
    moves, frame = stage.perform(plan, notes), 0
    try:
        for frame, cast in enumerate(moves):
            row = np.concatenate([np.ravel(v) for joints, panels, _ in cast for v in (*joints.values(), *panels)])
            if out is None:
                layout = [{"joints": list(joints), "panels": [p.shape for p in panels]}
                          for joints, panels, _ in cast]
                out = np.lib.format.open_memmap(job["out"], "w+", np.float64, (plan["frames"], len(row)))
            out[frame] = row
            for actor, (_, _, checks) in zip(plan["actors"], cast):
                stage.record(stats, actor["id"], frame, checks)
    except ValueError as err:
        raise ValueError(f"plan frame {frame + (out is not None)}: {err}") from err
    out.flush()
    for name, note in notes.items():
        stats[name]["dynamics"] = note
    return {"layout": layout, "checks": stats}


def table(rows, layout, names):
    """The whole simulated performance as named tracks, for the automatic camera."""
    out, at = {}, 0
    for name, actor in zip(names, layout):
        shapes = [(joint, (3,)) for joint in actor["joints"]]
        shapes += [(f"piece_{j}", tuple(shape)) for j, shape in enumerate(actor["panels"])]
        for part, shape in shapes:
            size = int(np.prod(shape))
            out[f"{name}.{part}"] = np.array(rows[:, at : at + size]).reshape(len(rows), *shape)
            at += size
    return out


def unpack(row, layout):
    """Rebuild what the simulation yielded for one frame."""
    cast, at = [], 0
    for actor in layout:
        joints, panels = {}, []
        for name in actor["joints"]:
            joints[name], at = row[at : at + 3], at + 3
        for shape in actor["panels"]:
            size = int(np.prod(shape))
            panels.append(row[at : at + size].reshape(shape))
            at += size
        cast.append((joints, panels, None))
    return cast


def pictures(job, memo):
    """Yield the images of plan frames start to stop - 1 at the film's size."""
    kind, base, size = job["kind"], Path(job["base"]), tuple(job["size"])
    start, stop = job["start"], job["stop"]
    if kind == "clip":
        for image in motion.clip((base / job["plan"]["file"]).resolve(), job["fps"], start, stop - start):
            image = image.convert("RGB")
            yield image if image.size == size else ImageOps.fit(image, size)
    elif kind == "body":
        plan, rows = job["plan"], np.load(job["tracks"], mmap_mode="r")
        span = None if plan.get("camera") is None else job["span"]
        name = json.dumps([str(base), plan, span])
        if memo.get("name") != name:
            scene = stage.scene(plan, base)
            if span:
                stage.aim(plan, scene, table(rows, job["layout"], [a["id"] for a in plan["actors"]]), *span)
            memo.update(name=name, scene=scene)
        for told in memo["scene"].bent.values():
            told.clear()
        for t in range(start, stop):
            yield stage.picture(memo["scene"], unpack(np.array(rows[t]), job["layout"]), t)
    else:
        _, fps, _, bg, layers, _ = motion.parse_plan(job["plan"], base, kind)
        yield from motion.play(layers, size, fps, bg, start, stop)


def measure(file):
    """Decode a movie. Return how many pictures came out and a hash of its decoder settings."""
    done = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_data_hash", "sha256",
         "-show_entries", "stream=nb_read_frames,extradata_hash", "-of", "json", str(file)],
        check=False, capture_output=True, text=True)
    if done.returncode or done.stderr.strip():
        raise ValueError(f"{Path(file).name} does not decode cleanly: {done.stderr.strip()}")
    stream = json.loads(done.stdout)["streams"][0]
    return int(stream["nb_read_frames"]), stream["extradata_hash"]


def draw(job, memo):
    """Encode one range as a self-contained H.264 file and decode it once as a check."""
    (w, h), fps, count = job["size"], job["fps"], job["stop"] - job["start"]
    call = ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
            "-r", str(fps), "-i", "pipe:0", *ENCODER, "-video_track_timescale", str(fps * 256), job["out"]]
    with subprocess.Popen(call, stdin=subprocess.PIPE) as proc:
        try:
            with contextlib.closing(pictures(job, memo)) as images:
                for image in images:
                    proc.stdin.write(image.tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            with contextlib.suppress(OSError):
                proc.stdin.close()
            raise ValueError("ffmpeg stopped while encoding, the disk may be full") from None
        except BaseException:
            proc.kill()
            raise
        if proc.wait():
            raise ValueError("ffmpeg could not encode this part")
    found, decoder = measure(job["out"])
    if found != count:
        raise ValueError(f"expected {count} encoded frames, decoded {found}")
    meta = {"frames": count, "decoder": decoder}
    bent = {n: r for n, r in memo["scene"].bent.items() if r} if job["kind"] == "body" else {}
    if bent:
        from nb3_drawn import summary

        asks = {name: summary(rows)["asks"] for name, rows in bent.items()}
        meta["asks"] = {name: [{**a, "from": a["from"] + job["start"], "to": a["to"] + job["start"]} for a in found]
                        for name, found in asks.items() if found}
    return meta


def answer(job, memo):
    """Do one job. Mistakes in the plan come back as text for the film command to place."""
    try:
        return {"meta": bake(job) if job["do"] == "bake" else draw(job, memo)}
    except KeyError as err:
        return {"error": f"missing field {err}"}
    except (ValueError, TypeError, AttributeError, OSError, ArithmeticError, Image.DecompressionBombError) as err:
        return {"error": str(err) or type(err).__name__}


def serve():
    """Take one JSON job per line and answer each with one line, until the parent goes away."""
    replies = os.fdopen(os.dup(1), "w", encoding="utf8")
    os.dup2(2, 1)  # Nothing else may write into the replies.
    lines, ready = [], threading.Semaphore(0)

    def listen():
        for line in sys.stdin:
            lines.append(line)
            ready.release()
        # The film command ended or was killed. Take a running decoder along.
        if hasattr(os, "killpg") and os.getpgrp() == os.getpid():
            os.killpg(0, signal.SIGKILL)
        os._exit(0)

    threading.Thread(target=listen, daemon=True).start()
    memo = {}
    while True:
        ready.acquire()
        replies.write(json.dumps(answer(json.loads(lines.pop(0)), memo)) + "\n")
        replies.flush()


if __name__ == "__main__":
    try:
        serve()
    except KeyboardInterrupt:
        os._exit(130)
