# Long films and physical motion: design

Status: approved direction, built on local branches. Nothing is pushed until the owner says so.

## Why

The skill makes good single shots of up to about a minute. A longer film has to be assembled by
hand-written code, every edit re-renders everything, and body motion ignores gravity. The target is
a 3 to 8 minute story, and fights with several contacts, described in scene files.

Measured on main at 7e7cb04 (Apple silicon, 10 cores, 32 GB):

- `cinema` holds every frame: 206, 414 and 797 MB for 1, 2 and 4 seconds of 1080x1920 at 24 fps.
- `stitch --crossfade` opens one ffmpeg input per image: 648, 1102, 1928 MB for 12, 24, 48 images at 540x960.
- `motion` frames are a pure function of the frame number. Drawing 192 frames in 24-frame chunks on
  six processes gave identical pixels, 3.8 times faster (76 ms per frame serial, six layers, 1080p).
- `body` simulation costs about 3 ms per frame per actor. Drawing is the slow part, not physics.
- A pickled `Fabric` resumes bit-identically. A cold restart is wrong by up to a metre.
- `examples/body.json`, airborne frames 16 to 62: vertical acceleration of a rough centre of mass
  runs from -59.6 to +40.7 m/s2. Real flight is a constant -9.81.
- Choosing 8 drawings by dynamic programming instead of even spacing lowers the average joint gap
  from 4.9 to 3.9 cm. Useful, small. The mesh warp has to carry the rest.

## Goals

1. Memory use independent of film length in every render path.
2. A film file that lists shots. Change one shot and only that shot renders again.
3. Timing written as relations between cues, solved to whole frames, with readable conflicts.
4. Body motion with ballistic flight, supported stance and planted feet.
5. A camera that keeps the action in frame without hand tuning.
6. Drawings that follow the 3D figure between pose changes.
7. A ranked list of the frames most worth a human look.

Non-goals: video diffusion models, automatic story writing, automatic push to any service,
self-collision for cloth, a GUI. Anti-goal: a clever solver that needs more hand tuning than the
numbers it replaces.

## Approaches considered

- One big engine that replaces the current modes. Rejected: breaks existing scene files.
- Generate a custom program per film. That is today's situation, 17 to 42 lines per second of film.
- **Chosen:** small independent modules next to the current engine, joined by a film file. Every
  existing command and scene file keeps working with the same output.

## Rules for every module

- Python 3.9 compatible. NumPy, Pillow and the ffmpeg/ffprobe programs only. SciPy stays optional
  and nothing here may require it.
- One feature per file, aiming at under about 350 lines. Split by concern when larger.
- Deterministic: same input, same bytes. No wall clock, no unseeded randomness.
- Bad input raises `ValueError` with a sentence that names the cue, shot, frame or joint.
- Each module exposes `add_parser(subparsers)` and `command(args)`. `scripts/nb3_video.py` is wired
  during integration only.
- Refuse to overwrite an input file. Write outputs to a temporary file, then `os.replace`.
- Tests use `unittest`, generate their own art, need no network, and finish in about 20 seconds
  per module.
- Units follow `references/body.md`: metres, +Y up, +Z to camera, +X forward, integer frames from 0.

## Modules and contracts

### Streaming (`nb3_video.py`: `cinema`, `stitch`, `parallax`, `caption`)
Pipe frames to ffmpeg one at a time. Keep only the frames a transition needs. Existing scene files
must produce the same decoded frames as before for cinema, parallax, caption and plain stitch.
Crossfaded stitch may differ by at most 2 levels per channel, with the same frame count.

### Timeline (`nb3_timeline.py`)
```json
{"fps": 60,
 "cues": [{"id": "now", "seconds": 1.07}, {"id": "line", "audio": "line.wav"}, {"id": "strike", "seconds": 0.4}],
 "rules": [{"from": "now.end", "to": "strike.start", "min": 0.2, "max": 0.2}],
 "length": {"min": 0, "max": 40}}
```
Events are `<cue>.start`, `<cue>.end`, `film.start`, `film.end`. A rule means
`min <= time(to) - time(from) <= max`; either bound may be omitted. Solve a simple temporal network
in whole frames with Bellman-Ford, so the answer is integral. `resolve(doc, base_dir)` returns
`{"events": {name: frame}, "slack": {name: frames}}` for the earliest schedule. Contradictions name
the rules on the offending cycle.

### Film graph (`nb3_film.py`)
```json
{"width": 1920, "height": 1080, "fps": 60, "timeline": "timeline.json", "audio": "mix.wav",
 "shots": [{"id": "approach", "kind": "motion", "plan": "shots/approach.json", "start": 0},
           {"id": "clash", "kind": "body", "plan": "shots/fight.json", "start": "strike.start-20", "offset": 0},
           {"id": "low", "kind": "body", "plan": "shots/fight.json", "start": "strike.end", "offset": 44, "set": {"camera_yaw": 35}}]}
```
Kinds: `motion`, `continuous`, `hybrid`, `body`, `clip`. Shots tile the film in order; each ends where
the next starts. `offset` is the first frame of the plan that the shot shows, so several angles can
share one continuous performance. Plans may use `"@strike.start+4"` wherever a frame number is
expected; it is converted to plan-local frames. The cache key is a SHA-256 over the resolved plan,
the bytes of every input file, the engine sources, the output format and the frame range, never
absolute paths or dates. Body simulation is baked once in order, cached as tracks, then drawn in
parallel. Encoded shots join without re-encoding. Commands: `film plan.json -o out.mp4`,
`--status` (what is stale and why), `--only id`, `--workers N` (default at most 4).

### Dynamics (`nb3_dynamics.py`)
Input: a body actor's keys plus `"dynamics": {"contacts": [{"foot": "l", "from": 0, "to": 15}], "gravity": 1.0}`.
Contacts may be inferred when omitted. Output: per-frame samples in the format of
`nb3_body.controls`, ready for `nb3_body.bake`. The solver changes the pelvis path (and airborne
ankle targets with it) as little as possible, subject to ballistic centre-of-mass flight, no pulling
on the ground, friction, balance over the support, reach, and exact planted feet. `gravity` below 1
gives longer hang time. `report()` lists before and after.

### Camera (`nb3_camera.py`)
Input: per-frame 2D points that must stay visible (in world units), output aspect, safe margin,
zoom limits, optional plate bounds and pinned frames. Output: `centre (frames, 2)` and
`half_height (frames,)`. Convex problem: every point inside the safe area on every frame, minimising
L1 norms of velocity, acceleration and jerk plus a preference for closer framing.

### Drawings on the figure (`nb3_poses.py`, `nb3_warp.py`)
`nb3_poses` picks which frames to draw by dynamic programming and writes, per chosen frame, a
reference render of the figure, joint pixel positions and a prompt. It never calls an image service.
`nb3_warp` bends one drawing with as-rigid-as-possible mesh deformation so its marked joints meet the
figure's projected joints on each frame, and reports fold-overs.

### Drift (`nb3_drift.py`)
Input: approved character references and a film or frame folder with optional per-shot boxes. Built-in
colour and shape features, optional precomputed embeddings from an `.npz`. Change detection per
character over shots. Output: JSON and a contact sheet of the most suspicious frames.

## Integration order

Streaming, timeline and film graph, camera, dynamics, drawings, drift. Then `body` scenes gain
`"camera": "auto"`, `"dynamics"` and `"drawings"`; `SKILL.md` and `README.md` are updated last.

## Acceptance

- All tests that exist on main still pass unchanged, and `examples/body.json` renders the same bytes.
- Changing one shot in a film re-renders one shot; the rest come from cache.
- The fencer's flight stays within 0.5 m/s2 of the requested gravity with feet planted to 1 mm.
- A private 31 second fight can be described with scene files and far less custom code.

## What changed while building

- **Hang time.** Authored timing is kept, so a lower `gravity` flattens a jump. Hang time needs more frames and a lower `gravity` together.
- **Parts, not shots.** The film cache works on parts of up to 60 frames, or 240 with video. An edit draws only the parts it touches.
- **Crossfaded `stitch`.** Earlier versions dropped images at some frame rates. Every image is kept now, so the frame count differs there.
- **Moves.** The move library was added after this document. It places the hits of a fight after the weight pass, because weight applied to a finished fight pulls the blades apart.
- **Drawings** work for turns of up to about 30 degrees per drawing. Beyond that the tool asks for another drawing.
