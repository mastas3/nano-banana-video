# Long films

A film file lists shots. Each shot points at a motion, body or video plan and says when it starts. The renderer draws only the parts that changed, on a few processes at once, and joins them without encoding the picture again. Memory use does not grow with the length of the film. No network or model key is needed.

## Try it

```bash
python3 examples/film.py                                   # build out/film and render five shots
python3 scripts/nb3_video.py film out/film/film.json --status    # everything is ready
```

Open `out/film/film.mp4`. Now change `camera_yaw` of the shot `low` in `out/film/film.json`, look at `--status`, and render again. Only that shot is drawn. Its movement is not simulated again, because the camera does not touch it.

```bash
python3 scripts/nb3_video.py film out/film/film.json -o out/film/film.mp4
```

## Time the story first

Write what must be true between moments, not frame numbers. Save this as `timeline.json`.

```json
{
  "fps": 60,
  "cues": [
    {"id": "bell", "audio": "bell.wav"},
    {"id": "strike", "seconds": 0.3},
    {"id": "rest", "seconds": 1.8}
  ],
  "rules": [
    {"name": "answer the bell", "from": "bell.end", "to": "strike.start", "min": 1.1, "max": 1.1},
    {"from": "strike.end", "to": "rest.start", "min": 1.2}
  ],
  "length": {"max": 12}
}
```

```bash
python3 scripts/nb3_video.py timeline timeline.json -o frames.json
```

- **Cues** last a number of `seconds`, or as long as a local `audio` file. Each gives two events, `bell.start` and `bell.end`. The film adds `film.start` and `film.end`, and every cue lies between them. Use names without spaces, `@`, `.` or `+`.
- **Rules** mean that `to` comes at least `min` and at most `max` seconds after `from`. Leave one out for an open end. Use the same number twice for an exact distance. A negative number means before. A `name` is optional and appears in messages.
- **Length** takes `min`, `max`, or one number for an exact length. Without it the film ends with its last cue.
- **The answer** is the earliest schedule that obeys every rule, in whole frames.
- **Slack** is how many frames an event can move later, together with the events tied to it, before the film gets longer. The events with slack 0 decide the length.

Bounds never round past what you asked. `min` rounds up and `max` rounds down. An exact rule uses the nearest frame, so 0.2 s at 60 fps is always 12 frames. If an exact time falls between two frames the solver says which frame it used. A cue ends on the first frame after its sound has finished.

When the rules contradict each other you get the ones on the loop and by how much they miss.

```
The timeline has no solution. These rules contradict each other by 12 frames (0.2 s):
  - rule 1 "breath": strike.start comes at least 30 frames (0.5 s) after now.end
  - rule 3 "hurry": strike.start comes at most 48 frames (0.8 s) after now.start
  - cue "now" lasts 30 frames (0.5 s)
Loosen or remove one of them.
```

If the rules agree in seconds and only the rounding breaks them, the message says so. Give one rule a range of a frame or two.

## List the shots

```json
{
  "width": 960, "height": 540, "fps": 60,
  "timeline": "timeline.json", "audio": "mix.wav",
  "shots": [
    {"id": "hills", "kind": "motion", "plan": "shots/hills.json", "start": 0},
    {"id": "wide", "kind": "body", "plan": "shots/fight.json", "start": "strike.start-65"},
    {"id": "low", "take": "wide", "start": "strike.start+3", "set": {"camera_yaw": -38}},
    {"id": "calm", "kind": "motion", "plan": "shots/calm.json", "start": "rest.start"}
  ]
}
```

Paths are relative to the file that contains them. The film gives its size and frame rate to every plan that leaves them out, and refuses a plan that disagrees.

| Field | Meaning |
|---|---|
| `kind` | `motion`, `continuous`, `hybrid` (see [motion.md](motion.md)), `body` (see [body.md](body.md)) or `clip`. |
| `plan` | The scene file. A `clip` takes `"file": "take.mp4"` instead. It is cropped to fill the frame and its sound is ignored. |
| `start` | A frame, or a cue with an optional shift such as `"strike.start-20"`. Shots fill the film in order. Each one ends where the next starts and the last one ends with the film. |
| `offset` | The first frame of the plan that the shot shows. The default is 0. |
| `take` | The id of an earlier shot. This shot continues the same performance from another angle without a jump in time. Add an `offset` to replay it from another frame. |
| `set` | Top-level fields of the plan to replace, for example `camera_yaw`. To frame a shot by hand while the plan has an automatic camera, set `"camera": null` together with `origin` and `pixels_per_metre`. |
| `end` | Optional check. The film is refused if the shot does not end there. |

A film without a `timeline` needs `frames`, its length. `audio` is one finished mix that starts with the film. It is cut or padded with silence to the length of the picture.

**Cues inside a plan.** Write `"@strike.start+4"` wherever a plan expects a frame number, for example in `f`, `in`, `out` or `frames`. It becomes the plan's own frame number. Shots of one `take` read cues in the same way, so a replay does not shift them. A section length is a duration and cannot be a cue.

**Fights written as moves** read the same cues. Name the film in the moves file, see [moves.md](moves.md). When a cue moves, the film refuses the old fight and tells you to expand it again.

**Drawn characters.** After a render the command lists the frames on which an actor needs another drawing. See [drawings.md](drawings.md).

**Mistakes** are reported before anything is drawn when that is possible, with the shot's id. Examples are an overlap, a shot longer than its plan, an unknown cue and a cue that falls before the plan begins.

## Commands

| Command | Result |
|---|---|
| `nb3_video.py film film.json -o film.mp4` | Draw what is missing, then write the film. |
| `... --status` | List the shots and what is stale. Draws nothing. |
| `... --only low -o low.mp4` | Work on one shot and write it with its own stretch of the sound. Without `-o` it only fills the cache. |
| `... --workers 2` | Number of drawing processes. The default is 4, or fewer on a small machine. The film is the same for any number. Expect about 0.3 GB for each at 960x540 and 0.7 GB at 1080p. |
| `... --clean` | Delete cached parts that no film uses any more. Parts of a stopped render are kept. |
| `... --cache folder` | Use another cache folder. Several films can share one. It has to be new, empty or a cache already, any other folder is refused. |

## What the cache does

A shot is drawn in parts of up to 60 frames, or 240 when it contains video. Each part is an H.264 file in `.film-cache` beside the film file. Its name is a hash of everything that shapes its pictures: the resolved plan, the bytes of the drawings on screen, the source of the engine, the size, the frame rate, the frame range and the encoder settings. Dates, folders and the position in the film are not in it.

- Moving a shot in the film costs nothing. Making it longer adds parts at the end.
- Editing a key redraws the parts near that key. In a body plan it also redraws every later part, because hair and cloth remember how they got there.
- A body performance is simulated once from frame 0 of its plan, saved, and drawn from any angle. A shot that starts at a later `offset` still gets cloth that has moved since the beginning.
- A plan with a field that the cache does not know is hashed as a whole, so a new feature cannot leave a stale picture.
- Every part has a checksum and is decoded once when it is made. A damaged or missing part is drawn again.
- You can stop a render at any time. Finished parts stay and the same command goes on from there.

A part that contains video decodes its source from the beginning to land on the exact frame. For a shot deep inside a long recording, cut a shorter file first. The versions of Pillow, NumPy and FFmpeg are not in the hash. Delete `.film-cache` after upgrading them if you want every frame from the same version.

## Read the status

```
film.json: 492 frames at 60 fps, 8.20 s
  hills    motion             0-132  3/3 parts  ready
  wide     body             133-200  2/2 parts  ready
  low      body             201-287  0/2 parts  stale: plan.camera_yaw was -38, now -30
  lantern  motion           288-383  0/2 parts  stale: file ../top.png changed
  calm     motion           384-491  1/2 parts  stale: length was 108, now 120
```

The columns are the shot, its kind, its frames in the film and how many of its parts can be reused. The reason compares the shot with the last time it was complete. A changed cue is shown with its name. `not drawn before` also covers a first render that was stopped, and `a cached part is damaged` means a checksum failed.
