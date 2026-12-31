# Directing a moving shot

A sheet supplies the changes of silhouette. A path supplies travel. A joint supplies contact. Use all three when the action calls for them. The renderer works locally with Pillow and FFmpeg. No API, video model or GPU is required.

## Try the four-second chase

From the repository root, run the following commands.

```bash
python3 -m pip install -r requirements.txt
python3 examples/clockwork.py
```

Open `out/clock/chase.mp4`. The demo reuses the included clockwork frog, draws a lamp on a mechanical arm, and writes an editable `out/clock/scene.json` plus `review.json`. The frog takes off in one section and lands in the next. Move a lamp goal in the JSON and rerender with the command below.

```bash
python3 scripts/nb3_video.py continuous out/clock/scene.json -o out/take.mp4 --report out/qa.json
```

## Plan the performance

For curved prop contacts and landmark stabilization, see [the worked example](contact.md).

1. Write the action in verbs. For a handoff, identify the last frame of approach, first contact, change of weight and release. Decide whose view matters. Leave room for the action and keep the camera still if the gesture carries the shot.
2. Ask the image generator for a clean plate and a separate sheet for each actor. Give it an approved reference and an ordered pose list. More drawings around contact and turns usually help more than extra drawings during a hold.
3. Slice and inspect each sheet. Check the face, number of fingers, prop size, planted foot and light direction. Align feet to the same baseline. Reorder or replace broken poses. A walking crowd needs distinct people and staggered steps.
4. Block the shot at delivery fps. Start with rough poses. Add independent foreground occlusion, weight shifts, cloth or a second action only where they help the story. Use explicit attachment points for props.
5. Check full speed, then step through the joins. If a shot fails, repair the relevant drawing, anchor, movement path or timing. The engine does not infer new anatomy, in-between drawings, hidden surfaces or collisions from one picture.

A sample sheet prompt follows.

> Draw the same worker in eight successive side views, approaching, planting a foot, leaning down, touching a basket, gripping, lifting, straightening and settling. Two rows of four equal invisible cells in reading order. Match the reference, lens, size and lighting. Keep the whole body and basket inside each cell with margins. Flat vivid magenta background without shadows. No grid lines or lettering.

## Describe the shot

Save this example alongside your own three drawings. The arm in this example is part of the drawing.

```json
{
  "width": 1280, "height": 720, "fps": 24,
  "background": "#152534",
  "sections": [{"name":"approach","frames":36},{"name":"offer","frames":60}],
  "layers": [
    {"id":"actor","poses":["step.png","plant.png","present.png"],
     "anchor":[0.5,1],
     "keys":[{"f":0,"x":125,"y":680,"pose":0},
             {"f":30,"x":372,"pose":1},
             {"f":"offer+4","x":411},
             {"f":"offer+12","pose":2}]}
  ]
}
```

| Command | Input and output |
| --- | --- |
| `motion scene.json -o take.mp4` | A frame count or named sections. Each actor has its own keys. |
| `continuous scene.json -o take.mp4` | Requires at least two sections. A single render clock keeps paths, cycles and attachments running across boundaries. To cut, end a layer and start the next at the same boundary. |
| `hybrid scene.json -o take.mp4` | Also accepts layers such as `{"id":"sky","video":"sky.mp4","trim":12}`. It reads local clips, skips 12 frames at project fps, then decodes one frame per active frame. A short source fails the render. Movie sound is ignored. |

Prefix each command with `python3 scripts/nb3_video.py`. Each accepts `--report review.json` and `--audio soundtrack.wav`. The soundtrack is padded or trimmed to the movie duration. Paths inside JSON are relative to that file. Use fresh output paths. The renderer encodes H.264 MP4 with even dimensions, square pixels and optional 48 kHz stereo or mono AAC.

- **Timing** uses zero-based frames at integer `fps` (default 24). Use `frames` or a list of positive-length sections. If both are given, lengths must sum to `frames`. Section names must be unique and omit `+`. An offset like `"offer+4"` means four frames after that section begins. Layer `in` is inclusive and `out` is exclusive. A key at the movie end can shape the approach to that instant.
- **Layers** paint back to front. Give each one a unique `id` and at most one source, either `image`, `poses` or `video`. An empty layer acts as a joint. Images use their native pixel sizes. Use `scale` to fit the canvas. An `anchor` of `[0,0]` pins the upper left, `[0.5,0.5]` the default center.
- **Keys** require increasing `f`. Each property has an independent curve. Root coordinates `x,y` start at the canvas center with positive y down. Angles are clockwise degrees. Scale is positive. Opacity is 0–1. Numeric properties hold their first and last authored values outside the key interval. Layer `ease` accepts `smooth` (default, monotone cubic), `linear` or `hold`.
- **Poses** switch on cue. `pose` starts at index 0. For repeating motion use `"cycle":3` to show each drawing for three frames starting at layer entry. Choose either a cycle or pose keys.
- **Attachments** name an earlier layer as `parent`. A child is placed relative to its parent's pivot, starting at local (0,0). It inherits scale, rotation, visibility and opacity. The parent does not clip it.

### Hold a hand or foot on a target

Give a shoulder joint an `ik` object for two-link inverse kinematics. This example places the hand on a moving handle. Draw both limb segments pointing right with their joint at the left edge. The art length from pivot to pivot must match the supplied lengths.

```json
[
  {"id":"handle","keys":[{"f":0,"x":260,"y":220},{"f":48,"x":400,"y":195}]},
  {"id":"arm","image":"upper.png","anchor":[0,0.5],"keys":[{"f":0,"x":240,"y":160}],
   "ik":{"target":"handle","lengths":[100,90],"bend":1}},
  {"id":"sleeve","parent":"arm.elbow","image":"lower.png","anchor":[0,0.5]},
  {"id":"hand","parent":"arm.tip","image":"hand.png","anchor":[0,0.5]}
]
```

The target and parent must be declared earlier. Choose `bend` of 1 or -1 for the two elbow directions. The solver controls the shoulder angle. Children attached to `.elbow` and `.tip` follow the second segment. Targets beyond reach or inside the minimum radius are clamped to the nearest feasible distance. Keep the target away from the shoulder origin to avoid flipping the bend direction.

The report gives section start frames, thumbnail RGB changes at joins or above a threshold, near-still intervals, counts of frames with a layer outside the canvas, and per-joint counts of unreachable frames. Review these as clues. An intentional cut, an entrance and a dramatic pause can all trigger them. The report cannot grade a performance.

## Headphone sound

Install SciPy for this optional command. Download [compact.zip](https://sound.media.mit.edu/resources/KEMAR/compact.zip) from the [MIT KEMAR archive](https://sound.media.mit.edu/resources/KEMAR.html). Keep it zipped and local. Measurements © 1994 MIT Media Laboratory by **Bill Gardner and Keith Martin**. Credit the authors when using the data in research or commercial applications. The archive is not bundled.

```bash
python3 -m pip install scipy
python3 scripts/nb3_video.py spatial mix.json --hrir compact.zip -o out/mix.wav
python3 scripts/nb3_video.py continuous scene.json --audio out/mix.wav -o out/final.mp4
```

Supply your own WAV files. Here a wingbeat passes close to the right ear.

```json
{
  "seconds":4,
  "sources":[
    {"file":"score.wav","db":-7},
    {"file":"wing.wav","at":0.55,"db":-12,
     "path":[[0,-2,1,0.4],[0.5,0,0.55,0.25],[0.8,0.38,0,0.1],[1.3,2,-1,0.35]]}
  ]
}
```

Each row is `[seconds since cue start, metres right, metres forward, metres up]`. Begin at zero and increase time. Position is linearly interpolated and held after the last point. Keep paths at least 5 cm from the listener, including between points. A single row gives a fixed location. Position does not change source duration. Provide enough audio and leave room for the tail.

Without a path, the input retains its stereo placement. With a path, it is folded to mono and filtered for each ear using interpolated measurements, changing propagation delay at 343 m/s, and inverse-distance gain capped at 2×. The output is 48 kHz floating-point stereo with linked peak protection. The mix ends at the specified duration. Listen in headphones and in mono, check loudness after the final encode, and keep dialogue clear. Direction perception varies across listeners.
