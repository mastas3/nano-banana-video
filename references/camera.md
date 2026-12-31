# Automatic camera for body scenes

The camera keeps every actor, blade tip and piece of cloth inside a safe area on every frame, and moves as little as that allows. It holds still, then makes a steady eased move, then holds again. It reads the whole shot first, so it widens before a blade goes up. No image service is involved.

## Use it

```bash
python3 scripts/nb3_video.py body fight.json -o out/fight.mp4 --tracks out/fight.npz
python3 scripts/nb3_video.py camera fight.json --tracks out/fight.npz -o out/camera.json
```

Without `--tracks` only the joints are followed, after any `dynamics` correction, which is faster and ignores hair and cloth. The result holds one `origin` and one `pixels_per_metre` per frame, the same path as `centre` and `half_height` in metres, and a report.

The defaults need no tuning. To direct the shot, add a `camera` object to the scene.

```json
"camera": {
  "stillness": 2,
  "spans": {"rival": [0, 400]},
  "pins": [{"f": 206, "half_height": 2.1}],
  "zoom": [1.1, 4]
}
```

**A close-up by hand.** In a film, give the shot `"set": {"camera": null, "origin": [300, 640], "pixels_per_metre": 420}`. With the automatic camera on, `origin` and `pixels_per_metre` change nothing, so a film refuses them. Or keep the camera and let it cut people off: `{"camera": {"zoom": [null, 0.8], "relax": true}}`.

## Directions

| Option | Meaning |
|---|---|
| `stillness` | The camera ignores any change that is over within this many seconds, unless somebody would leave the safe area. Default 2. |
| `ease` | Seconds that a free move takes from standstill to standstill. Default 1. |
| `lead` | Compose for where the action will be this many seconds from now. This gives a runner room in front. Default 0.25. |
| `pace` | Comfortable speed in frame heights per second. Faster only when framing demands it or the action keeps moving faster. Default 0.75. |
| `balance` | Share of the spare room on the left and below. Default `[0.5, 0.35]`. |
| `margin` | Safe margin as a share of the frame. One number, or `left`, `right`, `top` and `bottom`. Default 0.08. |
| `zoom` | Smallest and largest half-height of the view in metres. Either may be `null`. |
| `bounds` | Left, bottom, right and top of the plate in metres. The view never shows more. |
| `pins` | Exact `centre`, `half_height` or both on a frame `f`. |
| `spans` | First and last frame on which an actor has to be visible. On all other frames the actor may enter or leave. |
| `cloth` | Share of each hair or cloth piece, from its attachment, that must stay visible. Default 1. |
| `ground` | Floor height that stays visible under each actor, so that a leap reads as height. Default 0, `null` to turn it off. |
| `relax` | Return a path even when the limits cannot hold everybody. |

Half-height is half of the picture height in metres. A standing adult needs about 1.1, two fighters at arm's length about 2.

A scene with a `plate` stays inside the area that the plate covers under the scene's fixed `origin` and `pixels_per_metre`. Paint a plate larger than the first view and set `bounds` to give the camera room.

## Direct the shot

1. Solve with no options and look at a contact sheet.
2. Set `spans` for every exit. An actor who runs away without one pulls the view wide until the last frame.
3. If the camera fusses, raise `stillness`. If it feels late or distant, lower it. For a single leap in the middle of a shot, 3 or 4 holds wide from the start and avoids zooming out and in again.
4. Pin the frame that sells the shot, such as the clash. The rest of the path eases into it.
5. Solve each side of a cut on its own. From Python, `plan_camera(doc, tracks, first=120, last=299)` solves one shot of a longer performance.

## When it refuses

An impossible frame stops the solve and is named with its cause.

> frame 0: camera cannot frame this, hero.ankle_l and rival.ankle_l are 11.15 apart across the frame and need a half-height of at least 3.733 but the zoom limits need a half-height of at most 3.1

Widen the limit, end a span earlier or lower the margin. With `"relax": true` points may pass the safe area. The worst overshoot is the least that the limits allow, frames within `ease` seconds can use a fading part of it, and the report counts them in `violations`, `worst_overshoot` (metres) and `worst_frame`.

## Python

```python
from nb3_camera import body_points, solve_camera, stage_view, overshoot, plate_boxes

points, names = body_points(tracks, yaw=18, actors=doc["actors"])
camera = solve_camera(points, 16 / 9, fps=60, names=names)
origin, ppm = stage_view(camera, 1920, 1080)
```

`solve_camera` accepts any points of shape (frames, points, 2) in metres with +Y up, so props and custom rigs work too. Use NaN or a boolean `mask` where a point does not exist. `overshoot` measures the returned camera against the points, and `plate_boxes` gives the plate crop per frame.

## How it works

With centre c and half-height h, "point p is inside the safe area" is a linear inequality, so the framing rule is exact. The path minimises a sum of absolute values: velocity, acceleration, jerk, distance from the preferred composition, and size. Absolute values give true holds and steady pans where squares would drift. Movement counts relative to the size of the view. That size comes from a first solve, and the second solve also raises the price of tiny corrections.

The solver is an interior-point method. Three frames form one block of a block tridiagonal system, which is reduced level by level in batched NumPy calls. Time grows in proportion to length: about 0.5 seconds for 1,800 frames, 2.4 for 6,000 and 9 for 18,000 on an Apple laptop.

## Limits

- It frames extremes, not meaning. It does not know who matters, does not cut, and does not use thirds or eye lines. Use `pins`, `balance` and `spans` for that.
- One view per frame with the scene's fixed `camera_yaw`. No perspective and no handheld shake.
- A sudden entrance far away forces a fast zoom, because the newcomer has to be visible on the first frame of the span. Start the span later, or cut.
- Joint thickness matches the preview figure. Larger heads, hats and props need their own points.
