# Body motion, hair and cloth

Draw the faces and environment with Nano Banana. Author the movements in a body scene. The local renderer previews them with an articulated figure and optional profile artwork. It can export every 3D joint and simulated point for a custom renderer.

## Reproduce the fencer

Install NumPy, Pillow, FFmpeg and ffprobe. Run from the checkout root.

```bash
python3 -m pip install -r requirements.txt
python3 scripts/nb3_video.py body examples/body.json -o out/body.mp4 \
  --report out/body.json --tracks out/body.npz
```

![Offline demo of the fencer](../examples/fencer.gif)

The [scene](../examples/body.json) uses a wind-up, a step with both feet off the ground, a planted strike and a recovery. In the final hold, the scarf and locks settle independently. No network access, model key or video generator is needed to render it.

## Direct the shot

1. Identify contact frames before timing the travel. Place each ankle at the same world coordinates across a planted interval. Put the pelvis and both legs within reach. Raise the trailing heel during flight. Use a deliberately fixed camera for the first check.
2. Ask for a clean environment plate and a separate side profile with neutral lighting, no trailing locks, and an unobstructed silhouette. For example, request an adult fencer looking to the right with hair tied back, cropped below the jaw, on a uniform green background. Convert the profile to a transparent PNG and inspect the edges. Keep extra room around the combatants for weapons, leaps and fabric.
3. Add the background using the scene's `plate` field and use `head` on each actor. Paths are relative to the plan. The profile is mirrored when facing left. Use different shots or a custom renderer to change the drawing during a turn.
4. Bake the shot in frame order. Use the report to check joint reach, cloth strain and root attachment. Inspect silhouettes, crossed limbs and floor clearance in motion. Check the actual contact point for each prop. For a held grip on a moving circular prop, see [the contact guide](contact.md).
5. Render the main shot and create an alternate angle from the same tracks. Reset at cuts or teleportation. Preserve simulation state across a continuous take.

## Scene format

The body plan is independent of the image manifest. It specifies an even `width` and `height`, a positive whole `frames` count, an optional `fps` (default 60) and a nonempty `actors` array. Lengths are metres. Time in keys uses integer frames starting at zero. Y points up, Z points toward the viewer and X points right. Camera projection is orthographic.

| Field | Meaning |
|---|---|
| `origin` | Canvas pixel coordinates of world zero. Defaults to the horizontal midpoint at 87% height. |
| `pixels_per_metre` | Camera magnification. Defaults to height divided by 2.7. |
| `camera_yaw` | Viewing angle in degrees. The default of 12 reveals depth between shoulders. |
| `plate`, `background` | Optional local plate, cropped to fill the frame, or a solid color. |

Actors paint in array order. Use a unique identifier such as `fencer` for `id`. Each actor has `keys`, an optional positive `scale`, a `pieces` array and a `physics` block. Preview options include `sword` (boolean), `head` (profile path), `head_width` (metres at unit scale), `color`, `hair_color` and `trim`.

### Key channels

Each key needs an increasing integer `f`. Omit unchanged channels. Each channel is interpolated separately with monotone cubic Hermite curves and held outside its keyed range. Use unwrapped degrees, for example 0 to 360 for a full revolution. With yaw and roll zero, a direction of 0 points forward along +X and 90 points up.

| Channel | Values |
|---|---|
| `root` | World XYZ of the pelvis. |
| `yaw`, `roll` | Heading and whole-body rotation, including flips. |
| `lean`, `twist`, `nod` | Torso forward tilt, shoulder twist and head elevation. |
| `arm_l`, `arm_r`, `leg_l`, `leg_r` | Four angles each. Upper elevation, lower elevation, upper lateral angle, lower lateral angle. Both elevations use the base frame. |
| `ankle_l`, `ankle_r`, `wrist_l`, `wrist_r` | XYZ targets in world space. Once keyed, each target takes over that limb for the shot. The two-bone solve uses a pole for the knee or elbow. |
| `foot_l`, `foot_r` | Toe pitch relative to the body base. |
| `blade`, `blade_depth` | Sword pitch and lateral rotation from the left wrist. The blade is 1.055 metres at unit scale. |
| `wind` | World XYZ acceleration in metres per second squared. Gravity is added separately. |

The arm lengths are 0.316 and 0.281 metres and the legs are 0.451 and 0.441 metres at unit scale. Out-of-reach targets fail by default. An actor with `allow_miss: true` gets the nearest reachable result and a reported error. Check the error before using the shot.

### Secondary motion

Each piece has a `type` of `hair`, `scarf`, `cape` or `skirt`. Hair is a one-column chain attached at the head. The other types are grids attached at the neck, chest and pelvis respectively. Set `offset` (attachment-local XYZ), `length`, `width`, `angle` (initial pitch), `rows`, `cols` and `drag` (wind multiplier). Preview controls are `color`, `shade` and `front`. Vary the roots, lengths, angles and drag for distinct locks.

The solver predicts particle positions with velocity, damping, gravity and wind. Extended position-based dynamics (XPBD) then solves length, diagonal shear and two-edge bending constraints. Compliance is divided by the squared step duration. The solver pins the top row, projects free points outside head and torso capsules and keeps them above the ground.

| Physics option | Starting value and use |
|---|---|
| `substeps`, `iterations` | Defaults of 4 and 10. Start at 6 and 12 for rapid motion. Increase substeps first if an impact stretches the fabric. |
| `preroll` | Settle for this many frames at the initial pose before recording. Defaults to 0. |
| `ground` | Floor height for free cloth and hair points, default 0. |
| `clearance` | Optional joint floor height. Rotates the blade and toes out of plane and adjusts the knee pole to clear the floor while retaining lengths. Author wrist and ankle positions above the floor. |
| `material` | Optional nonnegative `stretch`, `shear`, `bend` compliances and velocity `damping`. Smaller compliance means stiffer constraints. |

### Inspect the result

The report stores `max_miss_m`, `max_pin_error_m`, `peak_strain` and `peak_frame` per actor at output frames. A strain of 0.02 means 2% change from structural rest length. The NPZ contains `fps`, arrays such as `fencer.wrist_l` of shape (frames, 3) and `fencer.piece_0` of shape (frames, rows, columns, 3). Load with `numpy.load(path, allow_pickle=False)`. For direct Python access use `nb3_body.controls`, `pose` and `bake` from the scripts folder.

This is a kinematic performer with simulated secondary motion. The preview has no automatic body reconstruction, face animation, joint limits, garment self-collision, actor collision or sword combat solver. Plan the hits and confirm them in world space. Inspect for intersections with limbs and props. A hero shot can replace the preview geometry with custom ink, lighting and occlusion using the same tracks.
