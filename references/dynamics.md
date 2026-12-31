# Weight: jumps, landings and planted feet

Keys on `root` are joined by smooth curves, so a jump has no gravity in it and feet drift. A `dynamics` block on an actor corrects that before the body is drawn. Poses, arms, blade and wind stay as authored. Only `root`, the ankles (or leg angles), the pitch of the feet and, in a flip or turn, `roll` or `yaw` change.

```json
{"id": "fencer", "keys": [], "dynamics": {}}
```

An empty block is enough to start. An actor without the block is left exactly as it was.

From a checkout, `scripts/nb3_dynamics.py` provides `perform(actor, frames, fps)`, which returns samples for `nb3_body.bake` and a report, and `correct_plan(plan)`, which returns a plan with a key on every corrected frame and one report per actor. The `dynamics` command wraps the second one:

```bash
python3 scripts/nb3_video.py dynamics scene.json -o out/scene.json --report out/dynamics.json
```

## Options

| Field | Meaning |
|---|---|
| `contacts` | List of `{"foot": "l", "from": 0, "to": 41}`. Both frames are included. The ankle stands where the authored foot is stillest in that range, or at an optional `"at": [x, y, z]`. Omit the list to have it inferred. |
| `gravity` | 1 is real. It covers the whole scene, standing included. |
| `flights` | Gravity for single jumps: `[{"at": 52, "gravity": 0.6}]`, where `at` is any frame in the air. |
| `friction` | Sideways grip as a share of the vertical push. Default 0.9. |
| `max_force` | The hardest push of the ground in body weights. Default 5. |
| `spin` | `false` keeps the authored `roll` and `yaw` in the air. |

## Work with it

1. Time the jump first. Real gravity ties height to time: 0.37 s in the air rises 16 cm, 0.5 s rises 31 cm, 0.7 s rises 60 cm. The frames you author are kept, the height changes.
2. Read `contacts` and `flights` in the report. Inference looks for low, slow ankles, then keeps the feet down until the rest of the jump can be a real parabola. Write the list yourself when it guesses wrong, when feet land on steps or platforms, or when leg angles let the feet bob by more than 4 cm. For an actor who stands on a raised floor all the time, set `physics.ground` to its height instead.
3. Compare `rise_m` with `authored_rise_m`. For a higher jump add frames. For hang time add frames and lower the gravity. Lower gravity alone makes a flatter jump. `gravity_for_authored_rise` is the value that keeps the drawn height in the drawn time.
4. Check `pelvis_moved`, `notes` and `conflicts`. Frames next to takeoff and landing are held closest to your keys, then other keys on the ground.

A move that legs cannot make stops with a sentence such as:

> the flight on frames 32-112 lasts 1.33 s, so the body must rise 2.19 m and leave the ground at 6.5 m/s. Legs that push with 5 body weights reach 5.9 m/s. Shorten it to 72 frames, set its gravity to 0.90, or raise max_force.

Somebody who stands or walks where no contact was found stops as well:

> frames 0-299 have no foot on the ground at either end, so gravity would carry the body 30.5 m above its drawn path. If somebody stands there, list the contacts, or set physics.ground to the height of the floor (the soles are lowest at 0.31 m). If the body is meant to hang in the air, set the gravity of that flight to 0.0033.

A clip that begins or ends in the air is fine while its path is within half a metre of what gravity asks for.

With `allow_miss: true` on the actor, the closest motion is returned and the sentence goes to `conflicts`. Frames without footing then keep their drawn height.

## How it works

The body gets segment masses from a standard anthropometric table. The solver looks for the path of the centre of mass, not of the pelvis, because swinging legs and arms move one against the other. In flight that path is a parabola by construction. On the ground it has to be possible with a push inside the friction cone, below `max_force`, applied inside the outline of the standing feet, with both hips in reach of the ankles. The pelvis follows from the pose. Airborne feet travel with the body and settle into their contacts.

A flight that turns more than 60 degrees in `roll` or `yaw` keeps its angular momentum, so a tuck turns faster. The legs start and stop the turn on the ground, up to 0.4 s around the flight. A note names a turn whose momentum still varies by more than 10%, and a solution that did not settle.

A foot that leaves the ground rolls over its toe, so its pitch can differ from yours for a few frames.

## Limits

- **Fights and flying.** The body path changes, so a blade or hand that met another actor before may miss by metres afterwards. Write the fight as moves with `meet` (see `moves.md`), which places the hits after the weight pass, or leave weight off for that shot. Leave it off for anyone who hovers or flies. Always read `conflicts` with `allow_miss: true`, because an impossible move is still drawn.
- **Sliding feet** look like a flight when contacts are inferred. List `contacts` for footwork that was not planted when it was drawn.
- Balance treats the body as one mass over the feet. Turning the trunk or swinging the arms does not help it balance, and flights that do not spin do not conserve angular momentum.
- Ankles stay fixed in a contact. The heel does not peel off before a jump. Feet turn with `yaw`, so a turn on the ground pivots them, which the report lists.
- A flight that turns in `roll` and `yaw` together keeps its authored rotation.
- `wrist_l` and `wrist_r` targets stay where they are in the world. If the body moves out of reach, the frames are named.
- Props have no weight. Actors do not push each other.
- Quick footwork is softened. Changes of the push faster than about 3.5 Hz are smoothed.

Sixty seconds at 60 fps take 1.5 to 6 seconds, in proportion to length.
