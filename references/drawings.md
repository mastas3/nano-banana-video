# Drawings on the figure

A few drawings perform a whole body scene. The tools choose which frames to draw, the artist (Nano
Banana or a person) draws them once, and every frame in between is one of those drawings, cut into
limbs and bent so that its joints sit on the figure's joints. Nothing here calls an image service.

## Round trip

```bash
# 1. Pick the frames. Writes a reference render and a prompt per drawing, and poses.json.
python3 scripts/nb3_video.py poses scene.json -o sheet --tolerance 10 --require 65 \
  --character "a young fencer in a teal jacket"

# 2. Draw. Make one neutral side view of the character first and approve it. Then, for every
#    pose_fNNNN.png (NNNN is the frame), give the image tool that picture first, the character
#    second, and the words of pose_fNNNN.txt. Look at the first result before you make the others.
#    Key the result and save it under the same name in sheet/drawn/.
python3 scripts/nb3_video.py chroma-key raw/f0009.jpg sheet/drawn/pose_f0009.png --color auto

# 3. Lay the marks over the drawings and look at them.
python3 scripts/nb3_video.py drawn sheet/poses.json --fit --check sheet/check.png

# 4. Correct marks in poses.json (see below), check again, then perform.
python3 scripts/nb3_video.py drawn sheet/poses.json --plan scene.json -o out/hero.mp4 --report out/hero.json
```

Use `--tracks body.npz` in steps 1 and 4 when the motion comes from saved tracks. Choose `--count`
for a fixed number of drawings, `--reuse` for walks and other cycles, `--hold` for the shortest time
on one drawing (4 frames unless you say otherwise). `--require` names frames that must be drawn
themselves, such as contacts. A fast hit may not allow 4 frames on its drawing. The error then names the
frame and the `--hold` or `--tolerance` that works.

In a body scene, `"drawings": "sheet/poses.json"` on the actor replaces the mannequin. Cloth, sword,
plate, `"camera": "auto"`, `dynamics` and film files work as usual. Apply `dynamics` before step 1, for
example with the `dynamics` command, so the drawings are made for the corrected motion.

## Add drawings, or change the motion

```bash
python3 scripts/nb3_video.py poses scene.json -o sheet --add 62 118   # also draw these frames
python3 scripts/nb3_video.py poses scene.json -o sheet --add          # only compare with the scene
```

`--add` keeps every drawing whose pose is unchanged, with its marks, `size` and `order`, and lists what is
left to draw. It uses the drawings of the sheet plus the new frames and picks no others. Moving the whole
actor changes no pose. If a joint moved by more than 5 mm against the pelvis, the output says that the
pose of that frame changed and asks for a new drawing under a new name, `pose_f0062_2.png`. The old
picture stays on disk, and the old sheet with its marks is copied to `poses_before_1.json`. A drawing is
only compared with its own frame, so after a change of timing the frames count as changed.

`--redo` chooses again from the start, with `--count` or `--tolerance`. Finished drawings of unchanged
poses stay in the sheet, even when the new choice does not use them. Sheets with the older names
(`pose_03_f0092.png`) still work, because the sheet stores the names.

## Check each drawing

- **Which arm is which.** Image models sometimes swap the near and the far arm when the silhouette is
  almost the same. Compare with the guide before keying and draw that pose again.
- **Same design.** Compare face, clothes and colours with the character picture, or run `drift` on them.
- **An empty answer.** Name the role of each input image. "Edit this mannequin" returned no picture,
  "the first image is a pose guide, the second is the character design" worked five times out of five.

## Mark the joints

`marks` in `poses.json` holds `[x, y]` for 21 joints, in pixels of a picture of the listed `size`.
The drawing may have any resolution with the same shape. `--fit` shifts and scales all marks together
from the silhouettes. Marks that you corrected stay as they are, `--fit --force` replaces them. A
drawing that overlaps its reference by less than 0.65 is not fitted, because it probably shows another
pose (right ones reached 0.83 to 0.88, others 0.5 on average).

In `check.png` red is the character's own left side and blue the right.

- Put shoulders, elbows, wrists, hips, knees and ankles at the centre of the joint, not on the outline.
- `chest` is the point between the shoulders, `neck` the base of the neck, `head` the middle of the
  skull, `gaze` the tip of the nose, `fist` the middle of the hand, `toe` the tip of the foot.
- Mark a hidden joint where it would be behind the body.
- Aim for 4 pixels or better on a 1024 pixel picture. In the test below 4 pixels gave a silhouette
  overlap of 0.93, 8 pixels 0.87 to 0.88, and 16 pixels lost the advantage over holding.

These stop the command, or the film, with the drawing, the frame and the joint:

- a missing mark, or one outside the picture;
- a border that is mostly solid, so the background was not keyed;
- a character that is see-through on more than a tenth of its inside.

An inside with an alpha of 192 or more is made solid when the drawing is read, because a little
transparency there opens gaps between the limbs. Soft edges stay soft. `--check` still writes its picture
when something is wrong and prints the reason on it.

## What bends and what does not

Layers: torso, head, and for each side upper arm, forearm with hand, thigh, calf with foot. A layer
is cut along ink lines and colour edges, starting from the marked bones. Order comes from the depth of
the figure on every frame, or from `"order"` (segments far to near) in an entry of `drawings`. What a
nearer limb hid is filled with the colours beside it. A limb hidden in its own drawing is borrowed,
for that whole span, from a drawing that shows it.

| Motion | Result |
|---|---|
| Limb turning in the picture | Good to about 60 degrees with ink and flat colour, 30 with painted shading. |
| Whole body moving, leaning or rotating | Good, no limit. |
| Body or head turning towards or away from the viewer | Good to about 25 degrees. Then the outline is right and the face looks the wrong way. |
| Limb getting shorter by pointing at the viewer | Good. |
| Limb drawn end on that has to come out | Fails. It stays a stub, at most 1.6 times its drawn length. |
| Arm lifted off the body it was drawn against | Small lifts are good. Larger ones show guessed colours. |
| Backpack, tail, cape, loose hair | Moves with the nearest limb. Leave it out and simulate it. |

The report says so per shot: `asks` lists the frames that want their own drawing and why. Give the worst
one, named in the text, to `poses --add` and draw only that. Ask the artist for the proportions of the mannequin. The joints always go to
the figure's joints, so a drawing with short legs has its legs stretched.

## Measured

`python3 examples/drawings.py out/drawings` paints a character with ink lines, stripes and patches from
the 3D joints, so the true picture of every frame is known. It draws only the chosen frames and guesses
the rest three ways. Averages over the frames between drawings, character about 700 pixels tall:

| Scene | Drawings | Silhouette overlap: hold, hold + pelvis, warp | Colour error of 255: same order |
|---|---|---|---|
| Fencer, 181 frames | 6 | 0.60, 0.72, **0.98** | 53.6, 42.3, **7.3** |
| Walk, 128 frames | 6 | 0.51, 0.70, **0.98** | 65.5, 40.9, **7.3** |
| Half turn on the spot, 91 frames | 6 | 0.92, 0.92, **0.98** | 22.9, 22.9, **10.6** |
| Arm swinging at the camera, 61 frames | 3 | 0.98, 0.98, 0.99 | 4.4, 4.4, 5.1 |

Moving a thin-lined picture by half a pixel already costs 3.7. For comparison, 45 held drawings that move
with the pelvis reach 0.91 on the fencer and 0.93 on the walk. This artist is perfect: it hits every
pose and never changes the design. A generated drawing will be worse on both counts. The limit for painted
shading comes from bending one generated character by eye, not from a measurement.

## With generated drawings

One character and five poses from Nano Banana 3 performed the fencer (181 frames) with cloth and sword.
All five followed the guide closely enough that `--fit` left every mark where it was, and no mark was
corrected by hand. Two of them held an arm differently from the guide. Seen up close, plain patches
replace the quilting of the jacket where an arm was lifted, and a hidden hand is clipped. This was judged
by eye on one flat-coloured character. Painted shading and other body shapes are untested.

## Paint from Python

```python
from nb3_drawn import load_drawings, paint_actor

drawn = load_drawings("sheet/poses.json", ppm)          # once, ppm as in the scene
report = paint_actor(canvas, drawn, t, joints, view, yaw)  # every frame, canvas is an RGB image
```

`view` and `yaw` are the projection and camera angle of `nb3_stage.render`. Paint back cloth first, then
the actor, then front cloth and the sword. `summary(reports)` gives the worst values and the `asks` of a
shot or of a part of one, in frames of the scene. `drawn.check()` reads every drawing the sheet uses and names the
broken ones, before a long render.

Frames can be painted in any order, with the same result. Going forwards is fastest, because only six
drawings stay ready and the one needed last makes room. A zoom is fine. About 70 ms per frame at 700
pixels, plus about 1.5 seconds whenever a drawing is prepared.
