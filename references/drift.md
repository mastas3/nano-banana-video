# Drift review

`drift` ranks the frames most worth a human look. It does not approve a film.
A listed frame may be fine and an unlisted one may be wrong.

```bash
python3 scripts/nb3_video.py drift review.json -o drift.json --sheet drift.png
```

```json
{"characters": [{"name": "mira", "refs": ["refs/front.png", "refs/run.png"],
                 "cels": "cels/mira",
                 "palette": {"jacket": "#2870aa", "scarf": "#cc2e2e"}}],
 "film": "film.mp4", "fps": 24,
 "shots": [{"id": "approach", "start": 0, "end": 48,
            "characters": {"mira": {"box": [100, 40, 320, 300], "mask": "masks/approach"}}}]}
```

- `refs`: approved drawings, ideally 4 to 8 poses, transparent. One works, but the noise
  floors then replace the measured spread. A reference without a readable figure is not used
  and appears under `warnings`. If none is left, the command stops.
- `cels`, `film` (or `frames`, a folder) and `palette` are optional. Give `cels` or a film.
  Set `"cels_have_lighting": true` if cels are already graded.
- Shot `end` is exclusive. Per character give one of: `mask` (an image of the box or frame,
  or a folder of `000123.png` per film frame), `plate` (the same background without the
  character, same grade, static camera), or `box` alone.
- `embeddings`: an `.npz` computed elsewhere. Array `ref:<name>` is n by d; queries are
  `<name>:<frame>`, `<name>:<shot id>` or `<name>:<cel file name or stem>`.
- All images of a `frames` folder must have one size. The error names the first that differs.
- Outputs may not replace an input or lie among the frames. Keep the sheet out of the cels
  folder as well, or it is read as a cel next time.
- `freeze_seconds` (default 0.5) sets how long a held picture is reported.

## Which input to trust

1. Cels before they enter the film. Most reliable and takes about a second.
2. Film with masks or plates.
3. Film with a box only: the background is guessed from the box edge. Use it on plain
   backgrounds only. On a generated busy stage it listed 22 of 23 clean shots.

A character without a readable figure appears under `unchecked`, not as a pass.
Black, flash, jump and frozen checks always run on the film.

## What it compares

Colour in CIELAB after removing one global light or grade gain per channel, share and
colour of each key costume colour, a sliced Wasserstein distance, and a coarse outline.
Each shot is compared with the approved drawings, never the previous shot. A score above
1.0 is beyond both the spread among the drawings and a fixed noise floor. A CUSUM over
shots (in film or file-name order) reports slow drift under `drift`.

## Measured on generated art

One flat-colour character with six approved poses, random poses and, for film, per-shot
exposure, warm or cool tint and gamma over random backgrounds, with plates. Thresholds
were chosen on seeds 101-105; these numbers come from other seeds. The test lighting is the
kind of change the tool models, so real grades will likely do worse.
Reproduce with `python tests/drift_art.py` (`--seeds`, `--mode`, `--clean`, `--sweep`).

| Share of faulty shots listed | cels (4 seeds) | film with plates (2 seeds) |
|---|---|---|
| jacket hue turned 3 / 5 / 8 degrees | 0 / 100 / 100% | 38 / 72 / 100% |
| scarf shrunk by 25 / 40% or more | 0 / 98-100% | 0 / 100% |
| head enlarged 1.2 / 1.35 / 1.5 times | 2 / 0 / 100% | 0 / 0 / 97% |
| body width 1.2 / 1.35 / 1.45 / 1.6 times | 0 / 33 / 77 / 100% | 0 / 56 / 88 / 100% |
| body width 0.7 times | 8% | 12% |
| clean shots listed | 1% | 3% |

| Total hue drift over ten shots | 3 | 4 | 6 degrees or more |
|---|---|---|---|
| CUSUM alarm, cels | 0 of 4 | 0 of 4 | 4 of 4 |
| CUSUM alarm, film | 0 of 2 | 1 of 2 | 2 of 2 |

No CUSUM false alarm appeared in clean 36-shot sequences.

Full 36-shot films (864 frames, 13 faulty shots including a 30 degree drift, one black
frame, one 16 frame hold): in 6 runs the hue, scarf, drift, black and hold faults were all
listed, the 1.35 head was missed every time, 0 or 1 of 23 clean shots was listed, and a
reviewer had 13 to 15 frames to open. Four clean films gave 2, 4, 0 and 0 entries.
Eight clean cel sets of 36 gave 3, 1 and then none.

## What it cannot see

- A different face, expression, eye colour, hand with six fingers or other fine detail.
  This is not face recognition. Look at faces yourself or supply embeddings.
- Small changes of proportion (see the table). The outline is compared with the nearest
  approved pose, so an unusual correct pose can be listed and a wrong build can pass.
- An accessory that is small, shares its colour with another part, or is only partly gone.
- A recolour that looks like lighting: all garments changed together, or any change on a
  character with fewer than three distinct key colours (then no light estimate is made and
  intentional grades will be listed).
- Strong coloured light, gradients, rim light, fog, or clipped highlights. The model is one
  gain per channel. Burnt-out garments are not judged for colour.
- Faults that last a few frames inside a shot. Colour is sampled every 8 frames
  (`--sample-every`) and a shot's score is the middle sample.
- Held runs shorter than `freeze_seconds`. Longer intended holds are listed too.

The test art is flat and clean. Expect more noise and weaker detection on textured or
painted art, and check the numbers on your own cels before relying on them.
