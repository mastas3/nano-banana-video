# Choreography as a list of moves

Write "walk 3 m, slash, leap back, land, guard" instead of hundreds of pose keys. The result is an ordinary body scene with a key on every frame, already corrected for weight and planted feet, so hair, cloth, camera and rendering work as usual. No image service is involved.

```bash
python3 scripts/nb3_video.py moves list
python3 scripts/nb3_video.py moves expand examples/duel.json -o out/duel.json --report out/duel-report.json
python3 scripts/nb3_video.py body out/duel.json -o out/duel.mp4
python3 scripts/nb3_video.py moves extract out/duel.json --actor red --range 119 187 --name big-cut --mark hit=150 -o moves/big-cut.json
```

`examples/solo.json` is a minute for one fencer. `examples/duel.json` is a 20 second fight with eight blade contacts.

## A sequence file

It is a body scene in which each actor has `moves` instead of `keys`. All other actor and scene fields pass through.

```json
{
  "fps": 60,
  "actors": [{
    "id": "fencer", "sword": true, "start": {"at": [0, 0], "heading": 0},
    "moves": [
      {"move": "guard", "seconds": 1},
      {"move": "walk", "travel": 3},
      {"move": "slash", "repeat": 2},
      "leap-back", "land",
      {"move": "slash", "heading": 180, "mirror": true, "id": "last", "at": {"hit": 600}},
      "guard"
    ]
  }]
}
```

| Entry field | Meaning |
|---|---|
| `move` | Name in the library. A plain string is short for `{"move": ...}`. `land` picks the landing that fits the jump. |
| `speed` | Playback speed, default 1. |
| `to`, `travel` | World `[x, z]` to reach, or metres forward. A gait changes its stride by 0.55 to 1.2. Other moves shift each step by up to 0.45 m. |
| `heading` | World yaw to face. A turn is inserted when the steps of the move are not enough. |
| `mirror` | `true`, `false` or `"auto"` for the cheaper join. Left out, a move is mirrored only when it cannot be joined otherwise. |
| `repeat` | Copies of a move, or rounds of a cycle. `frames` or `seconds` set the length of a cycle instead. |
| `at` | Marks on exact frames, `{"hit": 600}`. Idle moves take up the slack, then the others run up to 1.3 times faster or slower. An idle move is added when there is nowhere to wait. |
| `id` | Name for reports and meetings. Repeated names become `slash`, `slash#2`, `slash#3`. |

Scene fields: `library` (folders or files, default the shipped moves), `rest` (idle move for waiting, default `guard`), `frames` (fixed length), `seed` and `vary` (small differences in tempo and carriage, none without a seed), `solve: false` (raw keys plus a `dynamics` block instead of corrected keys).

From guard to guard a walk needs about 1.75 m and a run about 3.75 m, because starting and stopping takes steps. Use `advance`, `pass` or `step-back` for less.

## Joins

Two moves are compared by pose, speed and footing. The cheapest pair of frames inside the free ends of both clips is the join, and the report lists it with its cost in metres. Up to 0.30 counts as clean. Anything dearer goes through other moves marked `"link": true`, by the shortest path, and those appear in the report with `"name": null`. When there is no path the error names both moves and the missing end.

A foot that is down on both sides of a join keeps its footprint. Footprints more than 10 cm out of place get a real step.

## Fights

```json
"meet": [
  {"a": "red.slash.hit", "b": "blue.parry.hit"},
  {"a": "blue.slash#2.hit", "b": "red.parry.hit", "at": 540, "tolerance": 0.01}
]
```

Each row puts two marks on one frame and two blades on one point. Rows may stand in any order. `a` is the attack. The first actor stays where the file puts it and the second is placed opposite, unless it has `start.at`. Steps before each meeting are then lengthened or shortened, and both sword arms take up the last centimetres after the physics pass. A cut that is blocked rebounds.

| Report field | Meaning |
|---|---|
| `miss_m` | Distance between the centre lines of the blades as drawn. 0.008 is edge on edge. More than `tolerance` (default 0.02) is an error. |
| `steps_changed_m` | Travel added to or taken from steps, at most 0.25 for each step of an actor of scale 1. Above 0.4 in all it shows. Add an `advance` or `step-back`. |
| `arm_moved_m`, `held_apart_m` | How far the hilts were moved at the hit, and around it to keep the blades from passing through each other. |
| `between`, `notes` | Frames on which blades still pass through each other, and the closest any blade comes to the trunk, neck, arms and legs of the other actor. `inside` lists every stay of a blade in a body, `notes` say what to change. They never stop the scene. Between meetings a `step-back` costs nothing. Another `along` right at a meeting can make the arms jerk, so compare `smoothness`: a graze of one or two frames may be the better choice. |

`"stop": false` lets a cut run on. `"along": [0.7, 0.4]` picks the crossing point on each blade from hilt to tip. `"blades": false` only matches the frames.

Give the defender time: at normal speed a parry needs 0.18 s before its mark and a slash 0.52 s. That is 11 and 31 frames at 60 fps, or 5 and 13 at 24 fps. A slash carries the attacker 44 cm forward, so follow each one with a `step-back` for somebody. A thrust reaches further than a slash and wants two before it. From a thrust to a slash the attacker needs an `advance`. When steps cannot make up the distance, the error says how far and which way.

Meetings are made for two actors at a time. With three, give each `start.at`.

## Cues from a film

Blows can follow the sound. Give the moves file the `timeline` of the film, or the film file itself, and write cues where a frame is expected.

```json
{
  "fps": 60, "timeline": "film.json", "start": "clash.start-90", "frames": "@film.end",
  "actors": [{"id": "red", "sword": true, "moves": ["guard", "slash", "guard"]},
             {"id": "blue", "sword": true, "moves": ["guard", "parry", "guard"]}],
  "meet": [{"a": "red.slash.hit", "b": "blue.parry.hit", "at": "@clash.start"}]
}
```

`start` is the film frame or cue on which frame 0 of the fight falls, the same as `start` of its first shot. Leave it out when that is 0. After a change of the timeline run `moves expand` again. The film checks this and refuses blows that no longer match their cues.

## A move file

```json
{
  "name": "stomp", "fps": 60, "frames": 40, "entry": "guard-l", "exit": "guard-l",
  "core": [4, 30], "marks": {"hit": 18}, "mirror": "sword", "link": false,
  "contacts": [{"foot": "l", "from": 0, "to": 6}, {"foot": "l", "from": 18, "to": 39}, {"foot": "r", "from": 0, "to": 39}],
  "keys": [{"f": 0, "root": [0, 0.8, 0], "ankle_l": [0.3, 0.075, 0.1], "ankle_r": [-0.32, 0.075, -0.12]}]
}
```

- `keys` are body keys that start at x = z = 0 facing +X. `extract` moves and turns a clip into that frame.
- `contacts` are inferred when left out. Write them for cycles.
- `core` is the part that is always played. Joins happen before and after it, so leave a few frames of settling at both ends. Marks lie inside it.
- `cycle: true` needs `travel: [x, z]` per round. Frame `frames` equals frame 0 plus the travel.
- `answers` lets several clips answer to one name, as `land` and `land-back` do.
- `dynamics: false` is for a move that breaks physics on purpose. It switches the correction off for the whole actor, and the report says so.
- `entry` and `exit` are labels for people. Joins are chosen by cost.

Author moves with a wind-up, a contact and a recovery, end them in the stance they started from, and look at a contact sheet of every fourth frame.

## Mirroring

The rig holds the sword in the left hand, so there are two kinds of mirror image. Legs always change sides, and `yaw`, `twist`, lateral angles and lateral positions always change sign. `roll`, `lean`, `nod` and all elevations stay.

- `"mirror": "arms"` (default, for walks and runs): the arms change sides too. The blade keeps its own pitch in the left hand.
- `"mirror": "sword"` (for blade work): each arm keeps its job and is mirrored about its own shoulder. A mirrored slash still cuts with the left hand, from the other side and with the other foot in front.

`guard-l` has the left foot in front, `guard-r` the right. `pass` changes between them.

## Limits

- Arms and trunk recover to one guard, so long exchanges look alike. Vary `speed`, use `mirror`, add a `seed`, and extract your own recoveries.
- The rig turns its feet with the body, so a planted foot pivots during turns. The report lists by how many degrees.
- Just after a hit, a blade may slide through the other fighter's fist. The first 2% of each blade from the wrist is not checked.
- Bodies are not kept apart, only blades are. Watch `between` and the preview.
