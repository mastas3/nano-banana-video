---
name: nano-banana-video
description: Direct long films from a shot list, full-body animation with real weight, sword fights written as lists of moves, automatic cameras, drawings that follow a 3D figure, hair and cloth physics, complex multi-second motion, timed poses, two-link character rigs, binaural headphone sound, loops, stop-motion shorts, sprite-sheet animations, and 2.5D parallax scenes with Nano Banana 3 (`gemini-nano-banana-3`). Works natively in Antigravity (`agy`) via the built-in `image-generator` subagent (zero API key required), and supports Claude Code, Codex, and Cursor via an optional cost-gated `GEMINI_API_KEY` fallback. Use whenever the user asks to animate Nano Banana images, generate frame-by-frame videos or GIFs, slice and animate sprite sheets, split a flat scene into 2.5D parallax layers, or create material-swap, relighting, or surface-text stop-motion reels.
license: MIT
metadata:
  author: mastas3
  version: 2.2.0
---

# Nano Banana Video

Turn **Nano Banana 3** (`gemini-nano-banana-3`) into a deterministic, flicker-controlled video and animation studio. Pairs native image generation with `scripts/nb3_video.py`, **FFmpeg**, and **HyperFrames**.

> **Core rule:** Never brute-force 120–150 raw frames at 24–30 fps through an image model. Choose the simplest mode that can carry the action. For sustained movement, use poses and joint paths.

## Mode Selection (Choose First)

| Mode | When to choose | Image calls | Render engine |
|---|---|---|---|
| **1. Layer-Split 2.5D** (`layers`) | Cinematic hero scenes, parallax camera drift, depth-occluded titles, zero-flicker 24–60 fps motion | 2–5 calls (hero + clean plate + isolated cutouts) | Offline `parallax` or HyperFrames (`scaffold-hyperframes --mode layers`) |
| **2. Stop-Motion / Masked Keyframes** (`stopmotion`) | Material swaps with live mirror reflections, moving-light relighting sweeps, surface-bending typography, intentional 4–12 fps stop-motion | 1–16 calls (beat grid or anchor-locked edits) | FFmpeg (`stitch --crossfade` / `--hold` / `--interpolate`) or HyperFrames |
| **3. Single-Call Sprite Sheet** (`spritesheet`) | Character cycles (walk, hop, idle, attack), animated mascots, icons, stickers, 360° turntables | **1 call** for 4–16 frames (+ optional single-frame fix) | `slice-sheet` → FFmpeg (`stitch`) and/or HyperFrames |
| **4. Multi-Shot Cinema Short** (`cinema`) | **9:16 portrait short films** (YouTube Shorts / Reels / TikTok) in anime, 90s cartoon, or VFX styles with dynamic camera moves, whip-pans, speedlines, rain, embers & film grain | 3–6 dedicated storyboard shots (parallel!) | `nb3_video.py cinema <storyboard.json>` → MP4 + GIF |
| **5. Drawn motion** (`motion`) | Several actors, handoffs, planted feet, independent rhythms and jointed props | A plate and pose sheets as needed | Timed drawings, paths, nested joints and two-link inverse kinematics |
| **6. Continuous action** (`continuous`) | A gesture or walk that extends across several story beats | Reuse drawings throughout the shot | One clock across named sections |
| **7. Mixed footage** (`hybrid`) | Local movie layers under, over or between drawings | Reuse approved footage | FFmpeg plus the same motion engine |
| **8. Full body (`body`)** | A planted stance, sword swing, airborne counter or fabric settling after a stop | Optional plate and profile PNGs | 3D joints, hair, cloth panels, MP4 preview and NPZ export |
| **9. Long film (`film`)** | Several shots, minutes of footage, cues tied to voice or sound | Whatever its shots need | Cached shots from modes 5–8, drawn in parallel and joined exactly |

### Long and complex work

Anything beyond one continuous take is a **film file**: a list of shots, each pointing at a `motion`, `body` or video plan. Never write a custom renderer for it. Read the guide for each part you use.

| Need | Use | Guide |
|---|---|---|
| Many shots, quick re-renders after an edit | `film` (add `--status` to see what will be drawn) | `references/film.md` |
| Timing such as "the strike lands 0.2 s after the word" | `timeline`, or a `timeline` in the film file | `references/film.md` |
| Walks, fights, long choreography | `moves expand`, with `meet` for blades that must touch and `timeline` for blows on a cue | `references/moves.md` |
| Jumps and steps with weight | `"dynamics": {}` on the actor | `references/dynamics.md` |
| Keep everyone in frame | `"camera": "auto"` on the scene. For a close-up by hand set `"camera": null` on that shot | `references/camera.md` |
| A drawn character on the 3D figure (experimental) | `poses`, then `"drawings"` on the actor | `references/drawings.md` |
| Find shots where a character changed | `drift`. It cannot judge faces, so check those by eye | `references/drift.md` |

1. Block the film with plain figures and approve timing and framing before you generate any art.
2. Generate the character sheet, approve it, then the pose drawings. Run `drift` on the drawings before they enter the film. When a render asks for another drawing, add that frame with `poses --add`.
3. Render, look at every cut and every contact at full size, change one shot, render again.

For full-body motion, read **`references/body.md`**. Start with `examples/body.json` and set the contact poses in world space. Use the `body` command directly with this scene format. Use separate locks, a scarf and coat panels as needed. Check reach, strain and intersections. Bake each continuous shot in order before rendering multiple angles.

Read `references/modes.md` for image prompt templates. Read **`references/motion.md`** before using modes 5–7 or `spatial`. These commands run locally. Use `spatial` with your own WAV files, SciPy and local MIT KEMAR ear measurements to make a headphone mix. Keep score and dialogue clear and check mono playback.

### Direct the action first

- For curved 3D contact and jitter in pose sheets, read `references/contact.md`. Use `scripts/nb3_contact.py` to track a rim and `scripts/nb3_anchors.py` to register marked cels before rendering. Use the optional `register` block on a timed `poses` layer for automatic translation in `motion`, `continuous` or `hybrid`.
- Plan where the viewer looks, who moves and when something changes. Choose a viewpoint with a reason. Leave space for the action. Use a centered frame for a deliberate beat. Avoid automatic push-ins, forced changes of angle and a procession of identical hero portraits.
- For a complex action, start with the hardest few seconds. Draw the contact and release poses, then build the approach, weight shift and recovery. Use separate sheets for different actors. Check the actual contact at full size.
- Keep the actor on one timeline through the section boundary. Use `--report` to flag possible holds, jumps, missing targets and offscreen motion. Inspect the frames. Request fresh artwork when a pose changes anatomy or costume.


## Image Generation Engine

1. **Inside Antigravity (`agy`) — Native Default (Zero API Key):**
   - Generate and edit all images with `invoke_subagent(TypeName="image-generator", ...)`, which already runs `gemini-nano-banana-3`.
   - `image-generator` outputs `.jpg` files without an alpha channel. Whenever a layer or sprite needs transparency (Modes 1, 3 and 5–7), prompt for a **flat, uniform, unshaded chroma-key backdrop** (`#00FF00` green, or `#FF00FF` magenta when the subject contains green) and run `nb3_video.py chroma-key` or `slice-sheet`.
   - For Mode 2 anchor edits, inspect Frame 1 first, then pass its exact file path to `send_message` on the same subagent (or a fresh `image-generator` call) specifying strict camera/geometry preservation.
   - If `gemini-nano-banana-3` returns a transient `HTTP 503` capacity error, log `--status failed` in `manifest.json` and retry only the missing frame(s) later.

2. **Outside `agy` (Claude Code / Codex / Cursor) — Direct API Fallback:**
   - Use `scripts/nb3_video.py generate` and `scripts/nb3_video.py edit` with `GEMINI_API_KEY` (supports `--transparent` native RGBA, binary `--mask` PNGs, and a mandatory cost gate requiring `--yes`).
   - Read `references/direct-api-fallback.md` for NB3 pricing and strict `HTTP 400` parameter exclusions (`seed`, `temperature`, `topP`, `topK`).

## Standard Workflow

Resolve `<SKILL_DIR>` to the directory containing this `SKILL.md` (typically `$HOME/.agents/skills/nano-banana-video`).

### Step 1 — Preflight & Initialize Workspace

```bash
python3 <SKILL_DIR>/scripts/nb3_video.py doctor
python3 <SKILL_DIR>/scripts/nb3_video.py init <project_dir> \
  --mode spritesheet --fps 8 --width 1080 --height 1080 --title "My Animation"
```

For modes 5–7, choose `--mode motion`, `--mode continuous` or `--mode hybrid` with the delivery fps. The asset manifest tracks sources. Write a separate scene JSON for playback as shown in `references/motion.md`.

### Step 2 — Generate & Register Assets

- Register every saved image so progress is resumable:
  ```bash
  python3 <SKILL_DIR>/scripts/nb3_video.py register <project_dir> \
    --kind spritesheet --id cycle_2x2 --src <generated_image_path> --prompt "..."
  python3 <SKILL_DIR>/scripts/nb3_video.py status <project_dir>
  ```
- **Mode 1 (`layers`):** Place clean background plate at `layers/00_bg.png`; key isolated foreground elements with `chroma-key` into `layers/01_mid.png`, `layers/02_fg.png`.
- **Mode 2 (`stopmotion`):** Place sequenced frames at `frames/frame_001.png .. frame_NNN.png` (or slice a multi-panel material-swap grid with `slice-sheet --chroma-key none --align none`).
- **Mode 3 (`spritesheet`):** Key, despill, slice, and baseline-align in one command:
  ```bash
  python3 <SKILL_DIR>/scripts/nb3_video.py slice-sheet \
    <raw_sheet.jpg> <project_dir>/frames \
    --cols 2 --rows 2 --chroma-key auto --align bottom-center --pad 32
  ```

### Step 3 — Mandatory Visual QA

Generate a numbered checkerboard contact sheet and inspect it before exporting:

```bash
python3 <SKILL_DIR>/scripts/nb3_video.py contact-sheet \
  <project_dir>/frames -o <project_dir>/qa/contact.png --cols 4 --label
```

Fix issues before final render:
- **Edge halo:** tune `--tolerance 72 --softness 32 --despill 0.92` (or `--erode 1`).
- **Jitter between frames:** switch `--align bottom-center` (grounded walks/hops) vs `--align center` (spins/floating icons) vs `--align none` (full-frame stop-motion).
- **One flawed frame:** edit only that frame and overwrite `frame_NNN.png`.

### Step 4 — Render Video (FFmpeg or HyperFrames)

**Offline MP4 + GIF via FFmpeg:**
```bash
# 3D performance and simulated fabric
python3 <SKILL_DIR>/scripts/nb3_video.py body <SKILL_DIR>/examples/body.json \
  -o out/body.mp4 --report out/body.json --tracks out/body.npz

# A fight written as moves, then a film made of cached shots
python3 <SKILL_DIR>/scripts/nb3_video.py moves expand <SKILL_DIR>/examples/duel.json -o out/duel.json
python3 <SKILL_DIR>/scripts/nb3_video.py film <project_dir>/film.json -o <project_dir>/out/film.mp4

# Named beats and independent actors on one timeline. Add --audio for an approved mix.
python3 <SKILL_DIR>/scripts/nb3_video.py continuous <project_dir>/scene.json \
  --report <project_dir>/qa/review.json -o <project_dir>/out/take.mp4

# Looped sprite animation
python3 <SKILL_DIR>/scripts/nb3_video.py stitch <project_dir>/frames \
  -o <project_dir>/out/animation.mp4 --fps 8 --out-fps 24 --loops 4 \
  --width 1080 --height 1080 --bg "#0f172a" --gif <project_dir>/out/animation.gif

# Smooth crossfaded stop-motion / material-swap / relighting sweep
python3 <SKILL_DIR>/scripts/nb3_video.py stitch <project_dir>/frames \
  -o <project_dir>/out/stopmotion.mp4 --fps 2 --crossfade 0.25 --out-fps 30

# Offline 2.5D multi-plane parallax loop from stacked layers/
python3 <SKILL_DIR>/scripts/nb3_video.py parallax <project_dir>/layers \
  -o <project_dir>/out/parallax.mp4 --duration 4 --fps 24 --drift 68 --seamless-loop \
  --gif <project_dir>/out/parallax.gif

# Multi-shot 9:16 portrait cinema short with camera rigs, transitions, exact frame/duration scaling & captions
python3 <SKILL_DIR>/scripts/nb3_video.py cinema <project_dir>/storyboard.json \
  -o <project_dir>/out/short.mp4 --total-duration 15 --captions <project_dir>/captions.json --caption-style hormozi \
  --gif <project_dir>/out/short.gif --gif-width 280

# Standalone animated subtitle burn-in onto any MP4 (preserves audio)
python3 <SKILL_DIR>/scripts/nb3_video.py caption <in.mp4> <captions.json> -o <out.mp4> --style karaoke
```

**Frame-count & duration controls:** pass `--start-index N` on `slice-sheet` (append multi-sheet animations into 16/24/36+ frames), `--target-frames N` or `--duration S` on `stitch`, `--frames N` on `parallax`, and `--total-duration S` or `--target-frames N` on `cinema`.
**Caption styles:** `hormozi` · `anime` · `cartoon90s` · `minimal` · `karaoke` (all safe-zone aware for Shorts/Reels/TikTok).

**Editable 2.5D / Timeline Project via HyperFrames:**
Read `references/hyperframes-bridge.md` for customization, or scaffold directly:
```bash
python3 <SKILL_DIR>/scripts/nb3_video.py scaffold-hyperframes \
  <project_dir> <project_dir>/hf --mode layers --fps 30 --duration 5
```

### Step 5 — Verify Final Export

Extract a quick verification strip from the output MP4 (`ffmpeg -i out.mp4 -vf "fps=4,scale=270:-1,tile=4x1" -frames:v 1 -update 1 qa/mp4_verify.png`) and inspect it visually before delivering.
