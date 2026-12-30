# Prompt & Pipeline Recipes for Modes 1–3

## Mode 1 — Layer-Split 2.5D Parallax (`layers`)

Best for high-polish hero shots, product reveals, and illustrated scenes where you want silky 24–60 fps camera movement with **zero AI flicker**.

### Workflow
1. **Generate Hero (`raw/hero.jpg`):** Prompt a rich scene with distinct depth planes (sky/backdrop, midground environment, foreground hero subject) and clear lighting.
2. **Generate Clean Background Plate (`layers/00_bg.png`):**
   > Edit `<hero_path>`: remove `<foreground subject>` completely and cleanly infill the background behind it, preserving the exact lighting, perspective, colors, and camera framing.
3. **Generate Isolated Foreground Layer (`raw/fg_key.jpg` → `layers/01_fg.png`):**
   > Edit `<hero_path>`: isolate ONLY `<foreground subject>` at its exact same screen position, scale, pose, and lighting, replacing the entire background with a perfectly flat, uniform, unshaded `#00FF00` chroma-key green background with no shadows cast onto the green.
   *(Use `#FF00FF` magenta instead of green whenever the foreground subject contains foliage, green clothing, frogs, or green reflections.)*
4. **Key the Foreground:**
   ```bash
   python3 scripts/nb3_video.py chroma-key raw/fg_key.jpg layers/01_fg.png \
     --color auto --tolerance 65 --despill 0.85
   ```
5. **Render Offline or in HyperFrames:**
   - **Instant offline MP4/GIF:** `python3 scripts/nb3_video.py parallax layers/ -o out/scene.mp4 --duration 4 --drift 68 --seamless-loop --gif out/scene.gif`
   - **Editable HyperFrames composition:** `python3 scripts/nb3_video.py scaffold-hyperframes . hf --mode layers --duration 5` (layer kinetic titles *between* `00_bg.png` and `01_fg.png` for depth-occluded text!).

---

## Mode 2 — Stop-Motion / Masked Keyframe Sequences (`stopmotion`)

Best for Nano Banana 3's signature physically consistent edits:
- **Material swaps with live reflection updates** (e.g., porcelain → chrome → amber glass → velvet plush in front of a mirror)
- **Moving light source with real-time room relighting** (e.g., floor lamp sliding left-to-right across 6–8 positions)
- **Surface-bending typography** (e.g., text on a curved wet can changing letter-by-letter: `S` → `SO` → `SOA` → `SODA`)
- **Handcrafted stop-motion / claymation** at 4–12 fps

### Two Ways to Generate Mode 2
- **Single-call 2×2 or 3×3 beat grid (fastest, zero drift):** Generate 4 or 9 locked-camera variants in one call, slice with `slice-sheet --chroma-key none --align none`, and stitch with `--crossfade 0.25`.
- **Sequential anchor edits (highest resolution per frame):**
  1. Generate Frame 1 and inspect it.
  2. For independent variants (material swaps), always edit **from Frame 1** to avoid generational drift.
  3. For cumulative trajectories (moving lamp, typing letters), chain `N-1 → N` while referencing Frame 1's locked framing.

---

## Mode 3 — Single-Call Sprite Sheet (`spritesheet`)

Best for character cycles, mascots, icons, reactions, and 360° turntables — **4 to 16 consistent frames in a single image call**.

### Grid Sizing Guidelines
- **`2×2` (4 frames @ 1024×1024 → ~512 px/frame):** Highest detail per frame; ideal for hop cycles, idle breathing, bounce loops, and reactions.
- **`3×3` (9 frames @ 1024×1024 → ~341 px/frame):** Great for full walk/run cycles or 360° product turntables.
- **`4×4` (16 frames @ 1024×1024 → ~256 px/frame):** Smooth retro/game sprite loops; keep silhouettes bold.

### Sprite Sheet Prompt Template
```text
Generate a clean <C>x<R> sprite sheet grid (<N> equal panels arranged in <R> rows x <C> columns,
NO grid lines, NO borders, NO panel numbers, NO text labels) showing ONE consistent <subject>
performing <action>, read left-to-right, top-to-bottom:
- Panel 1 (row 1, col 1): <explicit pose>
- Panel 2 (row 1, col 2): <explicit pose>
...
- Panel <N>: <explicit pose that loops cleanly back to Panel 1>

Render on a perfectly flat, uniform, unshaded solid #00FF00 chroma-key green background
(use #FF00FF magenta if subject has green) with NO drop shadows on the background.
Keep identical character design, proportions, line weight, lighting, and camera angle in every panel,
with generous green margin around the subject in each cell so limbs never cross cell boundaries.
```

### Alignment Modes
- `--align bottom-center`: Grounded walks, hops, and bounces (locks feet to a shared baseline).
- `--align center`: Spinning objects, flying/floating icons, turntables.
- `--align none`: Full-frame stop-motion grids or sheets that encode exact screen coordinates.

---

## Mode 4 — Multi-Shot Portrait Short Films (`cinema`)

Best for vertical **9:16 Shorts / Reels / TikToks** (anime sakuga trailers, 1990s cel-animated cartoons, or photorealistic VFX cinema) built from 3–6 high-impact storyboard shots.

### Directing Rules
1. **Choose a viewpoint for the action.** Hold the camera when the movement within the frame tells the story. Change angle to reveal information, follow an eyeline or show a shift in power. Check framing across adjacent shots.
2. **Lock character & wardrobe tokens across prompts:** Repeat identical character silhouette, hair, outfit color, and lighting palette in every shot prompt (and specify `9:16 vertical portrait, NO text, NO subtitles, NO borders`).
3. **Match camera rig + VFX to genre:**
   - **Anime Sakuga:** `pan-up` + `crash-zoom` + `dutch-tilt`, VFX `["rain", "speedlines", "chromatic", "shake", "flash", "embers"]`, transitions `"whip-left"` & `"flash"`.
   - **90s Cel Cartoon:** `dolly-in` + `crash-zoom` + `pan-up` + `dolly-out`, VFX `["grain90s", "stars", "speedlines", "shake", "flash"]`, transition `"whip-up"`.
   - **IMAX VFX Cinema:** `dolly-in` with slow Dutch tilt (`-4° → +4°`) + `pan-up` + `dolly-out`, VFX `["embers", "chromatic", "vignette", "flash"]`.

### Available `cinema` Storyboard Options
- **Cameras:** `dolly-in`, `dolly-out`, `crash-zoom`, `pan-up`, `pan-down`, `pan-left`, `pan-right`, `dutch-tilt`, `orbit-sway`
- **VFX (`fx`):** `speedlines`, `rain`, `embers`, `stars`, `grain90s`, `chromatic`, `shake`, `flash`, `vignette`
- **Transitions:** `cut`, `flash`, `whip-left`, `whip-right`, `whip-up`, `crossfade`

See `examples/storyboard-template.json` for a ready-to-edit 4-shot 9:16 JSON template.
