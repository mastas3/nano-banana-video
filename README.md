<div align="center">

# 🍌🎬 nano-banana-video

**Turn Google's Nano Banana 3 (`gemini-nano-banana-3`) into a deterministic AI animation & video studio — natively inside Antigravity (`agy`) with zero API keys, or via Gemini API in Claude Code, Codex, and Cursor.**

[![Agent Skill](https://img.shields.io/badge/Agent_Skill-skills.sh-black?style=flat-square)](https://skills.sh)
[![Model](https://img.shields.io/badge/Model-gemini--nano--banana--3-4285F4?style=flat-square&logo=google)](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/)
[![Antigravity Native](https://img.shields.io/badge/Antigravity_(agy)-Zero_API_Key-10b981?style=flat-square)](#quick-install)
[![Works With](https://img.shields.io/badge/Also_Supports-Claude_Code_%7C_Codex_%7C_Cursor-6366f1?style=flat-square)](#using-outside-antigravity-optional-api-mode)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b?style=flat-square)](LICENSE)

<br />

### 🎬 Portrait Short Films (9:16 · Anime · 90s Cartoon · IMAX VFX)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="examples/anime-sakuga-short.gif" alt="NEON BLADE — 9:16 Anime Sakuga Short" width="230" /><br />
      <strong>Anime Sakuga · <em>"NEON BLADE"</em></strong><br />
      <sub>Low-angle wide → Dutch-tilt ECU → lunge → lightning climax · whip-pans, rain, speedlines, chromatic split</sub>
    </td>
    <td align="center" width="33%">
      <img src="examples/cartoon-90s-short.gif" alt="ASTRO CAT '94 — 9:16 90s Cel Cartoon Short" width="230" /><br />
      <strong>90s Cel Cartoon · <em>"ASTRO CAT '94"</em></strong><br />
      <sub>Hand-inked 1994 cel art · helmet monster reflection, crash-zoom shake, rocket whip-up, 90s grain & sparkles</sub>
    </td>
    <td align="center" width="33%">
      <img src="examples/vfx-portal-short.gif" alt="THE RIFT — 9:16 IMAX VFX Cinema Short" width="230" /><br />
      <strong>IMAX VFX Cinema · <em>"THE RIFT"</em></strong><br />
      <sub>Vertigo top-down rotation → zero-gravity book vortex → backlit nebula portal · embers & anamorphic glow</sub>
    </td>
  </tr>
</table>

### ✨ Asset Loops, Material Swaps & 2.5D Parallax

<table>
  <tr>
    <td align="center" width="33%">
      <img src="examples/clockwork-frog.gif" alt="Clockwork Frog Sprite Sheet Loop" width="240" /><br />
      <strong>Mode 3 · Single-Call Sprite Loop</strong><br />
      <sub>1 image call → 4 despilled, baseline-locked RGBA frames</sub>
    </td>
    <td align="center" width="33%">
      <img src="examples/fox-mirror-materials.gif" alt="Crowned Fox Mirror Material Swap" width="240" /><br />
      <strong>Mode 2 · Physics-Locked Material Swap</strong><br />
      <sub>Porcelain → Chrome → Amber → Plush w/ live reflections</sub>
    </td>
    <td align="center" width="33%">
      <img src="examples/monolith-parallax.gif" alt="Monolith Traveler 2.5D Parallax" width="265" /><br />
      <strong>Mode 1 · Layer-Split 2.5D Parallax</strong><br />
      <sub>Clean infilled plate + keyed foreground → silky 24–60fps</sub>
    </td>
  </tr>
</table>

*All 6 animated demos above were generated end-to-end with `nano-banana-video` — zero Photoshop, zero After Effects, zero external video APIs.*

</div>

---

## Why This Skill Exists

Nano Banana 3 is an image model, not a video diffuser. If you naively ask an agent to generate **every frame of a 5-second 24 fps clip**, you burn **120 image calls** (~$4–$14), wait minutes, and end up with ugly frame-to-frame "boiling" flicker.

**`nano-banana-video`** replaces brute force with **nine animation modes** paired with a deterministic local Python + FFmpeg + HyperFrames engine:

| Approach | Image Calls | Motion Quality | Best For |
|---|---:|---|---|
| ❌ Brute-force 24 fps frames | 120–150 | Flickery, slow, expensive | — |
| ✅ **Mode 1 · Layer-Split 2.5D** | **2–5** | Silky 24–60 fps, **zero flicker** | Hero reels, Shorts hooks, depth-occluded titles, living posters |
| ✅ **Mode 2 · Stop-Motion / Masked Edits** | **1–16** | Intentional 2–12 fps or crossfaded | Material swaps w/ live reflections, relighting sweeps, curved surface text |
| ✅ **Mode 3 · Single-Call Sprite Sheet** | **1** (4–16 frames) | Crisp looping cycles | Game sprites, mascots, Telegram/web stickers, 360° turntables |
| ✅ **Mode 4 · Portrait Cinema Short (`cinema`)** | **3–6** (parallel!) | Dramatic 20–30 fps camera rigs + VFX | 9:16 anime trailers, 90s cel cartoons, sci-fi VFX Shorts/Reels/TikToks |
| **5 · Drawn motion (`motion`)** | Plate + pose sheets | Timed drawings, joints and paths | A reach, a turn or several actors moving together |
| **6 · Continuous action (`continuous`)** | Reuse sheets | One clock across named sections | Gestures that cross story beats |
| **7 · Mixed footage (`hybrid`)** | Existing clips + artwork | Frame-accurate local video layers | Combining drawn action with approved footage |
| **8 · Full body (`body`)** | Optional profile and environment | 3D joint paths and simulated hair, scarves and cloth | A planted strike, a leap, a sudden stop |
| **9 · Long film (`film`)** | Whatever its shots need | Cached shots, exact joins | Stories of several minutes, fights with many shots |

## 2.2 · Long films

[![Two fighters act out a list of moves, which lights up below them](examples/long-film-showcase.gif)](examples/long-film-showcase.mp4)

**[Watch the 49-second film with sound](examples/long-film-showcase.mp4).** It compares 2.1 with 2.2 and was made with the commands below. Version 2.1 drew the "before" side of the jump, the camera and the drawings.

Write a list of shots. The renderer draws them in parallel, keeps the results and draws only what changed next time. Memory does not grow with the length of the film.

```bash
python3 examples/film.py                                             # a small film, five shots
python3 scripts/nb3_video.py film out/film/film.json --status        # what would be drawn again

python3 scripts/nb3_video.py moves expand examples/duel.json -o out/duel.json   # 20 s, eight blade contacts
python3 scripts/nb3_video.py body out/duel.json -o out/duel.mp4
```

- **[Film files and elastic timing](references/film.md):** "the strike comes 0.2 s after the bell". When a recording gets longer, everything after it moves along. Contradictions are named.
- **[Moves](references/moves.md):** 22 sword moves, walks, runs and jumps. A fight is a list of them, and marks such as `slash.hit` and `parry.hit` meet on one frame and at one point.
- **[Weight](references/dynamics.md):** jumps follow gravity, planted feet stay put, and an impossible jump is refused with advice.
- **[Automatic camera](references/camera.md):** holds still, moves when it has to, and never loses an actor or a blade tip.
- **[Drawings on the figure](references/drawings.md), experimental:** a few Nano Banana poses perform a whole scene. Expect plain patches where a lifted arm used to cover the body.
- **[Drift review](references/drift.md):** ranks the drawings and frames where colours, accessories or proportions left the character sheet. It cannot judge faces.

**Changed:** `stitch --crossfade` now keeps every image. At higher frame rates earlier versions dropped some, so those videos come out longer.

## 2.1 · Full-body motion and cloth physics

![A fencer steps into a strike, brakes and recovers](examples/fencer.gif)

The [fencer scene](examples/body.json) runs offline with NumPy, Pillow and FFmpeg. Move the pelvis, plant feet, swing a blade and let the hair and cloth settle after the stop. Add a transparent profile and a background plate, or export all the 3D tracks for a custom renderer.

```bash
python3 -m pip install -r requirements.txt
python3 scripts/nb3_video.py body examples/body.json -o out/body.mp4 \
  --tracks out/body.npz --report out/body.json
```

The [body guide](references/body.md) covers world-space targets, floor clearance, material settings and diagnostics. The [contact guide](references/contact.md) covers curved hand contacts and the optional `register` block for smoothing a marked point across timed drawings.


## New in 2.0 · Direct a performance over several seconds

<img src="examples/clockwork-chase.gif" alt="A clockwork frog jumps twice while a hinged brass arm holds a moving light ahead of it" width="440">

The frog uses four drawings. The lamp follows a moving target. Two rigid links bend to place the light, and the jumps carry across the section boundaries. Run the demo offline from the repo root after installing the dependencies and FFmpeg.

```bash
python3 examples/clockwork.py
# Edit out/clock/scene.json, then run again with your changes
python3 scripts/nb3_video.py continuous out/clock/scene.json --report out/review.json -o out/take.mp4
```

The [motion and audio guide](references/motion.md) covers timed poses, looping actions, parent joints, two-link inverse kinematics, contact checks, local clip layers and optional binaural sound. With `spatial`, a WAV can travel around the listener. This command needs SciPy and the separate [MIT KEMAR measurements](https://sound.media.mit.edu/resources/KEMAR.html) by Bill Gardner and Keith Martin.

---

## Quick Install

Install in one command with the open [Agent Skills CLI](https://github.com/vercel-labs/skills):

```bash
npx skills add mastas3/nano-banana-video
```

Or clone directly into your global skills folder:

```bash
git clone https://github.com/mastas3/nano-banana-video.git ~/.agents/skills/nano-banana-video
pip install -r ~/.agents/skills/nano-banana-video/requirements.txt
```

Verify your local toolchain (`Pillow`, `numpy`, `ffmpeg`/`ffprobe`):

```bash
python3 ~/.agents/skills/nano-banana-video/scripts/nb3_video.py doctor
```

> **Antigravity (`agy`) users:** Zero configuration needed. `nano-banana-video` automatically routes all generation and editing through `agy`'s built-in `image-generator` subagent (powered natively by `gemini-nano-banana-3`) — **no `GEMINI_API_KEY` required**.

---

## Real End-to-End Examples

### Mode 3 — Single-Call Sprite Sheet → Keyed, Despilled, Aligned Loop

One Nano Banana 3 call generates a `2×2` (or `3×3` / `4×4`) pose grid on a uniform chroma backdrop. `nb3_video.py slice-sheet` strips the backdrop (including **enclosed interior holes** like wind-up key loops and gaps between limbs), suppresses green edge spill, tight-crops JPEG specks, and aligns every frame to a shared ground baseline.

<table>
  <tr>
    <td align="center" width="32%">
      <img src="examples/clockwork-frog-sheet.jpg" alt="Raw 2x2 Sprite Sheet" width="240" /><br />
      <sub><b>1. Raw NB3 Output</b> (1 call, 1024×1024)</sub>
    </td>
    <td align="center" width="38%">
      <img src="examples/clockwork-frog-qa.png" alt="Checkerboard Visual QA" width="320" /><br />
      <sub><b>2. Auto-Keyed + Baseline QA</b> (open key loops, zero halo)</sub>
    </td>
    <td align="center" width="30%">
      <img src="examples/clockwork-frog.gif" alt="Final Animated Frog GIF" width="220" /><br />
      <sub><b>3. Final MP4 + GIF</b> (FFmpeg / HyperFrames)</sub>
    </td>
  </tr>
</table>

```bash
# Slice, flood-fill + interior-hole chroma key, despill, and lock feet to baseline
python3 scripts/nb3_video.py slice-sheet examples/clockwork-frog-sheet.jpg frames/ \
  --cols 2 --rows 2 --chroma-key auto --tolerance 72 --despill 0.92 --align bottom-center --pad 32

# Visual QA on checkerboard before rendering
python3 scripts/nb3_video.py contact-sheet frames/ -o qa/contact.png --cols 4 --label

# Export 1080p MP4 + palette-optimized GIF
python3 scripts/nb3_video.py stitch frames/ -o out/frog.mp4 \
  --fps 6 --out-fps 24 --loops 5 --width 1080 --height 1080 --bg "#0f172a" --gif out/frog.gif
```

---

### Mode 2 — Material Swaps & Physically Consistent Edits

Nano Banana 3 preserves locked camera geometry while dynamically updating **reflections, caustics, and room lighting**. Generate a locked-camera 2×2 / 3×3 beat grid (or sequential anchor-locked edits) and blend them with smooth FFmpeg crossfades.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="examples/fox-mirror-sheet.jpg" alt="Raw 2x2 Material Swap Grid" width="320" /><br />
      <sub><b>1. Single Locked-Camera Grid</b> (mirror + reflection update per material)</sub>
    </td>
    <td align="center" width="50%">
      <img src="examples/fox-mirror-materials.gif" alt="Animated Fox Mirror Morph" width="320" /><br />
      <sub><b>2. Crossfaded Loop</b> (<code>--fps 1.1 --crossfade 0.25</code>)</sub>
    </td>
  </tr>
</table>

```bash
python3 scripts/nb3_video.py slice-sheet examples/fox-mirror-sheet.jpg frames/ \
  --cols 2 --rows 2 --chroma-key none --align none

python3 scripts/nb3_video.py stitch frames/ -o out/fox_mirror.mp4 \
  --fps 1.1 --crossfade 0.25 --out-fps 24 --loops 2 --gif out/fox_mirror.gif
```

---

### Mode 1 — Layer-Split 2.5D Parallax (Offline or HyperFrames)

Generate one cinematic hero scene, split it into an **infilled background plate** (`00_bg`) + **isolated chroma-key foreground** (`01_fg`), and render silky multi-plane camera truck parallax offline with `nb3_video.py parallax` — or scaffold a full editable **HyperFrames** project to slide depth-occluded typography *between* the layers.

<table>
  <tr>
    <td align="center" width="52%">
      <img src="examples/monolith-layers-qa.png" alt="Monolith Separated Layers QA" width="420" /><br />
      <sub><b>1. Separated Layers QA</b> (seamlessly infilled valley + keyed foreground cutout)</sub>
    </td>
    <td align="center" width="48%">
      <img src="examples/monolith-parallax.gif" alt="2.5D Parallax Animation" width="380" /><br />
      <sub><b>2. Seamless 2.5D Camera Loop</b> (zero flicker, zero border leaks)</sub>
    </td>
  </tr>
</table>

```bash
# Key the isolated foreground cliff + traveler
python3 scripts/nb3_video.py chroma-key raw/fg_chromakey.jpg layers/01_fg.png \
  --color auto --tolerance 70 --softness 32 --despill 0.92

# Option A: Instant offline 2.5D parallax MP4 + seamless loop GIF
python3 scripts/nb3_video.py parallax layers/ -o out/monolith.mp4 \
  --duration 3.5 --fps 24 --drift 68 --zoom 0.06 --seamless-loop --gif out/monolith.gif

# Option B: Editable HyperFrames composition (add titles behind foreground, audio, timelines)
python3 scripts/nb3_video.py scaffold-hyperframes . hf --mode layers --fps 30 --duration 5
```

---

### Mode 4 — Multi-Shot 9:16 Portrait Short Films (`cinema`)

Generate 3–4 dramatic vertical shots in parallel (varying camera angles: low-angle wide → Dutch-tilt extreme close-up → foreshortened lunge → backlit climax), then direct camera moves, transitions, and procedural VFX in a lightweight JSON storyboard ([`examples/storyboard-template.json`](examples/storyboard-template.json)):

```bash
python3 scripts/nb3_video.py cinema examples/storyboard-template.json \
  -o out/neon_blade_9x16.mp4 \
  --total-duration 15 \
  --captions examples/captions-template.json --caption-style hormozi \
  --gif out/neon_blade_9x16.gif --gif-width 280 --gif-fps 13
```

**Built-in `cinema` camera, frame-control & VFX toolkit (100% offline, deterministic):**
- **Exact Length / Frame Controls:** `--total-duration S` (e.g. `15`, `30`, `60`) or `--target-frames N` on `cinema` & `stitch`; `--frames N` on `parallax`; `--start-index N` on `slice-sheet` to combine multiple sheets into 16 / 24 / 36+ frame animations.
- **Cameras:** `dolly-in`, `dolly-out`, `crash-zoom`, `pan-up`, `pan-down`, `pan-left`, `pan-right`, `dutch-tilt`, `orbit-sway`
- **Procedural VFX:** `speedlines` (on-twos radial manga lines), `rain`, `embers`, `stars` (90s 4-point sparkles), `grain90s` (warm cel film grain + scan sheen), `chromatic` (RGB impact split), `shake`, `flash`, `vignette`
- **Transitions:** `whip-left`, `whip-right`, `whip-up` (motion-blurred whip pans), `flash`, `crossfade`, `cut`

---

### 💬 Built-In Animated Subtitles (5 Styles · Safe-Zone Aware)

Burn word-synced animated captions directly inside `cinema --captions` or onto any existing MP4 with `nb3_video.py caption` (preserving its audio track):

<img src="examples/caption-styles-gallery.png" alt="5 Animated Subtitle Styles: hormozi, anime, cartoon90s, minimal, karaoke" width="880" />

<table>
  <tr>
    <td align="center" width="38%">
      <img src="examples/neon-blade-captioned.gif" alt="Extended 8s Captioned 9:16 Short" width="230" /><br />
      <sub><b>Extended <code>--total-duration 7.8</code> + <code>--caption-style hormozi</code></b></sub>
    </td>
    <td width="62%">
      <ul>
        <li><code>hormozi</code> — Bold Impact uppercase word-pop with yellow active highlight &amp; thick stroke</li>
        <li><code>anime</code> — Glowing speaker badge + lower-third cinema pill</li>
        <li><code>cartoon90s</code> — Chunky orange comic banner with thick ink border &amp; drop shadow</li>
        <li><code>minimal</code> — Sleek documentary translucent dark pill</li>
        <li><code>karaoke</code> — Glowing cyan active-word highlight sweep</li>
      </ul>
      <pre><code>python3 scripts/nb3_video.py caption in.mp4 examples/captions-template.json \
  -o out_captioned.mp4 --style hormozi</code></pre>
    </td>
  </tr>
</table>

---

## Architecture

```mermaid
flowchart LR
    U["User Prompt / Brief"] --> R{"Mode Router<br/>(SKILL.md)"}
    R -->|"Mode 1: 2.5D Scene"| M1["Hero → Clean Plate + Cutouts"]
    R -->|"Mode 2: Stop-Motion"| M2["Anchor-Locked Keyframes / Beat Grid"]
    R -->|"Mode 3: Sprite Loop"| M3["Single-Call NxM Sprite Sheet"]

    M1 & M2 & M3 --> G["Image Backend<br/>• agy native image-generator (default)<br/>• Direct NB3 API fallback (cost-gated)"]
    G --> MAN["Resumable manifest.json<br/>(503 retry only missing frames)"]
    MAN --> PROC["nb3_video.py<br/>chroma-key · despill · slice · align"]
    PROC --> QA["Checkerboard Visual QA<br/>(contact-sheet)"]
    QA --> EXP1["FFmpeg Export<br/>stitch / parallax → MP4 + GIF"]
    QA --> EXP2["HyperFrames Export<br/>scaffold-hyperframes → Studio / 60fps"]
```

---

## What You Can Build (Ready-to-Try Prompts)

Once installed, just ask your agent naturally:

| Use Case | Mode | Try Asking Your Agent |
|---|---|---|
| **Game sprite cycles** | Sprite Sheet | *"Use nano-banana-video to make an 8-frame pixel-art samurai run cycle and export transparent PNGs + a looping GIF."* |
| **Animated mascots & stickers** | Sprite Sheet | *"Create a cute bouncing coffee-cup mascot sticker loop (2×2 sprite sheet) with a transparent background."* |
| **Viral material-swap reels** | Stop-Motion | *"Make a 4-material showcase of a ceramic sneaker in front of a mirror morphing through porcelain, liquid chrome, glass, and plush."* |
| **Real-time relighting sweeps** | Stop-Motion | *"Generate 6 frames of a warm floor lamp sliding left-to-right across a moody studio desk so the shadows sweep smoothly."* |
| **Surface-bending typography** | Stop-Motion | *"Animate the embossed word on a chilled wet aluminum can typing out letter-by-letter from S → SO → SOA → SODA."* |
| **YouTube Shorts / Reels hooks** | Layer-Split 2.5D | *"Create a 16:9 cyberpunk rooftop scene, split it into layers, and scaffold a HyperFrames shot with bold title text rising behind the character."* |
| **Living tarot / album / book art** | Layer-Split 2.5D | *"Turn this illustration into a seamless 4-second 2.5D parallax loop for Spotify Canvas."* |
| **360° product turntables** | Sprite Sheet | *"Generate a 3×3 turntable sprite sheet of a minimalist brass watch rotating 360° and stitch it into a smooth MP4 loop."* |

---

## Using Outside Antigravity (Optional API Mode)

In **Claude Code**, **Codex**, **Cursor**, or standalone scripts, `nb3_video.py` includes cost-gated `generate` and `edit` commands targeting `gemini-nano-banana-3` directly:

```bash
pip install google-genai
export GEMINI_API_KEY="your-key-from-google-ai-studio"

# Preview cost first (exits with [COST GATE] until you pass --yes)
python3 scripts/nb3_video.py generate \
  --prompt "Clean 2x2 sprite sheet of a brass clockwork frog hopping, no borders, no text." \
  --size 1K --transparent -o raw/sheet.png --yes

# Anchor-locked edit (supports optional binary PNG --mask)
python3 scripts/nb3_video.py edit \
  --base raw/frame_001.png --mask raw/mask.png \
  --prompt "Change only the frog's material to iridescent chrome and update its mirror reflection." \
  --size 1K -o raw/frame_002.png --yes
```

**Built-in Nano Banana 3 safeguards:**
- **Cost gate + sidecar logs:** Prints estimated USD cost (`~$0.034` 1K · `~$0.050` 2K · `~$0.113` 4K) and writes a `.meta.json` audit file beside every output.
- **NB3 `HTTP 400` protection:** Automatically excludes legacy text-generation flags (`seed`, `temperature`, `topP`, `topK`, `logprobs`) that `gemini-nano-banana-3` rejects.
- **Native RGBA support:** `--transparent` requests native alpha PNGs directly from NB3, skipping chroma-keying.

---

## CLI Command Reference

```text
scripts/nb3_video.py <command>

  doctor                Verify Python, Pillow, numpy, ffmpeg, HyperFrames, and optional API SDK
  init                  Create a resumable project workspace + manifest.json
  register / status     Track generated images & recover cleanly from transient 503s
  generate / edit       Optional cost-gated direct gemini-nano-banana-3 API calls
  chroma-key            Flood-fill + interior-hole chroma keyer with green/blue/magenta despill
  slice-sheet           Key, slice NxM grids, filter JPEG noise, and baseline/center-align frames
  contact-sheet         Render numbered checkerboard QA strips before final export
  stitch                Compile frames to H.264 MP4 + palette GIF (--duration / --target-frames / --crossfade / --pingpong)
  parallax              Render silky offline 2.5D multi-plane camera parallax MP4 + seamless GIF (--frames / --duration)
  motion                Render paths, parented joints, pose changes and two-link inverse kinematics
  continuous            Render multiple sections on one clock with an optional review report
  hybrid                Layer local movie clips with drawings
  body                  Animate 3D joints, hair and cloth and export NPZ tracks
  film                  Render a list of shots with a cache, in parallel, with exact joins
  timeline              Solve cue rules into exact frames
  moves                 Expand lists of moves into body scenes, list moves, extract new ones
  dynamics              Correct a body scene for gravity, balance and planted feet
  camera                Solve an automatic camera path for a body scene
  poses / drawn         Choose poses to draw, then perform a scene with the drawings
  drift                 Rank frames where a character left the approved design
  spatial               Mix moving WAV sources for headphones (optional SciPy and KEMAR data)
  cinema                Direct multi-shot 9:16 / 16:9 short films with camera rigs, VFX, --total-duration & captions
  caption               Burn 5 styles of word-synced animated subtitles onto any MP4 (preserving audio)
  scaffold-hyperframes  Generate a lint-clean HyperFrames project (index.html + templated scene.html)
```

---

## Repository Structure

```text
nano-banana-video/
├── SKILL.md                    # Agent Skills entry point (progressive disclosure)
├── README.md                   # Documentation & visual gallery
├── LICENSE                     # MIT
├── requirements.txt            # pillow, numpy (+ optional google-genai)
├── scripts/
│   ├── nb3_video.py            # Video/image CLI
│   ├── nb3_motion.py           # Poses, rigs, paths and layered video
│   ├── nb3_body.py             # Articulation, clearance and simulation
│   ├── nb3_fabric.py           # XPBD cloth and locks
│   ├── nb3_stage.py            # Body preview and tracks
│   ├── nb3_film.py             # Film files (with nb3_shotlist, nb3_shots, nb3_cache, nb3_crew, nb3_reel)
│   ├── nb3_timeline.py         # Cue rules to frames
│   ├── nb3_moves.py            # Move lists and fights (with nb3_clip, nb3_joins, nb3_duel and others)
│   ├── nb3_dynamics.py         # Weight (with nb3_flight, nb3_footing, nb3_spin, nb3_mass, nb3_chain)
│   ├── nb3_camera.py           # Automatic camera
│   ├── nb3_poses.py            # Which poses to draw
│   ├── nb3_drawn.py            # Drawings on the figure (with nb3_warp, nb3_cutout, nb3_skeleton)
│   ├── nb3_drift.py            # Design review (with nb3_drift_*)
│   ├── nb3_encode.py           # Frames to FFmpeg one at a time
│   ├── nb3_contact.py          # Curved contacts and 3D two-link geometry
│   ├── nb3_anchors.py          # Banded cel registration
│   └── nb3_spatial.py          # Optional headphone mix
├── references/
│   ├── film.md                 # Film files, cue rules and the cache
│   ├── moves.md                # Move lists, fights and new moves
│   ├── dynamics.md             # Weight, contacts and gravity
│   ├── camera.md               # Automatic camera
│   ├── drawings.md             # Generated poses on the 3D figure
│   ├── drift.md                # Design review
│   ├── body.md                 # 3D scene control and simulation settings
│   ├── contact.md              # Curved contact and pose registration
│   ├── motion.md               # Motion plans, contact checks and sound paths
│   ├── modes.md                # Prompt templates & alignment recipes (Modes 1–3)
│   ├── hyperframes-bridge.md   # HyperFrames composition & Studio editing guide
│   └── direct-api-fallback.md  # Optional GEMINI_API_KEY & NB3 parameter guide
├── tests/
│   ├── test_motion.py          # Timeline, joints, video and spatial audio
│   ├── test_body.py           # Rig, floor, cloth, locks and export
│   ├── test_contact.py        # 3D contact geometry
│   ├── test_anchors.py        # Registration and dense reference checks
│   ├── test_studio.py         # The long-film parts working together
│   ├── test_*.py              # One file for each of the long-film modules
│   └── test_nb3_video.py       # Offline deterministic unittest suite
└── examples/                   # Real end-to-end visual assets & rendered GIFs
```

---

## Companion Skills (Complete 4-Skill AI Short-Film Studio)

Combine `nano-banana-video` with its companion skills for a full **character → script/narration → shots/VFX/captions → synced sound** workflow:

| Skill | What It Adds | Install |
|---|---|---|
| [`mastas3/nano-banana-character-bible`](https://github.com/mastas3/nano-banana-character-bible) | 4-angle turnarounds, expression sheets, exact hex palettes across 5 styles | `npx skills add mastas3/nano-banana-character-bible` |
| **`mastas3/nano-banana-video`** *(this repo)* | 9:16 portrait short films (`cinema`), 5 subtitle styles, sprite loops, material swaps & 2.5D parallax | `npx skills add mastas3/nano-banana-video` |
| [`mastas3/short-film-sfx`](https://github.com/mastas3/short-film-sfx) | Auto-cued procedural Foley, stereo whip-pans, impact hits & auto-ducked music beds | `npx skills add mastas3/short-film-sfx` |
| [`mastas3/short-film-director`](https://github.com/mastas3/short-film-director) | General-purpose 15s–60s director with ElevenLabs / Gemini TTS / offline narration & 3-bus audio master | `npx skills add mastas3/short-film-director` |

---

## Security & Permissions Notice

- **100% local processing by default:** `doctor`, `init`, `register`, `status`, `chroma-key`, `slice-sheet`, `contact-sheet`, `stitch`, `parallax`, `scaffold-hyperframes` and all motion, body and film commands run completely offline using local `Pillow`, `numpy`, and `ffmpeg`.
- **No telemetry, no hidden network calls:** Network requests occur **only** if you explicitly invoke `generate` or `edit` with `--yes` and `GEMINI_API_KEY` set (or when `agy` runs its native `image-generator` subagent).
- **Run tests locally:** `python3 -m unittest discover -s tests -v`

---

## License

MIT © 2026 [Stas Maksin](https://github.com/mastas3)
