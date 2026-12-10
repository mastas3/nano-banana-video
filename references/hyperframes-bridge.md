# HyperFrames Bridge Guide

`nb3_video.py scaffold-hyperframes` generates a valid, lint-clean HyperFrames project so you can combine Nano Banana 3 raster frames or layers with deterministic 30–60 fps camera motion, depth-occluded typography, audio, and Studio timeline editing.

## Running HyperFrames in `agy`

```bash
HF_CLI="node $HOME/.gemini/antigravity-cli/skills/hyperframes/scripts/plugin-cli.mjs"

# 1. Lint & contract check
$HF_CLI check <hf_dir> --json

# 2. Visual frame snapshots at key timestamps
$HF_CLI snapshot <hf_dir> --at 0,1.5,3

# 3. Deterministic MP4 render
$HF_CLI render <hf_dir> -o <out.mp4>
```

## Enhancing Scaffolded Compositions

### Mode 1 (`layers`): Depth-Occluded Titles & Atmospheric Motion
Because `00_bg.png` and `01_fg.png` are separate DOM `<img>` nodes inside `#main-scene-stage`:
- Place a `<h1 id="main-scene-title">` with `z-index` **between** `00_bg` (`z-index: 1`) and `01_fg` (`z-index: 2`) so the headline rises cleanly *behind* your foreground subject.
- Scale parallax travel proportionally to layer depth (`scale >= 1.06` prevents edge exposure during pans).

### Mode 3 (`spritesheet`): Stepped Sprite Frames + Smooth Stage Motion
The scaffolded `compositions/scene.html` drives sprite visibility purely from GSAP timeline time (`Math.floor(state.t * spriteFps) % els.length`), keeping playback **100% seek-safe and deterministic**. Layer smooth 30–60 fps motion onto `#main-scene-sprite-wrap` (hop parabolas, shrinking ground shadows, or a scrolling Mode 1 backdrop).

## HyperFrames Contract Rules
1. Keep `<style>`, `<div id="root" data-composition-id="main-scene">`, and `<script>` inside `<template>` in `compositions/scene.html`.
2. Never put CSS `transform` on an element that GSAP tweens; initialize inside `gsap.fromTo(...)`.
3. Never use `Date.now()`, unseeded `Math.random()`, timers, or `repeat: -1`.
4. Keep asset paths relative (`assets/...`, no leading `/`) and prefix sub-composition IDs (`#main-scene-...`).
