# Direct Gemini API Fallback (Outside Antigravity)

Inside Antigravity (`agy`), use the built-in `image-generator` subagent — it already runs `gemini-nano-banana-3` with zero API key setup.

When running from **Claude Code**, **Codex**, **Cursor**, or standalone scripts — or when you specifically want native NB3 API flags (`background="TRANSPARENT"`, binary hard masks, or 2K/4K resolution) — use `nb3_video.py generate` and `nb3_video.py edit`.

## Setup
```bash
pip install google-genai pillow numpy
export GEMINI_API_KEY="your-key-from-google-ai-studio"
```

## Cost-Gated Commands
Both commands print the estimated cost and exit with code `2` unless `--yes` is passed, preventing accidental spend:

```bash
# Single-call transparent sprite sheet (1K ~$0.034)
python3 scripts/nb3_video.py generate \
  --prompt "Clean 2x2 sprite sheet of a brass clockwork frog hopping, no borders, no text." \
  --size 1K --aspect-ratio 1:1 --transparent -o raw/sheet.png --yes

# Anchor-locked edit (with optional binary PNG mask)
python3 scripts/nb3_video.py edit \
  --base raw/frame_001.png --mask raw/mask.png \
  --prompt "Change only the frog's material to iridescent chrome and update its mirror reflection." \
  --size 1K -o raw/frame_002.png --yes
```

Every API call writes a `<output>.meta.json` sidecar recording the model, prompt, resolution, and estimated USD cost.

## Pricing & Important `gemini-nano-banana-3` Gotchas
- **PayGo only (no free API tier):** ~$0.034 (1K), ~$0.050 (2K), ~$0.113 (4K).
- **Forbidden parameters (`HTTP 400 INVALID_ARGUMENT`):** Never pass `temperature`, `topP`, `topK`, `seed`, `logprobs`, or `responseLogprobs` to `gemini-nano-banana-3`. `nb3_video.py` strips all of them by design.
- **Native RGBA transparency:** `--transparent` sends `imageConfig.background = "TRANSPARENT"` so you can skip chroma-keying when using the direct API.
