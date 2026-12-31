#!/usr/bin/env python3
"""
nb3_video.py — Deterministic helper CLI for the `nano-banana-video` agent skill.

Built natively for Antigravity (`agy`)'s built-in `image-generator` subagent
(powered by gemini-nano-banana-3, zero API key required), with an optional
direct Gemini API fallback (`generate` / `edit`) for Claude Code, Codex,
Cursor, and standalone CI workflows.

Dependencies: Python 3.9+, Pillow, numpy, ffmpeg/ffprobe.
Optional for `generate`/`edit`: google-genai. Optional for `spatial`: scipy and MIT KEMAR compact.zip.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("ERROR: Pillow is required. Install with: pip install pillow", file=sys.stderr)
    sys.exit(1)

try:
    import numpy as np
except ImportError:
    np = None


NB3_MODEL_ID = "gemini-nano-banana-3"
NB3_PRICING_USD = {
    "1K": 0.034,
    "2K": 0.050,
    "4K": 0.113,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_hex_color(value: str) -> Tuple[int, int, int]:
    v = value.strip().lower()
    presets = {
        "green": (0, 255, 0),
        "magenta": (255, 0, 255),
        "blue": (0, 0, 255),
        "white": (255, 255, 255),
        "black": (0, 0, 0),
    }
    if v in presets:
        return presets[v]
    if v.startswith("#"):
        v = v[1:]
    if len(v) == 3:
        v = "".join(c * 2 for c in v)
    if len(v) != 6:
        raise ValueError(f"Invalid color: {value!r}")
    return (int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16))


def estimate_corner_color(img: Image.Image, patch: int = 8) -> Tuple[int, int, int]:
    rgb = img.convert("RGB")
    w, h = rgb.size
    p = max(1, min(patch, w // 8, h // 8))
    samples = []
    corners = [
        (0, 0, p, p),
        (w - p, 0, w, p),
        (0, h - p, p, h),
        (w - p, h - p, w, h),
    ]
    for box in corners:
        crop = rgb.crop(box)
        if np is not None:
            samples.extend(map(tuple, np.array(crop).reshape(-1, 3).tolist()))
        else:
            samples.extend(list(crop.get_flattened_data() if hasattr(crop, "get_flattened_data") else crop.getdata()))
    rs = sorted(c[0] for c in samples)
    gs = sorted(c[1] for c in samples)
    bs = sorted(c[2] for c in samples)
    mid = len(samples) // 2
    return (rs[mid], gs[mid], bs[mid])


def chroma_key_image(
    img: Image.Image,
    color: str = "auto",
    tolerance: float = 65.0,
    softness: float = 30.0,
    despill: float = 0.85,
    flood_fill: bool = True,
    erode: int = 0,
) -> Image.Image:
    """Convert an opaque RGB image on a uniform key backdrop into clean RGBA."""
    if np is None:
        raise RuntimeError("numpy is required for chroma-keying. Install with: pip install numpy")

    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.float32)
    h, w, _ = arr.shape

    if color.strip().lower() == "auto":
        key_rgb = estimate_corner_color(img)
    else:
        key_rgb = parse_hex_color(color)

    kr, kg, kb = float(key_rgb[0]), float(key_rgb[1]), float(key_rgb[2])

    dr = arr[:, :, 0] - kr
    dg = arr[:, :, 1] - kg
    db = arr[:, :, 2] - kb
    dist = np.sqrt(dr * dr + dg * dg + db * db)

    lo = max(1.0, float(tolerance))
    hi = lo + max(1.0, float(softness))
    alpha = np.clip((dist - lo) / (hi - lo), 0.0, 1.0)

    if flood_fill:
        bg_candidate = dist < hi
        visited = np.zeros((h, w), dtype=bool)
        q: deque[Tuple[int, int]] = deque()

        for x in range(w):
            if bg_candidate[0, x] and not visited[0, x]:
                visited[0, x] = True
                q.append((0, x))
            if bg_candidate[h - 1, x] and not visited[h - 1, x]:
                visited[h - 1, x] = True
                q.append((h - 1, x))
        for y in range(h):
            if bg_candidate[y, 0] and not visited[y, 0]:
                visited[y, 0] = True
                q.append((y, 0))
            if bg_candidate[y, w - 1] and not visited[y, w - 1]:
                visited[y, w - 1] = True
                q.append((y, w - 1))

        # Seed BFS from unmistakable pure-key interior holes (e.g., loops in keys,
        # gaps between limbs) so enclosed key holes get full feathered edges too.
        pure_key = dist < (lo * 0.8)
        inner_ys, inner_xs = np.where(pure_key & (~visited))
        for iy, ix in zip(inner_ys.tolist(), inner_xs.tolist()):
            if not visited[iy, ix]:
                visited[iy, ix] = True
                q.append((iy, ix))

        while q:
            cy, cx = q.popleft()
            if cy > 0 and bg_candidate[cy - 1, cx] and not visited[cy - 1, cx]:
                visited[cy - 1, cx] = True
                q.append((cy - 1, cx))
            if cy + 1 < h and bg_candidate[cy + 1, cx] and not visited[cy + 1, cx]:
                visited[cy + 1, cx] = True
                q.append((cy + 1, cx))
            if cx > 0 and bg_candidate[cy, cx - 1] and not visited[cy, cx - 1]:
                visited[cy, cx - 1] = True
                q.append((cy, cx - 1))
            if cx + 1 < w and bg_candidate[cy, cx + 1] and not visited[cy, cx + 1]:
                visited[cy, cx + 1] = True
                q.append((cy, cx + 1))

        alpha = np.where(visited, alpha, 1.0)

    if erode > 0:
        for _ in range(erode):
            padded = np.pad(alpha, 1, mode="edge")
            alpha = np.minimum.reduce([
                padded[0:h, 1:w + 1],
                padded[2:h + 2, 1:w + 1],
                padded[1:h + 1, 0:w],
                padded[1:h + 1, 2:w + 2],
                padded[1:h + 1, 1:w + 1],
            ])

    # Chroma spill suppression (despill) along near-key edges
    if despill > 0:
        r = arr[:, :, 0]
        g = arr[:, :, 1]
        b = arr[:, :, 2]
        if kg > kr + 40 and kg > kb + 40:
            limit = np.maximum(r, b)
            excess = np.maximum(0.0, g - limit)
            edge_weight = np.clip(1.5 - (dist / (hi * 2.2)), 0.15, 1.0)
            arr[:, :, 1] = g - excess * float(despill) * edge_weight
        elif kb > kr + 40 and kb > kg + 40:
            limit = np.maximum(r, g)
            excess = np.maximum(0.0, b - limit)
            edge_weight = np.clip(1.5 - (dist / (hi * 2.2)), 0.15, 1.0)
            arr[:, :, 2] = b - excess * float(despill) * edge_weight
        elif kr > kg + 40 and kb > kg + 40:
            rb_min = np.minimum(r, b)
            excess = np.maximum(0.0, rb_min - g)
            edge_weight = np.clip(1.5 - (dist / (hi * 2.2)), 0.15, 1.0)
            arr[:, :, 0] = r - excess * float(despill) * edge_weight * 0.7
            arr[:, :, 2] = b - excess * float(despill) * edge_weight * 0.7

    arr[:, :, 3] = np.clip(alpha * 255.0, 0.0, 255.0)
    transparent_mask = arr[:, :, 3] < 2.0
    arr[transparent_mask, :3] = 0.0

    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def clean_alpha_bbox(
    img: Image.Image,
    alpha_threshold: int = 24,
    min_pixel_frac: float = 0.002,
) -> Optional[Tuple[int, int, int, int]]:
    """Return a noise-resistant bounding box of opaque pixels in an RGBA image."""
    rgba = img.convert("RGBA")
    if np is None:
        return rgba.getbbox()
    a = np.array(rgba)[:, :, 3]
    mask = a >= alpha_threshold
    if not mask.any():
        return None
    h, w = mask.shape
    min_row = max(2, int(w * min_pixel_frac))
    min_col = max(2, int(h * min_pixel_frac))
    ys = np.where(mask.sum(axis=1) >= min_row)[0]
    xs = np.where(mask.sum(axis=0) >= min_col)[0]
    if len(ys) == 0 or len(xs) == 0:
        ys, xs = np.where(mask)
    return (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)


def make_checkerboard(w: int, h: int, tile: int = 16) -> Image.Image:
    c1 = (44, 48, 58)
    c2 = (58, 63, 76)
    if np is not None:
        yy, xx = np.indices((h, w))
        pat = ((xx // tile) + (yy // tile)) % 2
        arr = np.where(pat[:, :, None] == 0, c1, c2).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
    im = Image.new("RGB", (w, h), c1)
    draw = ImageDraw.Draw(im)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            if ((x // tile) + (y // tile)) % 2 == 1:
                draw.rectangle([x, y, x + tile - 1, y + tile - 1], fill=c2)
    return im


def collect_images(inputs: Sequence[str]) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    paths: List[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in exts:
                    paths.append(child)
        elif any(ch in item for ch in "*?["):
            for match in sorted(glob.glob(item)):
                mp = Path(match)
                if mp.is_file() and mp.suffix.lower() in exts:
                    paths.append(mp)
        elif p.is_file():
            paths.append(p)
    return paths


def load_manifest(project_dir: Path) -> dict:
    mpath = project_dir / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"manifest.json not found in {project_dir}. Run `init` first.")
    return json.loads(mpath.read_text(encoding="utf-8"))


def save_manifest(project_dir: Path, data: dict) -> None:
    mpath = project_dir / "manifest.json"
    mpath.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _extract_genai_image_bytes(response) -> Tuple[bytes, str]:
    """Pull the first image part bytes and mime type from a google-genai response."""
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                mime = getattr(inline, "mime_type", None) or "image/png"
                return inline.data, mime
    raise RuntimeError("No image data returned by gemini-nano-banana-3 response.")


def _run_nb3_api(
    prompt: str,
    output_path: Path,
    model: str = NB3_MODEL_ID,
    aspect_ratio: str = "1:1",
    size: str = "1K",
    transparent: bool = False,
    base_image: Optional[Path] = None,
    mask_image: Optional[Path] = None,
    yes: bool = False,
) -> None:
    """Direct Gemini API fallback for non-Antigravity agents (Claude Code / Codex / Cursor)."""
    est = NB3_PRICING_USD.get(size.upper(), 0.05)
    if not yes:
        print(
            f"[COST GATE] Model={model} | size={size} | aspect={aspect_ratio} | "
            f"transparent={transparent} | est. cost ~${est:.3f} USD.\n"
            f"Re-run with --yes to approve and execute this paid API call.",
            file=sys.stderr,
        )
        sys.exit(2)

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print(
            "ERROR: GEMINI_API_KEY is not set. Inside Antigravity (agy), use the built-in "
            "`image-generator` subagent instead (no API key needed).",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        print("ERROR: google-genai SDK is required for API mode. Install: pip install google-genai", file=sys.stderr)
        sys.exit(1)

    client = genai.Client(api_key=api_key)

    contents: list = []
    if base_image is not None:
        contents.append(Image.open(base_image))
    if mask_image is not None:
        contents.append(Image.open(mask_image))
    contents.append(prompt)

    # IMPORTANT: Never pass temperature, topP, topK, seed, or logprobs to gemini-nano-banana-3
    # (they trigger HTTP 400 INVALID_ARGUMENT).
    image_cfg_kwargs = {"aspect_ratio": aspect_ratio}
    if size.upper() in ("1K", "2K", "4K"):
        image_cfg_kwargs["image_size"] = size.upper()
    if transparent:
        image_cfg_kwargs["background"] = "TRANSPARENT"

    try:
        image_cfg = types.ImageConfig(**image_cfg_kwargs)
    except TypeError:
        # Older google-genai SDK versions may not expose `background` or `image_size` yet.
        image_cfg_kwargs.pop("background", None)
        image_cfg_kwargs.pop("image_size", None)
        image_cfg = types.ImageConfig(**image_cfg_kwargs)

    config = types.GenerateContentConfig(
        response_modalities=["IMAGE"],
        image_config=image_cfg,
    )

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=config,
    )
    raw_bytes, mime = _extract_genai_image_bytes(response)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(raw_bytes)

    sidecar = output_path.with_suffix(output_path.suffix + ".meta.json")
    sidecar.write_text(
        json.dumps(
            {
                "model": model,
                "prompt": prompt,
                "aspect_ratio": aspect_ratio,
                "size": size,
                "transparent": transparent,
                "base_image": str(base_image) if base_image else None,
                "mask_image": str(mask_image) if mask_image else None,
                "mime_type": mime,
                "estimated_cost_usd": est,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved NB3 API image ({mime}, est ~${est:.3f}) -> {output_path}")


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def cmd_doctor(_args: argparse.Namespace) -> None:
    """Inspect local environment readiness for native agy and API modes."""
    checks = []
    checks.append(("python", True, sys.version.split()[0]))
    try:
        import PIL
        checks.append(("Pillow", True, PIL.__version__))
    except ImportError:
        checks.append(("Pillow", False, "pip install pillow"))
    checks.append(("numpy", np is not None, getattr(np, "__version__", "pip install numpy")))
    ff = shutil.which("ffmpeg")
    checks.append(("ffmpeg", ff is not None, ff or "brew install ffmpeg"))
    fp = shutil.which("ffprobe")
    checks.append(("ffprobe", fp is not None, fp or "brew install ffmpeg"))

    try:
        import google.genai  # noqa: F401
        genai_ok = True
        genai_info = "installed (optional direct API fallback)"
    except ImportError:
        genai_ok = False
        genai_info = "not installed (optional — not needed inside agy)"
    checks.append(("google-genai", genai_ok, genai_info))

    has_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    checks.append(("GEMINI_API_KEY", has_key, "set" if has_key else "unset (optional — not needed inside agy)"))

    hf_cli = Path.home() / ".gemini/antigravity-cli/skills/hyperframes/scripts/plugin-cli.mjs"
    checks.append(("hyperframes-cli", hf_cli.exists(), str(hf_cli) if hf_cli.exists() else "not installed (optional)"))

    print("nano-banana-video doctor:")
    required_ok = True
    for name, ok, detail in checks:
        req = name in {"python", "Pillow", "numpy", "ffmpeg", "ffprobe"}
        tag = "OK  " if ok else ("FAIL" if req else "INFO")
        if req and not ok:
            required_ok = False
        print(f"  [{tag}] {name:<16} {detail}")

    if not required_ok:
        sys.exit(1)


def cmd_init(args: argparse.Namespace) -> None:
    root = Path(args.project_dir).resolve()
    for sub in ("raw", "frames", "layers", "qa", "out"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    manifest_path = root / "manifest.json"
    if manifest_path.exists() and not args.force:
        print(f"Manifest already exists at {manifest_path} (use --force to overwrite).")
        return

    manifest = {
        "title": args.title or root.name,
        "mode": args.mode,
        "fps": args.fps,
        "width": args.width,
        "height": args.height,
        "spritesheets": [],
        "frames": [],
        "layers": [],
    }
    save_manifest(root, manifest)
    print(f"Initialized nano-banana-video project ({args.mode}) at: {root}")


def cmd_register(args: argparse.Namespace) -> None:
    root = Path(args.project_dir).resolve()
    manifest = load_manifest(root)

    copied_path = None
    if args.src:
        src = Path(args.src).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"Source image not found: {src}")
        ext = src.suffix.lower() or ".jpg"
        dest_name = f"{args.kind}_{args.id}{ext}"
        dest = root / "raw" / dest_name
        shutil.copy2(src, dest)
        copied_path = str(dest.relative_to(root))

    bucket_map = {
        "frame": "frames",
        "layer": "layers",
        "spritesheet": "spritesheets",
    }
    bucket = manifest[bucket_map[args.kind]]
    existing = next((item for item in bucket if item.get("id") == args.id), None)

    entry = existing or {"id": args.id}
    if args.index is not None:
        entry["index"] = args.index
    if copied_path:
        entry["raw_path"] = copied_path
    if args.prompt:
        entry["prompt"] = args.prompt
    entry["status"] = args.status
    if args.kind == "layer":
        entry["z"] = args.z if args.z is not None else entry.get("z", len(bucket))
        entry["parallax"] = args.parallax if args.parallax is not None else entry.get("parallax", 1.0)
    if args.kind == "frame":
        entry["hold"] = args.hold if args.hold is not None else entry.get("hold", 1)

    if existing is None:
        bucket.append(entry)
    if args.kind == "frame":
        bucket.sort(key=lambda x: (x.get("index", 9999), x.get("id", "")))
    elif args.kind == "layer":
        bucket.sort(key=lambda x: (x.get("z", 0), x.get("id", "")))

    save_manifest(root, manifest)
    print(f"Registered {args.kind} '{args.id}' (status={args.status}) -> {copied_path or 'no file'}")


def cmd_status(args: argparse.Namespace) -> None:
    root = Path(args.project_dir).resolve()
    manifest = load_manifest(root)
    print(f"Project: {manifest['title']} | mode={manifest['mode']} | {manifest['width']}x{manifest['height']} @ {manifest['fps']}fps")
    for section in ("spritesheets", "layers", "frames"):
        items = manifest.get(section, [])
        if not items:
            continue
        done = sum(1 for i in items if i.get("status") == "done")
        failed = sum(1 for i in items if i.get("status") == "failed")
        pending = len(items) - done - failed
        print(f"\n[{section}] total={len(items)} done={done} failed={failed} pending={pending}")
        for it in items:
            extra = f"raw={it.get('raw_path', '-')}"
            if section == "layers":
                extra += f" z={it.get('z', 0)} parallax={it.get('parallax', 1.0)}"
            print(f"  - {it['id']:<16} {it.get('status', 'pending'):<8} {extra}")


def cmd_generate(args: argparse.Namespace) -> None:
    _run_nb3_api(
        prompt=args.prompt,
        output_path=Path(args.output).expanduser().resolve(),
        model=args.model,
        aspect_ratio=args.aspect_ratio,
        size=args.size,
        transparent=args.transparent,
        yes=args.yes,
    )


def cmd_edit(args: argparse.Namespace) -> None:
    _run_nb3_api(
        prompt=args.prompt,
        output_path=Path(args.output).expanduser().resolve(),
        model=args.model,
        aspect_ratio=args.aspect_ratio,
        size=args.size,
        transparent=args.transparent,
        base_image=Path(args.base).expanduser().resolve(),
        mask_image=Path(args.mask).expanduser().resolve() if args.mask else None,
        yes=args.yes,
    )


def cmd_chroma_key(args: argparse.Namespace) -> None:
    src = Path(args.input).expanduser().resolve()
    dst = Path(args.output).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(src)
    keyed = chroma_key_image(
        im,
        color=args.color,
        tolerance=args.tolerance,
        softness=args.softness,
        despill=args.despill,
        flood_fill=not args.no_flood_fill,
        erode=args.erode,
    )
    keyed.save(dst, "PNG")
    print(f"Saved keyed RGBA PNG ({keyed.size[0]}x{keyed.size[1]}): {dst}")


def cmd_slice_sheet(args: argparse.Namespace) -> None:
    src = Path(args.input).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    im = Image.open(src)
    w, h = im.size
    cols, rows = args.cols, args.rows

    if args.chroma_key.lower() != "none":
        im = chroma_key_image(
            im,
            color=args.chroma_key,
            tolerance=args.tolerance,
            softness=args.softness,
            despill=args.despill,
            flood_fill=not args.no_flood_fill,
            erode=args.erode,
        )
    else:
        im = im.convert("RGBA")

    cw = w / cols
    ch = h / rows

    cells: List[Image.Image] = []
    coords = (
        [(r, c) for r in range(rows) for c in range(cols)]
        if args.order == "row-major"
        else [(r, c) for c in range(cols) for r in range(rows)]
    )
    for r, c in coords:
        x0 = int(round(c * cw))
        y0 = int(round(r * ch))
        x1 = int(round((c + 1) * cw))
        y1 = int(round((r + 1) * ch))
        cells.append(im.crop((x0, y0, x1, y1)))

    start_idx = max(1, int(getattr(args, "start_index", 1)))
    if args.align == "none":
        target_w, target_h = int(round(cw)), int(round(ch))
        if args.canvas:
            target_w, target_h = map(int, args.canvas.lower().split("x"))
        for idx, cell in enumerate(cells, start_idx):
            if cell.size != (target_w, target_h):
                cell = cell.resize((target_w, target_h), Image.Resampling.LANCZOS)
            out_path = out_dir / f"frame_{idx:03d}.png"
            cell.save(out_path, "PNG")
        print(f"Sliced {len(cells)} raw grid frames ({target_w}x{target_h}, start={start_idx}) -> {out_dir}")
        return

    cropped: List[Tuple[Image.Image, Tuple[int, int, int, int]]] = []
    max_w = 1
    max_h = 1
    heights = []
    for idx, cell in enumerate(cells, 1):
        bbox = clean_alpha_bbox(cell)
        if bbox is None:
            print(f"WARNING: frame {idx} appears empty after keying.", file=sys.stderr)
            cropped.append((cell, (0, 0, cell.width, cell.height)))
            continue
        sub = cell.crop(bbox)
        cropped.append((sub, bbox))
        max_w = max(max_w, sub.width)
        max_h = max(max_h, sub.height)
        heights.append(sub.height)

    pad = args.pad
    if args.canvas:
        canvas_w, canvas_h = map(int, args.canvas.lower().split("x"))
    else:
        canvas_w = max_w + 2 * pad
        canvas_h = max_h + 2 * pad
        canvas_w += canvas_w % 2
        canvas_h += canvas_h % 2

    scale = 1.0
    avail_w = max(1, canvas_w - 2 * pad)
    avail_h = max(1, canvas_h - 2 * pad)
    if max_w > avail_w or max_h > avail_h:
        scale = min(avail_w / max_w, avail_h / max_h)

    for idx, (sub, _bbox) in enumerate(cropped, start_idx):
        if scale < 1.0:
            nw = max(1, int(round(sub.width * scale)))
            nh = max(1, int(round(sub.height * scale)))
            sub = sub.resize((nw, nh), Image.Resampling.LANCZOS)

        frame = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        px = (canvas_w - sub.width) // 2
        if args.align == "bottom-center":
            py = canvas_h - pad - sub.height
        else:
            py = (canvas_h - sub.height) // 2
        frame.alpha_composite(sub, (px, py))

        out_path = out_dir / f"frame_{idx:03d}.png"
        frame.save(out_path, "PNG")

    print(f"Sliced & aligned ({args.align}) {len(cropped)} frames on {canvas_w}x{canvas_h} (start={start_idx}) -> {out_dir}")
    if heights:
        mn, mx = min(heights), max(heights)
        drift = (mx - mn) / max(1, mx)
        print(f"Sprite height range: {mn}px..{mx}px (spread {drift * 100:.1f}%)")
        if drift > 0.35:
            print("NOTE: >35% height spread detected (normal for crouch-vs-jump; verify in contact sheet).")


def cmd_contact_sheet(args: argparse.Namespace) -> None:
    files = collect_images(args.inputs)
    if not files:
        print("ERROR: No input images found.", file=sys.stderr)
        sys.exit(1)

    cols = min(args.cols, len(files))
    rows = math.ceil(len(files) / cols)
    tw = args.thumb_width

    first = Image.open(files[0])
    aspect = first.height / max(1, first.width)
    th = max(64, int(round(tw * aspect)))
    label_h = 28 if args.label else 0
    gap = 8

    sheet_w = cols * tw + (cols + 1) * gap
    sheet_h = rows * (th + label_h) + (rows + 1) * gap
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 26, 32))
    draw = ImageDraw.Draw(sheet)

    for idx, fp in enumerate(files):
        r = idx // cols
        c = idx % cols
        x = gap + c * (tw + gap)
        y = gap + r * (th + label_h + gap)

        im = Image.open(fp).convert("RGBA")
        im.thumbnail((tw, th), Image.Resampling.LANCZOS)

        if args.bg == "checkerboard":
            bg = make_checkerboard(tw, th, tile=14)
        else:
            bg = Image.new("RGB", (tw, th), parse_hex_color(args.bg))

        ox = (tw - im.width) // 2
        oy = (th - im.height) // 2
        bg_rgba = bg.convert("RGBA")
        bg_rgba.alpha_composite(im, (ox, oy))
        sheet.paste(bg_rgba.convert("RGB"), (x, y))

        if args.label:
            text = f"#{idx + 1:02d}  {fp.name}"
            draw.rectangle([x, y + th, x + tw, y + th + label_h], fill=(32, 36, 46))
            draw.text((x + 8, y + th + 6), text[:40], fill=(230, 234, 244))

    dst = Path(args.output).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dst, "PNG")
    print(f"Saved contact sheet ({len(files)} frames, {cols}x{rows}) -> {dst}")


def cmd_stitch(args: argparse.Namespace) -> None:
    files = collect_images(args.inputs)
    if not files:
        print("ERROR: No input frames found.", file=sys.stderr)
        sys.exit(1)

    seq: List[Path] = list(files)
    if args.pingpong and len(seq) > 2:
        seq = seq + list(reversed(seq[1:-1]))
    base_cycle = list(seq)
    loops = max(1, args.loops)
    target_src_frames = 0
    if getattr(args, "target_frames", 0) and args.target_frames > 0:
        out_fps_est = args.out_fps or max(24, int(round(args.fps)))
        target_dur = args.target_frames / max(1.0, float(out_fps_est))
        target_src_frames = max(1, int(math.ceil(target_dur * args.fps / max(1, args.hold))))
    elif getattr(args, "duration", 0.0) and args.duration > 0:
        target_src_frames = max(1, int(math.ceil(args.duration * args.fps / max(1, args.hold))))

    if target_src_frames > 0:
        reps = max(1, math.ceil(target_src_frames / max(1, len(base_cycle))))
        seq = (base_cycle * reps)[:target_src_frames]
    else:
        seq = base_cycle * loops

    bg_img: Optional[Image.Image] = None
    if args.bg_image:
        bg_img = Image.open(Path(args.bg_image).expanduser().resolve()).convert("RGBA")

    first = Image.open(seq[0])
    out_w = args.width or first.width
    out_h = args.height or first.height
    out_w += out_w % 2
    out_h += out_h % 2
    bg_rgb = parse_hex_color(args.bg)

    out_mp4 = Path(args.output).expanduser().resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="nb3_stitch_") as tmp:
        tmp_dir = Path(tmp)
        prepared: List[Path] = []
        for fp in seq:
            im = Image.open(fp).convert("RGBA")
            if bg_img is not None:
                canvas = bg_img.resize((out_w, out_h), Image.Resampling.LANCZOS).copy()
            else:
                canvas = Image.new("RGBA", (out_w, out_h), (*bg_rgb, 255))

            scale = min(out_w / im.width, out_h / im.height)
            nw = max(1, int(round(im.width * scale)))
            nh = max(1, int(round(im.height * scale)))
            resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
            ox = (out_w - nw) // 2
            oy = (out_h - nh) // 2
            canvas.alpha_composite(resized, (ox, oy))

            repeat_count = max(1, args.hold) if args.crossfade <= 0 else 1
            for _ in range(repeat_count):
                out_frame = tmp_dir / f"f_{len(prepared) + 1:05d}.png"
                canvas.convert("RGB").save(out_frame, "PNG")
                prepared.append(out_frame)

        out_fps = args.out_fps or max(24, int(round(args.fps)))

        if args.crossfade > 0 and len(prepared) > 1:
            frame_dur = (1.0 / args.fps) * max(1, args.hold)
            xf = min(args.crossfade, frame_dur * 0.45)
            cmd = ["ffmpeg", "-y"]
            for p in prepared:
                cmd += ["-loop", "1", "-t", f"{frame_dur:.4f}", "-i", str(p)]
            filters = []
            prev = "[0:v]"
            offset = frame_dur - xf
            for i in range(1, len(prepared)):
                nxt = f"[{i}:v]"
                lbl = f"[v{i}]" if i < len(prepared) - 1 else "[vout]"
                filters.append(f"{prev}{nxt}xfade=transition=fade:duration={xf:.4f}:offset={offset:.4f}{lbl}")
                prev = lbl
                offset += frame_dur - xf
            cmd += [
                "-filter_complex", ";".join(filters),
                "-map", "[vout]",
                "-r", str(out_fps),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
                str(out_mp4),
            ]
        else:
            vf_parts = []
            if args.interpolate and args.interpolate > args.fps:
                vf_parts.append(
                    f"minterpolate=fps={args.interpolate}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
                )
                out_fps = args.interpolate
            cmd = [
                "ffmpeg", "-y",
                "-framerate", str(args.fps),
                "-i", str(tmp_dir / "f_%05d.png"),
            ]
            if vf_parts:
                cmd += ["-vf", ",".join(vf_parts)]
            cmd += [
                "-r", str(out_fps),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
                str(out_mp4),
            ]

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print("FFmpeg error:\n" + res.stderr, file=sys.stderr)
            sys.exit(res.returncode)

        if args.gif:
            gif_path = Path(args.gif).expanduser().resolve()
            gif_path.parent.mkdir(parents=True, exist_ok=True)
            gif_fps = min(15, max(4, int(round(args.fps)))) if args.crossfade <= 0 else min(18, out_fps)
            gif_w = min(args.gif_width, out_w)
            gif_cmd = [
                "ffmpeg", "-y", "-i", str(out_mp4),
                "-vf", f"fps={gif_fps},scale={gif_w}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer",
                str(gif_path),
            ]
            gres = subprocess.run(gif_cmd, capture_output=True, text=True)
            if gres.returncode != 0:
                print("FFmpeg GIF error:\n" + gres.stderr, file=sys.stderr)
                sys.exit(gres.returncode)
            print(f"Saved GIF -> {gif_path}")

    print(f"Rendered MP4 ({len(seq)} source frames @ {args.fps}fps -> {out_fps}fps) -> {out_mp4}")


def cmd_parallax(args: argparse.Namespace) -> None:
    """Render a smooth 2.5D multi-plane parallax MP4 (and optional seamless loop GIF) offline."""
    layer_files = collect_images(args.inputs)
    if len(layer_files) < 2:
        print("ERROR: parallax needs at least 2 layer images (sorted back-to-front).", file=sys.stderr)
        sys.exit(1)

    loaded = [Image.open(p).convert("RGBA") for p in layer_files]
    out_w = args.width or loaded[0].width
    out_h = args.height or loaded[0].height
    out_w += out_w % 2
    out_h += out_h % 2

    fps = max(1, int(args.fps))
    if getattr(args, "frames", 0) and args.frames > 0:
        total_frames = max(2, int(args.frames))
    else:
        total_frames = max(2, int(round(args.duration * fps)))
    drift = float(args.drift)
    zoom = float(args.zoom)
    n_layers = len(loaded)

    # Pre-fit base layers to output aspect
    fitted = [im.resize((out_w, out_h), Image.Resampling.LANCZOS) for im in loaded]

    out_mp4 = Path(args.output).expanduser().resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="nb3_parallax_") as tmp:
        tmp_dir = Path(tmp)
        for fi in range(total_frames):
            t = fi / total_frames
            if args.seamless_loop:
                # Smooth cosine ping-pong: starts at 0, peaks at 1, returns seamlessly to 0
                u = 0.5 - 0.5 * math.cos(2.0 * math.pi * t)
            else:
                # Smooth ease-in-out 0 -> 1
                u = 0.5 - 0.5 * math.cos(math.pi * t)

            canvas = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 255))
            for idx, layer in enumerate(fitted):
                depth = idx / max(1, n_layers - 1)
                # Back layers drift slightly right, foreground layers drift further left -> real camera truck
                travel = (0.28 - 1.0 * depth) * drift
                dx = travel * (u - 0.5)
                dy = (-0.18 * depth) * drift * (u - 0.5)

                # Overscale enough so edges never expose empty margins
                min_margin_scale = 1.0 + (abs(travel) * 1.35 + 12.0) / min(out_w, out_h)
                sc = min_margin_scale + zoom * (0.35 + 0.65 * depth) * u
                sw = max(out_w, int(round(out_w * sc)))
                sh = max(out_h, int(round(out_h * sc)))
                scaled = layer.resize((sw, sh), Image.Resampling.BICUBIC)

                ox = int(round((out_w - sw) / 2.0 + dx))
                oy = int(round((out_h - sh) / 2.0 + dy))
                # Clamp so full-bleed layers never uncover borders
                ox = min(0, max(out_w - sw, ox))
                oy = min(0, max(out_h - sh, oy))
                canvas.alpha_composite(scaled, (ox, oy))

            frame_path = tmp_dir / f"p_{fi + 1:05d}.png"
            canvas.convert("RGB").save(frame_path, "PNG")

        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", str(tmp_dir / "p_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
            str(out_mp4),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print("FFmpeg error:\n" + res.stderr, file=sys.stderr)
            sys.exit(res.returncode)

        if args.gif:
            gif_path = Path(args.gif).expanduser().resolve()
            gif_path.parent.mkdir(parents=True, exist_ok=True)
            gif_fps = min(18, fps)
            gif_w = min(args.gif_width, out_w)
            gif_cmd = [
                "ffmpeg", "-y", "-i", str(out_mp4),
                "-vf", f"fps={gif_fps},scale={gif_w}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer",
                str(gif_path),
            ]
            gres = subprocess.run(gif_cmd, capture_output=True, text=True)
            if gres.returncode != 0:
                print("FFmpeg GIF error:\n" + gres.stderr, file=sys.stderr)
                sys.exit(gres.returncode)
            print(f"Saved parallax GIF -> {gif_path}")

    print(f"Rendered 2.5D parallax MP4 ({n_layers} layers, {total_frames} frames @ {fps}fps) -> {out_mp4}")


def _render_camera_frame(
    img: Image.Image,
    out_w: int,
    out_h: int,
    t: float,
    camera: str,
    zoom_from: float,
    zoom_to: float,
    tilt_from: float,
    tilt_to: float,
    shake_amp: float,
    fi: int,
) -> Image.Image:
    """Apply smooth cinematic zoom, pan, Dutch tilt, and optional impact shake."""
    # Easing curve based on camera style
    if camera == "crash-zoom":
        u = 1.0 - (1.0 - t) ** 4
    elif camera in ("dolly-in", "dolly-out", "dutch-tilt"):
        u = 0.5 - 0.5 * math.cos(math.pi * t)
    else:
        # Smooth S-curve for sweeps
        u = t * t * (3.0 - 2.0 * t)

    zoom = zoom_from + (zoom_to - zoom_from) * u
    angle = tilt_from + (tilt_to - tilt_from) * u

    # Base fit-cover scale from source to output canvas
    sw, sh = img.size
    cover_scale = max(out_w / sw, out_h / sh)

    # Extra safety zoom if rotated so corners never expose empty background
    rad = abs(math.radians(angle))
    rot_safety = math.cos(rad) + math.sin(rad) * max(out_w / out_h, out_h / out_w)
    eff_zoom = max(zoom, rot_safety + 0.02)

    # Directional pan offsets expressed as fraction of available overflow
    pan_x_frac = 0.0
    pan_y_frac = 0.0
    if camera == "pan-up":
        pan_y_frac = 0.45 - 0.90 * u
    elif camera == "pan-down":
        pan_y_frac = -0.45 + 0.90 * u
    elif camera == "pan-left":
        pan_x_frac = 0.45 - 0.90 * u
    elif camera == "pan-right":
        pan_x_frac = -0.45 + 0.90 * u
    elif camera == "orbit-sway":
        pan_x_frac = 0.30 * math.sin(2.0 * math.pi * t)
        pan_y_frac = 0.15 * math.cos(2.0 * math.pi * t)

    total_scale = cover_scale * eff_zoom
    # Max safe center shift in source pixels
    vis_w_src = out_w / total_scale
    vis_h_src = out_h / total_scale
    max_dx_src = max(0.0, (sw - vis_w_src) * 0.48)
    max_dy_src = max(0.0, (sh - vis_h_src) * 0.48)

    cx = sw * 0.5 + pan_x_frac * max_dx_src
    cy = sh * 0.5 + pan_y_frac * max_dy_src

    if shake_amp > 0:
        decay = max(0.25, 1.0 - t * 0.75)
        sx = math.sin(fi * 2.7 + 0.4) * shake_amp * decay
        sy = math.cos(fi * 3.3 + 1.1) * shake_amp * decay
        cx += sx / total_scale
        cy += sy / total_scale

    # Affine transform mapping output (x, y) -> source (u, v)
    cos_a = math.cos(math.radians(-angle)) / total_scale
    sin_a = math.sin(math.radians(-angle)) / total_scale
    ox, oy = out_w * 0.5, out_h * 0.5
    a = cos_a
    b = -sin_a
    c = cx - a * ox - b * oy
    d = sin_a
    e = cos_a
    f = cy - d * ox - e * oy

    return img.transform(
        (out_w, out_h),
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=Image.Resampling.BICUBIC,
    )


def _apply_cinema_fx(
    frame: Image.Image,
    fx_list: Sequence[str],
    t: float,
    fi: int,
    shot_idx: int,
) -> Image.Image:
    """Apply deterministic procedural VFX overlays (speedlines, rain, embers, 90s grain, etc.)."""
    if not fx_list:
        return frame

    w, h = frame.size
    out = frame.convert("RGBA")

    # Chromatic aberration split (impact / sci-fi glitch)
    if "chromatic" in fx_list and np is not None:
        arr = np.array(out)
        shift = max(2, int(round(4.5 * (0.4 + 0.6 * math.sin(t * math.pi)))))
        r = np.roll(arr[:, :, 0], shift, axis=1)
        b = np.roll(arr[:, :, 2], -shift, axis=1)
        arr[:, :, 0] = r
        arr[:, :, 2] = b
        out = Image.fromarray(arr, mode="RGBA")

    # Diagonal neon rain streaks
    if "rain" in fx_list:
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        rng = np.random.default_rng(1000 + shot_idx * 37) if np is not None else None
        count = 55
        for i in range(count):
            seed_x = float(rng.random()) if rng is not None else ((i * 73) % 100) / 100.0
            seed_y = float(rng.random()) if rng is not None else ((i * 41) % 100) / 100.0
            speed = 1.6 + (i % 4) * 0.45
            x = int(((seed_x * w) - fi * 3.5 * speed) % (w + 60)) - 30
            y = int(((seed_y * h) + fi * 28.0 * speed) % (h + 120)) - 60
            length = 26 + (i % 3) * 14
            alpha = 65 + (i % 3) * 35
            draw.line([(x, y), (x - 6, y + length)], fill=(180, 235, 255, alpha), width=1 + (i % 2))
        out = Image.alpha_composite(out, overlay)

    # Drifting glowing embers / plasma sparks
    if "embers" in fx_list:
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for i in range(38):
            bx = ((i * 97 + shot_idx * 53) % w)
            by = ((i * 131 + shot_idx * 29) % h)
            x = int((bx + math.sin(fi * 0.14 + i) * 18) % w)
            y = int((by - fi * (3.5 + (i % 4) * 1.4)) % h)
            r = 2 + (i % 3)
            col = (110, 245, 255, 190) if (i % 3 == 0) else (255, 195, 105, 195)
            glow = (col[0], col[1], col[2], 60)
            draw.ellipse([x - r * 2, y - r * 2, x + r * 2, y + r * 2], fill=glow)
            draw.ellipse([x - r, y - r, x + r, y + r], fill=col)
        out = Image.alpha_composite(out, overlay)

    # Classic 90s cartoon 4-point sparkles
    if "stars" in fx_list:
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for i in range(14):
            sx = int(((i * 113 + 47) % (w - 60)) + 30)
            sy = int(((i * 197 + 83) % (h - 80)) + 40)
            pulse = 0.5 + 0.5 * math.sin(fi * 0.45 + i * 1.3)
            if pulse < 0.25:
                continue
            rad = int(6 + pulse * 14)
            a = int(120 + pulse * 135)
            col = (255, 252, 210, a)
            draw.line([(sx - rad, sy), (sx + rad, sy)], fill=col, width=2)
            draw.line([(sx, sy - rad), (sx, sy + rad)], fill=col, width=2)
            draw.ellipse([sx - 3, sy - 3, sx + 3, sy + 3], fill=(255, 255, 255, a))
        out = Image.alpha_composite(out, overlay)

    # Radial anime sakuga speedlines along frame perimeter
    if "speedlines" in fx_list:
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        cx, cy = w * 0.5, h * 0.46
        step = fi // 2  # change on twos like authentic anime
        n_lines = 44
        outer_r = math.hypot(w, h) * 0.65
        for i in range(n_lines):
            ang = (2.0 * math.pi * i / n_lines) + ((step * 0.19 + i * 0.07) % 0.12)
            inner_r = min(w, h) * (0.34 + ((i * 17 + step * 11) % 19) * 0.014)
            x0 = cx + math.cos(ang) * inner_r
            y0 = cy + math.sin(ang) * inner_r
            x1 = cx + math.cos(ang) * outer_r
            y1 = cy + math.sin(ang) * outer_r
            w_line = 2 + ((i + step) % 3)
            alpha = 115 + ((i * 23 + step * 7) % 105)
            draw.line([(x0, y0), (x1, y1)], fill=(255, 255, 255, alpha), width=w_line)
        out = Image.alpha_composite(out, overlay)

    # 90s cel-animation film grain + warm gate-weave + soft scan texture
    if "grain90s" in fx_list and np is not None:
        arr = np.array(out.convert("RGB"), dtype=np.float32)
        rng = np.random.default_rng(7000 + fi)
        noise = rng.normal(0.0, 7.5, size=(h, w, 1)).astype(np.float32)
        arr = arr + noise
        # Slight warm 90s celluloid tint
        arr[:, :, 0] *= 1.03
        arr[:, :, 2] *= 0.96
        # Subtle VHS/cel horizontal line sheen every 4px
        arr[::4, :, :] *= 0.97
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    # Subtle cinematic vignette
    if "vignette" in fx_list and np is not None:
        arr = np.array(out.convert("RGB"), dtype=np.float32)
        yy, xx = np.indices((h, w), dtype=np.float32)
        nx = (xx - w * 0.5) / (w * 0.5)
        ny = (yy - h * 0.5) / (h * 0.5)
        r2 = np.clip(nx * nx + ny * ny, 0.0, 2.0)
        mask = np.clip(1.0 - 0.30 * np.maximum(0.0, r2 - 0.55), 0.58, 1.0)
        arr *= mask[:, :, None]
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    # Entry impact flash
    if "flash" in fx_list and t < 0.22 and np is not None:
        strength = (1.0 - t / 0.22) ** 2 * 0.78
        arr = np.array(out.convert("RGB"), dtype=np.float32)
        arr = arr * (1.0 - strength) + 255.0 * strength
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    return out.convert("RGB")


def _blend_whip_transition(prev_img: Image.Image, next_img: Image.Image, direction: str, u: float) -> Image.Image:
    """Fast directional whip-pan slide with simulated motion blur."""
    w, h = prev_img.size
    canvas = Image.new("RGB", (w, h))
    # Ease fast through the middle
    e = u * u * (3.0 - 2.0 * u)
    if direction == "whip-left":
        shift = int(round(e * w))
        canvas.paste(prev_img, (-shift, 0))
        canvas.paste(next_img, (w - shift, 0))
    elif direction == "whip-right":
        shift = int(round(e * w))
        canvas.paste(prev_img, (shift, 0))
        canvas.paste(next_img, (shift - w, 0))
    else:  # whip-up
        shift = int(round(e * h))
        canvas.paste(prev_img, (0, -shift))
        canvas.paste(next_img, (0, h - shift))

    # Fast horizontal/vertical box-streak blur approximation using numpy
    if np is not None:
        arr = np.array(canvas, dtype=np.float32)
        acc = arr.copy()
        axis = 0 if direction == "whip-up" else 1
        for k in (-14, -7, 7, 14):
            acc += np.roll(arr, k, axis=axis)
        canvas = Image.fromarray(np.clip(acc / 5.0, 0, 255).astype(np.uint8), mode="RGB")
    return canvas


CAPTION_STYLES = ("hormozi", "anime", "cartoon90s", "minimal", "karaoke")

_FONT_CACHE: dict[Tuple[str, int], object] = {}


def _load_bold_font(size: int, style: str = "bold"):
    key = (style, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Impact.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Unicode.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if style == "impact"
        else [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    )
    font = None
    for fp in candidates:
        if Path(fp).exists():
            try:
                font = ImageFont.truetype(fp, size=size)
                break
            except Exception:
                continue
    if font is None:
        font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _normalize_caption_segments(raw_caps: list) -> List[dict]:
    """Ensure every caption segment has word-level timings (auto-split if absent)."""
    segs: List[dict] = []
    for item in raw_caps:
        s = float(item["start"])
        e = float(item["end"])
        text = str(item.get("text", "")).strip()
        speaker = str(item.get("speaker", "")).strip()
        if not text or e <= s:
            continue
        words = item.get("words")
        if not words:
            toks = text.split()
            total_chars = sum(max(1, len(tk)) for tk in toks)
            cur = s
            words = []
            for tk in toks:
                wdur = (e - s) * (max(1, len(tk)) / total_chars)
                words.append({"w": tk, "s": cur, "e": cur + wdur})
                cur += wdur
        segs.append({"start": s, "end": e, "text": text, "speaker": speaker, "words": words})
    return segs


def _draw_caption_overlay(
    frame: Image.Image,
    cur_t: float,
    segments: Sequence[dict],
    style: str = "hormozi",
) -> Image.Image:
    """Burn styled, safe-zone-aware animated captions onto a frame."""
    active = None
    for seg in segments:
        if seg["start"] <= cur_t <= seg["end"]:
            active = seg
            break
    if active is None:
        return frame

    w, h = frame.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Active word index
    words = active["words"]
    active_wi = 0
    for idx, wd in enumerate(words):
        if wd["s"] <= cur_t <= wd["e"]:
            active_wi = idx
            break
        if cur_t > wd["e"]:
            active_wi = idx

    # Fade factor at segment edges
    seg_dur = max(0.05, active["end"] - active["start"])
    local_t = cur_t - active["start"]
    fade = min(1.0, local_t / min(0.10, seg_dur * 0.25), (active["end"] - cur_t) / min(0.10, seg_dur * 0.25))
    alpha_scale = int(round(max(0.0, min(1.0, fade)) * 255))

    # Safe zone: keep clear of TikTok/Shorts bottom 18% UI & right 12% icons
    max_text_w = int(w * 0.82)

    if style == "hormozi":
        # Show punchy 3-word chunk centered around active word, uppercase Impact bold
        chunk_idx = active_wi // 3
        chunk = words[chunk_idx * 3 : (chunk_idx + 1) * 3]
        local_active = active_wi - chunk_idx * 3
        fsize = max(24, int(w * 0.095))
        font = _load_bold_font(fsize, "impact")
        stroke = max(3, int(fsize * 0.11))

        tokens = [c["w"].upper() for c in chunk]
        space_w = int(draw.textlength(" ", font=font))
        widths = [int(draw.textlength(tk, font=font)) for tk in tokens]
        total_w = sum(widths) + space_w * max(0, len(tokens) - 1)
        # Shrink slightly if chunk exceeds safe width
        if total_w > max_text_w:
            fsize = max(18, int(fsize * (max_text_w / total_w)))
            font = _load_bold_font(fsize, "impact")
            space_w = int(draw.textlength(" ", font=font))
            widths = [int(draw.textlength(tk, font=font)) for tk in tokens]
            total_w = sum(widths) + space_w * max(0, len(tokens) - 1)

        cx = (w - total_w) // 2
        cy = int(h * 0.72)
        for i, (tk, tw) in enumerate(zip(tokens, widths)):
            is_act = i == local_active
            fill = (253, 224, 71, alpha_scale) if is_act else (255, 255, 255, alpha_scale)
            y_pop = cy - (6 if is_act else 0)
            draw.text((cx, y_pop + 4), tk, font=font, fill=(0, 0, 0, int(alpha_scale * 0.7)))
            draw.text(
                (cx, y_pop),
                tk,
                font=font,
                fill=fill,
                stroke_width=stroke,
                stroke_fill=(0, 0, 0, alpha_scale),
            )
            cx += tw + space_w

    elif style == "cartoon90s":
        # Chunky tilted/boxed Saturday-morning comic caption banner
        chunk_idx = active_wi // 4
        chunk = words[chunk_idx * 4 : (chunk_idx + 1) * 4]
        local_active = active_wi - chunk_idx * 4
        fsize = max(20, int(w * 0.072))
        font = _load_bold_font(fsize, "impact")
        tokens = [c["w"].upper() for c in chunk]
        line_str = " ".join(tokens)
        tw = int(draw.textlength(line_str, font=font))
        if tw > max_text_w:
            fsize = max(16, int(fsize * (max_text_w / tw)))
            font = _load_bold_font(fsize, "impact")
            tw = int(draw.textlength(line_str, font=font))

        pad_x, pad_y = 20, 12
        bx0 = (w - tw) // 2 - pad_x
        by0 = int(h * 0.73) - pad_y
        bx1 = bx0 + tw + 2 * pad_x
        by1 = by0 + fsize + 2 * pad_y
        # Comic hard drop shadow + bright orange-gold pill with thick ink border
        draw.rounded_rectangle([bx0 + 6, by0 + 6, bx1 + 6, by1 + 6], radius=14, fill=(10, 10, 14, int(alpha_scale * 0.9)))
        draw.rounded_rectangle([bx0, by0, bx1, by1], radius=14, fill=(249, 115, 22, alpha_scale), outline=(12, 12, 16, alpha_scale), width=4)

        cx = bx0 + pad_x
        space_w = int(draw.textlength(" ", font=font))
        for i, tk in enumerate(tokens):
            fill = (254, 240, 138, alpha_scale) if i == local_active else (255, 255, 255, alpha_scale)
            draw.text((cx, by0 + pad_y - 2), tk, font=font, fill=fill, stroke_width=3, stroke_fill=(12, 12, 16, alpha_scale))
            cx += int(draw.textlength(tk, font=font)) + space_w

    elif style == "karaoke":
        # Full phrase with glowing cyan/magenta word sweep
        fsize = max(20, int(w * 0.068))
        font = _load_bold_font(fsize, "bold")
        tokens = [c["w"] for c in words]
        # Wrap into max 2 lines
        lines_toks: List[List[Tuple[int, str]]] = [[]]
        cur_w = 0
        sp_w = int(draw.textlength(" ", font=font))
        for idx, tk in enumerate(tokens):
            tw = int(draw.textlength(tk, font=font))
            if lines_toks[-1] and cur_w + sp_w + tw > max_text_w:
                lines_toks.append([(idx, tk)])
                cur_w = tw
            else:
                lines_toks[-1].append((idx, tk))
                cur_w += (sp_w if len(lines_toks[-1]) > 1 else 0) + tw

        y_base = int(h * 0.75) - (len(lines_toks) - 1) * int(fsize * 0.65)
        for li, row in enumerate(lines_toks):
            row_w = sum(int(draw.textlength(tk, font=font)) for _, tk in row) + sp_w * max(0, len(row) - 1)
            rx = (w - row_w) // 2
            ry = y_base + li * int(fsize * 1.35)
            draw.rounded_rectangle([rx - 14, ry - 8, rx + row_w + 14, ry + fsize + 10], radius=10, fill=(10, 14, 26, int(alpha_scale * 0.72)))
            for wi, tk in row:
                tw = int(draw.textlength(tk, font=font))
                if wi == active_wi:
                    draw.rounded_rectangle([rx - 5, ry - 4, rx + tw + 5, ry + fsize + 6], radius=7, fill=(6, 182, 212, int(alpha_scale * 0.85)))
                    col = (255, 255, 255, alpha_scale)
                elif wi < active_wi:
                    col = (103, 232, 249, alpha_scale)
                else:
                    col = (210, 220, 236, int(alpha_scale * 0.85))
                draw.text((rx, ry), tk, font=font, fill=col, stroke_width=2, stroke_fill=(8, 10, 18, alpha_scale))
                rx += tw + sp_w

    else:
        # `anime` or `minimal`: clean cinema lower-third pill (with optional speaker badge for anime)
        fsize = max(18, int(w * 0.056))
        font = _load_bold_font(fsize, "bold")
        tokens = active["text"].split()
        lines: List[str] = []
        cur = ""
        for tk in tokens:
            cand = f"{cur} {tk}".strip()
            if cur and draw.textlength(cand, font=font) > max_text_w:
                lines.append(cur)
                cur = tk
            else:
                cur = cand
        if cur:
            lines.append(cur)

        line_h = int(fsize * 1.32)
        box_w = max(int(draw.textlength(ln, font=font)) for ln in lines) + 34
        box_h = len(lines) * line_h + 18
        bx0 = (w - box_w) // 2
        by0 = int(h * 0.78) - box_h // 2
        bg_alpha = int(alpha_scale * (0.68 if style == "anime" else 0.80))
        draw.rounded_rectangle([bx0, by0, bx0 + box_w, by0 + box_h], radius=12, fill=(10, 14, 24, bg_alpha))

        if style == "anime" and active.get("speaker"):
            sp_font = _load_bold_font(max(13, int(fsize * 0.62)), "bold")
            sp_txt = active["speaker"].upper()
            sp_w = int(draw.textlength(sp_txt, font=sp_font)) + 16
            draw.rounded_rectangle([bx0, by0 - 26, bx0 + sp_w, by0 - 2], radius=6, fill=(14, 165, 233, alpha_scale))
            draw.text((bx0 + 8, by0 - 23), sp_txt, font=sp_font, fill=(255, 255, 255, alpha_scale))

        for li, ln in enumerate(lines):
            lw = int(draw.textlength(ln, font=font))
            lx = (w - lw) // 2
            ly = by0 + 10 + li * line_h
            fill = (255, 250, 220, alpha_scale) if style == "anime" else (245, 248, 255, alpha_scale)
            draw.text((lx, ly), ln, font=font, fill=fill, stroke_width=2 if style == "anime" else 1, stroke_fill=(0, 0, 0, alpha_scale))

    return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")


def cmd_caption(args: argparse.Namespace) -> None:
    """Burn animated styled captions onto an existing MP4 (preserving its audio track)."""
    vid_in = Path(args.video).expanduser().resolve()
    caps_in = Path(args.captions).expanduser().resolve()
    vid_out = Path(args.output).expanduser().resolve()
    vid_out.parent.mkdir(parents=True, exist_ok=True)

    raw = json.loads(caps_in.read_text(encoding="utf-8"))
    seg_list = raw["segments"] if isinstance(raw, dict) and "segments" in raw else raw
    segments = _normalize_caption_segments(seg_list)

    # Probe fps of input video
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "default=noprint_wrappers=1:nokey=1", str(vid_in)],
        capture_output=True, text=True, check=True,
    )
    num, _, den = probe.stdout.strip().partition("/")
    fps = float(num) / float(den or 1) if num else 24.0

    with tempfile.TemporaryDirectory(prefix="nb3_cap_") as tmp:
        tmp_dir = Path(tmp)
        raw_dir = tmp_dir / "in"
        out_dir = tmp_dir / "out"
        raw_dir.mkdir()
        out_dir.mkdir()

        subprocess.run(
            ["ffmpeg", "-y", "-i", str(vid_in), str(raw_dir / "f_%05d.png")],
            check=True, capture_output=True,
        )
        frames = sorted(raw_dir.glob("f_*.png"))
        for idx, fp in enumerate(frames):
            cur_t = idx / fps
            im = Image.open(fp).convert("RGB")
            im = _draw_caption_overlay(im, cur_t, segments, style=args.style)
            im.save(out_dir / fp.name, "PNG")

        # Re-encode video and copy original audio stream if present
        cmd = [
            "ffmpeg", "-y",
            "-framerate", f"{fps:.6f}",
            "-i", str(out_dir / "f_%05d.png"),
            "-i", str(vid_in),
            "-map", "0:v:0", "-map", "1:a?",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-c:a", "copy", "-shortest", "-movflags", "+faststart",
            str(vid_out),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print("FFmpeg caption mux error:\n" + res.stderr, file=sys.stderr)
            sys.exit(res.returncode)
    print(f"Burned {len(segments)} '{args.style}' captions across {len(frames)} frames -> {vid_out}")


def cmd_cinema(args: argparse.Namespace) -> None:
    """Render a multi-shot portrait/landscape short film with camera moves, VFX, and optional captions."""
    sb_path = Path(args.storyboard).expanduser().resolve()
    sb = json.loads(sb_path.read_text(encoding="utf-8"))
    base_dir = sb_path.parent

    out_w = args.width or int(sb.get("width", 540))
    out_h = args.height or int(sb.get("height", 960))
    out_w += out_w % 2
    out_h += out_h % 2
    fps = args.fps or int(sb.get("fps", 24))
    shots = sb.get("shots", [])
    if not shots:
        print("ERROR: Storyboard JSON must contain a non-empty `shots` list.", file=sys.stderr)
        sys.exit(1)

    # Optional proportional scaling to hit an exact --total-duration or --target-frames
    raw_total_dur = sum(float(s.get("duration", 1.2)) for s in shots)
    dur_scale = 1.0
    if getattr(args, "target_frames", 0) and args.target_frames > 0:
        desired_dur = args.target_frames / max(1.0, float(fps))
        dur_scale = desired_dur / max(0.1, raw_total_dur)
    elif getattr(args, "total_duration", 0.0) and args.total_duration > 0:
        dur_scale = float(args.total_duration) / max(0.1, raw_total_dur)

    captions_segs: List[dict] = []
    if getattr(args, "captions", ""):
        cap_raw = json.loads(Path(args.captions).expanduser().resolve().read_text(encoding="utf-8"))
        seg_list = cap_raw["segments"] if isinstance(cap_raw, dict) and "segments" in cap_raw else cap_raw
        captions_segs = _normalize_caption_segments(seg_list)
    cap_style = getattr(args, "caption_style", "hormozi")

    out_mp4 = Path(args.output).expanduser().resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    # Render each shot into an in-memory frame sequence, then stitch transitions
    rendered_shots: List[Tuple[List[Image.Image], str]] = []
    global_fi = 0
    for s_idx, shot in enumerate(shots):
        img_path = Path(shot["image"])
        if not img_path.is_absolute():
            img_path = (base_dir / img_path).resolve()
        im = Image.open(img_path).convert("RGB")

        dur = float(shot.get("duration", 1.2)) * dur_scale
        n_frames = max(2, int(round(dur * fps)))
        camera = shot.get("camera", "dolly-in")
        zoom_from = float(shot.get("zoom_from", 1.06 if camera != "dolly-out" else 1.24))
        zoom_to = float(shot.get("zoom_to", 1.22 if camera != "dolly-out" else 1.06))
        tilt_from = float(shot.get("tilt_from", 0.0))
        tilt_to = float(shot.get("tilt_to", 0.0))
        fx = list(shot.get("fx", []))
        shake_amp = float(shot.get("shake", 8.0 if "shake" in fx else 0.0))
        transition = shot.get("transition", "cut")

        frames: List[Image.Image] = []
        for fi in range(n_frames):
            t = fi / max(1, n_frames - 1)
            cam_im = _render_camera_frame(
                im, out_w, out_h, t, camera, zoom_from, zoom_to, tilt_from, tilt_to, shake_amp, global_fi
            )
            fx_im = _apply_cinema_fx(cam_im, fx, t, global_fi, s_idx)
            frames.append(fx_im)
            global_fi += 1

        rendered_shots.append((frames, transition))

    # Assemble final frames with transitions
    final_frames: List[Image.Image] = []
    for idx, (frames, transition) in enumerate(rendered_shots):
        if idx == 0:
            final_frames.extend(frames)
            continue

        prev_trans = rendered_shots[idx - 1][1]
        if prev_trans in ("whip-left", "whip-right", "whip-up") and len(final_frames) >= 4 and len(frames) >= 4:
            overlap = 4
            tail = final_frames[-overlap:]
            final_frames = final_frames[:-overlap]
            head = frames[:overlap]
            for k in range(overlap):
                u = (k + 1) / (overlap + 1)
                final_frames.append(_blend_whip_transition(tail[k], head[k], prev_trans, u))
            final_frames.extend(frames[overlap:])
        elif prev_trans == "crossfade" and len(final_frames) >= 6 and len(frames) >= 6:
            overlap = 6
            tail = final_frames[-overlap:]
            final_frames = final_frames[:-overlap]
            head = frames[:overlap]
            for k in range(overlap):
                alpha = (k + 1) / (overlap + 1)
                final_frames.append(Image.blend(tail[k], head[k], alpha))
            final_frames.extend(frames[overlap:])
        elif prev_trans == "flash" and len(final_frames) >= 2 and len(frames) >= 2:
            white = Image.new("RGB", (out_w, out_h), (255, 255, 255))
            final_frames[-1] = Image.blend(final_frames[-1], white, 0.72)
            frames[0] = Image.blend(frames[0], white, 0.78)
            frames[1] = Image.blend(frames[1], white, 0.35)
            final_frames.extend(frames)
        else:
            final_frames.extend(frames)

    with tempfile.TemporaryDirectory(prefix="nb3_cinema_") as tmp:
        tmp_dir = Path(tmp)
        for i, fr in enumerate(final_frames, 1):
            if captions_segs:
                fr = _draw_caption_overlay(fr, (i - 1) / max(1.0, float(fps)), captions_segs, style=cap_style)
            fr.save(tmp_dir / f"c_{i:05d}.png", "PNG")

        cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", str(tmp_dir / "c_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
            str(out_mp4),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print("FFmpeg error:\n" + res.stderr, file=sys.stderr)
            sys.exit(res.returncode)

        if args.gif:
            gif_path = Path(args.gif).expanduser().resolve()
            gif_path.parent.mkdir(parents=True, exist_ok=True)
            gif_fps = min(args.gif_fps, fps)
            gif_w = min(args.gif_width, out_w)
            gif_cmd = [
                "ffmpeg", "-y", "-i", str(out_mp4),
                "-vf", f"fps={gif_fps},scale={gif_w}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=192:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
                str(gif_path),
            ]
            gres = subprocess.run(gif_cmd, capture_output=True, text=True)
            if gres.returncode != 0:
                print("FFmpeg GIF error:\n" + gres.stderr, file=sys.stderr)
                sys.exit(gres.returncode)
            print(f"Saved cinema GIF -> {gif_path}")

    print(f"Rendered cinema short ({len(shots)} shots, {len(final_frames)} frames @ {fps}fps) -> {out_mp4}")


def cmd_scaffold_hyperframes(args: argparse.Namespace) -> None:
    proj = Path(args.project_dir).resolve()
    hf = Path(args.hf_dir).resolve()
    assets_dir = hf / "assets"
    comp_dir = hf / "compositions"
    assets_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)

    w, h = args.width, args.height
    fps = args.fps
    dur = args.duration
    bg = args.bg
    mode = args.mode

    if mode == "layers":
        layer_files = collect_images([str(proj / "layers")])
        if not layer_files:
            raise FileNotFoundError(f"No layer PNGs found in {proj / 'layers'}")
        layers_out = assets_dir / "layers"
        layers_out.mkdir(parents=True, exist_ok=True)
        rel_layers = []
        for idx, lf in enumerate(layer_files):
            dst = layers_out / lf.name
            shutil.copy2(lf, dst)
            rel_layers.append((idx, f"assets/layers/{lf.name}"))

        layer_tags = "\n".join(
            f'          <img id="main-scene-layer-{i}" class="nb3-layer" src="{src}" alt="layer {i}" style="z-index: {i + 1};" />'
            for i, src in rel_layers
        )
        count = max(1, len(rel_layers) - 1)
        tween_lines = []
        for i, _ in rel_layers:
            depth = i / count
            dx = round((depth - 0.35) * 48, 1)
            sc_start = round(1.06 + depth * 0.03, 3)
            sc_end = round(1.06 + depth * 0.09, 3)
            tween_lines.append(
                f'          tl.fromTo("#main-scene-layer-{i}", {{ x: {-dx}, scale: {sc_start} }}, {{ x: {dx}, scale: {sc_end}, duration: {dur}, ease: "sine.inOut" }}, 0);'
            )
        tweens_js = "\n".join(tween_lines)

        scene_html = f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
  </head>
  <body>
    <template>
      <style>
        #root {{
          position: absolute;
          inset: 0;
          overflow: hidden;
          background: {bg};
        }}
        .nb3-stage {{
          position: absolute;
          inset: 0;
        }}
        .nb3-layer {{
          position: absolute;
          inset: 0;
          width: 100%;
          height: 100%;
          object-fit: cover;
          will-change: transform;
        }}
      </style>

      <div id="root" data-composition-id="main-scene" data-width="{w}" data-height="{h}">
        <div id="main-scene-stage" class="nb3-stage" data-layout-allow-overflow>
{layer_tags}
        </div>
      </div>

      <script>
        (function () {{
          const tl = gsap.timeline({{ paused: true }});
{tweens_js}
          window.__timelines["main-scene"] = tl;
        }})();
      </script>
    </template>
  </body>
</html>
"""
    else:
        frame_files = collect_images([str(proj / "frames")])
        if not frame_files:
            raise FileNotFoundError(f"No frame images found in {proj / 'frames'}")
        frames_out = assets_dir / "frames"
        frames_out.mkdir(parents=True, exist_ok=True)
        rel_frames = []
        for ff in frame_files:
            dst = frames_out / ff.name
            shutil.copy2(ff, dst)
            rel_frames.append(f"assets/frames/{ff.name}")

        frames_json = json.dumps(rel_frames)
        sprite_fps = args.sprite_fps
        img_tags = "\n".join(
            f'          <img id="main-scene-f-{i}" class="nb3-frame" src="{src}" alt="frame {i}" style="opacity: {1 if i == 0 else 0};" />'
            for i, src in enumerate(rel_frames)
        )

        motion_js = ""
        if mode == "spritesheet":
            motion_js = f"""
          tl.fromTo("#main-scene-sprite-wrap", {{ x: -160 }}, {{ x: 160, duration: {dur}, ease: "none" }}, 0);"""

        scene_html = f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
  </head>
  <body>
    <template>
      <style>
        #root {{
          position: absolute;
          inset: 0;
          overflow: hidden;
          background: radial-gradient(circle at 50% 42%, #1d2b44 0%, {bg} 78%);
          display: flex;
          align-items: center;
          justify-content: center;
        }}
        #main-scene-sprite-wrap {{
          position: relative;
          width: 72%;
          height: 72%;
          will-change: transform;
        }}
        .nb3-frame {{
          position: absolute;
          inset: 0;
          width: 100%;
          height: 100%;
          object-fit: contain;
          pointer-events: none;
        }}
      </style>

      <div id="root" data-composition-id="main-scene" data-width="{w}" data-height="{h}">
        <div id="main-scene-sprite-wrap" data-layout-allow-overlap>
{img_tags}
        </div>
      </div>

      <script>
        (function () {{
          const frames = {frames_json};
          const els = frames.map((_, i) => document.getElementById("main-scene-f-" + i));
          const state = {{ t: 0 }};
          const spriteFps = {sprite_fps};
          const tl = gsap.timeline({{ paused: true }});
          tl.to(state, {{
            t: {dur},
            duration: {dur},
            ease: "none",
            onUpdate: function () {{
              const idx = Math.floor(state.t * spriteFps) % els.length;
              for (let i = 0; i < els.length; i++) {{
                els[i].style.opacity = i === idx ? "1" : "0";
              }}
            }},
          }}, 0);{motion_js}
          window.__timelines["main-scene"] = tl;
        }})();
      </script>
    </template>
  </body>
</html>
"""

    index_html = f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width={w}, height={h}" />
    <title>Nano Banana Video</title>
    <script src="https://cdn.jsdelivr.net/npm/gsap@3.14.2/dist/gsap.min.js"></script>
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      body {{ margin: 0; overflow: hidden; background: {bg}; }}
      #root {{ position: relative; width: 100%; height: 100%; overflow: hidden; }}
      .scene-host {{ position: absolute; inset: 0; width: 100%; height: 100%; }}
    </style>
  </head>
  <body>
    <div id="root"
         data-composition-id="root"
         data-start="0"
         data-width="{w}"
         data-height="{h}"
         data-fps="{fps}"
         data-duration="{dur}">
      <div id="scene-main"
           class="clip scene-host"
           data-start="0"
           data-duration="{dur}"
           data-track-index="0"
           data-track-kind="graphics"
           data-composition-id="main-scene"
           data-composition-src="compositions/scene.html"
           data-width="{w}"
           data-height="{h}"></div>
    </div>
    <script>
      const rootTl = gsap.timeline({{ paused: true }});
      rootTl.to({{}}, {{ duration: {dur} }}, 0);
      window.__timelines["root"] = rootTl;
    </script>
  </body>
</html>
"""

    (comp_dir / "scene.html").write_text(scene_html, encoding="utf-8")
    (hf / "index.html").write_text(index_html, encoding="utf-8")
    print(f"Scaffolded HyperFrames ({mode}) project at: {hf}")


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------

def cmd_spatial(args: argparse.Namespace) -> None:
    try:
        from nb3_spatial import command
    except ImportError as err:
        raise SystemExit("spatial requires numpy and scipy. Install: pip install numpy scipy") from err
    command(args)


def cmd_body(args: argparse.Namespace) -> None:
    from nb3_stage import command
    command(args)


def cmd_motion(args: argparse.Namespace) -> None:
    from nb3_motion import command
    command(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Helper CLI for the nano-banana-video skill.")
    sub = p.add_subparsers(dest="cmd", required=True)

    for mode, help_text in [
        ("motion", "Render timed drawings, paths and parented joints"),
        ("continuous", "Render named sections on one unbroken timeline"),
        ("hybrid", "Combine local movie layers with animated artwork"),
    ]:
        m = sub.add_parser(mode, help=help_text)
        m.add_argument("plan", help="Motion JSON (see references/motion.md)")
        m.add_argument("-o", "--output", required=True, help="Destination MP4")
        m.add_argument("--report", type=Path, help="Save visual review markers in JSON")
        m.add_argument("--audio", type=Path, help="Local soundtrack, padded or cut to length")
        m.set_defaults(func=cmd_motion)

    body = sub.add_parser("body", help="Render 3D joints, dynamic hair and cloth panels")
    body.add_argument("plan", type=Path, help="Body scene JSON (see references/body.md)")
    body.add_argument("-o", "--output", type=Path, required=True, help="MP4 preview")
    body.add_argument("--report", type=Path, help="Write reach, attachment and strain checks")
    body.add_argument("--tracks", type=Path, help="Export world-space joints and pieces to NPZ")
    body.set_defaults(func=cmd_body)

    sp = sub.add_parser("spatial", help="Mix moving sounds for headphones with MIT KEMAR data")
    sp.add_argument("plan", type=Path)
    sp.add_argument("--hrir", type=Path, required=True, help="Local KEMAR compact.zip")
    sp.add_argument("-o", "--output", type=Path, required=True)
    sp.set_defaults(func=cmd_spatial)

    p_doc = sub.add_parser("doctor", help="Check local dependencies (Pillow, numpy, ffmpeg, optional API SDK)")
    p_doc.set_defaults(func=cmd_doctor)

    p_init = sub.add_parser("init", help="Initialize a resumable animation project workspace")
    p_init.add_argument("project_dir")
    p_init.add_argument("--mode", choices=["layers", "stopmotion", "spritesheet", "motion", "continuous", "hybrid"], required=True)
    p_init.add_argument("--fps", type=float, default=8.0)
    p_init.add_argument("--width", type=int, default=1080)
    p_init.add_argument("--height", type=int, default=1080)
    p_init.add_argument("--title", default="")
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=cmd_init)

    p_reg = sub.add_parser("register", help="Record a generated image in manifest.json")
    p_reg.add_argument("project_dir")
    p_reg.add_argument("--kind", choices=["frame", "layer", "spritesheet"], required=True)
    p_reg.add_argument("--id", required=True)
    p_reg.add_argument("--src", default="")
    p_reg.add_argument("--prompt", default="")
    p_reg.add_argument("--index", type=int, default=None)
    p_reg.add_argument("--status", choices=["done", "failed", "pending"], default="done")
    p_reg.add_argument("--z", type=int, default=None)
    p_reg.add_argument("--parallax", type=float, default=None)
    p_reg.add_argument("--hold", type=int, default=None)
    p_reg.set_defaults(func=cmd_register)

    p_stat = sub.add_parser("status", help="Show manifest progress and failed/pending items")
    p_stat.add_argument("project_dir")
    p_stat.set_defaults(func=cmd_status)

    p_gen = sub.add_parser("generate", help="Direct gemini-nano-banana-3 API generation (optional fallback outside agy)")
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("-o", "--output", required=True)
    p_gen.add_argument("--model", default=NB3_MODEL_ID)
    p_gen.add_argument("--aspect-ratio", default="1:1")
    p_gen.add_argument("--size", choices=["1K", "2K", "4K"], default="1K")
    p_gen.add_argument("--transparent", action="store_true", help="Request native RGBA transparency")
    p_gen.add_argument("--yes", action="store_true", help="Confirm paid API call")
    p_gen.set_defaults(func=cmd_generate)

    p_ed = sub.add_parser("edit", help="Direct gemini-nano-banana-3 image edit / masked edit (optional fallback outside agy)")
    p_ed.add_argument("--base", required=True, help="Anchor image path")
    p_ed.add_argument("--mask", default="", help="Optional binary PNG mask path")
    p_ed.add_argument("--prompt", required=True)
    p_ed.add_argument("-o", "--output", required=True)
    p_ed.add_argument("--model", default=NB3_MODEL_ID)
    p_ed.add_argument("--aspect-ratio", default="1:1")
    p_ed.add_argument("--size", choices=["1K", "2K", "4K"], default="1K")
    p_ed.add_argument("--transparent", action="store_true")
    p_ed.add_argument("--yes", action="store_true", help="Confirm paid API call")
    p_ed.set_defaults(func=cmd_edit)

    p_ck = sub.add_parser("chroma-key", help="Convert solid-backdrop image to clean despilled RGBA PNG")
    p_ck.add_argument("input")
    p_ck.add_argument("output")
    p_ck.add_argument("--color", default="auto", help="auto|green|magenta|blue|#RRGGBB")
    p_ck.add_argument("--tolerance", type=float, default=65.0)
    p_ck.add_argument("--softness", type=float, default=30.0)
    p_ck.add_argument("--despill", type=float, default=0.85)
    p_ck.add_argument("--no-flood-fill", action="store_true")
    p_ck.add_argument("--erode", type=int, default=0)
    p_ck.set_defaults(func=cmd_chroma_key)

    p_sl = sub.add_parser("slice-sheet", help="Key, slice, and anchor-align an NxM sprite sheet")
    p_sl.add_argument("input")
    p_sl.add_argument("output_dir")
    p_sl.add_argument("--cols", type=int, required=True)
    p_sl.add_argument("--rows", type=int, required=True)
    p_sl.add_argument("--chroma-key", default="auto", help="auto|green|magenta|blue|#RRGGBB|none")
    p_sl.add_argument("--tolerance", type=float, default=65.0)
    p_sl.add_argument("--softness", type=float, default=30.0)
    p_sl.add_argument("--despill", type=float, default=0.85)
    p_sl.add_argument("--no-flood-fill", action="store_true")
    p_sl.add_argument("--erode", type=int, default=0)
    p_sl.add_argument("--align", choices=["bottom-center", "center", "none"], default="bottom-center")
    p_sl.add_argument("--pad", type=int, default=24)
    p_sl.add_argument("--canvas", default="", help="Optional WxH e.g. 512x512")
    p_sl.add_argument("--order", choices=["row-major", "col-major"], default="row-major")
    p_sl.add_argument("--start-index", type=int, default=1, help="Starting frame number for multi-sheet appending")
    p_sl.set_defaults(func=cmd_slice_sheet)

    p_cs = sub.add_parser("contact-sheet", help="Build a numbered QA contact sheet")
    p_cs.add_argument("inputs", nargs="+")
    p_cs.add_argument("-o", "--output", required=True)
    p_cs.add_argument("--cols", type=int, default=4)
    p_cs.add_argument("--thumb-width", type=int, default=360)
    p_cs.add_argument("--bg", default="checkerboard")
    p_cs.add_argument("--label", action="store_true")
    p_cs.set_defaults(func=cmd_contact_sheet)

    p_st = sub.add_parser("stitch", help="Stitch frames into MP4 (and optional GIF)")
    p_st.add_argument("inputs", nargs="+")
    p_st.add_argument("-o", "--output", required=True)
    p_st.add_argument("--fps", type=float, default=8.0)
    p_st.add_argument("--out-fps", type=int, default=0)
    p_st.add_argument("--hold", type=int, default=1)
    p_st.add_argument("--loops", type=int, default=1)
    p_st.add_argument("--duration", type=float, default=0.0, help="Target output duration in seconds (auto-loops frames)")
    p_st.add_argument("--target-frames", type=int, default=0, help="Exact target output frame count (auto-loops frames)")
    p_st.add_argument("--pingpong", action="store_true")
    p_st.add_argument("--width", type=int, default=0)
    p_st.add_argument("--height", type=int, default=0)
    p_st.add_argument("--bg", default="#0f172a")
    p_st.add_argument("--bg-image", default="")
    p_st.add_argument("--crossfade", type=float, default=0.0)
    p_st.add_argument("--interpolate", type=int, default=0, help="Target fps for FFmpeg optical-flow minterpolate")
    p_st.add_argument("--gif", default="")
    p_st.add_argument("--gif-width", type=int, default=540)
    p_st.set_defaults(func=cmd_stitch)

    p_px = sub.add_parser("parallax", help="Render a smooth 2.5D parallax MP4/GIF offline from stacked layers")
    p_px.add_argument("inputs", nargs="+", help="Layer directory or ordered layer PNGs (back-to-front)")
    p_px.add_argument("-o", "--output", required=True)
    p_px.add_argument("--duration", type=float, default=4.0)
    p_px.add_argument("--frames", type=int, default=0, help="Exact number of frames to render (overrides duration * fps)")
    p_px.add_argument("--fps", type=int, default=24)
    p_px.add_argument("--width", type=int, default=0)
    p_px.add_argument("--height", type=int, default=0)
    p_px.add_argument("--drift", type=float, default=64.0, help="Horizontal camera parallax amplitude in px")
    p_px.add_argument("--zoom", type=float, default=0.06, help="Subtle depth push-in scale factor")
    p_px.add_argument("--seamless-loop", action="store_true", help="Cosine back-and-forth loop with zero seam")
    p_px.add_argument("--gif", default="")
    p_px.add_argument("--gif-width", type=int, default=560)
    p_px.set_defaults(func=cmd_parallax)

    p_cn = sub.add_parser("cinema", help="Render a multi-shot portrait/landscape short film with camera moves & VFX")
    p_cn.add_argument("storyboard", help="Path to storyboard JSON defining shots, camera moves, transitions, and VFX")
    p_cn.add_argument("-o", "--output", required=True)
    p_cn.add_argument("--fps", type=int, default=0)
    p_cn.add_argument("--total-duration", type=float, default=0.0, help="Scale shot durations proportionally to hit exact seconds (e.g. 15, 30, 60)")
    p_cn.add_argument("--target-frames", type=int, default=0, help="Scale shot durations proportionally to hit exact output frame count")
    p_cn.add_argument("--captions", default="", help="Optional captions JSON to burn in")
    p_cn.add_argument("--caption-style", choices=list(CAPTION_STYLES), default="hormozi")
    p_cn.add_argument("--width", type=int, default=0)
    p_cn.add_argument("--height", type=int, default=0)
    p_cn.add_argument("--gif", default="")
    p_cn.add_argument("--gif-width", type=int, default=300)
    p_cn.add_argument("--gif-fps", type=int, default=14)
    p_cn.set_defaults(func=cmd_cinema)

    p_cap = sub.add_parser("caption", help="Burn animated styled captions onto any MP4 (preserving audio)")
    p_cap.add_argument("video", help="Input MP4 file")
    p_cap.add_argument("captions", help="Captions JSON with start/end/text (and optional word timings)")
    p_cap.add_argument("-o", "--output", required=True)
    p_cap.add_argument("--style", choices=list(CAPTION_STYLES), default="hormozi")
    p_cap.set_defaults(func=cmd_caption)

    p_hf = sub.add_parser("scaffold-hyperframes", help="Create a ready-to-render HyperFrames composition")
    p_hf.add_argument("project_dir")
    p_hf.add_argument("hf_dir")
    p_hf.add_argument("--mode", choices=["layers", "spritesheet", "stopmotion"], required=True)
    p_hf.add_argument("--fps", type=int, default=30)
    p_hf.add_argument("--duration", type=float, default=5.0)
    p_hf.add_argument("--width", type=int, default=1080)
    p_hf.add_argument("--height", type=int, default=1080)
    p_hf.add_argument("--bg", default="#0b1020")
    p_hf.add_argument("--sprite-fps", type=float, default=8.0)
    p_hf.set_defaults(func=cmd_scaffold_hyperframes)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
