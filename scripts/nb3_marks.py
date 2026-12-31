"""Check the drawings of a pose sheet and lay its joint marks over them."""

from __future__ import annotations

import math

import numpy as np
from nb3_cutout import grow
from nb3_skeleton import JOINTS, SEGMENTS
from PIL import Image, ImageColor, ImageDraw

SOLID = 192  # alpha from which a pixel inside the character counts as solid
MATCH = 0.65  # smallest overlap believed. Right poses reach 0.83 or more, others 0.50 on average


def label(sheet, k):
    item = sheet["drawings"][k]
    return f"drawing {k} (frame {item['frame']}, {item['drawing']})"


def some(words, what, most=4, joint="; "):
    """The first few entries of a list, and how many more there are."""
    more = [f"and {len(words) - most} more {what}"] if len(words) > most else []
    return joint.join([*words[:most], *more])


def usable(p):
    """Two finite numbers."""
    return (
        isinstance(p, (list, tuple))
        and len(p) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in p)
    )


def bad_marks(item):
    """What is wrong with the marks of one drawing, in words, or None."""
    marks, (w, h) = item.get("marks") or {}, item["size"]
    lost = [n for n in JOINTS if not usable(marks.get(n))]
    if lost:
        return "needs [x, y] in pixels for " + some(lost, "joints", joint=", ")
    # A toe may touch the rim. Anything further out has no picture to bend.
    near = 0.02 * max(w, h)
    out = [
        f"{n} [{marks[n][0]:g}, {marks[n][1]:g}]"
        for n in JOINTS
        if not (-near <= marks[n][0] <= w + near and -near <= marks[n][1] <= h + near)
    ]
    return f"has marks outside its {w}x{h} picture: " + some(out, "joints", joint=", ") if out else None


def solidify(image):
    """An RGBA drawing ready to cut. Refuses pictures that were not keyed.

    Some keyers leave the inside a little see-through, which would open gaps between the limbs. The
    inside becomes solid. Soft edges stay as they are.
    """
    rgba = np.array(image.convert("RGBA"))
    alpha = rgba[..., 3]
    rim = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
    share = float((rim > 128).mean())
    if share > 0.5:
        raise ValueError(f"is solid on {share:.0%} of its border, key the background first")
    if not (alpha > 8).any():
        raise ValueError("is empty")
    inside = ~grow(alpha <= 8, 3)
    haze = float((alpha[inside] < SOLID).mean()) if inside.any() else 0.0
    if haze > 0.1:
        raise ValueError(
            f"is see-through on {haze:.0%} of the character, so limbs would show through each other. "
            "Key it again with a solid inside, and fade the actor in the film instead"
        )
    core = (alpha >= SOLID) & ~grow(alpha < SOLID, 2)
    if core.any():
        level = float(np.median(alpha[core]))
        if level < 255:
            alpha = np.rint(np.minimum(255, alpha * (255 / level)))
        rgba[..., 3] = np.where(core, 255, alpha)
    return Image.fromarray(rgba)


def fit_marks(reference, drawing, key):
    """Uniform scale and shift that lay the figure's silhouette over the drawn one.

    reference: the flat key-colour render. Returns (scale, dx, dy, overlap from 0 to 1) in the
    pixels of the reference. Good for a first guess of the marks, the joints still need a look.
    """
    n = 192
    figure = np.abs(np.asarray(reference.convert("RGB"), int) - ImageColor.getrgb(key)).max(-1) > 90
    side = max(reference.size)
    alpha = drawing.convert("RGBA").getchannel("A").resize(reference.size, Image.Resampling.BOX)

    def shrink(mask):
        small = Image.fromarray(mask.astype(np.uint8) * 255)
        out = Image.new("L", (2 * n, 2 * n))
        out.paste(small.resize([round(v * n / side) for v in small.size], Image.Resampling.BOX))
        return np.asarray(out, float) / 255

    if not figure.any():
        raise ValueError("the reference render shows no figure")
    goal = shrink(np.asarray(alpha) > 128)
    if goal.sum() < 20:
        raise ValueError("the drawing is empty")
    there = np.fft.rfft2(goal)
    best = (0.0, 1.0, 0.0, 0.0)
    for zoom in np.linspace(0.75, 1.3, 23):
        size = [max(1, round(v * zoom)) for v in reference.size]
        scaled = Image.fromarray(figure.astype(np.uint8) * 255).resize(size, Image.Resampling.BOX)
        crop = np.zeros((side, side), bool)
        part = np.asarray(scaled)[:side, :side] > 128
        crop[: part.shape[0], : part.shape[1]] = part
        mine = shrink(crop)
        both = np.fft.irfft2(there * np.conj(np.fft.rfft2(mine)), s=goal.shape)
        overlap = both / np.maximum(1e-9, mine.sum() + goal.sum() - both)
        y, x = np.unravel_index(overlap.argmax(), overlap.shape)
        if overlap[y, x] > best[0]:
            dx, dy = (v - 2 * n if v > n else v for v in (x, y))
            best = (float(overlap[y, x]), float(zoom), float(dx * side / n), float(dy * side / n))
    return best[1], best[2], best[3], best[0]


def laid(item, fit):
    """The marks that a fit (scale, dx, dy) gives."""
    zoom, dx, dy = fit
    return {
        name: [round(x * zoom + dx, 2), round(y * zoom + dy, 2)]
        for name, (x, y) in item["reference_marks"].items()
    }


def corrected(item):
    """True when somebody changed the marks after the sheet or the last fit wrote them."""
    if item["marks"] == item["reference_marks"]:
        return False
    return "fit" not in item or item["marks"] != laid(item, item["fit"])


def adjust(drawn, force=False):
    """Refit the marks of the drawings from their silhouettes, in place.

    Always starts from the reference, so fitting twice gives the same. Marks corrected by hand stay
    unless forced, and a drawing that does not match its reference keeps its marks as well.
    Returns (one line per drawing, one line per drawing that did not match).
    """
    pictures = [drawn.read(k) for k in range(len(drawn.files))]  # refuses unkeyed ones before any fit
    lines, poor = [], []
    for k, (item, picture) in enumerate(zip(drawn.sheet["drawings"], pictures)):
        name = label(drawn.sheet, k)
        if corrected(item) and not force:
            lines.append(f"{name}: marks were corrected by hand and stay, --fit --force replaces them")
            continue
        with Image.open(drawn.folder / item["reference"]) as src:
            fit = fit_marks(src, picture, drawn.sheet["key"])
        zoom, dx, dy, overlap = fit
        found = f"scale {zoom:.3f}, shift {dx:.0f} {dy:.0f}, overlap {overlap:.2f}"
        if overlap < MATCH:
            poor.append(f"{name} does not match its reference ({found}), so its marks were not fitted")
            continue
        item["fit"] = [round(float(v), 5) for v in fit[:3]]
        item["marks"] = laid(item, item["fit"])
        ppm = item.get("reference_pixels_per_metre", drawn.sheet["pixels_per_metre"])
        item["pixels_per_metre"] = round(ppm * zoom, 4)
        lines.append(f"{name}: {found}")
    return lines, poor


def overlay(drawn, width=640):
    """Contact sheet of the drawings with their marks, to check them by eye. Shows broken ones too."""
    cells = []
    for k, item in enumerate(drawn.sheet["drawings"]):
        with Image.open(drawn.files[k]) as src:
            image = src.convert("RGBA")
        cell = Image.new("RGB", image.size, "#c8c8c8")
        cell.paste(image, (0, 0), image)
        cell = cell.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
        pen, s = ImageDraw.Draw(cell), width / item["size"][0]
        spots = {n: (p[0] * s, p[1] * s) for n, p in (item.get("marks") or {}).items() if usable(p)}
        for name, bones in SEGMENTS.items():
            tone = "#ff2d2d" if name.endswith("_l") else "#1c6bff" if name.endswith("_r") else "#111111"
            for a, b, *_ in bones:
                if a in spots and b in spots:
                    pen.line([spots[a], spots[b]], tone, 2)
        for name, (x, y) in spots.items():
            pen.ellipse([x - 4, y - 4, x + 4, y + 4], "#ffe14d", "#111111")
            pen.text((x + 6, y - 6), name, "#111111")
        pen.text((8, 8), f"{k}: {drawn.files[k].name}   red = left side, blue = right side", "#111111")
        for row, words in enumerate(drawn.problems(k)):
            pen.text((8, 24 + 14 * row), words, "#d00000")
        cells.append(cell)
    columns = min(4, len(cells))
    tall = max(c.height for c in cells)
    sheet = Image.new("RGB", (columns * width, -(-len(cells) // columns) * tall), "#c8c8c8")
    for k, cell in enumerate(cells):
        sheet.paste(cell, (k % columns * width, k // columns * tall))
    return sheet
