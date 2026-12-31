"""Contact sheet for nb3_drift: the approved drawing beside each suspect."""

from __future__ import annotations

import os
import tempfile

import numpy as np
from PIL import Image, ImageDraw

import nb3_drift_video as video


def publish(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    os.close(handle)
    try:
        write(tmp)
        os.replace(tmp, str(path))
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def tile(rgb, size=(150, 190), mask=None):
    canvas = Image.new("RGB", size, (90, 92, 98))
    if rgb is None:
        return canvas
    image = Image.fromarray(np.ascontiguousarray(rgb))
    alpha = Image.fromarray(mask.astype(np.uint8) * 255) if mask is not None else None
    image.thumbnail(size, Image.Resampling.LANCZOS)
    if alpha:
        alpha = alpha.resize(image.size)
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2), alpha)
    return canvas


def wrap(text, width=46):
    lines, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width and line:
            lines.append(line)
            line = ""
        line = (line + " " + word).strip()
    return lines + [line]


def pictures(review, ranked, load_figure):
    """Suspect pictures for the sheet, from cels or a second streaming pass."""
    shown = {}
    wanted = {}
    for i, item in enumerate(ranked):
        if item.get("cel"):
            figure = load_figure(item["cel"])
            shown[i] = tile(figure[0], mask=figure[1])
        else:
            wanted.setdefault(item["frame"], []).append(i)
    if wanted:
        for number, frame in enumerate(video.frames(review.film)):
            for i in wanted.pop(number, []):
                box = (ranked[i].get("where") or {}).get("box")
                if box:
                    shown[i] = tile(frame[box[1] : box[3], box[0] : box[2]])
                else:
                    shown[i] = tile(frame, (310, 190))
            if not wanted:
                break
    return shown


def contact_sheet(review, ranked, path, load_figure, limit=24):
    ranked = ranked[:limit]
    shown = pictures(review, ranked, load_figure)
    columns = 1 if len(ranked) <= 6 else 2
    cell_w, cell_h = 640, 204
    rows = max(1, (len(ranked) + columns - 1) // columns)
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), (24, 26, 32))
    draw = ImageDraw.Draw(sheet)
    if not ranked:
        draw.text((12, 12), "Nothing flagged. That is not proof the film is clean.", fill="white")
    for i, item in enumerate(ranked):
        x, y = (i % columns) * cell_w + 6, (i // columns) * cell_h + 6
        name, picture = item["character"], shown.get(i)
        wide = picture is not None and picture.width > 200
        if name and not wide:
            rgb, mask = review.refs[name][item["nearest"]]
            sheet.paste(tile(rgb, mask=mask), (x, y))
            draw.text((x + 4, y + 2), "approved", fill="white")
        if picture is not None:
            sheet.paste(picture, (x if wide else x + 156, y))
        lines = ["#%d  frame %d  %s" % (i + 1, item["frame"], item["shot"] or ""),
                 "%s  %s  score %.1f" % (item["kind"], name or "", item["score"])]
        for reason in item["reasons"][:4]:
            lines += wrap("- " + reason, 50)
        for j, line in enumerate(lines[:14]):
            draw.text((x + 320, y + 2 + j * 13), line, fill=(232, 234, 240))
    publish(path, lambda tmp: sheet.save(tmp, "PNG"))
