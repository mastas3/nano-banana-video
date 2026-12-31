"""Split one drawing into overlapping body layers, so an arm over the torso is not glued to it."""

from __future__ import annotations

import numpy as np
from nb3_skeleton import HINGES, SEGMENTS, capsule, reach
from PIL import Image

NEAR = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def premultiply(image):
    """RGBA picture to float32 colour times alpha, all channels 0 to 255."""
    a = np.asarray(image.convert("RGBA"), np.float32).copy()
    a[..., :3] *= a[..., 3:] / 255
    return a


def straight(pre):
    """Back to an ordinary RGBA picture."""
    alpha = pre[..., 3:]
    rgb = np.divide(pre[..., :3] * 255, alpha, out=np.zeros_like(pre[..., :3]), where=alpha > 0.5)
    out = np.concatenate([rgb, alpha], axis=-1)
    return Image.fromarray(np.rint(out).clip(0, 255).astype(np.uint8), "RGBA")


def resize(pre, size):
    planes = [
        Image.fromarray(pre[..., c]).resize(size, Image.Resampling.LANCZOS) for c in range(4)
    ]
    out = np.stack([np.asarray(p, np.float32) for p in planes], axis=-1)
    out[..., 3] = out[..., 3].clip(0, 255)
    out[..., :3] = np.clip(out[..., :3], 0, out[..., 3:])
    return out


def widest(a, radius):
    """Largest value in a square of 2 radius + 1 pixels, by doubling shifts along each axis."""
    for axis in (0, 1):
        a = np.moveaxis(a, axis, 0)
        pad = np.full((radius, *a.shape[1:]), a.min(), a.dtype)
        a = np.concatenate([pad, a, pad])
        left, done = 2 * radius, 1
        while left > 0:
            hop = min(done, left)
            a = np.maximum(a[:-hop], a[hop:])
            left, done = left - hop, done + hop
        a = np.moveaxis(a, 0, axis)
    return a


def grow(mask, radius):
    return widest(mask, int(radius)) if radius >= 1 else mask


def spread(cost, label, tone, wall, rate):
    """Grow labels into every pixel whose cost is infinite, along the cheapest path.

    Crossing an ink line or a colour edge costs extra, so neighbouring limbs meet at outlines.
    """
    h, w = cost.shape
    pad = [np.pad(x, 1, constant_values=v) for x, v in ((cost, np.inf), (label, -1), (wall, 0.0))]
    cost, label, wall = (x.ravel() for x in pad)
    tone = np.pad(tone, ((1, 1), (1, 1), (0, 0))).reshape(-1, tone.shape[-1])
    inside = np.pad(np.ones((h, w), bool), 1).ravel()
    todo = np.flatnonzero(~np.isfinite(cost) & inside)
    if len(todo):
        side = todo[:, None] + np.array([dy * (w + 2) + dx for dy, dx in NEAR])
        edge = np.abs(tone[side] - tone[todo][:, None]).max(axis=-1)
        hop = np.hypot(*np.array(NEAR).T) * (1 + 14 * edge)
        extra = np.maximum(wall[side], wall[todo][:, None])
        rate = np.append(rate, np.inf)
        row = np.arange(len(todo))
        for _ in range(h + w):
            there = cost[side] + hop * rate[label[side]] + extra
            best = there.argmin(axis=1)
            low = there[row, best]
            better = low < cost[todo]
            if not better.any():
                break
            label[todo[better]] = label[side[row, best]][better]
            cost[todo[better]] = low[better]
    shape = (h + 2, w + 2)
    return cost.reshape(shape)[1:-1, 1:-1], label.reshape(shape)[1:-1, 1:-1]


def centres(h, w, step=1):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.stack([(xx + 0.5) * step, (yy + 0.5) * step], axis=-1)


def segment(pre, lines, marks, unit, order):
    """Label every pixel with an index into order.

    The figure says which segment is in front at each point. Pixels well inside it are certain, and
    the rest follow the picture itself: geodesic distance that stops at outlines.
    """
    h, w = pre.shape[:2]
    f = max(1, round(unit / 130))
    gh, gw = -(-h // f), -(-w // f)
    room = ((0, gh * f - h), (0, gw * f - w))
    small = np.pad(pre, (*room, (0, 0))).reshape(gh, f, gw, f, 4).mean(axis=(1, 3))
    wall = np.pad(lines, room).reshape(gh, f, gw, f).mean(axis=(1, 3))
    spots = centres(gh, gw, f)
    far = np.stack([reach(spots, marks, name, unit) for name in order])
    label = np.full((gh, gw), -1)
    clear = small[..., 3] > 128
    hidden = np.zeros((gh, gw), bool)
    for i in reversed(range(len(order))):
        label[(far[i] < 0.7) & ~hidden & clear & (wall < 0.3)] = i
        hidden |= far[i] < 1.15
    cost = np.where(label >= 0, 0.0, np.inf)
    width = np.array([np.mean([r for b in SEGMENTS[n] for r in b[2:]]) * unit for n in order])
    cost, label = spread(cost, label, small / 255, 0.8 * wall + 2 * (small[..., 3] < 8), f / width)
    big = np.where(np.isfinite(cost), label, far.argmin(axis=0)).repeat(f, 0).repeat(f, 1)[:h, :w]
    # Redo a thin band along the borders at full resolution.
    border = widest(big, f + 1) != -widest(-big, f + 1)
    empty = pre[..., 3] == 0
    cost, fine = spread(
        np.where(border, np.inf, 0.0),
        np.where(border, -1, big),
        pre / 255,
        0.3 * lines + 2 * empty,
        1 / width,
    )
    fine = np.where(np.isfinite(cost), fine, big)
    # An outline between two layers belongs to the nearer one, which has the larger number.
    r = max(1, round(0.012 * unit))
    lines = grow(lines, 1)
    near = widest(np.where(lines | empty, -1, fine), r + 1)
    fine = np.where(lines & (near >= 0), near, fine)
    # A majority vote removes scraps and jagged borders. Straight borders stay where they are.
    votes = np.stack([total(((fine == i) & ~empty).astype(np.float32), r) for i in range(len(order))])
    return np.where(empty, fine, votes.argmax(axis=0))


def total(a, radius):
    """Sum over a square of 2 radius + 1 pixels."""
    for axis in (0, 1):
        edge = [(radius + 1, radius) if k == axis else (0, 0) for k in (0, 1)]
        run = np.cumsum(np.pad(a, edge), axis=axis)
        size = a.shape[axis]
        a = np.take(run, np.arange(size) + 2 * radius + 1, axis) - np.take(run, np.arange(size), axis)
    return a


def ink(pre, radius):
    """Thin dark lines, whatever the fill on either side."""
    light = pre[..., :3].mean(axis=-1) + (255 - pre[..., 3])
    return -widest(-widest(light, radius), radius) - light > 30


def typical(colors):
    """The member nearest to the median, so that the result is a colour the artist used."""
    return colors[abs(colors - np.median(colors, axis=0)).sum(axis=1).argmin()]


def bands(pre, source, hole, marks, name, unit):
    """Colour a hidden area in bands across the limb, from what is visible at the same height.

    A cuff, belt or boot top that disappears behind another limb therefore continues in a ring.
    """
    ys, xs = np.nonzero(source | hole)
    z = (xs + 0.5) + 1j * (ys + 0.5)
    spots = np.stack([z.real, z.imag], axis=-1)
    best, which, along = np.full(len(z), np.inf), np.zeros(len(z), int), np.zeros(len(z))
    for k, (a, b, ra, rb) in enumerate(SEGMENTS[name]):
        way = complex(*marks[b]) - complex(*marks[a])
        if (name == "torso" and "_" in b) or abs(way) < 0.03 * unit:
            continue
        gap = capsule(spots, marks[a], marks[b], ra * unit, rb * unit)
        near = gap < best
        best = np.where(near, gap, best)
        which = np.where(near, k, which)
        along = np.where(near, ((z - complex(*marks[a])) * np.conj(way / abs(way))).real, along)
    color = pre[ys, xs]
    seen, wanted = source[ys, xs], hole[ys, xs]
    out = np.zeros((int(wanted.sum()), 4), np.float32)
    slot = np.full(len(z), -1)
    slot[wanted] = np.arange(len(out))
    enough = max(3, 0.02 * unit)
    everything = typical(color[seen])
    for k in np.unique(which[wanted]):
        row = np.round(along[which == k]).astype(int)
        have, want = seen[which == k], wanted[which == k]
        base = row.min()
        table, known = np.zeros((row.max() - base + 1, 4), np.float32), []
        tint = color[which == k][have]
        order = np.argsort(row[have], kind="stable")
        level, start = np.unique(row[have][order], return_index=True)
        for at, group in zip(level, np.split(tint[order], start[1:])):
            if len(group) >= enough:
                table[at - base] = typical(group)
                known.append(at - base)
        if known:
            known = np.array(known)
            gap = abs(np.arange(len(table))[:, None] - known)
            table = table[known[gap.argmin(axis=1)]]
        else:
            table[:] = everything
        out[slot[which == k][want]] = table[row[want] - base]
    out[:, 3] = 255
    return out


def split(pre, marks, unit, order):
    """Layers far to near: {name: (texture, visible share)}. Textures keep the full drawing size.

    Stacked in order, unmoved layers give back the drawing. Hidden areas under a nearer layer are
    filled with colours from around them, since the artist never drew what is there.
    """
    h, w = pre.shape[:2]
    thick = max(1, round(0.012 * unit))
    lines = ink(pre, thick)
    solid, drawn = pre[..., 3] > 250, pre[..., 3] > 0
    label = segment(pre, lines | (drawn & ~solid), marks, unit, order)
    rim = solid & grow(~drawn, 2)
    outlined = rim.any() and lines[rim].mean() > 0.4
    dark = np.median(pre[lines & solid], axis=0) if outlined else None
    # Line width from area and border length, since a line of width w has two borders.
    inner = lines & ~grow(~lines, 1)
    pen = 2 * lines.sum() / max(1, (lines & ~inner).sum()) if outlined else 0
    spots = centres(h, w)
    layers = {}
    for i, name in enumerate(order):
        mine = (label == i) & drawn
        far = reach(spots, marks, name, unit)
        expected = far < 0.8
        texture = pre * mine[..., None]
        shown = float((mine & expected).sum() / max(1, expected.sum()))
        # How wide the artist drew this part: where it meets the background, or as far as it shows.
        edge = mine & rim
        size = float(np.median(far[edge])) if edge.sum() > 30 else 0.95
        if mine.any():
            size = max(size, float(np.quantile(far[mine], 0.88)))
        size = min(max(size, 0.6), 1.7)
        under = (label > i) & solid & (far < size)
        calm = mine & solid & ~grow(lines, 1)
        source = calm if calm.sum() > 40 else mine & solid
        if under.any() and source.any():
            tint = bands(pre, source, under, marks, name, unit)
            mean = np.mean([r for b in SEGMENTS[name] for r in b[2:]]) * unit
            inset = (size - far[under]) * mean
            if outlined:
                line = np.clip(pen - inset + 0.5, 0, 1)[:, None]
                tint = tint + line * (dark - tint)
            texture[under] = tint * np.clip(inset + 0.5, 0, 1)[:, None]
        # A disc around the hinge is kept on both sides so that a bend leaves no gap.
        for child, (parent, joint) in HINGES.items():
            if name in (child, parent):
                other = order.index(parent if name == child else child)
                r = next(b[3] if b[1] == joint else b[2] for b in SEGMENTS[name] if joint in b[:2])
                disc = np.hypot(*(spots - marks[joint]).transpose(2, 0, 1)) < 0.9 * r * unit
                both = disc & solid & (label == other)
                texture[both] = pre[both]
        layers[name] = (texture, shown)
    return layers
