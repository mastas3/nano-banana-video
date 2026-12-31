"""Pose-tolerant measurements of one drawn figure, compared with approved drawings.

Colour is measured in CIELAB after a global light/grade estimate; shape is coarse.
Every score reads the same way: above 1.0 means farther from the approved drawings
than the drawings are from each other (with a fixed noise floor). None of this is
face recognition.
"""

from __future__ import annotations

import colorsys
import math

import numpy as np
from PIL import Image

HEIGHT = 220  # figures are measured at this size at most
RADIUS = 24.0  # farthest a pixel may be from a key colour and still count as it
# Noise floors and multipliers. Chosen on development seeds; see references/drift.md.
FLOOR_HUE, FLOOR_SHARE, FLOOR_DIST, FLOOR_SHAPE = 5.5, 0.075, 4.5, 1.7
_WEIGHT = np.array([0.6, 1.0, 1.0])
_XYZ = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
_WHITE = _XYZ.sum(axis=1)
_rng = np.random.RandomState(7)
_DIRS = _rng.normal(size=(12, 3))
_DIRS /= np.linalg.norm(_DIRS, axis=1)[:, None]


def linear(rgb):
    v = np.asarray(rgb, dtype=np.float64) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def decode(encoded):
    """Pure power curve: a grade that scales pixel values stays a plain gain."""
    return np.clip(encoded, 0, 1) ** 2.2


def lab(lin):
    t = lin.dot(_XYZ.T) / _WHITE
    f = np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)
    return np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1
    )


def erode(mask):
    out = mask.copy()
    out[1:] &= mask[:-1]
    out[:-1] &= mask[1:]
    out[:, 1:] &= mask[:, :-1]
    out[:, :-1] &= mask[:, 1:]
    out[0] = out[-1] = False
    out[:, 0] = out[:, -1] = False
    return out


def estimate_mask(rgb, tolerance=9.0):
    """Guess the figure inside a box: whatever differs from the colours on the box edge.

    Returns None when the edge is not a few flat colours, because the guess would be
    wrong. Costume-coloured backgrounds still fool it; prefer a mask, plate or alpha.
    """
    colour = lab(linear(rgb))
    edge = np.concatenate([colour[:2].reshape(-1, 3), colour[-2:].reshape(-1, 3),
                           colour[:, :2].reshape(-1, 3), colour[:, -2:].reshape(-1, 3)])
    seeds = []
    left = edge[:: max(1, len(edge) // 600)]
    for _ in range(6):
        if not len(left):
            break
        near = np.linalg.norm(left[:, None] - left[None], axis=2) < tolerance
        best = int(near.sum(axis=1).argmax())
        if near[best].sum() < 0.04 * min(600, len(edge)):
            break
        seeds.append(left[near[best]].mean(axis=0))
        left = left[~near[best]]
    if len(left) > 0.08 * min(600, len(edge)):
        return None
    mask = np.ones(colour.shape[:2], dtype=bool)
    for seed in seeds:
        mask &= np.linalg.norm(colour - seed, axis=2) > tolerance
    return mask


def crop_figure(rgb, mask):
    """Trim to the figure and shrink without mixing colours. None if nearly empty."""
    if mask is None:
        return None
    ys, xs = np.where(mask)
    if len(ys) < 64:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    rgb, mask = rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    if rgb.shape[0] > HEIGHT:
        size = (max(1, rgb.shape[1] * HEIGHT // rgb.shape[0]), HEIGHT)
        rgb = np.array(Image.fromarray(rgb).resize(size, Image.Resampling.NEAREST))
        small = Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.Resampling.NEAREST)
        mask = np.array(small) > 127
    return rgb, np.pad(mask, 1)[1:-1, 1:-1]


def samples(lin_pixels, limit=3000):
    return lin_pixels[:: max(1, int(math.ceil(len(lin_pixels) / float(limit))))]


def colour_name(value):
    text = value.lstrip("#") if isinstance(value, str) else ""
    if len(text) != 6:
        raise ValueError("Palette colours must look like #rrggbb, got %r" % (value,))
    return np.array([int(text[i : i + 2], 16) for i in (0, 2, 4)])


def describe(lab_colour):
    """A plain name for a Lab colour, used when the palette is not named."""
    fy = (lab_colour[0] + 16) / 116
    f = np.array([fy + lab_colour[1] / 500, fy, fy - lab_colour[2] / 200])
    xyz = np.where(f > 0.2069, f ** 3, (f - 16 / 116) / 7.787) * _WHITE
    rgb = np.clip(np.linalg.solve(_XYZ, xyz), 0, 1)
    rgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
    h, s, v = colorsys.rgb_to_hsv(*rgb)
    if v < 0.22:
        return "near-black"
    if s < 0.18:
        return "white" if v > 0.75 else "grey"
    names = [(0.04, "red"), (0.11, "orange"), (0.18, "yellow"), (0.45, "green"),
             (0.55, "teal"), (0.72, "blue"), (0.88, "purple"), (1.01, "red")]
    hue = next(name for limit, name in names if h < limit)
    if hue in ("orange", "red") and s < 0.6 and v > 0.6:
        hue = "skin/peach"
    elif hue == "orange" and v < 0.6:
        hue = "brown"
    return ("dark " if v < 0.45 else "") + hue


def auto_palette(colours, limit=8):
    """Deterministic k-means over the approved drawings, keeping small distinct colours."""
    x = colours * _WEIGHT
    centres = [np.median(x, axis=0)]
    far = np.linalg.norm(x - centres[0], axis=1)
    while len(centres) < limit + 3 and far.max() > 14:
        # Farthest point of a dense neighbourhood, so stray blend pixels are ignored.
        order = np.argsort(-far, kind="stable")
        pick = next((i for i in order[::5] if far[i] > 14
                     and (np.linalg.norm(x - x[i], axis=1) < 6).sum() > 0.003 * len(x)), None)
        if pick is None:
            break
        centres.append(x[pick])
        far = np.minimum(far, np.linalg.norm(x - x[pick], axis=1))
    centres = np.array(centres)
    for _ in range(8):
        label = np.linalg.norm(x[:, None] - centres[None], axis=2).argmin(axis=1)
        centres = np.array([x[label == i].mean(axis=0) if (label == i).any() else c
                            for i, c in enumerate(centres)])
    count = np.bincount(label, minlength=len(centres))
    keep = []
    for i in np.argsort(-count, kind="stable"):
        if count[i] >= 0.006 * len(x) and all(np.linalg.norm(centres[i] - centres[j]) > 13
                                              for j in keep):
            keep.append(i)
    return centres[keep[:limit]] / _WEIGHT


def assign(colour, centres):
    gap = np.linalg.norm((colour[:, None] - centres[None]) * _WEIGHT, axis=2)
    label = gap.argmin(axis=1)
    label[gap[np.arange(len(label)), label] > RADIUS] = len(centres)
    return label, gap.min(axis=1)


def fit_light(pixels, centres, centres_enc):
    """One gain per pixel-value channel that lets most key colours agree with the drawings.

    A light or grade change moves every garment together; a costume change moves one.
    Candidates come from single garments and are judged by all of them, so one changed
    garment cannot pull the estimate. Returns ones when fewer than three colours help.
    """
    usable = [i for i in range(len(centres)) if centres[i][0] > 22]
    one = np.ones(3)
    if len(usable) < 3:
        return one
    few = pixels[:: max(1, len(pixels) // 500)]

    def cost(gain):
        colour = lab(decode(few / gain))
        total = np.minimum(assign(colour, centres)[1], RADIUS).mean()
        # Each key colour that is found counts once, however small its area.
        gap = np.linalg.norm((colour[:, None] - centres[None, usable]) * _WEIGHT, axis=2)
        found = np.sort(gap, axis=0)[min(4, len(few) - 1)]
        parts = np.sort(np.minimum(found, RADIUS))
        return total + parts[: max(3, len(parts) - 1)].mean() + 2.0 * np.abs(np.log(gain)).sum()

    tints = [(1, 1, 1), (1.12, 1, 0.88), (0.88, 1, 1.12)]
    starts = [np.array(t) * e for e in (0.55, 0.7, 0.85, 1.0, 1.15) for t in tints]
    best = min(starts, key=cost)
    for _ in range(4):
        label = assign(lab(decode(pixels / best)), centres)[0]
        found = [(i, np.median(pixels[label == i], axis=0)) for i in usable
                 if (label == i).sum() >= 6]
        if len(found) < 3:
            break
        ratios = np.array([np.clip((m + 0.02) / (centres_enc[i] + 0.02), 0.35, 2)
                           for i, m in found])
        agreed = [np.exp(np.median(np.log(ratios), axis=0))]
        for ratio in ratios:
            close = np.abs(np.log(ratios / ratio)).max(axis=1) < 0.12
            agreed.append(np.exp(np.log(ratios[close]).mean(axis=0)))
        best = min(agreed + [best], key=cost)
    return best


def shape_vector(mask):
    """Coarse outline description: aspect, fill, thickness profile and edge direction."""
    h, w = mask.shape
    area = float(mask.sum())
    thick, current, step = [], np.pad(mask, 1), max(1, h // 90)
    for _ in range(5):
        for _ in range(step * 2):
            current = erode(current)
        thick.append(current.sum() / area)
    rows = np.array([part.sum(axis=1).mean() for part in np.array_split(mask, 6, axis=0)])
    soft = mask.astype(np.float64)
    for _ in range(3):
        soft[1:-1, 1:-1] = (soft[1:-1, 1:-1] + soft[:-2, 1:-1] + soft[2:, 1:-1]
                            + soft[1:-1, :-2] + soft[1:-1, 2:]) / 5
    gy, gx = np.gradient(soft)
    angle = np.arctan2(gy, gx) % math.pi
    turn = np.histogram(angle, bins=4, range=(0, math.pi), weights=np.hypot(gx, gy))[0]
    return np.concatenate([[w / float(h) * 3, area / (h * h) * 6], np.array(thick) * 3,
                           rows / math.sqrt(area) * 3, turn / max(turn.sum(), 1e-9) * 6])


class Profile:
    """What the approved drawings of one character look like, and how much they vary."""

    def __init__(self, name, figures, palette=None):
        if not figures:
            raise ValueError("Character %r has no usable reference drawing" % name)
        self.name = name
        pixels = [samples(linear(rgb[erode(mask)])) for rgb, mask in figures]
        if min(len(p) for p in pixels) < 40:
            raise ValueError("A reference for %r is too small to measure" % name)
        if palette:
            self.names = list(palette)
            self.centres = lab(linear(np.array([colour_name(palette[k]) for k in self.names])))
        else:
            self.centres = auto_palette(lab(np.concatenate(pixels)))
            names = [describe(c) for c in self.centres]
            self.names = [n if n not in names[:i] else "%s %d" % (n, names[:i].count(n) + 1)
                          for i, n in enumerate(names)]
        found = [self._regions(lab(p)) for p in pixels]
        self.share = np.array([f[0] for f in found])
        hue = np.array([f[1] for f in found])
        self.seen = np.isfinite(hue[:, :, 0])
        clean = np.nan_to_num(hue)
        self.hue = clean.sum(axis=0) / np.maximum(self.seen.sum(axis=0), 1)[:, None]
        # Key colours as they really are in the drawings, for the light fit.
        measured = self.seen.any(axis=0)
        self.centres = np.where(measured[:, None], self.hue, self.centres)
        every = np.concatenate([samples(rgb[erode(mask)] / 255.0) for rgb, mask in figures])
        label = assign(lab(linear(every * 255)), self.centres)[0]
        self.encoded = np.array([np.median(every[label == i], axis=0) if (label == i).any()
                                 else [0.5, 0.5, 0.5] for i in range(len(self.centres))])
        spread = np.array([[np.linalg.norm(row[i] - self.hue[i]) if np.isfinite(row[i, 0]) else 0
                            for i in range(len(self.centres))] for row in hue]).max(axis=0)
        self.hue_tol = np.maximum(FLOOR_HUE, 2 * spread)
        root = np.sqrt(self.share)
        self.low, self.high = root.min(axis=0), root.max(axis=0)
        self.share_tol = np.maximum(FLOOR_SHARE, 0.5 * (self.high - self.low))
        self.quant = [self._quantiles(lab(p)) for p in pixels]
        self.shapes = np.array([shape_vector(m) for _, m in figures])
        self.shape_scale = np.maximum(0.12, self.shapes.std(axis=0))
        self.dist_tol = max(FLOOR_DIST, 1.25 * self._loo(self.quant, self._colour_gap))
        self.shape_tol = max(FLOOR_SHAPE, 1.25 * self._loo(list(self.shapes), self._shape_gap))

    @staticmethod
    def _loo(items, gap):
        if len(items) < 2:
            return 0.0
        return max(min(gap(a, b) for j, b in enumerate(items) if j != i)
                   for i, a in enumerate(items))

    @staticmethod
    def _quantiles(colour):
        return np.percentile(colour.dot(_DIRS.T), np.linspace(2, 98, 25), axis=0)

    @staticmethod
    def _colour_gap(a, b):
        return float(np.abs(a - b).mean())

    def _shape_gap(self, a, b):
        return float(np.sqrt(np.mean(((a - b) / self.shape_scale) ** 2)))

    def _regions(self, colour):
        label = assign(colour, self.centres)[0]
        share = np.bincount(label, minlength=len(self.centres) + 1) / float(len(label))
        hue = np.full((len(self.centres), 3), np.nan)
        for i in range(len(self.centres)):
            if (label == i).sum() >= max(6, 0.004 * len(label)):
                hue[i] = np.median(colour[label == i], axis=0)
        return share, hue

    def measure(self, rgb, mask, graded=True):
        """Scores for one figure. graded=False skips the light estimate (clean cels)."""
        inner = erode(mask)
        if inner.sum() < 40:
            return None
        pixels = samples(rgb[inner] / 255.0)
        gain = np.ones(3)
        if graded:
            unclipped = pixels[pixels.max(axis=1) < 0.995]
            fit_on = unclipped if len(unclipped) > 0.6 * len(pixels) else pixels
            gain = fit_light(fit_on, self.centres, self.encoded)
        colour = lab(linear(np.clip(pixels / gain, 0, 1) * 255))
        share, hue = self._regions(colour)
        if graded:
            # A burnt-out garment has lost its colour; do not judge it.
            burnt = pixels.max(axis=1) >= 0.975
            label = assign(colour, self.centres)[0]
            for i in range(len(self.centres)):
                if (label == i).any() and burnt[label == i].mean() > 0.2:
                    hue[i] = np.nan
        root = np.sqrt(share)
        short = np.maximum(self.low - root, 0) / self.share_tol
        extra = np.maximum(root - self.high, 0) / self.share_tol
        reasons = []
        for i, name in enumerate(self.names):
            usual = np.median(self.share[:, i])
            if short[i] > 1:
                reasons.append((float(short[i]), "palette", "%s covers %.1f%% of the figure, "
                                "drawings have about %.1f%% (missing or recoloured?)"
                                % (name, 100 * share[i], 100 * usual)))
            elif extra[i] > 1.3:
                reasons.append((float(extra[i] / 1.3), "palette", "more %s than in the drawings "
                                "(%.1f%% against %.1f%%)" % (name, 100 * share[i], 100 * usual)))
            if np.isfinite(hue[i, 0]) and self.centres[i][0] > 18 and share[i] > 0.006:
                off = np.linalg.norm((hue[i] - self.hue[i]) * _WEIGHT) / self.hue_tol[i]
                if off > 1:
                    reasons.append((float(off), "colour", "%s is off its approved colour by "
                                    "%.0f Lab units" % (name, off * self.hue_tol[i])))
        other = math.sqrt(share[-1]) - np.sqrt(self.share[:, -1]).max()
        if other / FLOOR_SHARE > 1.3:
            reasons.append((other / FLOOR_SHARE / 1.3, "palette",
                            "%.0f%% of the figure is a colour the drawings lack" % (100 * share[-1])))
        quant = self._quantiles(colour)
        gaps = [self._colour_gap(quant, q) for q in self.quant]
        dist = min(gaps) / self.dist_tol
        if dist > 1:
            reasons.append((dist, "distribution", "overall colour mix differs (sliced "
                            "Wasserstein %.1f Lab)" % min(gaps)))
        shape = shape_vector(mask)
        away = min(self._shape_gap(shape, s) for s in self.shapes) / self.shape_tol
        if away > 1:
            reasons.append((away, "shape", "outline and proportions match no approved pose "
                            "(could be a new pose)"))
        # Outline alone is weak evidence, so it ranks below colour findings.
        score = max([r[0] if r[1] != "shape" else 0.5 + r[0] / 2 for r in reasons] or
                    [max(dist, short.max(), extra.max() / 1.3, 0.0) * 0.99])
        track = np.concatenate([(hue - self.hue)[:, 1:].ravel(), root[:-1]])
        return {"score": float(score), "reasons": sorted(reasons, reverse=True), "track": track,
                "nearest": int(np.argmin(gaps)), "gain": [round(float(g), 3) for g in gain]}

    def track_model(self):
        """Centre, noise scale and label of each series watched for slow drift."""
        k = len(self.centres)
        centre = np.concatenate([self.hue[:, 1:].ravel() * 0, np.median(np.sqrt(self.share[:, :-1]), 0)])
        spread = np.sqrt(self.share[:, :-1]).std(axis=0)
        scale = np.concatenate([np.repeat(self.hue_tol / 2.5, 2),
                                np.maximum(FLOOR_SHARE * 0.6, spread)])
        labels = []
        for name in self.names:
            labels += ["%s hue (green to red)" % name, "%s hue (blue to yellow)" % name]
        labels += ["amount of %s" % name for name in self.names]
        usable = np.concatenate([np.repeat(self.centres[:k, 0] > 18, 2), np.ones(k, bool)])
        return centre, scale, labels, usable
