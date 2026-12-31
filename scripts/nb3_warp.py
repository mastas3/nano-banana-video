"""Bend one drawing so its marked joints meet the figure: layered as-rigid-as-possible warp.

Every body segment of the drawing is its own layer, so an arm over the torso is not glued to it.
Upper and lower limb share mesh corners around the elbow or knee and nowhere else.
"""

from __future__ import annotations

import numpy as np
from nb3_cutout import grow, premultiply, resize, split
from nb3_skeleton import HINGES, JOINTS, LIMBS, SEGMENTS, capsule, paint_order
from PIL import Image, ImageDraw

CELL = 0.042  # mesh spacing, metres at unit scale
PULL = 3000.0  # weight of the joints against the shape
REST = 0.004  # weak pull to the first guess, keeps loose islands in place
ROUNDS = 5
MOST = 1.6  # a bone is never drawn out further than this, so a limb drawn end on stays a stub
GIVE = 0.3  # how far the torso follows a shoulder or hip, in drawn distances from the spine
CHAINS = [("shoulder", "elbow", "wrist", "fist"), ("hip", "knee", "ankle", "toe")]
# Bones that steer the mesh. The hand follows the forearm, shoulders and hips are plain points.
STEER = [
    (name, a, b)
    for name, bones in SEGMENTS.items()
    for a, b, *_ in bones
    if name != "head" and not b.startswith("fist") and not (name == "torso" and "_" in b)
] + [("head", "head", "gaze")]


def spot(points, name):
    return complex(*points[name])


def gap_to(z, a, b):
    """Distance from z to the line segment from a to b, all complex."""
    u = ((z - a) * np.conj(b - a)).real / max(1e-9, abs(b - a) ** 2)
    return abs(z - a - min(max(u, 0.0), 1.0) * (b - a))


class Puppet:
    """One drawing cut into layers with a prefactored mesh. Reuse it for every frame it serves.

    image: RGBA drawing. marks: {joint: (x, y)} in its pixels. unit: its pixels per metre of figure.
    z: {joint: metres towards the camera} of the drawn pose, or order: segments from far to near.
    scale: resize the drawing by this factor first. Targets are then in the resized pixels.
    """

    def __init__(self, image, marks, unit, z=None, order=None, scale=1.0):
        for name in JOINTS:
            if name not in marks:
                raise ValueError(f"mark every joint, missing {name}")
            if np.shape(marks[name]) != (2,) or not np.isfinite(marks[name]).all():
                raise ValueError(f"mark {name} must be two finite pixel coordinates")
        if not (0 < unit < np.inf and 0 < scale < np.inf):
            raise ValueError("expected a positive drawing scale")
        if order is None and z is None:
            raise ValueError("give the depth of the drawn joints or a layer order")
        self.order = list(order or paint_order(z))
        if sorted(self.order) != sorted(SEGMENTS):
            raise ValueError("the layer order must name every body segment once")
        self.pre = premultiply(image)
        if scale != 1:
            self.pre = resize(self.pre, [max(1, round(n * scale)) for n in image.size])
        self.unit = unit * scale
        self.marks = {n: np.asarray(marks[n], float) * scale for n in JOINTS}
        layers = split(self.pre, self.marks, self.unit, self.order)
        # Share of each segment the artist could show. 0 means there is nothing to bend.
        self.seen = {name: share for name, (_, share) in layers.items()}
        self.step = CELL * self.unit
        self._mesh({name: texture for name, (texture, _) in layers.items()})
        self._factor()

    # Equilateral lattice over the whole picture. A triangle is (column, row, upper half).
    def _corner(self, a, b):
        return (a + b * complex(0.5, 0.75**0.5)) * self.step

    def _locate(self, z):
        v = z.imag / (0.75**0.5 * self.step)
        u = z.real / self.step - 0.5 * v
        a, b = np.floor(u).astype(int), np.floor(v).astype(int)
        p, q = u - a, v - b
        up = p + q > 1
        return a, b, up, np.where(up, [p + q - 1, 1 - p, 1 - q], [1 - p - q, p, q])

    def _mesh(self, textures):
        rest, home, where = [], [], {}
        self.parts = {}
        for name in self.order:
            texture = textures[name]
            clear = texture[..., 3] > 0
            if not clear.any():
                continue
            ys, xs = np.nonzero(clear)
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            crop = np.pad(texture[y0:y1, x0:x1], ((3, 3), (3, 3), (0, 0)))
            busy = grow(crop[..., 3] > 0, 1)
            # Two pixels of margin, so that interpolated edges stay on the mesh.
            ys, xs = np.nonzero(grow(busy, 1))
            z = (xs + x0 - 2.5) + 1j * (ys + y0 - 2.5)
            a, b, up, _ = self._locate(np.concatenate([z, self._along(name, self.marks)]))
            keys = np.unique((a + 4096) * 2**20 + (b + 4096) * 2 + up)
            tris, table = [], {}
            for key in keys.tolist():
                a, b, up = (key >> 20) - 4096, ((key % 2**20) >> 1) - 4096, key & 1
                tri = []
                for c in ((a + up, b + up), (a + 1 - up, b + up), (a + up, b + 1 - up)):
                    owner = self._owner(name, self._corner(*c))
                    index = where.setdefault((owner, *c), len(rest))
                    if index == len(rest):
                        rest.append(self._corner(*c))
                        home.append(owner)
                    tri.append(index)
                table[key] = len(tris)
                tris.append(tri)
            self.parts[name] = (crop, busy, complex(x0 - 3, y0 - 3), np.array(tris), table)
        if not self.parts:
            raise ValueError("the drawing is empty at the marked joints")
        self.rest, self.home = np.array(rest), home

    def _owner(self, name, z):
        """Mesh corners near a hinge belong to both neighbours, elsewhere to one layer."""
        for child, (parent, joint) in HINGES.items():
            if name in (child, parent):
                bones = [b for b in SEGMENTS[parent] if joint in b[:2]]
                r = bones[0][3] if bones[0][1] == joint else bones[0][2]
                if abs(z - spot(self.marks, joint)) < 1.25 * r * self.unit:
                    return joint
        return name

    def _along(self, name, points, turn=1.0):
        """Matching handles on the bones of a layer for any pose. The head is one rigid disc."""
        if name == "head":
            ring = np.array([0, 1, 1j, -1, -1j]) * 0.09 * self.unit
            return spot(points, "head") + ring * turn
        out = []
        for a, b, *_ in SEGMENTS[name]:
            if not b.startswith("fist"):
                p, q = spot(points, a), spot(points, b)
                u = np.ones(1) if name == "torso" and "_" in b else np.linspace(0, 1, 7)
                out.append(p + u * (q - p))
        return np.concatenate(out)

    def _factor(self):
        n = len(self.rest)
        tris = np.concatenate([part[3] for part in self.parts.values()])
        pairs = np.sort(tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        pairs, times = np.unique(pairs, axis=0, return_counts=True)
        self.i, self.j = pairs.T
        self.w = times * 0.5 * 3**-0.5
        lap = np.zeros((n, n))
        lap[self.i, self.j] = lap[self.j, self.i] = -self.w
        lap[np.arange(n), np.arange(n)] = REST - lap.sum(axis=1)
        rows = []
        for name, (*_, tris, table) in self.parts.items():
            a, b, up, share = self._locate(self._along(name, self.marks))
            for k, key in enumerate(((a + 4096) * 2**20 + (b + 4096) * 2 + up).tolist()):
                row = np.zeros(n)
                corners = tris[table[key]]
                row[corners] = share[:, k]
                rows.append(row)
        self.handles = np.array(rows)
        self.solve = np.linalg.inv(lap + PULL * self.handles.T @ self.handles)
        # How much each mesh corner follows each bone, for the first guess and for foreshortening.
        near = {joint: (child, parent) for child, (parent, joint) in HINGES.items()}
        spots = np.stack([self.rest.real, self.rest.imag], axis=-1)
        weight = np.zeros((n, len(STEER)))
        for k, (name, a, b) in enumerate(STEER):
            mine = [h == name or name in near.get(h, ()) for h in self.home]
            gap = capsule(spots, self.marks[a], self.marks[b], self.unit, self.unit)
            weight[:, k] = np.where(mine, (gap + 0.02) ** -4, 0)
        self.weight = weight / weight.sum(axis=1, keepdims=True)
        self.start = np.array([spot(self.marks, a) for _, a, _ in STEER])
        self.axis = np.array([spot(self.marks, b) for *_, b in STEER]) - self.start

    def reachable(self, targets):
        """Shorten bones that would be drawn out too far. Returns new targets and what was cut."""
        out, short = dict(targets), {}
        for chain in CHAINS:
            for side in ("_l", "_r"):
                for a, b in zip(chain, chain[1:]):  # noqa: RUF007 (Python 3.9)
                    a, b = a + side, b + side
                    way = np.asarray(targets[b], float) - np.asarray(targets[a], float)
                    drawn = float(np.hypot(*(self.marks[b] - self.marks[a])))
                    most = max(MOST * drawn, 0.02 * self.unit)
                    size = float(np.hypot(*way))
                    if size > most:
                        way = way * (most / size)
                        if not b.startswith(("fist", "toe")):
                            short[b] = 1 - most / size
                    out[b] = np.asarray(out[a], float) + way
        return out, short

    def shoulders(self, targets, turn):
        """Where the torso layer keeps its shoulders and hips.

        Drawn side on, they lie almost on the spine, and pulling them apart would tear the torso.
        So it follows them only as far as their drawn distance from the spine allows. The arms and
        legs still start exactly on their joints.
        """
        out = dict(targets)
        spine = [spot(self.marks, n) for n in ("pelvis", "chest", "neck")]
        for name, base in (("shoulder", "chest"), ("hip", "pelvis")):
            for side in ("_l", "_r"):
                drawn = spot(self.marks, name + side)
                room = min(gap_to(drawn, *spine[:2]), gap_to(drawn, *spine[1:]))
                rest = spot(targets, base) + (drawn - spot(self.marks, base)) * turn
                pull = spot(targets, name + side) - rest
                pull *= min(1.0, GIVE * room / max(1e-9, abs(pull)))
                out[name + side] = ((rest + pull).real, (rest + pull).imag)
        return out

    def pose(self, targets):
        """Mesh corners for new joint positions, and {segment: how far its bones miss them}."""
        a = np.array([spot(targets, name) for _, name, _ in STEER])
        axis = np.array([spot(targets, name) for *_, name in STEER]) - a
        body = (spot(targets, "neck") - spot(targets, "pelvis")) * np.conj(
            spot(self.marks, "neck") - spot(self.marks, "pelvis")
        )
        body = body / abs(body) if abs(body) > 1e-9 else 1.0
        # A bone seen end on has no direction in the picture, so it follows the body.
        size = np.minimum(abs(self.axis), abs(axis)) / self.unit
        trust = np.clip((size - 0.03) / 0.07, 0, 1)
        own = axis * np.conj(self.axis) / np.maximum(1e-9, abs(axis) * abs(self.axis))
        turn = trust * own + (1 - trust) * body
        turn = np.where(abs(turn) > 1e-6, turn / np.maximum(1e-9, abs(turn)), body)
        # The head turns with the neck and the face together and never changes size.
        neck = spot(targets, "head") - spot(targets, "neck")
        head = axis[-1] * np.conj(self.axis[-1]) + neck * np.conj(
            spot(self.marks, "head") - spot(self.marks, "neck")
        )
        turn[-1] = head / abs(head) if abs(head) > 1e-9 else body
        length = np.maximum(1e-9, abs(self.axis))
        ratio = np.clip(abs(axis) / length, 0.2, MOST)
        ratio[-1] = 1.0
        way = self.axis / length
        local = (self.rest[:, None] - self.start) * np.conj(way)
        along = np.clip(local.real, 0, length)
        guess = (self.weight * (a + (local + along * (ratio - 1)) * way * turn)).sum(axis=1)
        body = self.shoulders(targets, turn[0])
        goal = np.concatenate(
            [self._along(n, body if n == "torso" else targets, turn[-1]) for n in self.parts]
        )
        # Rest edges are first foreshortened along their bone, so that only bending is resisted.
        edge = self.rest[self.i] - self.rest[self.j]
        mix = 0.5 * (self.weight[self.i] + self.weight[self.j]) * (ratio - 1)
        edge = edge + (mix * (edge[:, None] * np.conj(way)).real * way).sum(axis=1)
        pull = PULL * self.handles.T @ goal + REST * guess
        now = guess
        for _ in range(ROUNDS):
            seen = self.w * (now[self.i] - now[self.j]) * np.conj(edge)
            spin = self._gather(seen, seen)
            spin = spin / np.maximum(1e-9, abs(spin))
            force = self.w * 0.5 * (spin[self.i] + spin[self.j]) * edge
            now = self.solve @ (pull + self._gather(force, -force))
        gap, miss, k = abs(self.handles @ now - goal), {}, 0
        for name in self.parts:
            size = len(self._along(name, targets))
            miss[name], k = float(gap[k : k + size].max()), k + size
        return now, miss

    def _gather(self, at_i, at_j):
        both, who = np.concatenate([at_i, at_j]), np.concatenate([self.i, self.j])
        n = len(self.rest)
        return np.bincount(who, both.real, n) + 1j * np.bincount(who, both.imag, n)

    def warp(self, targets, order=None, zoom=1.0, lenders=None):
        """Draw the character with its joints on targets, {joint: (x, y)} on the canvas.

        order: segments far to near on this frame. zoom: canvas pixels per drawing pixel.
        lenders: {limb: Puppet}, limbs to take from another drawing because they are hidden here.
        Returns a premultiplied float RGBA patch, its (x, y) on the canvas, and a report.
        """
        order = list(order or self.order)
        cast = {name: self for name in order}
        for limb, other in (lenders or {}).items():
            for name in LIMBS[limb]:
                cast[name] = other
        plain = order == self.order and zoom == 1 and all(p is self for p in cast.values())
        if plain and all(np.abs(np.asarray(targets[n]) - self.marks[n]).max() < 1e-7 for n in JOINTS):
            report = {"miss_px": 0.0, "fold": 0.0, "stretch": 1.0, "squeeze": 1.0, "short": {}}
            return self.pre.copy(), (0, 0), report
        aim = {n: np.asarray(targets[n], float) / zoom for n in JOINTS}
        mesh, miss, short = {}, 0.0, {}
        for puppet in dict.fromkeys(cast.values()):
            goal, cut = puppet.reachable(aim)
            now, gap = puppet.pose(goal)
            mesh[puppet] = now * zoom
            used = [n for n in order if cast[n] is puppet]
            miss = max([miss, *(gap[n] * zoom for n in used if n in gap)])
            mine = {j for n in used for b in SEGMENTS[n] for j in b[:2]}
            short.update({joint: round(cut[joint], 3) for joint in cut if joint in mine})
        return compose([(cast[name], name) for name in order], mesh, {"miss_px": miss, "short": short})


def compose(layers, mesh, report):
    """Stack bent layers far to near and measure what the bending did to the triangles."""
    layers = [(puppet, name) for puppet, name in layers if name in puppet.parts]
    corners = [mesh[p][p.parts[name][3]] for p, name in layers]
    if not corners:
        raise ValueError("no layer of the drawing is visible")
    every = np.concatenate([c.ravel() for c in corners])
    x0, y0 = int(np.floor(every.real.min())) - 1, int(np.floor(every.imag.min())) - 1
    x1, y1 = int(np.ceil(every.real.max())) + 2, int(np.ceil(every.imag.max())) + 2
    out = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
    quality = []
    for (puppet, name), target in zip(layers, corners):
        crop, busy, corner, tris, _ = puppet.parts[name]
        quality.append(draw_mesh(out, crop, busy, puppet.rest[tris] - corner, target - complex(x0, y0)))
    area, longest, shortest = (np.concatenate(rows) for rows in zip(*quality))
    report["fold"] = float((area <= 0).mean())
    report["stretch"] = float(np.quantile(longest, 0.99))
    report["squeeze"] = float(np.quantile(shortest, 0.01))
    return out, (x0, y0), report


def draw_mesh(out, texture, busy, source, target):
    """Composite one textured layer. Returns area ratio, longest and shortest axis per triangle."""
    e1, e2 = source[:, 1] - source[:, 0], source[:, 2] - source[:, 0]
    f1, f2 = target[:, 1] - target[:, 0], target[:, 2] - target[:, 0]
    # The map z -> p z + q conj(z) is any linear map of the plane, written with complex numbers.
    det = np.conj(e1) * e2 - e1 * np.conj(e2)
    p = (f2 * np.conj(e1) - f1 * np.conj(e2)) / det
    q = (f1 * e2 - f2 * e1) / det
    area = abs(p) ** 2 - abs(q) ** 2
    h, w = out.shape[:2]
    x0, y0 = int(max(0, target.real.min() - 1)), int(max(0, target.imag.min() - 1))
    x1, y1 = int(min(w, target.real.max() + 2)), int(min(h, target.imag.max() + 2))
    # Paint triangle numbers, folded ones first so that whatever still faces up covers them.
    ids = Image.new("I", (max(1, x1 - x0), max(1, y1 - y0)))
    pen = ImageDraw.Draw(ids)
    pts = target - complex(x0 + 0.5, y0 + 0.5)
    folds = np.flatnonzero(area < -1e-4)
    for k in np.concatenate([folds, np.flatnonzero(area > 1e-4)]).tolist():
        pen.polygon([(z.real, z.imag) for z in pts[k].tolist()], fill=k + 1)
    ids = np.asarray(ids)
    ys, xs = np.nonzero(ids)
    k = ids[ys, xs] - 1
    d = (xs + x0 + 0.5) + 1j * (ys + y0 + 0.5) - target[k, 0]
    z = (np.conj(p)[k] * d - q[k] * np.conj(d)) / area[k] + source[k, 0]
    u, v = z.real - 0.5, z.imag - 0.5
    # Skip the clear margin of the mesh before the costly lookup.
    left = u.astype(np.int32).clip(0, busy.shape[1] - 1)
    top = v.astype(np.int32).clip(0, busy.shape[0] - 1)
    keep = np.flatnonzero(busy.ravel().take(top * busy.shape[1] + left))
    color = sample(texture, u[keep], v[keep])
    at = (ys[keep] + y0) * w + xs[keep] + x0
    plane = out.reshape(-1, 4)
    plane[at] = color + plane[at] * (1 - color[:, 3:] / 255)
    return area, abs(p) + abs(q), abs(abs(p) - abs(q))


def sample(texture, x, y):
    """Bicubic (Catmull-Rom) lookup in premultiplied colour. The texture has a clear margin of 3."""
    h, w = texture.shape[:2]
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    corner = (y0.clip(1, h - 3) - 1) * w + x0.clip(1, w - 3) - 1

    def taps(t):
        t = t.astype(np.float32)
        a, d = ((-0.5 * t + 1) * t - 0.5) * t, (0.5 * t - 0.5) * t * t
        b = (1.5 * t - 2.5) * t * t + 1
        return [c[:, None] for c in (a, b, 1 - a - b - d, d)]

    table = texture.reshape(-1, 4)
    out = np.zeros((len(x), 4), np.float32)
    across = taps(x - x0)
    for dy, wy in enumerate(taps(y - y0)):
        row = np.zeros_like(out)
        for dx, wx in enumerate(across):
            row += table.take(corner + dy * w + dx, axis=0) * wx
        out += row * wy
    np.clip(out[:, 3], 0, 255, out=out[:, 3])
    np.clip(out[:, :3], 0, out[:, 3:], out=out[:, :3])
    return out
