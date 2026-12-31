"""Convex trajectory optimisation on a chain of frames, in plain NumPy.

A path (frames, dims) is an affine function of free nodes: ordinary frames own a node, planted
frames are constants, and frames in flight are fixed by the nodes at both ends. Costs and limits
touch frames t-1 to t+2, so the normal equations are block tridiagonal. Cyclic reduction solves
them with batched matrix products, and work grows linearly with the length of the clip.
"""

from __future__ import annotations

import numpy as np

START = 1.0
WIDTH = 4  # Frames per row, and the most consecutive nodes such a row can touch.


class Nodes:
    """Affine map from nodes to frames.

    `fixed` marks frames whose value is `value`. `spans` lists (first, last, share, offset):
    inner frames equal (1 - share) * first + share * last + offset.
    """

    def __init__(self, frames, dims, fixed=None, value=None, spans=()):
        free = np.ones(frames, bool) if fixed is None else ~np.asarray(fixed)
        self.offset = np.zeros((frames, dims))
        if value is not None:
            self.offset[~free] = value[~free]
        for first, last, _, _ in spans:
            free[first + 1 : last] = False
        index = np.cumsum(free) - 1
        self.count = int(free.sum())
        self.first = np.maximum(index, 0)
        self.weight = np.zeros((frames, 2))
        self.weight[free, 0] = 1.0
        for first, last, share, offset in spans:
            inner = slice(first + 1, last)
            self.weight[inner, 0], self.weight[inner, 1] = 1 - share, share
            self.offset[inner] = offset
        self.free, self.frames, self.dims = free, frames, dims
        self.second = np.minimum(self.first + 1, max(self.count - 1, 0))
        # Rows at frame t see frames t-1..t+2 through nodes start..start+3.
        window = np.arange(frames)[:, None] + np.arange(-1, WIDTH - 1)
        self.inside = (window >= 0) & (window < frames)
        window = np.clip(window, 0, frames - 1)
        used = np.where(self.inside & (self.weight[window].sum(2) != 0), self.first[window], 1 << 30)
        start = used.min(axis=1)
        self.start = np.where(start == 1 << 30, 0, start)
        self.window = window
        mix = np.zeros((frames, WIDTH, WIDTH))
        rows = np.arange(frames)
        for j in range(WIDTH):
            f = window[:, j]
            for node, side in ((self.first[f], 0), (self.second[f], 1)):
                w = self.weight[f, side] * self.inside[:, j]
                mix[rows, np.clip(node - self.start, 0, WIDTH - 1), j] += w
        self.mix = mix

    def expand(self, x):
        """Path (frames, dims) from node values (nodes, dims)."""
        if not self.count:
            return self.offset.copy()
        return (
            self.weight[:, :1] * x[self.first] + self.weight[:, 1:] * x[self.second] + self.offset
        )

    def reduce(self, rows):
        """Rows (frames, k, WIDTH, dims) on frames become rows on nodes plus a constant."""
        shift = np.where(self.inside[:, :, None], self.offset[self.window], 0.0)
        const = np.einsum("tkjd,tjd->tk", rows, shift)
        flat = np.einsum("tij,tkjd->tkid", self.mix, rows)
        return flat.reshape(flat.shape[0], flat.shape[1], -1), const

    def gather(self, x):
        """Node values seen by each window, flattened."""
        index = np.minimum(self.start[:, None] + np.arange(WIDTH), self.count - 1)
        return x[index].reshape(self.frames, -1)

    def spread(self, window):
        """Transpose of `gather`: sum window vectors (frames, WIDTH * dims) over nodes."""
        out = np.zeros((self.count + WIDTH, self.dims))
        np.add.at(out, self.start[:, None] + np.arange(WIDTH), window.reshape(-1, WIDTH, self.dims))
        return out[: self.count]


class Factor:
    """Block cyclic reduction of a symmetric positive definite block tridiagonal matrix."""

    def __init__(self, diagonal, upper):
        self.levels = []
        while len(diagonal) > 1:
            inverse = np.linalg.inv(diagonal[1::2])
            inverse = 0.5 * (inverse + inverse.swapaxes(1, 2))
            left, right = upper[0::2], upper[1::2]
            low = left @ inverse
            high = right.swapaxes(1, 2) @ inverse[: len(right)]
            even = diagonal[0::2].copy()
            even[: len(left)] -= low @ left.swapaxes(1, 2)
            even[1 : 1 + len(right)] -= high @ right
            self.levels.append((inverse, left, right, low, high))
            diagonal, upper = even, -low[: len(right)] @ right
        self.last = np.linalg.inv(diagonal[0])

    def solve(self, b):
        b, odds = b[..., None], []
        for _, left, right, low, high in self.levels:
            odd, even = b[1::2], b[0::2].copy()
            even[: len(left)] -= low @ odd
            even[1 : 1 + len(right)] -= high @ odd[: len(right)]
            odds.append(odd)
            b = even
        x = (self.last @ b[0])[None]
        for (inverse, left, right, _, _), odd in zip(reversed(self.levels), reversed(odds)):
            rest = odd - left.swapaxes(1, 2) @ x[: len(left)]
            rest[: len(right)] -= right @ x[1 : 1 + len(right)]
            out = np.empty((len(x) + len(odd),) + x.shape[1:])
            out[0::2], out[1::2] = x, inverse @ rest
            x = out
        return x[..., 0]


def _factor(nodes, blocks):
    """Sum window blocks (frames, 4d, 4d) into superblocks of three nodes and factor them."""
    d, size = nodes.dims, 3 * nodes.dims
    starts, begin = np.unique(nodes.start, return_index=True)
    summed = np.add.reduceat(blocks, begin, axis=0)
    count = nodes.count // 3 + 2
    pair = np.zeros((count, 2 * size, 2 * size))
    for o in range(3):
        pick = starts % 3 == o
        a = slice(o * d, (o + WIDTH) * d)
        pair[starts[pick] // 3, a, a] += summed[pick]
    diagonal = pair[:, :size, :size].copy()
    diagonal[1:] += pair[:-1, size:, size:]
    # Padding nodes past the end of the chain get an identity row.
    empty = np.arange(count * 3) >= nodes.count
    tail = np.repeat(empty, d).reshape(count, size)
    diagonal[:, np.arange(size), np.arange(size)] += tail
    return Factor(diagonal, pair[:-1, :size, size:])


def minimise(nodes, costs, limits=None, start=None, tolerance=1e-6, iterations=40):
    """Minimise 1/2 sum weight (row.x - target)^2 + sum price max(0, row.x - bound).

    `costs` is a list of (rows, target, weight) and `limits` one (rows, bound, price), with rows
    (frames, k, WIDTH, dims). Limits are elastic, so a clash of limits still returns the closest
    path. Returns (path, excess), excess being how far each limit was exceeded.
    """
    d, frames = nodes.dims, nodes.frames
    if not nodes.count:
        path = nodes.expand(None)
        return path, None if limits is None else np.maximum(0, _value(nodes, limits[0], path) - limits[1])
    blocks = np.zeros((frames, WIDTH * d, WIDTH * d))
    linear = np.zeros((frames, WIDTH * d))
    for rows, target, weight in costs:
        flat, const = nodes.reduce(rows)
        scaled = flat * weight[..., None]
        blocks += scaled.swapaxes(1, 2) @ flat
        linear += np.einsum("tk,tki->ti", const - target, scaled)

    def solve(factor, window):
        rhs = np.zeros(((nodes.count // 3 + 2) * 3, d))
        rhs[: nodes.count] = nodes.spread(window)
        return factor.solve(rhs.reshape(-1, 3 * d)).reshape(-1, d)[: nodes.count]

    x = solve(_factor(nodes, blocks), -linear) if start is None else start.copy()
    if limits is None:
        return nodes.expand(x), None
    rows, bound, price = limits
    g, const = nodes.reduce(rows)
    # Rows without coefficients, for example ground force in mid flight, are left out.
    used = np.any(g != 0, axis=2) & (price > 0) & np.isfinite(bound)
    g = np.where(used[..., None], g, 0.0)
    h = np.where(used, bound - const, 0.0)
    price = np.where(used, price, 1.0)
    total = max(1, int(used.sum()))

    def times(v):
        return np.einsum("tki,ti->tk", g, nodes.gather(v))

    gx = times(x)
    if start is None and np.all(gx <= h + 1e-12):
        return nodes.expand(x), np.zeros_like(h)
    # Primal-dual interior point: slack y, excess s, multipliers a (limit) and b (excess >= 0).
    # Start centred, with every product a * y and b * s equal to `gap`.
    room = h - gx
    gap = START * float(np.mean(price[used]))
    z = price * room
    root = np.sqrt(z * z + 4 * gap * gap)

    def centred(z):
        """(2 gap + root - z) / (2 price) without cancellation for large z."""
        rest = np.where(z > 0, 4 * gap * gap / np.maximum(root + z, 1e-300), root - z)
        return (2 * gap + rest) / (2 * price)

    s, y = np.where(used, centred(z), 1.0), np.where(used, centred(-z), 1.0)
    a, b = np.where(used, gap / y, 0.0), np.where(used, gap / s, 1.0)
    for _ in range(iterations):
        hx = np.einsum("tij,tj->ti", blocks, nodes.gather(x))
        dual = hx + linear + np.einsum("tk,tki->ti", a, g)
        primal = np.where(used, y - (h - gx + s), 0.0)
        gap = float(np.sum((a * y + b * s)[used])) / (2 * total)
        size = abs(nodes.spread(dual)).max()
        # Rounding limits the balance of forces, so judge it against the largest term in it.
        if gap < tolerance and size < 1e-7 * (1 + (abs(g).max(axis=2) * a).max()) or gap < 1e-3 * tolerance:
            break
        stiff = np.where(used, a / (y + a * s / b), 0.0)
        factor = _factor(nodes, blocks + (g * stiff[..., None]).swapaxes(1, 2) @ g)

        def step(first, second):
            e = np.where(used, first / np.maximum(a, 1e-300) - second / b + primal, 0.0)
            rhs = -dual - np.einsum("tk,tki->ti", stiff * e, g)
            dx = solve(factor, rhs)
            # One refinement: near the end the limit rows are 1e12 times stiffer than the costs.
            seen = nodes.gather(dx)
            back = np.einsum("tij,tj->ti", blocks, seen)
            back += np.einsum("tk,tki->ti", stiff * np.einsum("tki,ti->tk", g, seen), g)
            dx = dx + solve(factor, rhs - back)
            gdx = times(dx)
            da = stiff * (gdx + e)
            ds = np.where(used, (second + s * da) / b, 0.0)
            return dx, gdx, da, ds, np.where(used, ds - gdx - primal, 0.0)

        def reach(da, ds, dy):
            limit = 1.0
            for value, change in ((a, da), (b, -da), (s, ds), (y, dy)):
                falling = used & (change < 0)
                if falling.any():
                    limit = min(limit, float((-value[falling] / change[falling]).min()))
            return limit

        _, _, da, ds, dy = step(-a * y, -b * s)
        k = reach(da, ds, dy)
        after = float(np.sum(((a + k * da) * (y + k * dy) + (b - k * da) * (s + k * ds))[used]))
        aim = gap * min(1.0, max(0.0, after / (2 * total) / gap)) ** 3
        dx, gdx, da, ds, dy = step(aim - a * y - da * dy, aim - b * s + da * ds)
        k = min(1.0, 0.995 * reach(da, ds, dy))
        x, gx = x + k * dx, gx + k * gdx
        a, b, s, y = a + k * da, b - k * da, s + k * ds, y + k * dy
    path = nodes.expand(x)
    return path, np.where(used, np.maximum(0.0, gx - h), 0.0)


def _value(nodes, rows, path):
    return np.einsum("tkjd,tjd->tk", rows, np.where(nodes.inside[:, :, None], path[nodes.window], 0.0))


def stencil(frames, dims, weights):
    """Rows (frames, dims, WIDTH, dims): the same difference on every axis.

    `weights` maps a frame offset from -1 to 2 to its coefficient. Rows that would leave the
    clip are zero.
    """
    rows = np.zeros((frames, dims, WIDTH, dims))
    for offset, weight in weights.items():
        rows[:, np.arange(dims), offset + 1, np.arange(dims)] = weight
    t = np.arange(frames)
    rows[(t + min(weights) < 0) | (t + max(weights) >= frames)] = 0.0
    return rows


SECOND = {-1: 1.0, 0: -2.0, 1: 1.0}
THIRD = {-1: -1.0, 0: 3.0, 1: -3.0, 2: 1.0}
