"""Interior-point solver for long L1-smooth paths. Work grows linearly with frames.

    minimise    sum weight * |k-th difference of x - shift|   for k = 1, 2, 3
              + sum pull_weight * |x @ pull - goal| + sum cost * x
    subject to  x @ side <= limit                     on every frame

x holds a few values per frame (three for a camera). A third difference touches four
neighbouring frames, so grouping three frames gives a block tridiagonal Newton system.
Eliminating every second block at once (cyclic reduction) keeps the factorization
inside batched NumPy calls. It is a Cholesky factorization in another order, so a
positive definite system needs no pivoting.
"""

from __future__ import annotations

import numpy as np

STENCILS = {1: (-1.0, 1.0), 2: (1.0, -2.0, 1.0), 3: (-1.0, 3.0, -3.0, 1.0)}
GROUP = 3  # Frames per block.
GOOD = 1e-4  # Relative error that is still far below anything visible.
PATIENCE = 8  # Steps without progress before the best answer so far is taken.


def turn(blocks):
    return np.swapaxes(blocks, -1, -2)


def factor(diagonal, upper):
    """Reduce a symmetric positive definite block tridiagonal matrix.

    diagonal: (blocks, n, n). upper: (blocks - 1, n, n) couples block i to i + 1.
    Each level eliminates blocks 1, 3, 5... and halves the length.
    """
    levels = []
    while len(diagonal) > 1:
        inverse = np.linalg.inv(diagonal[1::2])
        inverse = 0.5 * (inverse + turn(inverse))
        before, after = upper[::2], upper[1::2]
        # With an even number of blocks the last eliminated one has no right neighbour.
        ends = len(after)
        left, right = inverse @ turn(before), inverse[:ends] @ after
        levels.append((inverse, left, right))
        kept = diagonal[::2].copy()
        kept[: len(left)] -= before @ left
        kept[1:] -= turn(after) @ right
        diagonal, upper = 0.5 * (kept + turn(kept)), -(before[:ends] @ right)
        upper = upper[: len(diagonal) - 1]
    return levels, np.linalg.inv(diagonal[0])


def back_substitute(factored, rhs):
    """Solve for one right-hand side of shape (blocks, n)."""
    levels, last = factored
    value = rhs[..., None]
    middles = []
    for _, left, right in levels:
        middle, value = value[1::2], value[::2].copy()
        value[: len(left)] -= turn(left) @ middle
        value[1:] -= turn(right) @ middle[: len(right)]
        middles.append(middle)
    value = (last @ value[0])[None]
    for (inverse, left, right), middle in zip(reversed(levels), reversed(middles)):
        full = np.empty((len(value) + len(middle), *value.shape[1:]))
        full[::2] = value
        middle = inverse @ middle - left @ value[: len(left)]
        middle[: len(right)] -= right @ value[1:]
        full[1::2] = middle
        value = full
    return value[..., 0]


def spread(order, y):
    """Transpose of the k-th difference."""
    for _ in range(order):
        y = -np.diff(np.pad(y, ((1, 1), (0, 0))), axis=0)
    return y


class Newton:
    """Factored Newton matrix. Frames are grouped so that blocks touch only neighbours."""

    def __init__(self, frame, curvature, frozen):
        frames, size = frozen.shape
        rows = np.arange(size)
        # links[k][i] is the diagonal coupling between frame i and frame i + k.
        links = {k: np.zeros((max(0, frames - k), size)) for k in range(1, 4)}
        frame = frame.copy()
        for order, weight in curvature:
            stencil = STENCILS[order]
            count = len(weight)
            for i, a in enumerate(stencil):
                frame[i : i + count, rows, rows] += a * a * weight
                for j in range(i + 1, len(stencil)):
                    links[j - i][i : i + count] += a * stencil[j] * weight
        free = ~frozen
        frame *= free[:, :, None] & free[:, None, :]
        frame[:, rows, rows] += frozen
        for k, link in links.items():
            link *= free[:-k] & free[k:]
        self.free, self.frames = free, frames
        blocks = -(-frames // GROUP)
        n = GROUP * size
        diagonal = np.zeros((blocks, n, n))
        upper = np.zeros((max(0, blocks - 1), n, n))
        for a in range(GROUP):
            part = frame[a::GROUP]
            at = slice(a * size, (a + 1) * size)
            diagonal[: len(part), at, at] = part
            if len(part) < blocks:
                diagonal[-1, at, at] = np.eye(size)
            for k, link in links.items():
                part = link[a::GROUP]
                b = a + k
                if b < GROUP:
                    diagonal[: len(part), a * size + rows, b * size + rows] = part
                    diagonal[: len(part), b * size + rows, a * size + rows] = part
                else:
                    b -= GROUP
                    upper[: len(part), a * size + rows, b * size + rows] = part
        self.diagonal, self.upper = diagonal, upper
        self.factored = factor(diagonal, upper)

    def precondition(self, rhs):
        padded = np.zeros((len(self.diagonal) * GROUP, rhs.shape[1]))
        padded[: self.frames] = rhs * self.free
        x = back_substitute(self.factored, padded.reshape(len(self.diagonal), -1))
        return x.reshape(-1, rhs.shape[1])[: self.frames]

    def solve(self, rhs, times):
        """Solve, then correct once along the error of the unassembled operator.

        Long stiff holds make the assembled matrix lose the small forces that place
        them. Applying the differences one after another keeps those digits.
        """
        rhs = rhs * self.free
        x = self.precondition(rhs)
        error = rhs - times(x) * self.free
        step = self.precondition(error)
        curvature = float((step * times(step)).sum())
        if curvature > 0:
            x = x + float((error * step).sum()) / curvature * step
        return x


def minimise(
    start,
    smooth,
    pull,
    goal,
    pull_weight,
    cost,
    side,
    limit,
    *,
    frozen=None,
    tolerance=1e-6,
    steps=80,
):
    """Return (x, info). `start` keeps its exact value wherever `frozen` is true.

    start, cost: (frames, n). smooth: [(order, weights (frames - order, n), shift)].
    pull: (n, m) with goal and pull_weight (frames, m). side: (n, p), limit (frames, p).
    All weights must be positive. Scale the problem so that x is around one.
    """
    x = np.array(start, float)
    frozen = np.zeros(x.shape, bool) if frozen is None else frozen
    smooth = [term for term in smooth if len(x) > term[0]]
    # Every absolute value |r| <= t becomes two slacks, t - r and t + r, whose
    # multipliers add up to the weight. The bound t is eliminated by hand.
    orders = [k for k, _, _ in smooth]
    apply = [lambda v, k=k: np.diff(v, n=k, axis=0) for k in orders]
    adjoint = [lambda y, k=k: spread(k, y) for k in orders]
    weights = [weight for _, weight, _ in smooth]
    shift = [offset for _, _, offset in smooth]
    apply.append(lambda v: v @ pull)
    adjoint.append(lambda y: y @ pull.T)
    weights.append(pull_weight)
    shift.append(goal)
    sizes = [w.size for w in weights]
    cuts = np.cumsum([0, *sizes])
    w = np.concatenate([v.ravel() for v in weights])

    def rows(v, offset=True):
        parts = [f(v) - (c if offset else 0.0) for f, c in zip(apply, shift)]
        return np.concatenate([p.ravel() for p in parts])

    def columns(y):
        total = np.zeros_like(x)
        for f, weight, a, b in zip(adjoint, weights, cuts, cuts[1:]):  # noqa: RUF007
            total += f(y[a:b].reshape(weight.shape))
        return total

    r = rows(x)
    scale = float(np.abs(r).mean()) + 1e-3
    bound = np.abs(r) + scale
    room = np.maximum((limit - x @ side).ravel(), scale)
    s = np.concatenate([bound - r, bound + r, room])
    m, p = len(w), limit.size
    z = np.concatenate([w / 2, w / 2, np.full(p, float(w.mean()))])
    size = 1.0 + float(np.abs(cost).max(initial=0.0)) + float(w.max(initial=0.0))
    best = np.inf, x, {}, 0
    for step in range(steps):
        s1, s2, s3 = s[:m], s[m : 2 * m], s[2 * m :]
        z1, z2, z3 = z[:m], z[m : 2 * m], z[2 * m :]
        missing = (x @ side - limit).ravel() + s3
        dual = columns(z1 - z2) + cost + z3.reshape(limit.shape) @ side.T
        dual[frozen] = 0.0
        gap = float(s @ z)
        value = float(w @ np.abs(rows(x)) + (cost * x).sum())
        errors = {
            "gap": gap / (1.0 + abs(value)),
            "infeasibility": float(np.abs(missing).max(initial=0.0)),
            "stationarity": float(np.abs(dual).max()) / size,
        }
        error = max(errors.values())
        if error < best[0]:
            best = error, x.copy(), {"steps": step, **errors}, step
        stuck = best[0] < GOOD and step - best[3] >= PATIENCE
        if error < tolerance or stuck:
            break
        d1, d2, d3 = z1 / s1, z2 / s2, z3 / s3
        both, skew = d1 + d2, (d1 - d2) / (d1 + d2)
        curve = 4 * d1 * d2 / both
        parts = [curve[a:b].reshape(v.shape) for v, a, b in zip(weights, cuts, cuts[1:])]
        frame = np.einsum("tm,im,jm->tij", parts[-1], pull, pull)
        frame += np.einsum("tm,im,jm->tij", d3.reshape(limit.shape), side, side)
        frame += 1e-9 * np.eye(x.shape[1])
        newton = Newton(frame, list(zip(orders, parts)), frozen)

        def times(v):
            pressed = d3.reshape(limit.shape) * (v @ side)
            return columns(curve * rows(v, False)) + pressed @ side.T + 1e-9 * v

        def direction(c):
            a, b, g = c[:m] / s1, c[m : 2 * m] / s2, c[2 * m :] / s3
            constant = a - b - skew * (a + b)
            push = g + d3 * missing
            force = columns(constant) + push.reshape(limit.shape) @ side.T
            dx = newton.solve(-dual - force, times)
            dr = rows(dx, False)
            dt = (a + b) / both + skew * dr
            ds = np.concatenate([dt - dr, dt + dr, -missing - (dx @ side).ravel()])
            return dx, ds, (c - z * ds) / s

        def reach(v, dv):
            shrink = dv < 0
            return min(1.0, float(np.min(-v[shrink] / dv[shrink], initial=np.inf)))

        product = s * z
        _, ds, dz = direction(-product)
        a, b = reach(s, ds), reach(z, dz)
        target = float((s + a * ds) @ (z + b * dz)) / max(gap, 1e-300)
        mean = gap / len(s)
        dx, ds, dz = direction(target**3 * mean - product - ds * dz)
        a, b = 0.995 * reach(s, ds), 0.995 * reach(z, dz)
        if not np.isfinite(dx).all():
            break
        x += a * dx
        s = np.maximum(s + a * ds, 1e-300)
        z = np.maximum(z + b * dz, 1e-300)
    error, x, info, _ = best
    return x, {"converged": error < max(tolerance, GOOD), **info}
