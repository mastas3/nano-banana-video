"""Small 3D XPBD solver for a batch of hair locks and rectangular cloth panels.

Metres, seconds, +Y up. Root rows are kinematic. Structural stretch, shear
and two-edge bend constraints use separate compliances. No self-collision.
"""

from __future__ import annotations

import numpy as np


class Fabric:
    def __init__(self, pieces, *, stretch=2e-8, shear=2e-5, bend=9e-5, damping=4.0):
        """Each initial array is (rows, columns, 3). Use one column for a lock."""
        if not all(np.isfinite(v) and v >= 0 for v in (stretch, shear, bend, damping)):
            raise ValueError("nonnegative finite material coefficients required")
        self.damping = damping
        grids, pins, links, slots = [], [], [], []
        count = 0
        for item in pieces:
            grid = np.asarray(item, dtype=float)
            if (
                grid.ndim != 3
                or grid.shape[2] != 3
                or grid.shape[0] < 2
                or grid.shape[1] < 1
                or not np.isfinite(grid).all()
            ):
                raise ValueError("need finite rows x columns x 3, at least two rows")
            row, col = grid.shape[:2]
            ids = np.arange(count, count + row * col).reshape(row, col)
            pins.extend(ids[0])
            slots.append(ids)
            grids.append(grid.reshape(-1, 3))
            count += row * col
            for dy, dx, compliance, kind in [
                (1, 0, stretch, 0),
                (0, 1, stretch, 0),
                (1, 1, shear, 1),
                (1, -1, shear, 1),
                (2, 0, bend, 2),
                (0, 2, bend, 2),
            ]:
                for y in range(row - dy):
                    for x in range(max(0, -dx), min(col, col - dx)):
                        if y or dy:
                            links.append(
                                (ids[y, x], ids[y + dy, x + dx], compliance, kind)
                            )
        if not grids:
            raise ValueError("empty fabric batch")
        self.x = np.concatenate(grids).copy()
        self.v = np.zeros_like(self.x)
        self.slots, self.pins = slots, np.asarray(pins)
        self.free = np.ones(count)
        self.free[self.pins] = 0
        left, right, compliance, kind = zip(*links)
        self.a, self.b = np.asarray(left), np.asarray(right)
        self.compliance = np.asarray(compliance)
        self.structural = np.asarray(kind) == 0
        self.length = self.lengths()
        if (self.length < 1e-9).any():
            raise ValueError("coincident nodes in rest shape")
        # Weighted Jacobi. The load of a vertex depends on stiffness as well as degree.
        self.weight = self.free[self.a] + self.free[self.b]

    def lengths(self):
        return np.linalg.norm(self.x[self.a] - self.x[self.b], axis=1)

    def strain(self):
        """Relative absolute structural length errors, excluding pinned spans."""
        return np.abs(self.lengths() / self.length - 1)[self.structural]

    def panels(self):
        return [self.x[s] for s in self.slots]

    def advance(
        self,
        roots,
        dt,
        *,
        acceleration=(0, -9.81, 0),
        capsules=(),
        ground=0.0,
        iterations=8,
    ):
        """Take a single substep. Each capsule is (start, end, radius) in world space."""
        roots = np.asarray(roots, float)
        if roots.shape != (len(self.pins), 3) or not np.isfinite(roots).all():
            raise ValueError("one finite xyz per pinned particle required")
        if not 0 < dt <= 1 or type(iterations) is not int or iterations < 1:
            raise ValueError("invalid step or iterations")
        force = np.broadcast_to(np.asarray(acceleration, float), self.x.shape)
        if not np.isfinite(force).all() or not np.isfinite(ground):
            raise ValueError("invalid force or floor")
        solids = []
        for start, end, radius in capsules:
            pair = np.asarray([start, end], float)
            if (
                pair.shape != (2, 3)
                or not np.isfinite(pair).all()
                or not 0 < radius < np.inf
            ):
                raise ValueError("invalid collision capsule")
            axis = pair[1] - pair[0]
            solids.append((pair[0], axis, max(axis @ axis, 1e-15), radius))
        x, a, b = self.x, self.a, self.b
        old = x.copy()
        x += dt * (self.v * np.exp(-dt * self.damping) + dt * force)
        x[self.pins] = roots
        alpha = self.compliance / (dt * dt)
        inv = 1 / (self.weight + alpha)
        n = len(x)
        degree = np.bincount(a, inv, n) + np.bincount(b, inv, n)
        relax = np.minimum(
            0.95,
            0.92
            / np.maximum(
                0.01, np.maximum(self.free[a] * degree[a], self.free[b] * degree[b])
            ),
        )
        lagrange = np.zeros_like(alpha)
        for it in range(iterations):
            diff = x[a] - x[b]
            dist = np.sqrt(np.einsum("ij,ij->i", diff, diff))
            dl = (self.length - dist - alpha * lagrange) * inv * relax
            lagrange += dl
            impulse = diff * (dl / np.maximum(1e-12, dist))[:, None]
            for j in range(3):
                x[:, j] += self.free * (
                    np.bincount(a, impulse[:, j], n) - np.bincount(b, impulse[:, j], n)
                )
            if it == iterations - 1 or it % 4 == 3:
                for start, axis, den, radius in solids:
                    rel = x - start
                    delta = rel - np.clip(rel @ axis / den, 0, 1)[:, None] * axis
                    rho = np.linalg.norm(delta, axis=1)
                    bad = rho < 1e-10
                    if bad.any():
                        normal = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
                        delta[bad] = (
                            normal / np.linalg.norm(normal) if axis.any() else [1, 0, 0]
                        )
                    normal = delta / np.where(bad, 1, rho)[:, None]
                    x += normal * (self.free * np.maximum(0, radius - rho))[:, None]
                x[:, 1] = np.maximum(ground, x[:, 1])
                x[self.pins] = roots
        self.v = (x - old) / dt
        if not np.isfinite(x).all():
            raise FloatingPointError("non-finite fabric position")
