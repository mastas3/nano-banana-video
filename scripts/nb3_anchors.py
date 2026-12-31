"""Register a sequence of cels to a smooth landmark path, with protected poses."""

from __future__ import annotations

import numpy as np


def register_cels(starts, anchors, frames, *, fps=60, window=0.12, pins=()):
    """Return the fitted path and translation per output frame in input units.

    starts: integer frame at which each drawing first appears, beginning with 0.
    anchors: (x, y) of the same landmark on each drawing, in common coordinates.
    frames: length of this *single shot* including the held last drawing.
    window: regularization timescale in seconds. Increase to suppress more jitter.
    pins: additional drawing indices whose positions must be hit on their first frame.
    First, last and end-of-hold positions are fixed. The banded solver uses
    time and memory proportional to the number of output frames.
    """
    keys = np.asarray(starts)
    marks = np.asarray(anchors, dtype=float)
    if not isinstance(frames, (int, np.integer)) or frames < 1:
        raise ValueError("expected positive frame count")
    if (
        keys.ndim != 1
        or not len(keys)
        or keys.dtype.kind not in "iu"
        or keys[0] != 0
        or np.any(keys[1:] <= keys[:-1])
        or keys[-1] >= frames
    ):
        raise ValueError("expected increasing frame indices starting at zero")
    if marks.shape != (len(keys), 2) or not np.isfinite(marks).all():
        raise ValueError("expected one finite 2D anchor per drawing")
    if not (0 < fps < np.inf and 0 < window < np.inf):
        raise ValueError("expected positive finite fps and window")
    indices = list(pins)
    if any(
        not isinstance(i, (int, np.integer)) or not 0 <= i < len(keys) for i in indices
    ):
        raise ValueError("pin must be a drawing index")
    held = marks[np.searchsorted(keys, np.arange(frames), side="right") - 1]
    if len(keys) == 1:
        return held, np.zeros_like(held)
    # Minimize position error at drawing changes + integrated squared jerk.
    # Scale finite differences for time, so a 60 Hz render can be rerun at 120.
    # Replicating endpoints twice penalizes entry and exit velocity/acceleration.
    # H[i, i+d] is stored in band[d, i]. A third difference touches
    # four neighbors, so H has only three nonzero superdiagonals.
    band = np.zeros((4, frames))
    index = np.clip(np.arange(frames + 1)[:, None] + np.arange(-2, 2), 0, frames - 1)
    coeff = [-1.0, 3.0, -3.0, 1.0]
    for i, left in enumerate(index.T):
        for j, right in enumerate(index.T):
            mask = left <= right
            np.add.at(band, (right[mask] - left[mask], left[mask]), coeff[i] * coeff[j])
    band *= (window * fps) ** 5
    band[0, keys] += 1.0
    rhs = np.zeros_like(held)
    rhs[keys] = marks
    lock = np.zeros(frames, dtype=bool)
    lock[keys[[0, len(keys) - 1, *indices]]] = True
    lock[-1] = True
    # Eliminate pinned coordinates from the right-hand side before factoring.
    for d in range(1, min(4, frames)):
        value = band[d, :-d]
        rhs[d:] -= (value * lock[:-d])[:, None] * held[:-d]
        rhs[:-d] -= (value * lock[d:])[:, None] * held[d:]
        value[lock[:-d] | lock[d:]] = 0.0
    band[0, lock] = 1.0
    rhs[lock] = held[lock]
    # Symmetric elimination in the band, followed by backward substitution.
    # Both coordinates share the same factorization.
    for i in range(frames):
        width = min(4, frames - i)
        pivot = band[0, i]
        if pivot <= 0 or not np.isfinite(pivot):
            raise ValueError("unstable registration, reduce fps or window")
        for d in range(1, width):
            ratio = band[d, i] / pivot
            band[: width - d, i + d] -= ratio * band[d:width, i]
            rhs[i + d] -= ratio * rhs[i]
    for i in reversed(range(frames)):
        width = min(4, frames - i)
        rhs[i] -= band[1:width, i] @ rhs[i + 1 : i + width]
        rhs[i] /= band[0, i]
    return rhs, rhs - held
