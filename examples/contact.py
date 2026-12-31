"""Offline example. Compare nine authored keys against a continuous prop-aware track."""

import csv
import sys
from math import tau
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nb3_anchors import register_cels
from nb3_contact import Rim, progress, solve


def run():
    count = 193  # inclusive endpoints, 3.2 seconds at 60 Hz
    rim = Rim([0, 0, 152], [0, 0, 1], [1, 0, 0], 40.5)
    phase = [-0.958 + tau * progress(i / (count - 1)) for i in range(count)]
    keys = np.arange(0, count, 24)
    tips = np.array([rim.sample(phase[i])[0] for i in keys])
    linear = np.column_stack(
        [np.interp(np.arange(count), keys, axis) for axis in tips.T]
    )
    rows = []
    last = None
    for i in range(count):
        target, _basis = rim.sample(phase[i])
        last = solve(
            [65, 410, 397], target, [10, -112, -92], [298, 252], [1, 0, 0], last
        )
        if i in keys:
            np.testing.assert_allclose(last.tip, linear[i], atol=1e-9)
        rows.append([i, rim.distance(linear[i]), rim.distance(last.tip), *last.tip])
    # A different shot, unrelated units. Each cel has one manually marked anchor.
    path, shifts = register_cels(
        [0, 6, 14, 24, 29],
        [[20, 30], [25, 29], [28, 25], [28, 29], [30, 31]],
        36,
        pins=[2],
    )
    folder = Path("out/contact")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "rim.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "linear_mm", "solved_mm", "x_mm", "y_mm", "z_mm"])
        writer.writerows(rows)
    np.savetxt(
        folder / "anchors.csv",
        np.column_stack((path, shifts)),
        delimiter=",",
        fmt="%.6f",
        header="x,y,dx,dy",
        comments="",
    )
    baseline, solved = np.max(np.array(rows)[:, 1:3], axis=0)
    print(f"Maximum rim gap (mm): straight {baseline:.4f}, constrained {solved:.4f}")


if __name__ == "__main__":
    run()
