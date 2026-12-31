import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nb3_anchors import register_cels


class AnchorTests(unittest.TestCase):
    def test_hold(self):
        for n in (1, 15):
            line, delta = register_cels([0], [[23.0, 71.0]], n)
            self.assertFalse(delta.any())
            self.assertTrue((line == [23.0, 71.0]).all())

    def test_timing_and_pins(self):
        keys = [0, 5, 11, 22, 28, 36]
        marks = np.array([[9, 5], [10, 6], [13, 4], [7, 5], [6, 6], [2, 3]])
        path, shift = register_cels(keys, marks, 42, pins=[2])
        raw = np.repeat(marks, np.diff(keys + [42]), axis=0)
        np.testing.assert_allclose(raw + shift, path)
        np.testing.assert_allclose(path[[0, 11, 36, 41]], marks[[0, 2, -1, -1]])
        self.assertLess(
            np.std(np.diff(path, n=3, axis=0)), 0.05 * np.std(np.diff(raw, n=3, axis=0))
        )
        offset, _ = register_cels(keys, marks + [2, 5], 42, pins=[2])
        np.testing.assert_allclose(offset, path + [2, 5], atol=1e-7)

    def test_invalid(self):
        for keys in ([], [1], [0, 5], [0, 3, 2], [0.0, 1.0], [0, 0]):
            with self.assertRaises(ValueError):
                register_cels(keys, np.zeros((len(keys), 2)), 5)
        for kw in ({"fps": 0}, {"window": np.inf}, {"pins": [3]}):
            with self.assertRaises(ValueError):
                register_cels([0, 1], [[0, 0], [1, 1]], 4, **kw)
        with self.assertRaises(ValueError):
            register_cels([0], [[np.nan, 0]], 3)

    def test_banded_matches_direct_solution(self):
        rng = np.random.default_rng(72)
        for n in (2, 3, 4, 5, 14, 63, 121):
            k = np.unique([0, *rng.choice(n, size=min(n, 8), replace=False), n - 1])
            m = rng.random((len(k), 2))
            pinned = [0, len(k) // 2, len(k) - 1]
            actual, _ = register_cels(k, m, n, window=0.09, pins=pinned)
            # Dense least squares provides an independent oracle on tiny examples.
            eye = np.eye(n)
            jerk = np.diff(np.pad(eye, ((2, 2), (0, 0)), mode="edge"), 3, axis=0)
            design = np.vstack([eye[k], (60 * 0.09) ** 2.5 * jerk])
            rhs = np.vstack([m, np.zeros((len(jerk), 2))])
            fixed = np.unique(pinned)
            free = np.setdiff1d(np.arange(n), k[fixed])
            target = rhs - design[:, k[fixed]] @ m[fixed]
            expected = np.linalg.lstsq(design[:, free], target, rcond=None)[0]
            np.testing.assert_allclose(actual[free], expected, atol=1e-8)
