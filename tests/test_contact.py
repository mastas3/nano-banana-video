import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nb3_contact import Rim, progress, solve, transport


class ContactTests(unittest.TestCase):
    def test_tilted_rim_continuous_sweep(self):
        rim = Rim((2, 5, -3), (1, 3, 4), (1, 0, 1), 1.5)
        root = np.array([-6.0, 0, 1.0])
        pose = None
        for t in np.linspace(0, 1, 241):
            target, frame = rim.sample(5 * np.pi * progress(t))
            np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(frame), 1.0)
            old = pose
            pose = solve(root, target, frame @ [0.2, 0.4, 0.1], (7, 6), [0, 1, 0], pose)
            self.assertLess(rim.distance(pose.tip), 1e-11)
            self.assertLess(pose.miss, 1e-11)
            self.assertAlmostEqual(np.linalg.norm(pose.elbow - root), 7.0)
            self.assertAlmostEqual(np.linalg.norm(pose.elbow - pose.wrist), 6.0)
            if old is not None:
                self.assertGreater(pose.bend @ old.bend, 0.98)

    def test_contact_and_lift(self):
        r = Rim([0, 0, 0], [0, 0, 1], [1, 0, 0], 7)
        self.assertAlmostEqual(r.distance(r.sample(0.74, 4)[0]), 4.0)
        self.assertAlmostEqual(r.distance([5, 0, 0]), 2.0)
        self.assertEqual(progress(-1), 0.0)
        self.assertEqual(progress(2), 1.0)
        self.assertLess(1 - progress(0.9999), 1e-10)

    def test_degeneracies(self):
        origin = np.zeros(3)
        for target in ([0, 0, 0], [1, 0, 0], [2, 0, 0]):
            p = solve(origin, target, origin, (1, 1), [1, 0, 0])
            self.assertAlmostEqual(np.linalg.norm(p.wrist - p.elbow), 1.0)
        for dist, miss in ((0.3, 0.7), (8.0, 3.0)):
            args = (origin, [dist, 0, 0], origin, (3, 2), [1, 0, 0])
            with self.assertRaises(ValueError):
                solve(*args)
            self.assertAlmostEqual(solve(*args, strict=False).miss, miss)
        np.testing.assert_allclose(
            transport([1, 0, 0], [-1, 0, 0], [0, 1, 0]), [0, 1, 0]
        )
        with self.assertRaises(ValueError):
            Rim(origin, [0, 0, 1], [0, 0, 1], 1)
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                progress(bad)
