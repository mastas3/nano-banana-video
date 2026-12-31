"""Pose selection and the pose sheet. Generates its own scenes, no network."""

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nb3_poses
from nb3_body import controls, pose
from nb3_poses import choose, lend, performance, write_sheet
from nb3_skeleton import JOINTS, SEGMENTS, camera, cost_matrix, depths, features, paint_order
from nb3_stage import project


def tracks(keys, frames):
    seq = [pose(q)[0] for q in controls(keys, frames)]
    return {n: np.array([j[n] for j in seq]) for n in JOINTS}


def covers(spans, n):
    return spans[0][1] == 0 and spans[-1][2] == n and all(a[2] == b[1] for a, b in zip(spans, spans[1:]))


class Choose(unittest.TestCase):
    def setUp(self):
        x = np.array([0, 0.1, 0.2, 5, 5.1, 5.2, 5.1, 9, 9.1, 9.0, 9.2, 9.1])
        self.cost = abs(x[:, None] - x)

    def test_finds_the_groups_and_covers_every_frame(self):
        spans = choose(self.cost, count=3)
        self.assertEqual([(a, b) for _, a, b in spans], [(0, 3), (3, 7), (7, 12)])
        self.assertTrue(all(a <= d < b for d, a, b in spans))
        self.assertEqual(choose(self.cost, tolerance=0.3), spans)

    def test_matches_brute_force(self):
        c = np.random.default_rng(3).random((9, 9))
        np.fill_diagonal(c, 0)
        best = np.inf
        for i in range(1, 8):
            for j in range(i + 1, 9):
                parts = [(0, i), (i, j), (j, 9)]
                best = min(best, sum(min(c[d, a:b].sum() for d in range(a, b)) for a, b in parts))
        got = sum(c[d, a:b].sum() for d, a, b in choose(c, count=3))
        self.assertAlmostEqual(got, best)

    def test_required_hold_and_impossible_requests(self):
        spans = choose(self.cost, count=4, required=[1, 6], hold=2)
        self.assertLessEqual({1, 6}, {d for d, _, _ in spans})
        self.assertGreaterEqual(min(b - a for _, a, b in spans), 2)
        self.assertTrue(covers(spans, 12))
        for words, kw in (
            ("2 required", {"count": 1, "required": [1, 6]}),
            ("at most --count 4", {"count": 5, "hold": 3}),
            ("outside", {"count": 2, "required": [12]}),
            ("does not fit", {"count": 1, "hold": 13}),
            ("either", {"count": 2, "tolerance": 1.0}),
            ("either", {}),
        ):
            with self.assertRaisesRegex(ValueError, words):
                choose(self.cost, **kw)
        with self.assertRaisesRegex(ValueError, "square"):
            choose(self.cost[:3], count=1)

    def test_recurring_poses_share_a_drawing(self):
        x = np.tile(np.repeat([0.0, 4.0], 5), 4)
        cost = abs(x[:, None] - x)
        spans = choose(cost, tolerance=0.5, hold=2, reuse=True)
        self.assertEqual(len({d for d, _, _ in spans}), 2)
        self.assertEqual(len(spans), 8)
        self.assertTrue(covers(spans, 40))
        self.assertEqual(max(cost[d, a:b].max() for d, a, b in spans), 0)
        self.assertLessEqual({7}, {d for d, _, _ in choose(cost, count=3, required=[7], reuse=True)})


class Cost(unittest.TestCase):
    def setUp(self):
        self.still = {"f": 0, "yaw": 0, "arm_l": [-60, -40, 0, 0]}

    def price(self, change, yaw=0):
        c = cost_matrix(features(tracks([self.still, {"f": 1, **change}], 2), yaw))
        self.assertAlmostEqual(c[0, 0], 0, places=5)
        return c

    def test_knows_what_a_warp_can_fix(self):
        bend = self.price({"arm_l": [-20, 0, 0, 0]})[0, 1]
        end_on = self.price({"arm_l": [-60, -40, 80, 80]})
        turned = self.price({"yaw": 60})[0, 1]
        self.assertGreater(bend, 0.5)
        self.assertGreater(turned, 3 * bend)
        # Pulling a limb out of a drawing that shows it end on is worse than shortening it.
        self.assertGreater(end_on[1, 0], 2 * end_on[0, 1])

    def test_moving_or_rotating_the_whole_picture_is_free(self):
        self.assertAlmostEqual(self.price({"root": [2, 1.4, 0]})[0, 1], 0, places=5)
        p = tracks([self.still], 1)
        a = np.radians(35)
        spin = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        both = {n: np.array([v[0], v[0] @ spin.T]) for n, v in p.items()}
        self.assertLess(cost_matrix(features(both, 0))[0, 1], 1e-4)

    def test_view_and_order_agree_with_the_stage(self):
        p = np.array([0.3, 1.1, -0.7])
        for yaw in (0, 18, -75, 140):
            seen = camera(yaw) @ p
            np.testing.assert_allclose(project(p, np.zeros(2), 100, yaw), seen[:2] * [100, -100])
        joints = pose({})[0]
        front = paint_order(depths(joints, 0))
        self.assertEqual(sorted(front), sorted(SEGMENTS))
        self.assertLess(front.index("upperarm_r"), front.index("torso"))
        self.assertGreater(front.index("upperarm_l"), front.index("torso"))
        behind = paint_order(depths(joints, 180))
        self.assertGreater(behind.index("upperarm_r"), behind.index("torso"))

    def test_bad_tracks_name_the_joint(self):
        p = tracks([self.still], 3)
        with self.assertRaisesRegex(ValueError, "knee_l"):
            features({n: v for n, v in p.items() if n != "knee_l"}, 0)
        p["wrist_r"] = np.full((3, 3), np.nan)
        with self.assertRaisesRegex(ValueError, "wrist_r"):
            features(p, 0)

    def test_hidden_limb_is_borrowed_from_a_drawing_that_shows_it(self):
        keys = [{"f": 0, "arm_r": [-90, -90, 0, 0]}, {"f": 20, "arm_r": [-30, 10, 0, 0]}]
        f = features(tracks(keys, 21), 0)
        self.assertEqual(lend(f, [(0, 0, 10), (20, 10, 21)]), [{"arm_r": 20}, {}])
        self.assertEqual(lend(f, [(0, 0, 21)]), [{}])


class Sheet(unittest.TestCase):
    def test_files_marks_and_prompt(self):
        doc = json.loads((ROOT / "examples/body.json").read_text())
        actor, path = performance(doc)
        self.assertEqual(len(path["pelvis"]), 181)
        with tempfile.TemporaryDirectory() as tmp:
            sheet = write_sheet(doc, tmp, [(9, 0, 60), (107, 60, 181)], actor, path, 512, "a tall fencer")
            self.assertEqual(sheet, json.loads((Path(tmp) / "poses.json").read_text()))
            self.assertEqual([s["to"] for s in sheet["spans"]], [60, 181])
            for item in sheet["drawings"]:
                with Image.open(Path(tmp) / item["reference"]) as im:
                    pixels = np.asarray(im.convert("RGB"), int)
                self.assertEqual(pixels.shape, (512, 512, 3))
                key = np.array([int(sheet["key"][i : i + 2], 16) for i in (1, 3, 5)])
                figure = abs(pixels - key).max(-1) > 60
                self.assertFalse(figure[[0, -1]].any() or figure[:, [0, -1]].any())
                self.assertEqual(set(item["marks"]), set(JOINTS))
                for name in ("head", "chest", "elbow_l", "wrist_l", "knee_l", "ankle_l", "knee_r"):
                    x, y = item["marks"][name]
                    self.assertTrue(figure[int(y), int(x)], name)
                text = (Path(tmp) / item["reference"]).with_suffix(".txt").read_text()
                self.assertIn("a tall fencer", text)
                self.assertIn(sheet["key"], text)
                self.assertIn("faces to the right", text)

    def test_command_protects_corrected_marks(self):
        parser = argparse.ArgumentParser()
        nb3_poses.add_parser(parser.add_subparsers())
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "scene.json"
            actor = {"id": "hero", "keys": [{"f": 0}]}
            scene = {"width": 640, "height": 360, "frames": 12, "actors": [actor]}
            plan.write_text(json.dumps(scene))
            args = ["poses", str(plan), "-o", tmp + "/sheet", "--count", "1", "--size", "256"]
            options = parser.parse_args(args)
            options.func(options)
            with self.assertRaisesRegex(SystemExit, "corrected marks"):
                options.func(options)
            options = parser.parse_args(args[:4] + ["--count", "1", "--actor", "nobody", "--redo"])
            with self.assertRaisesRegex(SystemExit, "nobody"):
                options.func(options)


if __name__ == "__main__":
    unittest.main()
